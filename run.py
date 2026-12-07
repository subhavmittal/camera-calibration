import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from calib import calibrate
from calib.ar import HEAD_TURN, align_poses, draw_figure, figure_blocks
from calib.camera import project, undistortion_maps
from calib.corners import (board_points, find_corners, guess_pattern, load_gray)

NAMES = ["fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3"]


def detect(folder, pattern):
    paths = sorted(p for p in Path(folder).glob("*")
                   if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"})
    images = [(p, load_gray(p)) for p in paths]
    images = [(p, g) for p, g in images if g is not None]
    if not images:
        raise SystemExit(f"no images found in {folder}")

    if pattern is None:
        try:
            pattern = guess_pattern([g for _, g in images])
        except ValueError as e:
            raise SystemExit(str(e))
    print(f"board: {pattern[0]}x{pattern[1]} inner corners")

    size = images[0][1].shape[::-1]
    names, points = [], []
    for path, gray in images:
        if gray.shape[::-1] != size:
            print(f"  skip {path.name}: size differs from the first image")
            continue
        corners = find_corners(gray, pattern)
        if corners is None:
            print(f"  skip {path.name}: board not found")
            continue
        names.append(path)
        points.append(corners)
    print(f"using {len(points)} of {len(images)} images, {size[0]}x{size[1]} px")
    return names, points, size, pattern


def opencv_reference(obj, points, size):
    rms, K, dist, _, _ = cv2.calibrateCamera(
        [obj.astype(np.float32)] * len(points),
        [p.astype(np.float32) for p in points], size, None, None)
    return rms, np.array([K[0, 0], K[1, 1], K[0, 2], K[1, 2], *dist.ravel()[:5]])


def read_colour(path):
    return cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)

def shrink(img, width):
    scale = width / img.shape[1]
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def save_figures(out, result, obj, paths, points, size):
    worst = int(np.argmax(result.view_errors))
    img = read_colour(paths[worst])
    predicted = project(obj, result.intrinsics, result.rotations[worst],
                        result.translations[worst])
    r = max(3, size[0] // 200)
    overlay = img.copy()
    for found, model in zip(points[worst], predicted):
        cv2.circle(overlay, tuple(map(int, found.round())), r, (0, 255, 0), 4)
        cv2.drawMarker(overlay, tuple(map(int, model.round())), (0, 0, 255),
                       cv2.MARKER_CROSS, 2 * r, 3)
    cv2.imwrite(str(out / "reprojection_worst.jpg"), shrink(overlay, 1000))

    undistorted = cv2.remap(img, *undistortion_maps(result.intrinsics, size),
                            cv2.INTER_LINEAR)
    cv2.imwrite(str(out / "undistorted.jpg"), shrink(np.hstack([img, undistorted]), 1600))


def save_ar(out, result, paths, pattern, square):
    folder = out / "ar"
    folder.mkdir(exist_ok=True)
    poses = align_poses((load_gray(p) for p in paths), result.intrinsics,
                        result.rotations, result.translations, pattern, square)
    for path, (R, t) in zip(paths, poses):
        img = draw_figure(read_colour(path), result.intrinsics, R, t, pattern, square)
        cv2.imwrite(str(folder / path.name), shrink(img, 800))
    return poses


def _facing(pose, intr, size, pattern, square):
    R, t = pose
    # skip photos where the figure goes out of frame
    pts = np.vstack([v for v, _ in figure_blocks(pattern, square, lift=1)])
    px = project(pts, intr, R, t)
    if (px < 20).any() or (px > np.array(size) - 20).any():
        return -2
    centre = np.array([pattern[0] - 1, pattern[1] - 1, 0]) * square / 2
    to_cam = -R.T @ t - centre
    look = np.array([np.cos(HEAD_TURN), np.sin(HEAD_TURN), 0])
    return look @ to_cam / np.linalg.norm(to_cam)


def save_wave(out, result, path, pose, pattern, square):
    img = shrink(read_colour(path), 1200)
    intr = result.intrinsics.copy()
    intr[:4] *= img.shape[1] / read_colour(path).shape[1]

    # crop around the board, with some room above for the arm
    corners = project(board_points(pattern, square), intr, *pose)
    lo, hi = corners.min(axis=0), corners.max(axis=0)
    pad = 0.3 * (hi - lo)
    x0, y0 = np.maximum(lo - pad, 0).astype(int)
    x1, y1 = (hi + pad).astype(int)

    # arm up, wave twice, arm down
    ease = (1 - np.cos(np.linspace(0, np.pi, 8))) / 2
    moves = ([(a, 0) for a in ease] + [(1, np.sin(p)) for p in np.linspace(0, 4 * np.pi, 25)]
             + [(a, 0) for a in ease[::-1]])
    frames = []
    for lift, swing in moves:
        frame = draw_figure(img, intr, *pose, pattern, square, lift, swing)[y0:y1, x0:x1]
        frames.append(Image.fromarray(cv2.cvtColor(shrink(frame, 420), cv2.COLOR_BGR2RGB)))
    # one palette for all frames keeps the gif small and stops flicker
    pal = frames[len(frames) // 2].quantize(128)
    frames = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    frames[0].save(out / "wave.gif", save_all=True, append_images=frames[1:],
                   duration=70, loop=0, optimize=True)


def main():
    parser = argparse.ArgumentParser(description="Calibrate a camera from checkerboard photos.")
    parser.add_argument("images", nargs="?", default="images")
    parser.add_argument("--pattern", help="inner corners, e.g. 9x6 (detected if omitted)")
    parser.add_argument("--square", type=float, default=1.0, help="square side, e.g. in mm")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    pattern = tuple(map(int, args.pattern.lower().split("x"))) if args.pattern else None
    paths, points, size, pattern = detect(args.images, pattern)
    obj = board_points(pattern, args.square)

    if len(points) < 3:
        raise SystemExit("need the board in at least 3 images (check --pattern)")
    try:
        result = calibrate(obj, points, size)
    except ValueError as e:
        raise SystemExit(str(e))
    cv_rms, cv_intr = opencv_reference(obj, points, size)

    print(f"\n{'':4}{'ours':>12}{'std err':>10}{'OpenCV':>12}")
    for name, a, s, b in zip(NAMES, result.intrinsics, result.std, cv_intr):
        print(f"{name:4}{a:12.4f}{s:10.4f}{b:12.4f}")
    print(f"\nRMS reprojection error (px): closed form {result.initial_rms:.4f}, "
          f"refined {result.rms:.4f}, OpenCV {cv_rms:.4f}")
    print("\nper view:")
    for path, err in zip(paths, result.view_errors):
        flag = "  <- much worse than the rest, check or remove" \
            if err > max(3 * np.median(result.view_errors), 0.5) else ""
        print(f"  {path.name:30} {err:.4f}{flag}")
    if np.any(result.std[:2] > 0.01 * result.intrinsics[:2]):
        print("\nwarning: focal length is poorly constrained, "
              "add photos with the board tilted in different directions")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {
        "image_size": size,
        "pattern": pattern,
        "square": args.square,
        "K": result.K.tolist(),
        "dist": result.dist.tolist(),
        "rms": float(result.rms),
        "opencv_rms": float(cv_rms),
        "views": [{"image": p.name, "rms": float(e), "R": R.tolist(), "t": t.tolist()}
                  for p, e, R, t in zip(paths, result.view_errors,
                                        result.rotations, result.translations)],
    }
    (out / "calibration.json").write_text(json.dumps(report, indent=2))
    save_figures(out, result, obj, paths, points, size)
    poses = save_ar(out, result, paths, pattern, args.square)
    # closest to a head-on look at the face
    face = max(range(len(paths)), key=lambda i: _facing(poses[i], result.intrinsics, size, pattern, args.square))
    save_wave(out, result, paths[face], poses[face], pattern, args.square)
    print(f"\nsaved to {out}/")


if __name__ == "__main__":
    main()

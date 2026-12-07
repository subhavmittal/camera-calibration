"""Augmented reality: stand a cube on the board using the calibrated camera and
the board pose of each photo. OpenCV is only used to fill and draw polygons."""
import cv2
import numpy as np

from .camera import project

# corners of a unit cube; z = -1 is up, out of the board towards the camera
VERTICES = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                     [0, 0, -1], [1, 0, -1], [1, 1, -1], [0, 1, -1]], float)
# each face listed so that its normal (right-hand rule) points outwards
FACES = [(0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]
COLOURS = [(90, 60, 30), (80, 200, 255), (60, 120, 230), (200, 140, 40),
           (90, 170, 60), (170, 80, 160)]  # BGR


def cube_vertices(pattern, square, side=3):
    """A cube of `side` squares in the middle of the board."""
    centre = np.array([pattern[0] - 1, pattern[1] - 1, 0]) / 2
    return (centre + side * (VERTICES - [0.5, 0.5, 0])) * square


def visible_faces(vertices, R, t):
    """Indices of the faces turned towards the camera, farthest first."""
    cam = vertices @ R.T + t
    seen = []
    for k, face in enumerate(FACES):
        p = cam[list(face)]
        normal = np.cross(p[1] - p[0], p[2] - p[1])
        if normal @ p.mean(axis=0) < 0:
            seen.append((np.linalg.norm(p.mean(axis=0)), k))
    return [k for _, k in sorted(seen, reverse=True)]


def draw_cube(img, intrinsics, R, t, pattern, square, alpha=0.8):
    vertices = cube_vertices(pattern, square)
    steps = np.linspace(0, 1, 20, endpoint=False)[:, None]
    thickness = max(2, img.shape[1] // 400)
    out = img.copy()
    for k in visible_faces(vertices, R, t):
        p = vertices[list(FACES[k])]
        # project many points per edge, so the edges follow the lens distortion
        outline = np.vstack([a + steps * (b - a) for a, b in zip(p, np.roll(p, -1, axis=0))])
        pixels = project(outline, intrinsics, R, t).round().astype(np.int32)
        layer = out.copy()
        cv2.fillPoly(layer, [pixels], COLOURS[k], cv2.LINE_AA)
        out = cv2.addWeighted(layer, alpha, out, 1 - alpha, 0)
        cv2.polylines(out, [pixels], True, (20, 20, 20), thickness, cv2.LINE_AA)
    return out

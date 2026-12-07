"""Augmented reality: sit a little blocky stick figure on the board using the
calibrated camera and the board pose of each photo. OpenCV is only used to fill
polygons and blur.

Every part of the figure is a cuboid in board coordinates. The faces are drawn
with a depth buffer, so blocks that overlap or cross hide each other correctly,
and a blurred shadow on the paper ties the figure to the surface.
"""
import cv2
import numpy as np

from .camera import project

# joints as (forward, left, up), in board squares, for a figure sitting with its
# knees up and leaning back on its hands
JOINTS = {
    "hip": (0.0, 0.0, 0.25), "neck": (-0.55, 0.0, 1.85), "head": (-0.55, 0.0, 2.45),
    "chest": (-0.45, 0.0, 1.55),
    "l_elbow": (-1.15, 0.55, 0.9), "l_hand": (-1.45, 0.7, 0.16),
    "r_elbow": (-1.15, -0.55, 0.9), "r_hand": (-1.45, -0.7, 0.16),
    "l_knee": (1.0, 0.35, 1.25), "l_foot": (1.75, 0.45, 0.16),
    "r_knee": (1.2, -0.4, 1.0), "r_foot": (2.15, -0.5, 0.16),
}
LIMBS = [("hip", "chest"), ("chest", "neck"),
         ("chest", "l_elbow"), ("l_elbow", "l_hand"),
         ("chest", "r_elbow"), ("r_elbow", "r_hand"),
         ("hip", "l_knee"), ("l_knee", "l_foot"),
         ("hip", "r_knee"), ("r_knee", "r_foot")]
SIZE = 1.2             # overall scale of the figure
THICKNESS = 0.24       # side of a limb's cross-section, in squares
HEAD = 0.95            # side of the head cube
BODY_COLOUR = (40, 100, 235)   # BGR
FACE_COLOUR = (30, 25, 30)

# unit cube centred on the origin, and its six faces
CORNERS = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)])
FACES = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
LIGHT = np.array([-0.4, -0.75, -0.55])  # towards the light, in camera coordinates


def figure_joints(pattern, square, R, t, turn=0.5):
    """Joint positions in board coordinates. The figure sits in the middle of the
    board, side-on in the picture, turned `turn` radians towards the viewer."""
    centre = np.array([pattern[0] - 1, pattern[1] - 1, 0]) * square / 2
    right = R[0] * [1, 1, 0]               # the image's x axis, laid on the board
    right /= np.linalg.norm(right)
    up = np.array([0, 0, -1.0])            # -z comes out of the board
    near = np.cross(up, right)             # along the board, towards the viewer
    if near @ (-R.T @ t - centre) < 0:
        near = -near
    forward = np.cos(turn) * right + np.sin(turn) * near
    axes = np.array([forward, np.cross(up, forward), up])
    # shift back a little so the whole body, legs included, is centred
    return {name: centre + SIZE * square * (np.array(p) - [0.35, 0, 0]) @ axes
            for name, p in JOINTS.items()}


def _box(centre, axes, sides):
    """The 8 corners of a cuboid with edge lengths `sides` along the rows of `axes`."""
    return centre + (CORNERS * sides) @ axes


def _beam(a, b, width):
    """A cuboid running from a to b, a little longer so that joints close up."""
    along = b - a
    length = np.linalg.norm(along)
    along = along / length
    side = np.cross(along, [0, 0, 1.0] if abs(along[2]) < 0.9 else [1.0, 0, 0])
    side /= np.linalg.norm(side)
    axes = np.array([along, side, np.cross(along, side)])
    return _box((a + b) / 2, axes, [length + 0.7 * width, width, width])


def _head(joints, square, R, t, turn=0.4):
    """The head cube, its eyes and its smile. It looks towards the camera, turned
    a little so that a side of the cube shows."""
    head, camera = joints["head"], -R.T @ t
    to_camera = (camera - head) / np.linalg.norm(camera - head)
    up = -R[1] - (-R[1] @ to_camera) * to_camera   # "up" in the picture
    up /= np.linalg.norm(up)
    left = np.cross(to_camera, up)
    forward = np.cos(turn) * to_camera + np.sin(turn) * left
    axes = np.array([forward, np.cross(up, forward), up])
    side = SIZE * HEAD * square

    def on_face(x, y, w, h):
        """A small block standing on the front of the head, in head-side units."""
        centre = head + side * np.array([0.53, x, y]) @ axes
        return _box(centre, axes, side * np.array([0.08, w, h]))

    cube = _box(head, axes, [side] * 3)
    eyes = [on_face(x, 0.14, 0.14, 0.17) for x in (-0.2, 0.2)]
    smile = [on_face(x, y, 0.12, 0.09)
             for x, y in ((-0.24, -0.13), (-0.12, -0.22), (0, -0.23),
                          (0.12, -0.22), (0.24, -0.13))]
    return cube, eyes + smile


def figure_blocks(pattern, square, R, t):
    """All cuboids of the figure as (corners, colour) pairs."""
    joints = figure_joints(pattern, square, R, t)
    width = SIZE * THICKNESS * square
    body = [_beam(joints[a], joints[b], width) for a, b in LIMBS]
    flat = np.eye(3)
    for end in ("l_hand", "r_hand", "l_foot", "r_foot"):
        body.append(_box(joints[end], flat, [1.2 * width] * 3))
    cube, features = _head(joints, square, R, t)
    return ([(v, BODY_COLOUR) for v in body + [cube]]
            + [(v, FACE_COLOUR) for v in features])


def _outline(corners, intrinsics, R, t):
    """Pixel outline of a polygon, following the lens distortion along each edge."""
    steps = np.linspace(0, 1, 12, endpoint=False)[:, None]
    points = np.vstack([a + steps * (b - a)
                        for a, b in zip(corners, np.roll(corners, -1, axis=0))])
    return project(points, intrinsics, R, t)


def _shadow(img, blocks, intrinsics, R, t, square):
    """Darken the paper under the figure, more where it touches."""
    soft = np.zeros(img.shape[:2], np.float32)
    contact = soft.copy()
    for corners, _ in blocks:
        height = -corners[:, 2].max()          # lowest point above the board
        pixels = project(corners * [1, 1, 0], intrinsics, R, t).astype(np.float32)
        hull = cv2.convexHull(pixels).astype(np.int32)
        cv2.fillConvexPoly(soft, hull, 0.35)
        if height < 0.15 * square:             # resting on the paper
            cv2.fillConvexPoly(contact, hull, 0.55)
    depth = (blocks[0][0].mean(axis=0) @ R.T + t)[2]
    unit = intrinsics[0] * square / depth      # one board square, in pixels
    mask = np.maximum(cv2.GaussianBlur(soft, (0, 0), 0.22 * unit),
                      cv2.GaussianBlur(contact, (0, 0), 0.07 * unit))
    return (img * (1 - mask[..., None])).astype(np.uint8)


def _draw_face(img, zbuffer, corners, colour, intrinsics, R, t, line):
    """Paint one flat face wherever it is the nearest thing seen so far."""
    cam = corners @ R.T + t
    normal = np.cross(cam[1] - cam[0], cam[2] - cam[0])
    normal /= np.linalg.norm(normal)
    pixels = _outline(corners, intrinsics, R, t).round().astype(np.int32)

    h, w = img.shape[:2]
    x0, y0 = np.maximum(pixels.min(axis=0) - line, 0)
    x1, y1 = np.minimum(pixels.max(axis=0) + line + 1, [w, h])
    if x0 >= x1 or y0 >= y1:
        return
    local = pixels - [x0, y0]
    fill = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(fill, [local], 1)
    edge = np.zeros_like(fill)
    cv2.polylines(edge, [local], True, 1, line)

    # depth where each pixel's ray meets the plane of the face
    fx, fy, cx, cy = intrinsics[:4]
    ray_x = (np.arange(x0, x1) - cx) / fx
    ray_y = (np.arange(y0, y1) - cy) / fy
    facing = normal[0] * ray_x[None, :] + normal[1] * ray_y[:, None] + normal[2]
    facing = np.where(np.abs(facing) < 1e-9, 1e-9, facing)
    depth = (normal @ cam[0]) / facing

    region = zbuffer[y0:y1, x0:x1]
    nearer = (fill > 0) & (depth < region)
    region[nearer] = depth[nearer]
    light = 0.55 + 0.55 * max(0.0, normal @ LIGHT / np.linalg.norm(LIGHT))
    patch = img[y0:y1, x0:x1]
    patch[nearer] = np.clip(np.array(colour) * light, 0, 255)
    patch[nearer & (edge > 0)] = np.array(colour) * 0.35


def draw_figure(img, intrinsics, R, t, pattern, square):
    blocks = figure_blocks(pattern, square, R, t)
    out = _shadow(img, blocks, intrinsics, R, t, square)
    zbuffer = np.full(img.shape[:2], np.inf)
    line = max(2, img.shape[1] // 500)
    camera = -R.T @ t
    for corners, colour in blocks:
        for face in FACES:
            p = corners[list(face)]
            normal = np.cross(p[1] - p[0], p[2] - p[0])
            if normal @ (p.mean(axis=0) - corners.mean(axis=0)) < 0:
                p, normal = p[::-1], -normal   # make the normal point outwards
            if normal @ (camera - p.mean(axis=0)) > 0:
                _draw_face(out, zbuffer, p, colour, intrinsics, R, t, line)
    return out

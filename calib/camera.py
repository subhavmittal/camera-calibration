"""Pinhole camera with Brown-Conrady distortion. Intrinsics are stored as
(fx, fy, cx, cy, k1, k2, p1, p2, k3)."""
import numpy as np


def distort(xy, dist):
    k1, k2, p1, p2, k3 = dist
    x, y = xy[:, 0], xy[:, 1]
    r2 = x**2 + y**2
    radial = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
    xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x**2)
    yd = y * radial + p1 * (r2 + 2 * y**2) + 2 * p2 * x * y
    return np.column_stack([xd, yd])


def project(points, intrinsics, R, t):
    """World points (N, 3) -> pixels (N, 2)."""
    f, c, dist = intrinsics[:2], intrinsics[2:4], intrinsics[4:]
    cam = points @ R.T + t
    return distort(cam[:, :2] / cam[:, 2:], dist) * f + c


def camera_matrix(intrinsics):
    fx, fy, cx, cy = intrinsics[:4]
    return np.array([[fx, 0, cx],
                     [0, fy, cy],
                     [0, 0, 1]])


def undistortion_maps(intrinsics, image_size):
    # for every pixel of the ideal image, find where to sample the real one
    w, h = image_size
    f, c, dist = intrinsics[:2], intrinsics[2:4], intrinsics[4:]
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    xy = (np.column_stack([u.ravel(), v.ravel()]) - c) / f
    src = (distort(xy, dist) * f + c).astype(np.float32)
    return src[:, 0].reshape(h, w), src[:, 1].reshape(h, w)

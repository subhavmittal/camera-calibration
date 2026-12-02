import numpy as np


def normalizing_transform(pts):
    # Hartley: centroid at the origin, mean distance sqrt(2)
    c = pts.mean(axis=0)
    s = np.sqrt(2) / np.linalg.norm(pts - c, axis=1).mean()
    return np.array([[s, 0, -s * c[0]],
                     [0, s, -s * c[1]],
                     [0, 0, 1]])


def to_homogeneous(pts):
    return np.column_stack([pts, np.ones(len(pts))])


def find_homography(src, dst):
    """Normalized DLT for H such that dst ~ H @ src."""
    T_src, T_dst = normalizing_transform(src), normalizing_transform(dst)
    p = to_homogeneous(src) @ T_src.T
    q = to_homogeneous(dst) @ T_dst.T

    A = np.zeros((2 * len(src), 9))
    A[0::2, 0:3] = p
    A[0::2, 6:9] = -q[:, [0]] * p
    A[1::2, 3:6] = p
    A[1::2, 6:9] = -q[:, [1]] * p

    H = np.linalg.svd(A)[2][-1].reshape(3, 3)
    H = np.linalg.inv(T_dst) @ H @ T_src
    return H / H[2, 2]

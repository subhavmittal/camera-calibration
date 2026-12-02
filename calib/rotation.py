import numpy as np


def skew(v):
    return np.array([[0, -v[2], v[1]],
                     [v[2], 0, -v[0]],
                     [-v[1], v[0], 0]])


def rodrigues(r):
    """Axis-angle vector -> rotation matrix."""
    theta = np.linalg.norm(r)
    if theta < 1e-12:
        return np.eye(3) + skew(r)
    K = skew(r / theta)
    return np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * K @ K


def log_map(R):
    """Rotation matrix -> axis-angle vector."""
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    cos = np.clip((np.trace(R) - 1) / 2, -1, 1)
    sin = np.linalg.norm(w) / 2
    theta = np.arctan2(sin, cos)

    if sin > 1e-6:
        return theta * w / (2 * sin)
    if cos > 0:
        return w / 2

    # near 180 degrees w vanishes, so take the axis from the symmetric part
    A = (R + R.T) / 2 - cos * np.eye(3)
    axis = A[:, np.argmax(np.diag(A))]
    axis /= np.linalg.norm(axis)
    if axis @ w < 0:
        axis = -axis
    return theta * axis

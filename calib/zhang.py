"""Closed-form initial estimate from Zhang, "A flexible new technique for
camera calibration" (2000)."""
import numpy as np


def _v(H, i, j):
    # h_i^T B h_j = v_ij . b  with  b = (B11, B12, B22, B13, B23, B33)
    a, b = H[:, i], H[:, j]
    return np.array([a[0] * b[0],
                     a[0] * b[1] + a[1] * b[0],
                     a[1] * b[1],
                     a[2] * b[0] + a[0] * b[2],
                     a[2] * b[1] + a[1] * b[2],
                     a[2] * b[2]])


def intrinsics_from_homographies(homographies, image_size):
    """B = K^-T K^-1 is the image of the absolute conic. Each view gives
    h1^T B h2 = 0 and h1^T B h1 = h2^T B h2."""
    w, h = image_size
    # work in roughly unit-sized pixel coordinates, otherwise V is ill-conditioned
    N = np.array([[2 / w, 0, -1],
                  [0, 2 / w, -h / w],
                  [0, 0, 1]])

    V = []
    for H in homographies:
        H = N @ H
        H = H / np.linalg.norm(H)
        V.append(_v(H, 0, 1))
        V.append(_v(H, 0, 0) - _v(H, 1, 1))

    V = np.array(V)
    b = np.linalg.svd(V)[2][-1]
    B = np.array([[b[0], b[1], b[3]],
                  [b[1], b[2], b[4]],
                  [b[3], b[4], b[5]]])
    if B[0, 0] < 0:
        B = -B

    try:
        # B = L L^T, hence K is proportional to L^-T
        K = np.linalg.inv(np.linalg.cholesky(B).T)
        K = K / K[2, 2]
    except np.linalg.LinAlgError:
        K = _centred_intrinsics(V)

    K = np.linalg.inv(N) @ K
    K[0, 1] = 0
    return K


def _centred_intrinsics(V):
    # fallback for weak views: assume the principal point is at the image centre,
    # which leaves only B11, B22 and B33
    b = np.linalg.svd(V[:, [0, 2, 5]])[2][-1]
    b = b * np.sign(b[0])
    if np.any(b <= 0):
        raise ValueError("cannot estimate the intrinsics, the views are probably "
                         "too similar. Tilt the board more between shots.")
    return np.diag([np.sqrt(b[2] / b[0]), np.sqrt(b[2] / b[1]), 1])


def extrinsics_from_homography(K, H):
    h1, h2, h3 = np.linalg.solve(K, H).T
    scale = 1 / np.linalg.norm(h1)
    if h3[2] < 0:  # the board has to be in front of the camera
        scale = -scale

    r1, r2, t = scale * h1, scale * h2, scale * h3
    U, _, Vt = np.linalg.svd(np.column_stack([r1, r2, np.cross(r1, r2)]))
    return U @ Vt, t

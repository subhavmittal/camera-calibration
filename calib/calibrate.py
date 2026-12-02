from dataclasses import dataclass

import numpy as np

from .camera import camera_matrix, project
from .homography import find_homography
from .lm import levenberg_marquardt
from .rotation import log_map, rodrigues
from .zhang import extrinsics_from_homography, intrinsics_from_homographies

N_INTR = 9  # fx, fy, cx, cy, k1, k2, p1, p2, k3


@dataclass
class Calibration:
    intrinsics: np.ndarray
    std: np.ndarray          # standard error of each intrinsic
    rotations: list
    translations: list
    rms: float               # reprojection error in pixels
    view_errors: np.ndarray
    initial_rms: float

    @property
    def K(self):
        return camera_matrix(self.intrinsics)

    @property
    def dist(self):
        return self.intrinsics[4:]


def _view_residuals(intr, pose, obj, img):
    R, t = rodrigues(pose[:3]), pose[3:]
    return (project(obj, intr, R, t) - img).ravel()


def _residuals(params, obj, views):
    intr, poses = params[:N_INTR], params[N_INTR:].reshape(-1, 6)
    return np.concatenate([_view_residuals(intr, p, obj, img)
                           for p, img in zip(poses, views)])


def _numeric_jacobian(f, x):
    steps = 1e-6 * np.maximum(1, np.abs(x))
    cols = [(f(x + d) - f(x - d)) / (2 * d[i])
            for i, d in enumerate(np.diag(steps))]
    return np.column_stack(cols)


def _jacobian(params, obj, views):
    # a view only depends on the intrinsics and its own pose, so J is mostly zeros
    intr, poses = params[:N_INTR], params[N_INTR:].reshape(-1, 6)
    m = 2 * len(obj)
    J = np.zeros((m * len(views), len(params)))
    for i, (pose, img) in enumerate(zip(poses, views)):
        rows = slice(i * m, (i + 1) * m)
        col = N_INTR + 6 * i
        J[rows, :N_INTR] = _numeric_jacobian(
            lambda a: _view_residuals(a, pose, obj, img), intr)
        J[rows, col:col + 6] = _numeric_jacobian(
            lambda p: _view_residuals(intr, p, obj, img), pose)
    return J


def _initial_radial(K, poses, obj, views):
    """Linear estimate of k1, k2 with K and the poses held fixed."""
    A, b = [], []
    for (R, t), img in zip(poses, views):
        cam = obj @ R.T + t
        xy = cam[:, :2] / cam[:, 2:]
        r2 = (xy**2).sum(axis=1)
        ideal = xy @ K[:2, :2].T + K[:2, 2]
        offset = ideal - K[:2, 2]
        A.append(np.column_stack([(offset * r2[:, None]).ravel(),
                                  (offset * r2[:, None]**2).ravel()]))
        b.append((img - ideal).ravel())
    return np.linalg.lstsq(np.vstack(A), np.concatenate(b), rcond=None)[0]


def calibrate(object_points, image_points, image_size):
    """object_points: (N, 3) board corners with Z = 0.
    image_points: one (N, 2) array of detected corners per view."""
    if len(image_points) < 3:
        raise ValueError("need at least 3 views of the board")

    homographies = [find_homography(object_points[:, :2], p) for p in image_points]
    K = intrinsics_from_homographies(homographies, image_size)
    poses = [extrinsics_from_homography(K, H) for H in homographies]
    k1, k2 = _initial_radial(K, poses, object_points, image_points)

    x0 = np.concatenate(
        [[K[0, 0], K[1, 1], K[0, 2], K[1, 2], k1, k2, 0, 0, 0]]
        + [np.concatenate([log_map(R), t]) for R, t in poses])

    def res(x):
        return _residuals(x, object_points, image_points)

    def jac(x):
        return _jacobian(x, object_points, image_points)

    x = levenberg_marquardt(res, jac, x0)

    r = res(x)
    per_point = (r.reshape(len(image_points), -1, 2)**2).sum(axis=2)

    # covariance of the estimate: sigma^2 (J^T J)^-1
    J = jac(x)
    sigma2 = r @ r / (len(r) - len(x))
    # SVD of the column-scaled J: forming J^T J would square its condition number
    scale = np.linalg.norm(J, axis=0)
    _, S, Vt = np.linalg.svd(J / scale, full_matrices=False)
    std = np.sqrt(sigma2 * ((Vt.T / S)**2).sum(axis=1)) / scale

    final = x[N_INTR:].reshape(-1, 6)
    return Calibration(
        intrinsics=x[:N_INTR],
        std=std[:N_INTR],
        rotations=[rodrigues(p[:3]) for p in final],
        translations=[p[3:] for p in final],
        rms=np.sqrt(per_point.mean()),
        view_errors=np.sqrt(per_point.mean(axis=1)),
        initial_rms=np.sqrt(2 * np.mean(res(x0)**2)),
    )

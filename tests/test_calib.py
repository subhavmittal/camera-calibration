import unittest

import cv2
import numpy as np

from calib import calibrate
from calib.ar import align_poses, figure_blocks, figure_joints
from calib.camera import camera_matrix, project
from calib.corners import board_points, find_corners, guess_pattern
from calib.homography import find_homography
from calib.lm import levenberg_marquardt
from calib.rotation import log_map, rodrigues
from calib.zhang import intrinsics_from_homographies

SIZE = (640, 480)
PINHOLE = np.array([800, 810, 330, 235, 0, 0, 0, 0, 0.0])
LENS = np.array([800, 810, 330, 235, -0.25, 0.12, 0.001, -0.0015, 0])
OBJ = board_points((9, 6), 1.0)


def make_poses(n, rng, near=13, shift=1.5):
    poses = []
    for _ in range(n):
        R = rodrigues(rng.uniform(-0.5, 0.5, 3))
        centre = np.array([*rng.uniform(-shift, shift, 2), rng.uniform(near, near + 5)])
        poses.append((R, centre - R @ OBJ.mean(axis=0)))
    return poses


def make_views(intr, noise, n=12):
    rng = np.random.default_rng(1)
    return [project(OBJ, intr, R, t) + rng.normal(0, noise, (len(OBJ), 2))
            for R, t in make_poses(n, rng)]


def render(intr, R, t, ss=4, pattern=(9, 6)):
    w, h = SIZE
    u, v = np.meshgrid((np.arange(w * ss) + 0.5) / ss - 0.5,
                       (np.arange(h * ss) + 0.5) / ss - 0.5)
    pix = np.stack([u.ravel(), v.ravel()], axis=1)[:, None]
    stop = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 20, 1e-9)
    xy = cv2.undistortPointsIter(pix, camera_matrix(intr), intr[4:], None, None, stop)
    H = np.column_stack([R[:, 0], R[:, 1], t])
    X, Y, W = np.linalg.solve(H, np.column_stack([xy[:, 0], np.ones(len(pix))]).T)
    X, Y = X / W, Y / W
    black = ((np.floor(X) + np.floor(Y)) % 2 == 0) & (X > -1) & (X < pattern[0]) & (Y > -1) & (Y < pattern[1])
    img = np.where(black, 30, 220).astype(np.uint8).reshape(h * ss, w * ss)
    img = cv2.resize(img, SIZE, interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(img, (0, 0), 1)  # perfectly sharp edges bias cornerSubPix


class TestParts(unittest.TestCase):
    def test_rotation_round_trip(self):
        rng = np.random.default_rng(0)
        for theta in [0, 1e-9, 0.3, 2.0, np.pi - 1e-3, np.pi - 1e-7, np.pi]:
            for _ in range(20):
                axis = rng.normal(size=3)
                r = theta * axis / np.linalg.norm(axis)
                back = log_map(rodrigues(r))
                np.testing.assert_allclose(rodrigues(back), rodrigues(r), atol=1e-9)
                if theta < np.pi:  # at pi both r and -r are right
                    np.testing.assert_allclose(back, r, atol=1e-8)

    def test_homography(self):
        H = np.array([[1.2, 0.1, 30], [-0.2, 0.9, 50], [1e-3, 2e-3, 1]])
        src = np.random.default_rng(0).uniform(0, 100, (20, 2))
        p = np.column_stack([src, np.ones(20)]) @ H.T
        np.testing.assert_allclose(find_homography(src, p[:, :2] / p[:, 2:]), H, rtol=1e-9)

    def test_closed_form_intrinsics(self):
        Hs = [find_homography(OBJ[:, :2], p) for p in make_views(PINHOLE, 0, n=4)]
        K = intrinsics_from_homographies(Hs, SIZE)
        np.testing.assert_allclose(K, camera_matrix(PINHOLE), rtol=1e-8, atol=1e-8)

    def test_levenberg_marquardt_rosenbrock(self):
        x = levenberg_marquardt(
            lambda x: np.array([10 * (x[1] - x[0]**2), 1 - x[0]]),
            lambda x: np.array([[-20 * x[0], 10], [-1, 0]]),
            np.array([-1.2, 1.0]))
        np.testing.assert_allclose(x, [1, 1], atol=1e-6)


class TestCalibration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.noise = 0.2
        cls.views = [p.astype(np.float32).astype(float)
                     for p in make_views(LENS, cls.noise)]
        cls.result = calibrate(OBJ, cls.views, SIZE)

    def test_recovers_truth(self):
        error = np.abs(self.result.intrinsics - LENS)
        self.assertTrue(np.all(error < 3 * self.result.std), error / self.result.std)
        np.testing.assert_allclose(self.result.intrinsics[:4], LENS[:4], rtol=0.01)
        n, p = 2 * 54 * 12, 9 + 6 * 12
        expected = self.noise * np.sqrt(2 * (1 - p / n))
        self.assertAlmostEqual(self.result.rms, expected, delta=0.05 * expected)

    def test_matches_opencv(self):
        rms, K, dist, _, _, std, _, _ = cv2.calibrateCameraExtended(
            [OBJ.astype(np.float32)] * len(self.views),
            [p.astype(np.float32) for p in self.views], SIZE, None, None)
        theirs = np.array([K[0, 0], K[1, 1], K[0, 2], K[1, 2], *dist.ravel()])
        gap = np.abs(self.result.intrinsics - theirs) / self.result.std
        self.assertLess(gap.max(), 0.01)
        self.assertAlmostEqual(self.result.rms, rms, delta=1e-5)
        np.testing.assert_allclose(self.result.std, std.ravel()[:9], rtol=0.02)


class TestRenderedImages(unittest.TestCase):
    def test_detect_and_calibrate(self):
        points = []
        for R, t in make_poses(12, np.random.default_rng(3), near=18, shift=1):
            corners = find_corners(render(LENS, R, t), (9, 6))
            self.assertIsNotNone(corners)
            truth = project(OBJ, LENS, R, t)
            nearest = np.linalg.norm(corners[:, None] - truth[None], axis=2).min(axis=1)
            self.assertLess(nearest.max(), 0.2)
            points.append(corners)

        result = calibrate(OBJ, points, SIZE)
        self.assertLess(result.rms, 0.1)
        np.testing.assert_allclose(result.intrinsics[:2], LENS[:2], rtol=0.005)
        np.testing.assert_allclose(result.intrinsics[2:4], LENS[2:4], atol=3)
        self.assertAlmostEqual(result.intrinsics[4], LENS[4], delta=0.02)

    def test_guess_pattern(self):
        poses = make_poses(3, np.random.default_rng(3), near=18, shift=1)
        self.assertEqual(guess_pattern([render(LENS, R, t) for R, t in poses]), (9, 6))


class TestAR(unittest.TestCase):
    def test_figure_sits_on_the_board(self):
        joints = figure_joints((7, 7), 1.0)
        heights = {name: -p[2] for name, p in joints.items()}  # -z is up
        self.assertGreater(min(heights.values()), 0)          # nothing below the paper
        self.assertEqual(max(heights, key=heights.get), "head")
        for corners, _ in figure_blocks((7, 7), 1.0):
            self.assertEqual(corners.shape, (8, 3))           # every part is a cuboid
            self.assertLess(corners[:, 2].max(), 0.05)        # and none sinks in

    def test_wave_lifts_the_hand(self):
        rest, up = figure_joints((7, 7), 1.0), figure_joints((7, 7), 1.0, lift=1)
        self.assertLess(up["r_hand"][2], up["neck"][2])       # above the neck
        np.testing.assert_allclose(up["l_hand"], rest["l_hand"])

    def test_poses_share_one_board_frame(self):
        quarter = rodrigues(np.array([0, 0, np.pi / 2]))
        centre = np.array([3, 3, 0.0])
        mark = np.array([[-2, 1, 0.0]])     # something beside the board
        grays, poses = [], []
        for tilt in ([0.5, 0, 0], [0.3, 0.3, 0], [0.4, -0.3, 0], [0.2, 0, 0]):
            R = rodrigues(np.array(tilt))
            t = np.array([0, 0, 18.0]) - R @ centre
            img = render(PINHOLE, R, t, pattern=(7, 7))
            spot = project(mark, PINHOLE, R, t)[0].round().astype(int)
            cv2.circle(img, tuple(map(int, spot)), 15, 0, -1)
            grays.append(img)
            poses.append((R, t))
        # give each view differently turned axes, as the corner detector may
        given = []
        for k, (R, t) in enumerate(poses):
            Q = np.linalg.matrix_power(quarter, k)
            given.append((R @ Q, t + R @ (centre - Q @ centre)))
        aligned = align_poses(grays, PINHOLE, *zip(*given), (7, 7), 1.0)
        for (R, t), (found_R, found_t) in zip(poses, aligned):
            np.testing.assert_allclose(found_R, R, atol=1e-9)
            np.testing.assert_allclose(found_t, t, atol=1e-9)


if __name__ == "__main__":
    unittest.main()

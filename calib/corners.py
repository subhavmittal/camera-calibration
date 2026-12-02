"""Checkerboard corner detection. This part leans on OpenCV."""
from collections import Counter

import cv2
import numpy as np

FLAGS = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE


def load_gray(path):
    # ignore EXIF rotation so that every photo stays in the sensor's frame
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)


def _shrink(gray, max_side=1200):
    s = min(1.0, max_side / max(gray.shape))
    return cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), s


def guess_pattern(grays):
    """Find the number of inner corners. Each image votes for the largest board
    seen in it, so one partial view or false match does not decide."""
    sizes = [(c, r) for c in range(3, 15) for r in range(3, c + 1)]
    sizes.sort(key=lambda s: s[0] * s[1], reverse=True)

    votes = Counter()
    for gray in grays[:7]:
        small, _ = _shrink(gray, 800)
        for size in sizes:
            found, _ = cv2.findChessboardCorners(
                small, size, flags=FLAGS | cv2.CALIB_CB_FAST_CHECK)
            if found:
                votes[size] += 1
                break
        if votes and max(votes.values()) == 3:
            break

    if not votes:
        raise ValueError("could not work out the board size, pass --pattern COLSxROWS")
    return max(votes, key=lambda s: (votes[s], s[0] * s[1]))


def find_corners(gray, pattern):
    small, s = _shrink(gray)
    found, corners = cv2.findChessboardCorners(small, pattern, flags=FLAGS)
    if not found:
        return None
    corners = (corners + 0.5) / s - 0.5

    # the sub-pixel window must not reach the neighbouring corner
    grid = corners.reshape(pattern[1], pattern[0], 2)
    spacing = min(np.linalg.norm(np.diff(grid, axis=0), axis=2).min(),
                  np.linalg.norm(np.diff(grid, axis=1), axis=2).min())
    win = int(np.clip(spacing / 4, 2, 15))
    stop = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)
    cv2.cornerSubPix(gray, corners, (win, win), (-1, -1), stop)
    return corners.reshape(-1, 2).astype(float)


def board_points(pattern, square):
    cols, rows = pattern
    pts = np.zeros((cols * rows, 3))
    pts[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square
    return pts

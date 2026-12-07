"""Checkerboard detection in NumPy, a simplified take on the sector-based idea
(Duda and Frese, "Accurate Detection and Localization of Checkerboard Corners
for Calibration", BMVC 2018). OpenCV is only used to read and resize images.

1. Radon response: average the image along short lines through each pixel. At a
   checkerboard corner one diagonal is all dark and another all bright.
2. Ring test: a circle around a real corner changes colour exactly four times.
3. Grid growing: link the candidates into a cols x rows lattice.
4. Sub-pixel refinement: every gradient near a corner is perpendicular to the
   line joining it to the corner.
"""
from collections import Counter

import cv2
import numpy as np

SCALES = ((1200, 5), (1600, 5), (800, 4))  # (longest image side, line radius)


def load_gray(path):
    # ignore EXIF rotation so that every photo stays in the sensor's frame
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)


def _blur(img, sigma):
    r = int(3 * sigma + 0.5)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma)**2)
    k /= k.sum()
    for axis in (0, 1):
        pad = [(r, r) if a == axis else (0, 0) for a in (0, 1)]
        padded = np.pad(img, pad, mode="edge")
        n = img.shape[axis]
        img = sum(w * padded.take(np.arange(i, i + n), axis=axis)
                  for i, w in enumerate(k))
    return img


def _sample(img, x, y):
    """Bilinear interpolation, clamped at the border."""
    x = np.clip(x, 0, img.shape[1] - 1.001)
    y = np.clip(y, 0, img.shape[0] - 1.001)
    i, j = x.astype(int), y.astype(int)
    a, b = x - i, y - j
    return ((1 - b) * ((1 - a) * img[j, i] + a * img[j, i + 1])
            + b * ((1 - a) * img[j + 1, i] + a * img[j + 1, i + 1]))


def _radon_response(img, radius, angles=8):
    h, w = img.shape
    padded = np.pad(img, radius, mode="edge")
    low = np.full(img.shape, np.inf, np.float32)
    high = np.full(img.shape, -np.inf, np.float32)
    for theta in np.arange(angles) * np.pi / angles:
        total = np.zeros(img.shape, np.float32)
        for t in range(-radius, radius + 1):
            dx, dy = int(round(t * np.cos(theta))), int(round(t * np.sin(theta)))
            total += padded[radius + dy:radius + dy + h, radius + dx:radius + dx + w]
        np.minimum(low, total, out=low)
        np.maximum(high, total, out=high)
    return ((high - low) / (2 * radius + 1))**2


def _peaks(response, radius, limit=1500):
    local_max = response
    for axis in (0, 1):
        pad = [(radius, radius) if a == axis else (0, 0) for a in (0, 1)]
        windows = np.lib.stride_tricks.sliding_window_view(
            np.pad(local_max, pad), 2 * radius + 1, axis=axis)
        local_max = windows.max(axis=-1)
    y, x = np.nonzero((response == local_max) & (response > 0.03 * response.max()))
    order = np.argsort(response[y, x])[::-1][:limit]
    return np.stack([x[order], y[order]], axis=1).astype(float)


def _ring_test(img, points, radius, samples=32):
    phi = np.arange(samples) * 2 * np.pi / samples
    ring = _sample(img, points[:, :1] + radius * np.cos(phi),
                   points[:, 1:] + radius * np.sin(phi))
    contrast = ring.std(axis=1)
    ring = (ring - ring.mean(axis=1, keepdims=True)) / (contrast[:, None] + 1e-9)
    changes = ((ring > 0) != (np.roll(ring, 1, axis=1) > 0)).sum(axis=1)
    # opposite sides of a corner look alike
    symmetry = (ring * np.roll(ring, samples // 2, axis=1)).mean(axis=1)
    return (changes == 4) & (symmetry > 0.4) & (contrast > 0.04)


def _grow_grid(points, seed):
    """Walk outwards from one point. Returns {(i, j): index into points}."""
    d = points - points[seed]
    dist = np.linalg.norm(d, axis=1)
    near = np.argsort(dist)[1:9]
    first = near[0]
    a = d[first]
    for second in near[1:]:
        b = d[second]
        if abs(a @ b) < 0.8 * dist[first] * dist[second] and dist[second] < 2.5 * dist[first]:
            break
    else:
        return {}

    grid = {(0, 0): seed, (1, 0): int(first), (0, 1): int(second)}
    used = set(grid.values())
    added = True
    while added and len(grid) <= 400:
        added = False
        for cell in list(grid):
            for step in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                new = (cell[0] + step[0], cell[1] + step[1])
                if new in grid:
                    continue
                here = points[grid[cell]]
                back = (cell[0] - step[0], cell[1] - step[1])
                if back in grid:  # continue the line, following perspective
                    guess = 2 * here - points[grid[back]]
                else:             # copy the step from a neighbouring line
                    for s in (-1, 1):
                        side = (cell[0] + s * step[1], cell[1] + s * step[0])
                        ahead = (side[0] + step[0], side[1] + step[1])
                        if side in grid and ahead in grid:
                            guess = here + points[grid[ahead]] - points[grid[side]]
                            break
                    else:
                        continue
                gap = np.linalg.norm(points - guess, axis=1)
                best = int(np.argmin(gap))
                if gap[best] < 0.25 * np.linalg.norm(guess - here) and best not in used:
                    grid[new] = best
                    used.add(best)
                    added = True
    return grid


def _order(points, grid, pattern):
    """(rows, cols, 2) array, or None unless exactly one full board fits in the
    lattice. Stray points hanging off its edge are ignored."""
    cols, rows = pattern
    cells = np.array(list(grid))
    cells -= cells.min(axis=0)
    shape = np.maximum(cells.max(axis=0) + 1, max(pattern))
    index = np.full(shape, -1)
    index[cells[:, 0], cells[:, 1]] = list(grid.values())

    blocks = []
    for w, h in {(cols, rows), (rows, cols)}:
        for i in range(shape[0] - w + 1):
            for j in range(shape[1] - h + 1):
                block = index[i:i + w, j:j + h]
                if (block >= 0).all():
                    blocks.append(block)
    # a square board matches once; so does a non-square one in its right turn
    if len(blocks) != 1 or len(grid) > 1.2 * cols * rows:
        return None
    block = blocks[0]
    out = points[block.T if block.shape == (cols, rows) else block]
    # columns then rows must turn the same way as image x then y
    u = (out[:, -1] - out[:, 0]).mean(axis=0)
    v = (out[-1] - out[0]).mean(axis=0)
    if u[0] * v[1] - u[1] * v[0] < 0:
        out = out[::-1]
    return out


def _refine(img, corners, win, iterations=20):
    offsets = np.arange(-win, win + 1, dtype=float)
    dx, dy = np.meshgrid(offsets, offsets)
    weight = np.exp(-(dx**2 + dy**2) / win**2)
    refined = corners.copy()
    for k, p in enumerate(corners):
        q = p.copy()
        for _ in range(iterations):
            x, y = q[0] + dx, q[1] + dy
            gx = (_sample(img, x + 1, y) - _sample(img, x - 1, y)) / 2
            gy = (_sample(img, x, y + 1) - _sample(img, x, y - 1)) / 2
            a, b, c = ((weight * g).sum() for g in (gx * gx, gx * gy, gy * gy))
            along = weight * (gx * dx + gy * dy)
            det = a * c - b * b
            if det <= 1e-12:
                break
            rx, ry = (along * gx).sum(), (along * gy).sum()
            move = np.array([c * rx - b * ry, a * ry - b * rx]) / det
            q = q + move
            if np.linalg.norm(move) < 1e-3:
                break
        if np.linalg.norm(q - p) <= win:  # otherwise it drifted off: keep p
            refined[k] = q
    return refined


def _candidates(full, max_side, radius):
    """Corner-like points in a shrunken copy of the image, and its scale."""
    s = min(1.0, max_side / max(full.shape))
    small = cv2.resize(full, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    small = _blur(small, 1.0).astype(np.float32)
    points = _peaks(_radon_response(small, radius), radius)
    return points[_ring_test(small, points, radius + 2)], s


def _largest_block(grid):
    """(cols, rows) of the biggest fully filled rectangle in a lattice."""
    cells = np.array(list(grid))
    cells -= cells.min(axis=0)
    filled = np.zeros(cells.max(axis=0) + 1, bool)
    filled[cells[:, 0], cells[:, 1]] = True
    best = (0, 0)
    heights = np.zeros(filled.shape[1], int)
    for i, row in enumerate(filled):
        heights = np.where(row, heights + 1, 0)
        for j in range(len(heights)):
            for k in range(j + 1, len(heights) + 1):
                w, h = int(heights[j:k].min()), k - j
                if w * h > best[0] * best[1]:
                    best = (w, h)
    return (max(best), min(best))


def guess_pattern(grays):
    """Find the number of inner corners. Each image votes for the largest board
    seen in it, so one partial view or false match does not decide."""
    votes = Counter()
    for gray in grays[:7]:
        points, _ = _candidates(gray.astype(np.float32) / 255, *SCALES[0])
        if len(points) < 9:
            continue
        blocks = (_largest_block(g) for g in
                  (_grow_grid(points, seed) for seed in range(len(points))) if g)
        size = max(blocks, key=lambda b: b[0] * b[1], default=(0, 0))
        if min(size) >= 3:
            votes[size] += 1
        if votes and max(votes.values()) == 3:
            break

    if not votes:
        raise ValueError("could not work out the board size, pass --pattern COLSxROWS")
    return max(votes, key=lambda s: (votes[s], s[0] * s[1]))


def find_corners(gray, pattern):
    """(cols * rows, 2) array of corners, row by row, or None."""
    full = gray.astype(np.float32) / 255
    for max_side, radius in SCALES:
        points, s = _candidates(full, max_side, radius)
        if len(points) < pattern[0] * pattern[1]:
            continue

        tried = set()
        for seed in range(len(points)):
            if seed in tried:
                continue
            grid = _grow_grid(points, seed)
            board = _order(points, grid, pattern) if grid else None
            if board is None:
                continue
            tried.update(grid.values())
            board = (board + 0.5) / s - 0.5
            spacing = min(np.linalg.norm(np.diff(board, axis=a), axis=2).min()
                          for a in (0, 1))
            win = int(np.clip(spacing / 4, 3, 15))
            return _refine(full, board.reshape(-1, 2), win)
    return None


def board_points(pattern, square):
    cols, rows = pattern
    pts = np.zeros((cols * rows, 3))
    pts[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square
    return pts

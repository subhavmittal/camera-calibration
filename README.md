# Camera calibration from scratch, plus a bit of AR

I wanted to understand what actually happens inside `calibrateCamera`, so this
does it in NumPy: finding the checkerboard corners, getting a first estimate with
Zhang's method, and refining it with my own Levenberg-Marquardt solver. Once the
camera is calibrated, it knows where the board is in every photo, so it can stand
a little blocky stick figure on it.

<p>
  <img src="results/ar/1000117668.jpg?v=2" width="24%">
  <img src="results/ar/1000117669.jpg?v=2" width="24%">
  <img src="results/ar/1000117672.jpg?v=2" width="24%">
  <img src="results/ar/1000117673.jpg?v=2" width="24%">
  <img src="results/ar/1000117674.jpg?v=2" width="24%">
  <img src="results/ar/1000117676.jpg?v=2" width="24%">
  <img src="results/ar/1000117677.jpg?v=2" width="24%">
</p>

The photos are of a printed board taped to my desk, taken with a Pixel 8. The figure
stays put; the last shot is from the far side, so you see its back.

## Running it

    git clone https://github.com/subhavmittal/camera-calibration.git
    cd camera-calibration
    pip install -r requirements.txt
    python3 run.py images/

This prints the camera parameters and writes everything to `results/`, including
the figure drawn on every photo in `results/ar/`.

To use your own camera, put 10-20 photos of a checkerboard in `images/`. Keep
focus and zoom fixed, keep all photos in the same orientation, keep the board
really flat, tilt it in different directions and get it near the corners of the
frame. The number of inner corners is detected automatically (or pass
`--pattern 9x6`), and `--square 25` sets the side of a square, for example in mm.

## What I got

9 photos, 3072x4080, board with 7x7 inner corners:

| | value | std error |
|---|---|---|
| fx, fy (px) | 3004.3, 2994.5 | 21.3, 21.9 |
| cx, cy (px) | 1537.5, 2041.7 | 5.2, 7.1 |
| k1, k2, k3 | 0.195, -1.248, 2.065 | 0.011, 0.075, 0.154 |
| p1, p2 | 0.0047, -0.0013 | 0.0007, 0.0006 |
| RMS reprojection error | 1.71 px | |

OpenCV's `calibrateCamera`, given the same corners, lands on the same numbers
(RMS 1.7111 px for both), so the solver does what it should.

Detected corners (green circles) and where the model puts them (red crosses), on
the photo with the largest error:

<img src="results/reprojection_worst.jpg" width="45%">

### What is not great about it

1.71 px is high. A careful calibration usually gets under 1 px. My guess at the
reasons: the paper was only taped down and is a little wavy, the tape runs over
the outer squares, and the focus moved between the far and close shots.

The distortion terms are the weakest part. No corner gets close to the edges of
the frame, so out there the model is only extrapolating. You can see it when
undistorting (original on the left): straight edges bend near the border.

<img src="results/undistorted.jpg" width="80%">

Setting k3 to zero bent things much less in my tests, at the cost of a higher
error (2.00 px). I kept the full model, but I would not use it to undistort
photos. The focal length also moves by a few percent between distortion models,
so it is less certain than the standard error suggests.

## How it works

**Finding corners** (`calib/corners.py`) is a simplified version of the idea
behind OpenCV's sector-based detector (Duda and Frese, BMVC 2018):

1. Average the image along short lines through every pixel. At a checkerboard
   corner one diagonal is all dark and the other all bright.
2. Keep the points where a small circle around them changes colour four times.
3. Grow a grid from those points and pick out the full board.
4. Refine each corner to sub-pixel precision using the image gradients.

I tuned it on my own photos, so expect to adjust thresholds for very different
lighting or very small boards.

**Calibration** is Zhang's method for the starting point, then Levenberg-Marquardt
on all parameters at once (details below).

**The figure** (`calib/ar.py`) is built only from cuboids: limbs, head, eyes and
smile. They are defined in board coordinates, moved into the camera with that
photo's rotation and translation, and projected with the same lens model. A depth
buffer sorts out which block is in front, each face is lit by its direction, and
a soft shadow sits on the paper. The figure never moves: only the camera does, so
photos from different sides show different sides of it.

One catch: my board has 7x7 inner corners, so after a quarter or half turn the grid
looks almost the same, and the corner order can start from a different corner in
each photo. Before drawing, I flatten every photo into a top-down view and turn it
until the paper margins and tape match the first one.

OpenCV is still used for reading, resizing and drawing images, and as the
reference to compare against.

## Tests

    python3 -m unittest discover tests

They check the individual pieces, recovery of a known synthetic camera,
agreement with OpenCV's solver on the same points, corner detection on rendered
boards, that the figure sits on top of the board, and that all views end up with
the same board axes.

## Layout

    run.py              command line interface
    calib/
      corners.py        checkerboard detection
      calibrate.py      full pipeline: Zhang's initialisation, then LM refinement
      zhang.py          intrinsics and extrinsics from homographies
      homography.py     DLT homography with Hartley normalisation
      lm.py             Levenberg-Marquardt solver
      camera.py         pinhole projection and lens distortion
      rotation.py       Rodrigues formula and its inverse
      ar.py             blocky stick figure overlay
    images/             my calibration photos
    results/            output from running on them
    tests/

## The math

**Camera model.** A board point X is moved into the camera frame, X_c = R X + t,
projected to (x, y) = (X_c/Z_c, Y_c/Z_c), distorted, and mapped to pixels:

    radial = 1 + k1 r² + k2 r⁴ + k3 r⁶            r² = x² + y²
    x_d = x·radial + 2 p1 x y + p2 (r² + 2x²)
    y_d = y·radial + p1 (r² + 2y²) + 2 p2 x y
    u = fx x_d + cx,   v = fy y_d + cy

**Homography.** The board is the plane Z = 0, so ignoring distortion

    s [u, v, 1]ᵀ = K [r1 r2 t] [X, Y, 1]ᵀ = H [X, Y, 1]ᵀ

Each corner gives two linear equations in the entries of H. They are solved by
SVD after Hartley normalization (`calib/homography.py`).

**Intrinsics.** r1 and r2 are orthonormal, so with B = K⁻ᵀ K⁻¹

    h1ᵀ B h2 = 0
    h1ᵀ B h1 = h2ᵀ B h2

B is symmetric with 6 unknowns, defined up to scale. Three or more views give a
homogeneous system V b = 0. Since B = K⁻ᵀ K⁻¹, its Cholesky factor L satisfies
K ∝ L⁻ᵀ (`calib/zhang.py`).

If noise leaves B not positive definite, the principal point is fixed at the
image centre and only the two focal lengths are solved for.

**Extrinsics.** With λ = 1/‖K⁻¹h1‖:

    r1 = λ K⁻¹h1,  r2 = λ K⁻¹h2,  r3 = r1 × r2,  t = λ K⁻¹h3

Noise makes [r1 r2 r3] slightly non-orthogonal, so it is replaced by the nearest
rotation U Vᵀ from its SVD.

**Distortion.** With K and the poses fixed, k1 and k2 enter linearly, which gives
a least-squares starting value. p1, p2 and k3 start at zero.

**Refinement.** All parameters (9 intrinsic, 6 per view, rotations as axis-angle)
minimise Σ‖observed − projected‖². Each step solves

    (JᵀJ + λ diag(JᵀJ)) δ = −Jᵀr

λ shrinks after a step that lowers the cost (towards Gauss-Newton) and grows
after one that does not (towards gradient descent). J is computed by central
differences; a view's residuals depend only on the intrinsics and its own pose,
so only those blocks are filled in (`calib/lm.py`, `calib/calibrate.py`).

**Uncertainty.** The standard errors printed next to each parameter are the
square roots of the diagonal of σ² (JᵀJ)⁻¹. A large value means the photos do
not constrain that parameter well.

## Limitations

- Skew is assumed to be zero.
- The pinhole + Brown-Conrady model does not suit fisheye lenses.
- No outlier rejection: a view with an unusually large error is flagged, and
  should be removed by hand.

## References

- Z. Zhang, *A flexible new technique for camera calibration*, IEEE TPAMI, 22(11), 2000.
- A. Duda and U. Frese, *Accurate detection and localization of checkerboard corners for calibration*, BMVC 2018.

## Author

Subhav Mittal

# Camera Calibration from First Principles

A monocular camera calibration library written from scratch in NumPy. It estimates
the intrinsic parameters, lens distortion and per-view pose of a camera from photos
of a planar checkerboard.

- **Zhang's method** for a closed-form initial estimate (homographies, then intrinsics and extrinsics).
- **Pinhole camera model with Brown-Conrady lens distortion**: radial (k1, k2, k3) and tangential (p1, p2).
- **Levenberg-Marquardt solver** (written from scratch) that jointly refines all
  parameters by minimizing reprojection error.
- **Parameter uncertainty**: standard errors for every intrinsic parameter.
- **Cross-checked against OpenCV's `calibrateCamera`**. OpenCV is used only to detect
  corners, resample images and as the reference. The calibration itself is NumPy.

## Installation

    git clone https://github.com/subhavmittal/camera-calibration.git
    cd camera-calibration
    pip install -r requirements.txt

## Usage

    python3 run.py images/ --square 25

Put 10-20 photos of the board in `images/`. `--square` is the side of one square
and only sets the units of the translations. The number of inner corners is
detected automatically, or can be given as `--pattern 9x6`.

For good results, keep focus and zoom fixed, keep the board flat, tilt it in
different directions, and cover the corners of the frame (that is where
distortion is visible). iPhone HEIC files need converting first:

    sips -s format jpeg *.HEIC --out .

The script prints the estimated parameters next to OpenCV's, the RMS reprojection
error of each method and the error of every view. It writes to `results/`:
`calibration.json`, the worst view with detected (circles) and reprojected (crosses)
corners, and an undistorted example.

### As a library

    from calib import calibrate
    from calib.corners import board_points

    obj = board_points((9, 6), square=25)          # (N, 3) board corners, Z = 0
    result = calibrate(obj, image_points, (w, h))  # image_points: list of (N, 2) arrays
    result.K, result.dist, result.rms, result.std

## Validation

The test suite (`python3 -m unittest discover tests`) checks:

- the rotation, homography, closed-form intrinsics and Levenberg-Marquardt pieces on their own;
- recovery of a known synthetic camera (with lens distortion and pixel noise) to within 3 standard errors;
- **agreement with OpenCV** on the same corners: the RMS reprojection errors differ
  by at most 1e-5 px on this synthetic data, parameters agree to well within their
  standard errors, and the standard errors agree to within 2%;
- an end-to-end run on rendered checkerboard images, including corner detection.

These comparisons use synthetic data, where the true camera is known. On real photos
`run.py` prints the same comparison for your own images.

## Project structure

    run.py              command line interface
    calib/
      calibrate.py      full pipeline: Zhang's initialisation, then LM refinement, uncertainty
      zhang.py          intrinsics and extrinsics from homographies
      homography.py     DLT homography with Hartley normalisation
      lm.py             Levenberg-Marquardt solver
      camera.py         pinhole projection and lens distortion
      rotation.py       Rodrigues formula and its inverse
      corners.py        checkerboard detection (via OpenCV)
    tests/test_calib.py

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

## Reference

Z. Zhang, *A flexible new technique for camera calibration*, IEEE TPAMI, 22(11), 2000.

## Author

Subhav Mittal

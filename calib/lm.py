import warnings

import numpy as np


def levenberg_marquardt(residuals, jacobian, x, max_iters=500, tol=1e-10):
    """Minimise ||residuals(x)||^2 by solving
    (J^T J + lambda diag(J^T J)) dx = -J^T r."""
    r = residuals(x)
    cost = r @ r
    lam = 1e-3

    for _ in range(max_iters):
        J = jacobian(x)
        JtJ, g = J.T @ J, J.T @ r
        D = np.diag(np.maximum(np.diag(JtJ), 1e-12))

        while lam < 1e10:
            dx = np.linalg.solve(JtJ + lam * D, -g)
            r_new = residuals(x + dx)
            cost_new = r_new @ r_new
            if cost_new < cost:
                break
            lam *= 10  # bad step: lean towards gradient descent
        else:
            break  # no downhill step left

        converged = cost - cost_new < tol * cost
        x, r, cost = x + dx, r_new, cost_new
        lam = max(lam / 10, 1e-7)  # good step: lean towards Gauss-Newton
        if converged:
            break
    else:
        warnings.warn("Levenberg-Marquardt did not converge")

    return x

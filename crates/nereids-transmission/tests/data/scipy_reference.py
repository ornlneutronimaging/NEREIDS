from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import least_squares

x = np.arange(6.0)
sigma = np.array([1.0, 0.75, 1.25, 0.5, 1.0, 1.5])
problems = [
    ("decay", lambda a, k: a * np.exp(-k * x),
     [5.3, 3.5, 2.7, 1.7, 1.3, 0.85], [1.0, 0.1], [4.0, 2.0]),
    ("saturation", lambda a, b: a * x / (b + x),
     [0.1, 1.5, 2.3, 2.8, 3.1, 3.5], [2.0, 0.2], [8.0, 6.0]),
]
rows = [f"SciPy {scipy.__version__} least_squares"]
for name, model, y, lower, upper in problems:
    fit = least_squares(lambda p: (model(*p) - y) / sigma, [3.0, 1.0],
                        jac="cs", bounds=(lower, upper), gtol=1e-14,
                        ftol=1e-14, xtol=1e-14)
    assert fit.success
    jac = fit.jac[:, fit.active_mask == 0]
    covariance = np.linalg.inv(jac.T @ jac)
    rows.append(" ".join([name, *(f"{v:.16g}" for v in
                          [*fit.x, 2 * fit.cost, *covariance.ravel()])]))
Path(__file__).with_name("scipy_reference.txt").write_text("\n".join(rows) + "\n")

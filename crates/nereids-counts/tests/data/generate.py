import csv
from pathlib import Path

import numpy as np
from scipy import __version__
from scipy.optimize import minimize
from scipy.special import kl_div

CASES = [
    ("exponential", [2, 1, 3, 2, 6, 4, 8, 7, 14], [-4, -3], [4, 3]),
    ("bounded_slope", [1, 1, 2, 3, 4, 6, 8, 10, 16], [-4, -1], [4, 0.4]),
    ("sparse_exponential", [0, 0, 0, 0, 1, 0, 0, 1, 0, 2, 1], [-5, -4], [3, 4]),
    ("peaks", [2, 4, 7, 8, 7, 4, 2, 4, 6, 5, 3, 2, 1], [0.05, 0, 0], [20, 30, 30]),
    ("bounded_peaks", [0, 0, 4, 8, 4, 0, 0, 0, 3, 0, 0, 0, 0], [0.25, 0, 0], [20, 5, 30]),
]


def generate(name, counts, lower, upper):
    x = np.linspace(-1, 1, len(counts))
    if len(lower) == 2:
        design = np.column_stack([np.ones_like(x), x])

        def mean(p):
            return np.exp(design @ p)

        def jacobian(p):
            return mean(p)[:, None] * design

        start = [0.25, 0.2]
    else:
        design = np.column_stack([
            np.ones_like(x),
            np.exp(-0.5 * ((x + 0.5) / 0.22) ** 2),
            np.exp(-0.5 * ((x - 0.4) / 0.24) ** 2),
        ])

        def mean(p):
            return design @ p

        def jacobian(p):
            return design

        start = [1.0, 2.0, 1.0]

    def objective(p):
        return kl_div(counts, mean(p)).sum()

    def gradient(p):
        return jacobian(p).T @ (1.0 - counts / mean(p))

    fit = minimize(objective, start, jac=gradient, bounds=list(zip(lower, upper)),
                   method="L-BFGS-B", options={"ftol": 1e-15, "gtol": 1e-12})
    assert fit.success, fit.message
    p = fit.x
    free = (p > np.array(lower)) & (p < np.array(upper))
    projected = gradient(p).copy()
    projected[(p == lower) & (projected > 0)] = 0
    projected[(p == upper) & (projected < 0)] = 0
    assert np.max(np.abs(projected)) < 1e-6
    j = jacobian(p)[:, free]
    covariance = np.full((len(p), len(p)), np.nan)
    covariance[np.ix_(free, free)] = np.linalg.inv(j.T @ (j / mean(p)[:, None]))
    path = Path(__file__).with_name(name + ".csv")
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerows([counts, lower, upper, start, p, [objective(p)], *covariance])
    print(name, p, objective(p), covariance.tolist())


if __name__ == "__main__":
    print("SciPy", __version__)
    for case in CASES:
        generate(*case)

import csv
from pathlib import Path

import numpy as np
from scipy import __version__
from scipy.interpolate import BSpline

breaks = [1.0, 1.25, 2.75, 3.0, 7.25, 9.0]
knots = [breaks[0]] * 3 + breaks + [breaks[-1]] * 3
coefficients = [-0.75, 1.25, 0.4, -1.0, 2.0, -0.5, 1.5, 0.25]
nodes = [1, 1.01, 1.125, 1.25, 1.5, 2, 2.74, 2.75, 2.875, 3,
         3.01, 3.5, 4, 5.125, 6.5, 7.25, 7.5, 8, 8.99, 9]
basis = BSpline(knots, np.eye(len(coefficients)), 3)
log_flux = BSpline(knots, coefficients, 3)
with Path(__file__).with_name("scipy_basis.csv").open("w", newline="") as stream:
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["u_us", "ln_phi", *(f"B{i}" for i in range(len(coefficients)))])
    for u in nodes:
        writer.writerow([u, log_flux(u), *basis(u)])
print("SciPy", __version__)

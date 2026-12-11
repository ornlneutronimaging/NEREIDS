"""Generate two-arm detector counts with SciPy 1.18.1 adaptive quadrature."""

from pathlib import Path

import numpy as np
from scipy.integrate import quad_vec
from scipy.optimize import minimize_scalar
from scipy.special import ndtr

EDGES = np.arange(97.0, 108.0)
DENSITY = 0.00015
WIDTH = 0.6
DECAY = 0.7
SIGMA = WIDTH / np.sqrt(2)


def cross_section(time):
    energy = 0.5 * 1.67492749804e-27 * (1e7 / time) ** 2 / 1.602176634e-19
    k2 = 2 * 939565420.52 * (55 / 56) ** 2 * energy / (197326980.4**2)
    neutron = 0.15 * np.sqrt(energy / 50)
    total = neutron + 0.8
    return np.pi / (100 * k2) * neutron * total / ((energy - 50) ** 2 + (total / 2) ** 2)


def cdf(x):
    z = SIGMA / DECAY
    return ndtr(x / SIGMA) - np.exp(-x / DECAY + z**2 / 2) * ndtr(x / SIGMA - z)


def generate():
    z = SIGMA / DECAY
    mode = minimize_scalar(
        lambda x: -np.exp(-x / DECAY) * ndtr(x / SIGMA - z),
        bounds=(0, DECAY), method="bounded", options={"xatol": 1e-14},
    ).x

    def integrate(density, slope):
        def integrand(t):
            probability = np.diff(cdf(EDGES - t + mode))
            return probability * np.exp(slope * (t - 102) - density * cross_section(t))
        return quad_vec(integrand, 55, 124, epsabs=1e-12, epsrel=2e-12)[0]

    open_beam = integrate(0, 0.32)
    sample = 1.3 * integrate(DENSITY, 0.32)

    def profiled_cost(n):
        ratio = 1.3 * integrate(n, 0)
        return ((open_beam + sample) * np.log1p(ratio) - sample * np.log(ratio)).sum()

    legacy = minimize_scalar(profiled_cost, bounds=(0, 0.001), method="bounded",
                             options={"xatol": 1e-14}).x
    print(f"generated density {DENSITY:.9g}, transmission-only fold {legacy:.9g}")
    np.savetxt(Path(__file__).with_name("detector_counts.csv"),
               np.column_stack((open_beam, sample)), delimiter=",", fmt="%.16g")


if __name__ == "__main__":
    generate()


def thermal_counts(edges):
    from scipy.special import roots_hermite, roots_legendre

    nodes, weights = roots_legendre(6)
    x, w = roots_hermite(160)
    t = (edges[1:] + edges[:-1])[:, None] / 2 + np.diff(edges)[:, None] * nodes / 2
    v = np.sqrt(0.5 * 1.67492749804e-27 / 1.602176634e-19) * 1e7 / t
    shifted = v[:, :, None] + np.sqrt(8.617333262e-5 * 400 / 55) * x
    time = np.sqrt(0.5 * 1.67492749804e-27 / 1.602176634e-19) * 1e7 / shifted
    sigma = (cross_section(time) * (shifted / v[:, :, None])**2) @ w / np.sqrt(np.pi)
    rate = 2e6
    return np.column_stack((rate * np.diff(edges), rate * np.diff(edges) *
                            (np.exp(-DENSITY * sigma) @ weights) / 2))


if __name__ == "__main__":
    np.savetxt(Path(__file__).with_name("thermal_counts.csv"), thermal_counts(np.linspace(98, 106, 33)),
               fmt="%.15g", delimiter=",")

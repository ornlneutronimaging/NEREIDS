"""Integrate a log-energy baseline with Gaussian timing width and linear flux panels."""

import math

import numpy as np

from _joint_lines import EV, MASS


def masked():
    """Return sample expectations for constant cross section two at two densities."""
    beam = 1000000 * np.array([1, 4, 2, 8, 1, 4, 1, 6])
    start = np.arange(91., 117., .5)[:, None]
    x, w = np.polynomial.legendre.leggauss(24)
    t = start + .25 * (x + 1.)
    flux = np.interp(t, 100.5 + np.arange(8), beam)
    energy = MASS * (1e7 / t) ** 2 / (2 * EV)
    baseline = 1. + .4 * np.log(energy / 50.)
    erf = np.vectorize(math.erf)
    for density in [.24, .32]:
        values = []
        for i, count in enumerate(beam):
            weight = flux * w * (erf(101 + i - t) - erf(100 + i - t))
            mean = (weight * baseline).sum() / weight.sum()
            values.append(round(2 * count * mean * math.exp(-2 * density)))
        print(values)


if __name__ == "__main__":
    masked()

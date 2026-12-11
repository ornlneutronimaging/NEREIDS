"""Generate detector-bin masses by independent time-domain quadrature."""

from math import erfc, exp, pi, sqrt

import scipy
from scipy.integrate import quad
from scipy.optimize import brentq


def gaussian(x):
    return exp(-x*x) / sqrt(pi)


def emg(x):
    return quad(lambda s: exp(-s/2) * gaussian(x-s) / 2, 0, max(x, 0)+12,
                epsabs=1e-15)[0]


def ic(x):
    if x < 0:
        return 0.0
    fast = x*x*exp(-x)/2
    slow = quad(lambda u: u*u*exp(-u)*0.5 * 0.25*exp(-(x-u)/4), 0, x)[0]
    return 0.75*fast + 0.25*slow


def main():
    print("SciPy", scipy.__version__)
    mode = brentq(lambda x: gaussian(x) - emg(x), 0, 2, xtol=1e-14)
    print("EMG mode", mode)
    print("C erfc", [erfc(x) for x in [-6, -1, 0, 1, 6, 26]])
    for a in [0.951, 1.0, 1.049]:
        print("storage", a, quad(lambda x: 0.5*a**3*x*x*exp(-a*x-(1-x)), 0, 1)[0])
    edges = [-12, -1, 0, 1, 3, 10, 60, 160]
    for name, density in [("Gaussian", gaussian), ("EMG", lambda x: emg(x+mode)),
                          ("Triangle", lambda x: max(1-abs(x-1)/2, 0)/2), ("IC", ic)]:
        print(name, [quad(density, a, b, epsabs=1e-14)[0]
                     for a, b in zip(edges, edges[1:])])


if __name__ == "__main__":
    main()

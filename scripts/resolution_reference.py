"""Generate detector-bin masses by independent time-domain quadrature."""

from math import erfc, exp, pi, sqrt

import scipy
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import gammainc, gammaincc
from sys import float_info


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


def folded_cdf(t):
    def cumulative(x):
        if x <= 0:
            return 0
        slow = quad(lambda u: 4*u*u*exp(-2*u)*(1-exp(-(x-u)/4)), 0, x)[0]
        return 0.75*gammainc(3, 2*x) + 0.25*slow
    return quad(lambda h: (1-abs(h)/0.35)*cumulative(t-h)/0.35,
                -0.35, 0.35, points=[0])[0]


def main():
    print("SciPy", scipy.__version__)
    print("folded bin masses", folded_cdf(1)-folded_cdf(0), folded_cdf(3)-folded_cdf(1))
    def negligible_storage(t):
        slow = quad(lambda u: u*u*exp(-u)*0.5*exp(-0.001*(t-u)), 0, t)[0]
        return gammaincc(3, t) + 1e-20*slow - float_info.epsilon
    print("prompt quantile", brentq(negligible_storage, 35, 50, xtol=1e-14))
    def folded_tail(t):
        def survival(h):
            x = t-h
            slow = quad(lambda u: u*u*exp(-u)*0.5*exp(-0.025*(x-u)), 0, x)[0]
            return (gammaincc(3, x) + 1e-20*slow) * (1-abs(h)/0.35)/0.35
        return quad(survival, -0.35, 0.35, points=[0], epsabs=1e-25)[0]
    print("folded tail quantile", brentq(lambda t: folded_tail(t)-float_info.epsilon, 35, 50))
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

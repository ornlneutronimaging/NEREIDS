"""Generate moderator bin masses for a uniform incident rate over a 0.2 µs incident interval."""

import itertools
from pathlib import Path

import numpy as np
from scipy.special import hyp1f1, ndtr, roots_legendre

from reference_flight import energy_at

X, W = roots_legendre(32)


def nodes(points):
    edges = np.unique(points)
    half = np.diff(edges) / 2
    return ((edges[:-1] + half)[:, None] + half[:, None] * X).ravel(), (half[:, None] * W).ravel()


def fold_cdf(x, burst, channel):
    if channel == 0:
        return ndtr(x / burst) if burst else (x >= 0).astype(float)
    y = -np.abs(x)
    if burst:
        def twice(v):
            z = v / burst
            return ((v**2 + burst**2) * ndtr(z) + burst * v * np.exp(-z*z / 2) / np.sqrt(2*np.pi)) / 2
    else:
        def twice(v):
            return np.maximum(v, 0)**2 / 2
    tail = (twice(y+channel) - 2*twice(y) + twice(y-channel)) / channel**2
    return np.where(x <= 0, tail, 1-tail)


def rate(time):
    return .48 * np.sqrt(energy_at(time)) + .27


def response(r, beta, burst, channel, edge, center):
    bounds = [edge, edge + 0.16]
    shifts = [c + n*burst for c in [-channel, 0, channel] for n in [-12, -6, -3, 0, 3, 6, 12]]
    lo, hi = center - .1, center + .1
    times, weights = nodes(np.clip([lo, hi] + [t-s for t in bounds for s in shifts], lo, hi))
    mass = 0.
    for time, weight in zip(times, weights):
        alpha = rate(time)
        limits = [t-time for t in bounds]
        stop = limits[1] + channel + 12*burst
        if stop <= 0:
            continue
        delay, quadrature = nodes(np.clip([0, stop, 2/alpha, 10/alpha, 5/beta] +
                                          [t-s for t in limits for s in shifts], 0, stop))
        prompt = alpha**3*delay**2*np.exp(-alpha*delay)/2
        stored = beta*alpha**3*delay**3*np.exp(-beta*delay)*hyp1f1(3, 4, (beta-alpha)*delay)/6
        probability = fold_cdf(limits[1]-delay, burst, channel)-fold_cdf(limits[0]-delay, burst, channel)
        mass += weight * np.dot(quadrature, probability*((1-r)*prompt+r*stored))
    return mass


if __name__ == "__main__":
    folds = [(0., 0.)] + [(s, c) for width in [.01, .1, 1.] for s, c in [(width, 0.), (0., width), (width, width)]]
    path = Path(__file__).resolve().parents[1]/"crates/nereids-physics/tests/data/moderator_bins.csv"
    with path.open("w") as out:
        def record(r, beta, burst, channel, center, start, k):
            edge = start + .16*k
            mass = response(r, beta, burst, channel, edge, center)
            print(r, beta, burst, channel, center, start, k, format(mass, ".16e"), sep=",", file=out)

        print("fraction,beta,burst,channel,source_center,first_edge,bin,mass", file=out)
        for r, beta in [(0., .1), (.13, .1), (.13, 5.), (.13, 7.), (.13, 9.5)]:
            for (burst, channel), edge in itertools.product(folds, [127.8, 133.8]):
                record(r, beta, burst, channel, 127.8, edge, 0)
        for center, burst, channel in [(128., 2., .35), (255.7, .1, .025), (500., 0., 0.)]:
            for k in [0, 1, 2, 40]:
                record(.13, .1, burst, channel, center, center, k)

        center = 127.8
        a = 7.0585684881026065  # Fixed rate for the transition probes (1/µs).
        for side in [.99, 1.01]:
            for beta in [a*side, .75*a*side, 1.25*a*side]:
                record(.13, beta, 0., 0., center, center, 8)
            record(.13, a*(1 + (side-1)*1e-5), 0., 0., center, center, 6)
            for beta in [.8*a*side, 1.2*a*side]:
                record(.13, beta, .1, 0., center, center, 6)
            record(.13, 14., 12*side/14, 0., center, center, 5)
            record(.13, .1, 2*side/a, .1, center, center, 24)
            record(.13, .1, 0., 16*side/a, center, center, 20)
            record(.13, 2., side, 0., center, center, 6)
            for product in [7., 12.]:
                sigma = product*side/a
                for k in [int(10*sigma/.16), int(10*sigma/.16)+3]:
                    record(.13, .1, sigma, 0., center, center, k)

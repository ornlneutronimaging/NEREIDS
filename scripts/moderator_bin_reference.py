"""Generate moderator bin masses for a uniform incident rate between 127.7 and 127.9 µs."""

import itertools
from pathlib import Path

import numpy as np
from scipy.special import hyp1f1, ndtr, roots_legendre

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


def response(r, beta, burst, channel, edge):
    bounds = [edge, edge + 0.16]
    shifts = [c + n*burst for c in [-channel, 0, channel] for n in [-12, -6, -3, 0, 3, 6, 12]]
    times, weights = nodes(np.clip([127.7, 127.9] + [t-s for t in bounds for s in shifts], 127.7, 127.9))
    mass = 0.
    for time, weight in zip(times, weights):
        alpha = .48 * np.sqrt(0.5*1.67492749804e-27/1.602176634e-19) * 25e6/time + .27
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
        print("fraction,beta,burst,channel,edge,mass", file=out)
        for r, beta in [(0., .1), (.13, .1), (.13, 5.), (.13, 7.), (.13, 9.5)]:
            for (burst, channel), edge in itertools.product(folds, [127.8, 133.8]):
                print(r, beta, burst, channel, edge, format(response(r, beta, burst, channel, edge), ".16e"), sep=",", file=out)

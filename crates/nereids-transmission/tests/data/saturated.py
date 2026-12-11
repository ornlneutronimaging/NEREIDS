"""Integrate single-level Breit-Wigner transmission over Gaussian detector bins."""

from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr, roots_legendre, voigt_profile
from scipy.stats import exponnorm, norm

TOF = 0.5 * 1.67492749804e-27 * (25e6)**2 / 1.602176634e-19
CENTER = 48.
WIDTH = .095
T = np.sqrt(TOF / CENTER)
W = WIDTH * T / (2 * CENTER)


def sigma(t):
    energy = TOF / t**2
    k = np.sqrt(2 * 939565420.52 * energy) * (55 / 56) / 197326980.4
    gn = .015 * np.sqrt(energy / CENTER)
    total = gn + .08
    phase = k * 1e-5
    shape = (total * np.cos(2*phase) + 2*(energy-CENTER)*np.sin(2*phase)) / ((energy-CENTER)**2 + (total/2)**2)
    return np.pi / (100*k*k) * (4*np.sin(phase)**2 + gn*shape)


def doppler_bins(nodes, weights):
    center, doppler = 6.67, .054
    time = np.sqrt(TOF / center)
    width = time * doppler / (2 * center)
    offsets = [-6., -4.12, -4.08, -3.23, -3.18, -2.56, -2.51, -2.02, -1.98,
               -1.2, 0., 1.48, 1.52, 2.37, 2.41, 3.09, 3.14, 4.21, 4.26, 6.]
    edges = time + width * np.array(offsets)
    for timing, decay in [(width*.03, 0.), (width*.03, width*.3)]:
        s = timing / np.sqrt(2.)
        if decay:
            kernel = exponnorm(decay/s, scale=s)
            mode = brentq(lambda x: norm.pdf(x, scale=s) - kernel.pdf(x), 0., 5*s)
        else:
            kernel, mode = norm(scale=s), 0.
        for ratio in (.5, .2):
            gamma = ratio/2
            peak = voigt_profile(0., 1/np.sqrt(2.), gamma)
            for a, b in zip(edges, edges[1:]):
                low, high = a - 10*timing - 40*decay, b + 10*timing + mode
                cuts = np.linspace(low, high, 1+int(np.ceil((high-low)/timing)))
                dx = np.diff(cuts)[:, None]/2
                t = cuts[:-1, None] + dx*(1+nodes)
                x = (TOF/t**2 - center)/doppler
                profile = voigt_profile(x, 1/np.sqrt(2.), gamma)/peak
                prob = kernel.cdf(b-t+mode) - kernel.cdf(a-t+mode)
                for depth in (1., 7., 30., 70., 100., 300.):
                    y = np.sum(dx*weights*prob*np.exp(-depth*profile))/(b-a)
                    yield timing, depth, a, b, y, ratio, decay


def generate():
    nodes, weights = roots_legendre(20)
    rows = []
    for bin_width in (.1, 1., 10.):
        h = W * bin_width
        n = min(18, max(2, round(9 / bin_width)))
        edges = T + (np.arange(-n, n+1) + .31) * h + (2*W if bin_width == .1 else 0)
        for kernel_width in (.1, 1., 10.):
            timing = kernel_width * W
            for depth in (1., 30., 100., 300.):
                density = depth / sigma(T)
                for a, b in zip(edges, edges[1:]):
                    cuts = np.linspace(a-9*timing, b+9*timing,
                                       1+int(np.ceil((h+18*timing)/(.2*min(W,timing)))))
                    dx = np.diff(cuts)[:, None] / 2
                    t = cuts[:-1, None] + dx * (1+nodes)
                    prob = ndtr((b-t)*np.sqrt(2)/timing) - ndtr((a-t)*np.sqrt(2)/timing)
                    value = np.sum(dx*weights*prob*np.exp(-density*sigma(t))) / h
                    rows.append((timing, density, a, b, value, 0., 0.))
    rows.extend(doppler_bins(nodes, weights))
    np.savetxt(Path(__file__).with_suffix(".csv"), rows, fmt="%.17g", delimiter=",")


if __name__ == "__main__":
    generate()

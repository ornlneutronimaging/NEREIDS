"""Generate two-isotope transmission and detector-count references with SciPy 1.18.1."""

from pathlib import Path

import numpy as np
from scipy.special import ndtr, roots_hermite, roots_legendre

from reference_flight import energy_at, slope_at

ROOT = Path(__file__).resolve().parents[3]
H, WH = roots_hermite(96)
WH /= np.sqrt(np.pi)
G, WG = roots_legendre(24)
TOF = 0.5 * 1.67492749804e-27 * (25e6)**2 / 1.602176634e-19


def attenuation(energy, densities=(0.00025, 0.00045)):
    depth = np.zeros_like(energy)
    for (awr, er), density in zip([(55, 48), (19, 58)], densities):
        v = np.sqrt(energy)[..., None]
        w = v + H * np.sqrt(8.617333262e-5 * 296 / awr)
        e = w*w
        k = np.sqrt(2 * 939565420.52 * e) * awr / (awr + 1) / 197326980.4
        gn = 0.15 * np.sqrt(e/er)
        width = gn + 0.8
        phase = k * 1e-5
        shape = (width * np.cos(2*phase) + 2*(e-er)*np.sin(2*phase)) / ((e-er)**2 + (width/2)**2)
        sigma = np.pi / (100*k*k) * (4*np.sin(phase)**2 + gn*shape)
        depth += density * (((w/v)**2 * sigma) @ WH)
    return np.exp(-depth)


def generate():
    trans, counts = [], []
    rng = np.random.default_rng(1947)
    for dt in [0.125, 0.25, 2.0]:
        edges = np.arange(219., 279.+dt/2, dt)
        times = (edges[1:]+edges[:-1])/2
        for t in times:
            e = energy_at(t)
            width = np.hypot(1., t*0.01/25)
            point = attenuation(e + H*slope_at(e)*width) @ WH
            trans.append((dt, t+2, point))
        panels = np.arange(edges[0]-9, edges[-1]+9.125, .25)
        u = ((panels[:-1,None]+panels[1:,None])/2 + .125*G).ravel()
        weights = np.tile(.125*WG, len(panels)-1)
        sample = attenuation(energy_at(u))
        seeded = attenuation(TOF/u**2)
        spread = np.hypot(1., u*.01/25) / np.sqrt(2)
        for a,b in zip(edges[:-1], edges[1:]):
            prob = ndtr((b-u)/spread) - ndtr((a-u)/spread)
            o, s = prob@weights, prob@(weights*sample)
            counts.append((dt, a+2, round(1e10*o), round(1e10*s), rng.poisson(2e6*o), rng.poisson(2e6 * (prob @ (weights*seeded)))))
    np.savetxt(ROOT/'nereids-transmission/tests/data/grid_points.csv', trans, delimiter=',', fmt='%.17g')
    np.savetxt(ROOT/'nereids-counts/src/model_tests/grid_counts.csv', counts, delimiter=',', fmt='%.17g')


if __name__ == "__main__":
    generate()

"""Generate a 4 × 8 Poisson map and its linearized density pull with SciPy 1.18.1."""

from pathlib import Path

import numpy as np
from scipy.special import ndtr

from reference_flight import energy_at
from grid_quadrature import G, TOF, WG, attenuation


def generate():
    edges = np.arange(219., 280., 2.)
    panels = np.arange(edges[0] - 9., edges[-1] + 9.125, .25)
    times = ((panels[:-1, None] + panels[1:, None]) / 2 + .125 * G).ravel()
    weights = np.tile(.125 * WG, len(panels) - 1)
    width = np.hypot(1., times * .01 / 25.) / np.sqrt(2.)
    response = np.diff(ndtr((edges[:, None] - times) / width), axis=0) * weights
    beam = response.sum(axis=1) * 125.
    response /= response.sum(axis=1)[:, None]
    density = np.array([.00025, .00045])

    def predict(n):
        return response @ attenuation(energy_at(times), n)

    t = predict(density)
    jac = np.column_stack([(predict(density+h) - predict(density-h))/(2*h.sum())
                           for h in np.diag(density * 1e-4)])
    w = beam/(t*(1+t))
    cov = np.linalg.inv(jac.T @ (w[:, None]*jac))
    pull = (cov @ jac.T @ (-w*(1+2*t)/beam)) / np.sqrt(cov.diagonal())
    rng = np.random.default_rng(1947)
    seeded = response @ attenuation(TOF/times**2, density)
    arms = rng.poisson(np.column_stack((beam*seeded, beam)), size=(32, len(t), 2))
    with Path(__file__).with_name("weight_bias.csv").open("w") as f:
        for row in [pull, beam, t]:
            np.savetxt(f, row[None, :], fmt="%.17g", delimiter=",")
        np.savetxt(f, arms.reshape(len(arms), -1), fmt="%d", delimiter=",")


if __name__ == "__main__":
    generate()

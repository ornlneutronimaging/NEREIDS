"""Generate detector-edge reference counts with SciPy adaptive quadrature."""

import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import BSpline


def reference():
    edges = np.array([.8, 1., 4., 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.7, 4.8, 4.9, 5., 5.2])
    masked = [0, 6, 7, 12]
    distinct = [1., 4., 4.1, 4.2, 5.]
    coeff = [.3, -.1, .08, .17, .12, -.2, .4]
    s = BSpline([distinct[0]] * 3 + distinct + [distinct[-1]] * 3, coeff, 3)
    def rate(t):
        endpoint = np.clip(t, distinct[0], distinct[-1])
        return np.exp(s(endpoint) + (t - endpoint) * s(endpoint, 1))

    bins = [quad(rate, lo, hi, points=[k for k in distinct if lo < k < hi])[0]
            for lo, hi in zip(edges, edges[1:])]
    slope, decay = -1. / 128., 1.8
    delayed_edges = 128. + .16 * np.arange(31)
    def delayed(t):
        return quad(lambda lag: np.exp(slope * (t - lag - 128.) - lag / decay) / decay, 0, t)[0]
    delayed_bins = [quad(delayed, lo, hi)[0] for lo, hi in zip(delayed_edges, delayed_edges[1:])]
    return dict(edges=edges.tolist(), mask=masked, knots=distinct, coefficients=coeff,
                open=bins, sample=(2 * np.exp(-.2) * np.asarray(bins)).tolist(),
                delayed_edges=delayed_edges.tolist(), delayed=delayed_bins)


if __name__ == "__main__":
    Path(__file__).with_name("beam_edges.json").write_text(json.dumps(reference(), indent=2) + "\n")

"""Fit detector-integrated open and sample Poisson means using SciPy."""

import json
import sys

import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import least_squares, root
from scipy.sparse import csc_array


def fit(stream):
    def read(count, kind="<f8"):
        return np.frombuffer(stream.read(count * 8), dtype=kind)

    bins, nodes, weights, interior, joint = read(5, "<u8").tolist()
    edges = read(bins + 1)
    counts = read(bins * (1 + joint))
    times = read(nodes)
    transmission = read(nodes)
    pointers = read(nodes + 1, "<u8").astype(np.int64)
    indices = read(weights, "<u8").astype(np.int64)
    response = csc_array((read(weights), indices, pointers), shape=(bins, nodes)).tocsr()
    knots = np.r_[[edges[0]] * 3, np.geomspace(edges[0], edges[-1], interior + 2), [edges[-1]] * 3]
    bounded = times.clip(edges[0], edges[-1])
    splines = BSpline(knots, np.eye(knots.size - 4), 3)
    basis = csc_array(splines(bounded) + (times - bounded)[:, None] * splines(bounded, 1))
    start = np.full(basis.shape[1], np.log(counts[:bins].sum() / np.ptp(edges)))
    if joint:
        start = np.r_[start, 0.]
    bounds = np.full(start.shape, -np.inf), np.full(start.shape, np.inf)
    if joint:
        bounds[0][-1], bounds[1][-1] = np.log([0.8, 1.2])

    def evaluate(params, derivative):
        flux = np.exp(basis @ params[:basis.shape[1]])
        open_mean = response @ flux
        if joint:
            attenuated = np.exp(params[-1]) * flux * transmission
            mu = np.r_[open_mean, response @ attenuated]
        else:
            mu = open_mean
        positive = counts > 0
        delta = (mu[positive] - counts[positive]) / counts[positive]
        residual = np.sqrt(2 * mu)
        residual[positive] = np.sign(delta) * np.sqrt(2 * counts[positive] * np.maximum(0., delta - np.log1p(delta)))
        if not derivative:
            return residual
        jac = (response @ basis.multiply(flux[:, None])).toarray()
        if joint:
            sample_jac = (response @ basis.multiply(attenuated[:, None])).toarray()
            jac = np.column_stack((np.vstack((jac, sample_jac)), np.r_[np.zeros(bins), mu[bins:]]))
        slope = np.divide(1. - counts / mu, residual, out=1. / np.sqrt(mu), where=residual != 0.)
        return slope[:, None] * jac

    result = least_squares(lambda p: evaluate(p, False), start, jac=lambda p: evaluate(p, True),
                           bounds=bounds, x_scale="jac", ftol=None, xtol=2e-14, gtol=1e-9,
                           max_nfev=600)
    if not result.success:
        raise RuntimeError(result.message)
    active = result.active_mask == 0
    def score(parameters):
        p = result.x.copy()
        p[active] = parameters
        residual = evaluate(p, False)
        jac = evaluate(p, True)
        return jac[:, active].T @ residual

    refined = root(score, result.x[active], method="hybr", options={"xtol": 1e-11})
    params = result.x.copy()
    if np.linalg.norm(refined.fun) < np.linalg.norm(score(params[active])):
        params[active] = refined.x
    if np.any(params < bounds[0]) or np.any(params > bounds[1]):
        raise ValueError("Score solution outside parameter bounds")
    residual = evaluate(params, False)
    print(f"SciPy evaluations={result.nfev} score={np.linalg.norm(score(params[active])):.3g}", file=sys.stderr)
    print(json.dumps([residual @ residual, params.tolist()]))


if __name__ == "__main__":
    fit(sys.stdin.buffer)

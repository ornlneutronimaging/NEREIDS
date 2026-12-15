"""Solve small paired-count maps by bounded Fisher scoring.

References
----------
Cousins, Hymes & Tucker, NIM A 612 (2010) 388, Secs. 2 and 4, arXiv:0905.3831.
    Conditioning on each Poisson pair total gives the binomial likelihood.
    Differentiation and binomial variance give score and information.

Boyd & Vandenberghe, Convex Optimization (2004), App. A.5.5 and §9.2.
    Schur elimination, block covariance inverse and backtracking.

Beer, Annalen der Physik 162 (1852) 78.
    Exponential attenuation in the two-pixel example.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class Solution:
    values: np.ndarray
    score: np.ndarray
    active: np.ndarray
    iterations: int
    log_likelihood: float
    local: np.ndarray
    loading: np.ndarray
    common: np.ndarray
    pixel: np.ndarray
    shared: np.ndarray

    def variance(self, weights):
        """Return conditional variance for a linear combination of the parameter planes."""
        weights = np.asarray(weights, dtype=float)
        if weights.shape != self.values.shape or np.any(weights[self.active]):
            raise ValueError("Supply one weight per entry and omit bound estimates.")
        local = weights[:, self.pixel]
        shared = weights[:, self.shared].sum(axis=0)
        shared += np.einsum("pi,pij->j", local, self.loading)
        return np.einsum("pi,pij,pj", local, self.local, local) + shared @ self.common @ shared


def terms(sample, beam, exposure, model, values):
    """Return fitted ratios, per-pixel scores and conditional expected information."""
    means, derivatives = zip(*(model(row) for row in values))
    mean = np.stack(means)
    if mean.shape != sample.shape or not np.all(np.isfinite(mean) & (mean > 0)):
        raise ValueError("Expected positive finite ratios for every bin.")
    jac = np.stack(derivatives) / mean[:, :, None]
    odds = exposure * mean
    p = odds / (1 + odds)
    score = np.einsum("pbi,pb->pi", jac, (sample - beam * odds) / (1 + odds))
    weight = (sample + beam) * p / (1 + odds)
    info = np.einsum("pbi,pb,pbj->pij", jac, weight, jac)
    return mean, score, info


def inverse(info, free):
    """Invert the identifiable interior block, leaving zeros for constrained coordinates."""
    result = np.zeros_like(info)
    if free.any():
        index = np.ix_(free, free)
        block = info[index]
        scale = np.sqrt(block.diagonal())
        if not np.all(scale > 0):
            raise ValueError("Unidentified coordinate.")
        unit = block / np.outer(scale, scale)
        if np.linalg.eigvalsh(unit)[0] <= 1e-12:
            raise ValueError("Singular information.")
        result[index] = np.linalg.inv(unit) / np.outer(scale, scale)
    return result


def step(values, score, info, pixel, shared, lower, upper):
    """Eliminate the free pixel blocks and solve for the shared step."""
    score[:, shared] = score[:, shared].sum(axis=0)
    active = ((values == lower) & (score <= 0)) | ((values == upper) & (score >= 0))
    active[:, ~(pixel | shared)] = False
    a = info[:, pixel][:, :, pixel]
    b = info[:, pixel][:, :, shared]
    g = info[:, shared][:, :, shared].sum(axis=0)
    local = np.stack([inverse(block, live) for block, live in zip(a, ~active[:, pixel])])
    loading = -local @ b
    reduced = g + (b.transpose(0, 2, 1) @ loading).sum(axis=0)
    common = inverse(reduced, ~active[0, shared])
    rhs = score[0, shared] + np.einsum("pij,pi->j", loading, score[:, pixel])
    delta = np.zeros_like(values)
    delta[:, shared] = common @ rhs
    delta[:, pixel] = np.einsum("pij,pj->pi", local, score[:, pixel]) + loading @ delta[0, shared]
    return delta, active, local, loading, common


def solve(sample, beam, exposure, model, start, roles, lower, upper):
    """Fit a map with positive model ratios and a free beam per pixel and bin."""
    sample, beam, values = (np.array(x, dtype=float) for x in (sample, beam, start))
    if sample.ndim != 2 or beam.shape != sample.shape or not np.isfinite(exposure) or exposure <= 0:
        raise ValueError("Supply two matching pixel by bin arrays and positive exposure.")
    for arm in (sample, beam):
        if not np.all(np.isfinite(arm) & (arm >= 0) & (arm == np.floor(arm))):
            raise ValueError("Supply nonnegative integer counts.")
        if np.any(arm.sum(axis=1) == 0):
            raise ValueError("The reference requires informative pixels in both arms.")
    roles = np.asarray(roles)
    pixel, shared = roles == "pixel", roles == "shared"
    if values.shape != (len(sample), len(roles)) or not np.all(pixel | shared | (roles == "fixed")):
        raise ValueError("Declare each role and supply one start per pixel and term.")
    if np.any(values[:, shared] != values[0, shared]):
        raise ValueError("Shared starts must agree.")
    lower, upper = (np.broadcast_to(bound, values.shape) for bound in (lower, upper))
    if any(np.any(x[:, shared] != x[0, shared]) for x in (lower, upper)):
        raise ValueError("Shared bounds must agree.")
    if not np.all(np.isfinite(values) & (lower < upper) & (lower <= values) & (values <= upper)):
        raise ValueError("Invalid start or bounds.")

    for iteration in range(101):
        mean, score, info = terms(sample, beam, exposure, model, values)
        delta, active, local, loading, common = step(values, score, info, pixel, shared, lower, upper)
        gain = (score[:, pixel] * delta[:, pixel]).sum() + score[0, shared] @ delta[0, shared]
        if 0 <= gain < 1e-16:
            ll = (sample * np.log(exposure * mean) - (sample + beam) * np.log1p(exposure * mean)).sum()
            return Solution(values, score, active, iteration, ll, local, loading, common, pixel, shared)
        for backtrack in range(40):
            trial = np.clip(values + 0.5 ** backtrack * delta, lower, upper)
            change = trial - values
            slope = (score[:, pixel] * change[:, pixel]).sum() + score[0, shared] @ change[0, shared]
            if slope <= 0:
                diag = info.diagonal(axis1=1, axis2=2).copy()
                diag[:, shared] = diag[:, shared].sum(axis=0)
                delta = np.divide(score, diag, out=np.zeros_like(delta), where=diag > 0)
                delta[:, ~(pixel | shared)] = 0
                continue
            proposed = np.stack([model(row)[0] for row in trial])
            if not np.all(np.isfinite(proposed) & (proposed > 0)):
                continue
            diff = proposed - mean
            log_odds = np.log1p(diff / mean)
            log_norm = np.log1p(exposure * diff / (1 + exposure * mean))
            if (sample * log_odds - (sample + beam) * log_norm).sum() >= 1e-4 * slope:
                values = trial
                break
        else:
            raise ArithmeticError("No feasible ascent step.")
    raise ArithmeticError("Iteration limit.")


def check_solution():
    """Check the profile optimum and the dense inverse on two attenuating pixels."""
    def constant(row):
        return np.full(2, row[0]), np.ones((2, 1))

    paired = solve([[3, 18]], [[0, 10]], 2., constant, [[.7]], ["shared"], [.1], [2.])
    np.testing.assert_allclose(paired.values, [[1.05]], atol=1e-9)
    np.testing.assert_allclose(paired.variance([[1]]), 1.05 ** 2 * (1 / 21 + 1 / 10))
    constrained = solve([[3, 18]], [[0, 10]], 2., constant, [[.7]], ["shared"], [.1], [1.])
    assert constrained.active[0, 0] and constrained.values[0, 0] == 1.
    depth = np.array([0., 1.])

    def model(row):
        density, amplitude = row
        t = np.exp(-density * depth)
        return amplitude * t, np.column_stack((-amplitude * depth * t, t))

    sample = np.array([[80, 50], [120, 25]])
    beam = np.full_like(sample, 100)
    start = np.array([[0., .4], [0., .4]])
    lower, upper = [-3., .2], [3., 2.]
    result = solve(sample, beam, 2., model, start, ["pixel", "shared"], lower, upper)
    expected = np.log([2., 4.])
    np.testing.assert_allclose(result.values[:, 0], expected, atol=1e-9)
    np.testing.assert_allclose(result.values[:, 1], .5, atol=1e-9)
    jac = np.array([[0, 0, 2], [-1, 0, 2], [0, 0, 2], [0, -1, 2]])
    dense = np.linalg.inv(jac.T @ np.diag([45, 100 / 3, 55, 20]) @ jac)
    contrast = np.array([.5, -.5, .25])
    weights = np.array([[.5, .25], [-.5, 0]])
    np.testing.assert_allclose(result.variance(weights), contrast @ dense @ contrast, rtol=1e-9)

    def likelihood(x):
        ratios = 2 * x[1] * np.exp(-x[0] * depth)
        return (sample[0] * np.log(ratios) - (sample[0] + beam[0]) * np.log1p(ratios)).sum()

    _, score, _ = terms(sample, beam, 2., model, start)
    for direction, value in zip(np.eye(2), score[0]):
        d = direction * 1e-5
        numerical = (likelihood(start[0] + d) - likelihood(start[0] - d)) / 2e-5
        np.testing.assert_allclose(value, numerical, rtol=1e-8)

    local = solve(sample, beam, 2., model, start, ["pixel", "pixel"], lower, upper)
    np.testing.assert_allclose(local.values[:, 0], np.log([1.6, 4.8]), atol=1e-9)
    limited = solve(sample, beam, 2., model, start, ["pixel", "fixed"], lower, [1., 2.])
    np.testing.assert_array_equal(limited.active[:, 0], [False, True])
    np.testing.assert_allclose(limited.values[:, 0], [np.log(1.6), 1.])
    np.testing.assert_allclose(limited.variance([[1, 0], [0, 0]]), .03)
    signed = solve(beam, sample, 1., model, [[0., 1.]] * 2, ["pixel", "fixed"], lower, upper)
    np.testing.assert_allclose(signed.values[:, 0], -expected, atol=1e-9)
    released = solve(sample, beam, 2., model, [[3., .2]] * 2, ["pixel", "shared"], lower, upper)
    np.testing.assert_allclose(released.values, result.values, atol=1e-9)
    with np.testing.assert_raises(ValueError):
        limited.variance(weights)
    with np.testing.assert_raises(ValueError):
        solve(sample[:, :1], beam[:, :1], 2., lambda x: (np.ones(1), np.ones((1, 2))),
              start, ["pixel", "shared"], lower, upper)

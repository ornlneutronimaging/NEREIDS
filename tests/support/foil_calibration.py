"""Profile bounded detector likelihoods and check both calibration solvers with SciPy."""

import json
import sys
from functools import lru_cache

import numpy as np
import nereids
from nereids import counts, transmission
from scipy.optimize import least_squares


class Objective:
    def __init__(self, data):
        self.knots = data["knots"]
        self.level = data.get("level", 0)
        self.edges = np.asarray(data["edges"])
        self.sample, self.open = (np.asarray(data[k], dtype=np.uint64) for k in ("sample", "open"))
        self.ratio = self.sample / self.open
        self.sigma = np.sqrt(self.ratio * (1 + self.ratio) / self.open)
        levels = list(map(tuple, data["levels"]))
        material = nereids.create_resonance_data(73, 181, 179.4, 7.64, levels)
        self.common = dict(isotopes=[(material, 0.000704)], fix_densities=True, temperature_k=296.)
        self.observed = np.r_[self.open, self.sample].astype(float)
        self.start = np.array(data["start"], dtype=float)
        self.lower, self.upper = map(np.array, data["bounds"])
        if self.knots:
            size = self.knots + 4
            log_rate = np.log(self.open.sum() / np.ptp(self.edges))
            self.start = np.r_[self.start, np.full(size, log_rate), 1.]
            self.lower = np.r_[self.lower, np.full(size, -np.inf), .8]
            self.upper = np.r_[self.upper, np.full(size, np.inf), 1.2]

    @lru_cache(maxsize=8)
    def evaluate(self, point):
        t0, path, width, decay = point[:4]
        geometry = dict(t0_us=t0, flight_path_m=path, delta_t_us=width, delta_e_us=decay)
        if self.knots == 0:
            mu = transmission._run("predict", None, self.ratio, self.sigma, bin_edges_us=self.edges,
                                   evaluation_level=self.level, **self.common, **geometry)
            return (self.ratio - mu) / self.sigma, None
        means, derivatives = counts._run(
            "predict", self.sample[None, :], self.open[None, :], self.edges,
            interior_knots=self.knots, evaluation=(point[4:-1], self.level),
            normalization=(point[-1], 0., 0.), background=((None, None), ((1., 1., 1.),)*2),
            **self.common, **geometry)
        mu = np.asarray(means)
        occupied = self.observed > 0
        z = (mu[occupied] - self.observed[occupied]) / self.observed[occupied]
        loss = z - np.log1p(z)
        near = np.abs(z) < 1.e-3
        x = z[near]
        loss[near] = x*x*(.5 + x*(-1/3 + x*(.25 - x/5)))
        term = mu.copy()
        term[occupied] = self.observed[occupied] * loss
        residual = np.sign(mu - self.observed) * np.sqrt(2 * term)
        slope = np.divide((mu-self.observed)/mu, residual,
                          out=1/np.sqrt(mu), where=residual != 0)
        nuisance = np.asarray(derivatives)[:, 2:-2]
        return residual, slope[:, None] * nuisance

    def fit(self, seed, free):
        point = np.array(seed, dtype=float)
        free = np.asarray(free, dtype=int)

        def residual(x):
            point[free] = x
            return self.evaluate(tuple(point))[0]

        def jacobian(x):
            base = residual(x)
            nuisance = self.evaluate(tuple(point))[1]
            columns = []
            for j in free:
                if j >= 4:
                    columns.append(nuisance[:, j-4])
                    continue
                h = np.cbrt(np.finfo(float).eps) * max(1., abs(point[j]))
                left, right = point.copy(), point.copy()
                left[j] = max(self.lower[j], point[j] - h)
                right[j] = min(self.upper[j], point[j] + h)
                lo = base if left[j] == point[j] else self.evaluate(tuple(left))[0]
                hi = base if right[j] == point[j] else self.evaluate(tuple(right))[0]
                columns.append((hi - lo)/(right[j] - left[j]))
            return np.column_stack(columns)

        result = least_squares(residual, point[free], jac=jacobian, x_scale="jac",
                               bounds=(self.lower[free], self.upper[free]),
                               ftol=1e-11, xtol=1e-11, gtol=1e-8, max_nfev=150)
        if not result.success:
            raise RuntimeError(result.message)
        point[free] = result.x
        return point, 2 * result.cost


def run(data):
    objective = Objective(data)
    seed = objective.start.copy()
    free = np.arange(len(seed))
    if "paths" in data:
        for path in data["paths"]:
            seed[1] = path
            seed, value = objective.fit(seed, free[free != 1])
            print(json.dumps(dict(path=path, parameters=seed.tolist(), statistic=value)), flush=True)
        return
    candidate = np.asarray(data["point"], dtype=float)
    if candidate.shape != seed.shape:
        raise ValueError("Both optimizers require the complete parameter vector")
    r = objective.evaluate(tuple(candidate))[0]
    at_candidate = float(r @ r)
    tolerance = 1.e-6 + 1.e-8 * data["statistic"]
    if abs(at_candidate - data["statistic"]) > tolerance:
        raise ValueError(f"Python objective {at_candidate} differs from {data['statistic']}")
    for label, point in (("standard", seed), ("returned", candidate)):
        optimum, value = objective.fit(point, free)
        print(f"SciPy {label} optimum={optimum[:4]} statistic={value:.12g}", flush=True)
        if value < at_candidate - tolerance:
            raise ValueError(f"Returned {at_candidate} exceeds {value} by more than {tolerance}")


if __name__ == "__main__":
    run(json.load(sys.stdin))

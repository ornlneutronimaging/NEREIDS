"""Profile bounded detector likelihoods and check both calibration solvers with SciPy."""

import json
import sys
from functools import lru_cache

import numpy as np
import nereids
from nereids import analysis as a
from scipy.optimize import least_squares


class Objective:
    def __init__(self, data):
        self.paired = data["paired"]
        self.level = data.get("level", 0)
        self.edges = np.asarray(data["edges"])
        self.sample, self.open = (np.asarray(data[k], dtype=np.uint64) for k in ("sample", "open"))
        self.ratio = self.sample / self.open
        self.sigma = np.sqrt(self.ratio * (1 + self.ratio) / self.open)
        levels = list(map(tuple, data["levels"]))
        material = nereids.create_resonance_data(73, 181, 179.4, 7.64, levels)
        self.materials = [(material, 0.000704)]
        self.observed = np.r_[self.open, self.sample].astype(float)
        self.start = np.array(data["start"], dtype=float)
        self.lower, self.upper = map(np.array, data["bounds"])
        if self.paired:
            self.start = np.r_[self.start, 1.]
            self.lower = np.r_[self.lower, .8]
            self.upper = np.r_[self.upper, 1.2]

    @lru_cache(maxsize=8)
    def evaluate(self, point):
        t0, path, width, decay = point[:4]
        geometry = dict(t0_us=t0, flight_path_m=path)
        if self.paired:
            flux = list(zip((self.edges[1:] + self.edges[:-1]) / 2, self.open / np.diff(self.edges)))
            data = a.Dataset.counts(self.sample, self.open, self.edges, incident_flux=flux,
                                    exposure_ratio=1., **geometry)
        else:
            data = a.Dataset.transmission(self.ratio, self.sigma, bin_edges_us=self.edges, **geometry)
        settings = a.defaults.fit(data, self.materials)
        settings.spectrum.groups[0].density = a.Param.fixed(self.materials[0][1])
        settings.spectrum.temperature = a.Param.fixed(296.)
        settings.instrument = {"Gaussian": [a.Param.fixed(v) for v in (width, 0., decay)]}
        if not self.paired:
            mu = a.predict_bins(data, self.materials, settings, level=self.level)
            return (self.ratio - mu) / self.sigma
        settings.spectrum.normalization = [a.Param.fixed(v) for v in (point[-1], 0., 0.)]
        _, r = a.predict_bins(data, self.materials, settings, np.ones_like(self.open), level=self.level)
        beam = (self.open + self.sample) / (1 + r)
        mu = np.r_[beam, r * beam]
        occupied = self.observed > 0
        z = (mu[occupied] - self.observed[occupied]) / self.observed[occupied]
        loss = z - np.log1p(z)
        near = np.abs(z) < 1.e-3
        x = z[near]
        loss[near] = x*x*(.5 + x*(-1/3 + x*(.25 - x/5)))
        term = mu.copy()
        term[occupied] = self.observed[occupied] * loss
        return np.where(self.sample >= r*self.open, 1., -1.) * np.sqrt(2 * term.reshape(2, -1).sum(axis=0))

    def fit(self, seed, free):
        point = np.array(seed, dtype=float)
        free = np.asarray(free, dtype=int)

        def residual(x):
            point[free] = x
            return self.evaluate(tuple(point))

        result = least_squares(residual, point[free], jac="3-point", x_scale="jac",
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
    r = objective.evaluate(tuple(candidate))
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

"""Generate paired count spectra, point estimates and marginal standard errors."""

import json

import numpy as np

from _joint_lines import EXPOSURE, draws, line
from _joint_oracle import solve


def reference(saturated, roles, start, sample, beam):
    names = {"S": "shared", "P": "pixel", "F": "fixed"}
    solution = solve(sample, beam, EXPOSURE, line(saturated), start,
                     [names[r] for r in roles], [0., .5, -.05, -.05, 0., 1.],
                     [1., 1.5, .05, .05, 1., 1000.])
    assert not solution.active.any()
    error = np.zeros_like(start)
    for p, j in np.ndindex(start.shape):
        if roles[j] != "F":
            weights = np.zeros_like(start)
            weights[p, j] = 1.
            error[p, j] = np.sqrt(solution.variance(weights))
    density = np.zeros_like(start)
    density[:, 0] = .5
    mean = solution.variance(density)
    density[:, 0] = [1., -1.]
    contrast = solution.variance(density)
    return dict(mean=mean, contrast=contrast, saturated=saturated, roles=roles, start=start[0].tolist(),
                sample=sample.astype(int).tolist(), beam=beam.astype(int).tolist(),
                optimum=solution.values.tolist(), error=error.tolist())


def paired():
    _, _, sample, beam = draws(False, 30, 2, 20261215, .03)
    start = np.tile([.00035, 1.02, .02, -.02, 0., 293.6], (2, 1))
    for roles in ("PSFFFF", "PPFFFF", "PFFFFF"):
        yield reference(False, roles, start, sample, beam)


if __name__ == "__main__":
    for result in paired():
        print(json.dumps(result, separators=(",", ":")))

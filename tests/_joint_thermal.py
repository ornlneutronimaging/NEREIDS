"""Generate resonant joint fits with free temperatures and baseline terms."""

import json

import numpy as np

from _joint_fixtures import reference
from _joint_lines import EXPOSURE, draws, line


def thermal():
    for saturated in (False, True):
        truth, *_ = draws(saturated, 30, 2, 20261215, .03, 60.)
        for role in ("PSSSSS", "PPSSSS", "PSSSSP", "PPPPPP"):
            roles = role if saturated else role[:4] + "F" + role[5]
            target = truth.copy()
            if roles[1] == "S":
                target[:, 1] = 1.02
            target[:, 5] = [244., 353.] if roles[5] == "P" else 293.6
            start = target.copy()
            start[:, 0] = .001 if saturated else .00035
            start[:, 1] = 1.
            start[:, 5] = 300.
            beam = np.full((2, 64), 1e8)
            signal = np.stack([line(saturated)(row)[0] for row in target])
            sample = np.rint(EXPOSURE * beam * signal)
            yield reference(saturated, roles, start, sample, beam)


if __name__ == "__main__":
    for result in thermal():
        print(json.dumps(result, separators=(",", ":")))

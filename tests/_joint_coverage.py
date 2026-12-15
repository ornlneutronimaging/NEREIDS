"""Draw independent Poisson maps from the bin-integrated single-level model."""

import json

import numpy as np

from _joint_lines import EXPOSURE, draws


def edge(seed, pixels=64):
    """Return paired central and edge samples with denser pixels in the dim strip."""
    truth, means, sample, beam = draws(False, 30, pixels, seed)
    order = np.argsort(truth[:, 0])
    truth, means, sample, beam = (a[order] for a in (truth, means, sample, beam))
    start = 3 * pixels // 4
    rng = np.random.default_rng(seed + 10**8)
    sample[start:] = rng.poisson(.01 * EXPOSURE * means[start:])
    beam[start:] = rng.poisson(.01, beam[start:].shape)
    return truth, sample, beam


def paired(saturated, level, pixels, seed, spread=0., temperature=None):
    """Return truth and paired draws for local or shared amplitudes."""
    truth, _, sample, beam = draws(saturated, level, pixels, seed, spread, temperature)
    modes = ("D", "E") if temperature is None else ("T",)
    return truth, [[saturated, mode, sample.tolist(), beam.tolist()] for mode in modes]


def strip(seed):
    """Return bright centres and the same centres with a low-count edge."""
    truth, sample, beam = edge(seed)
    return truth, [[False, "D", sample[:n].tolist(), beam[:n].tolist()] for n in (48, 64)]


def fixture():
    """Emit eight bright pixels per map and one paired low-flux control."""
    for i in range(16):
        truth, _, sample, beam = draws(False, 30, 8, 78421 + i)
        yield truth[:, 0].tolist(), [False, "control", sample.tolist(), beam.tolist()]
    truth, sample, beam = edge(78447, 12)
    yield truth[:, 0].tolist(), [False, "control", sample.tolist(), beam.tolist()]


if __name__ == "__main__":
    for row in fixture():
        print(json.dumps(row, separators=(",", ":")))

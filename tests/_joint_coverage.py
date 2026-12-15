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


if __name__ == "__main__":
    for seed in (883000, 883151):
        _, sample, beam = edge(seed)
        print(json.dumps([seed, sample.tolist(), beam.tolist()], separators=(",", ":")))

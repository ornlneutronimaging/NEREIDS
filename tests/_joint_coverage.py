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


def coverage():
    """Return density truths and paired slope configurations for Poisson maps."""
    for i in range(16):
        truth, _, sample, beam = draws(False, 30, 8, 78421 + i)
        yield truth[:, 0].tolist(), sample.tolist(), beam.tolist()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--coverage", action="store_true")
    if parser.parse_args().coverage:
        for row in coverage():
            print(json.dumps(row, separators=(",", ":")))
    else:
        for seed in (883000, 883151):
            _, sample, beam = edge(seed)
            print(json.dumps([seed, sample.tolist(), beam.tolist()], separators=(",", ":")))

"""Generate paired 8 by 8 maps and check their known count moments."""

from contextlib import contextmanager
from functools import cache
import json
import os
import subprocess

import numpy as np

from _joint_lines import EXPOSURE, line


LAWS = ("independent", "patch", "compound", "space-time", "compound-time")
LEVELS = (3, 30, 300)
DENSITY = .001
LINK = .0385


def draw(rng, mu, law):
    """Draw one arm including patches that extend beyond the array."""
    if law == 0:
        return rng.poisson(mu, (64, len(mu)))

    def events(rate, copies):
        shape = (*copies, len(rate))
        if law in (2, 4):
            return rng.poisson(.4 * rate, shape) + 2 * rng.poisson(.3 * rate, shape)
        return rng.poisson(rate, shape)

    link = LINK * np.minimum(mu[:-1], mu[1:]) if law >= 3 else np.zeros(len(mu)-1)
    independent = .4 * mu - 4 * (np.r_[link, 0] + np.r_[0, link])
    pixels = events(independent, (8, 8))
    patch = events(.15 * mu, (9, 9))
    links = events(link, (2, 9, 9))
    for y in range(2):
        for x in range(2):
            side = (slice(y, y+8), slice(x, x+8))
            pixels += patch[side]
            pixels[:, :, :-1] += links[y ^ x][side]
            pixels[:, :, 1:] += links[1 ^ y ^ x][side]
    return pixels.reshape(64, -1)


def moments(law, level, groups, length):
    """Use independent groups and known means to estimate normalized covariances."""
    linked = law >= 3
    fano = 1.6 if law in (2, 4) else 1.
    spatial = .3 if law else 0.
    aggregate = 160.6 if law else 64.
    if linked:
        aggregate += 392 * LINK
    expected = dict(mean=1., fano=fano, edge=spatial, distant=0., same_lag=0.,
                    edge_lag=2 * LINK if linked else 0., lag_two=0.,
                    sum_lag=448 * LINK / aggregate if linked else 0.)
    batches = []
    for batch in range(groups):
        rng = np.random.default_rng([87101, law, level, batch])
        # Drop end bins so that both link directions contribute.
        x = draw(rng, np.full(length+2, level), law)[:, 1:-1]
        z = (x-level) / np.sqrt(level*fano)
        total = z.sum(axis=0) / np.sqrt(aggregate)
        a = z.reshape(8, 8, -1)
        batches.append([x.mean()/level, np.mean(z*z)*fano,
                        np.mean(a[:, :-1]*a[:, 1:]), np.mean(a[:, :-3]*a[:, 3:]),
                        np.mean(z[:, :-1]*z[:, 1:]), np.mean(a[:, :-1, :-1]*a[:, 1:, 1:]),
                        np.mean(z[:, :-2]*z[:, 2:]), np.mean(total[:-1]*total[1:])])
    se = np.std(batches, axis=0, ddof=1) / np.sqrt(groups)
    actual = np.mean(batches, axis=0)
    return {name: dict(expected=target, mean=x, se=s, passed=bool(abs(x-target) <= 4*s))
            for (name, target), x, s in zip(expected.items(), actual, se, strict=True)}


@cache
def spectrum():
    return line(True)([DENSITY, 1.02, .02, -.02, .01, 293.6])[0]


def pair(law, level, trial):
    rng = np.random.default_rng([91505, law, level, trial])
    return draw(rng, level*EXPOSURE*spectrum(), law), draw(rng, np.full(64, level), law)


@contextmanager
def solver(executable):
    """Send one draw per line to a single-threaded counts test binary."""
    env = dict(os.environ, NEREIDS_JOINT_STUDY="1", RAYON_NUM_THREADS="1")
    command = [executable, "model_tests::grid::joint_grid_recovery",
               "--ignored", "--exact", "--nocapture"]
    with subprocess.Popen(command, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          env=env) as process:
        def fit(mode, sample, beam, slopes=True):
            payload = [True, mode, slopes, sample.tolist(), beam.tolist()]
            print(json.dumps(payload), file=process.stdin, flush=True)
            for row in process.stdout:
                if "map-result " in row:
                    return json.loads(row.split("map-result ", 1)[1])
            raise RuntimeError("The joint study stopped without a result.")

        try:
            yield fit
        finally:
            process.stdin.close()
            process.stdout.read()
            if process.wait():
                raise RuntimeError("The joint study failed.")

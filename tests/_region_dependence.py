"""Run synthetic paired-region cells against the conditional binomial score."""

import argparse
import json
import os
import subprocess

import numpy as np


CELLS = ((16, 5, 4), (64, 5, 4), (64, 7, 8), (1024, 6, 2), (3072, 12, 5))


def generate(rng, mu, law):
    def draw(rate):
        if law in (2, 4):
            return rng.poisson(.4 * rate) + 2 * rng.poisson(.3 * rate)
        return rng.poisson(rate)

    if law == 0:
        return draw(64 * mu)
    link = (.0385 if law >= 3 else 0.) * np.minimum(mu[1:], mu[:-1])
    both = np.r_[link, 0] + np.r_[0, link]
    # In a square with eight rows, the 81 patch origins have multiplicities one, two and four.
    one = 64 * (.4 * mu - 4 * both) + 4 * (.15 * mu + both)
    counts = draw(one) + 2 * draw(28 * .15 * mu) + 4 * draw(49 * .15 * mu)
    events = 2 * draw(98 * link) + draw(56 * link)
    counts[:-1] += events
    counts[1:] += events
    return counts


def model(p, cell):
    bins, span, depth = cell
    z = np.linspace(-1, 1, bins)
    width = np.exp(p[5])
    energy = span * z
    profile = depth * width / (energy**2 + width**2)
    tau = .08 + profile
    base = np.exp(p[1] + p[2] * z + p[3] * z**2 - p[0] * tau)
    mean = base + p[4]
    width_score = -p[0] * profile * (1 - 2 * width**2 / (energy**2 + width**2))
    design = np.stack([-tau, np.ones(bins), z, z**2, 1 / base, width_score])
    return 6 * mean, design * base / mean


def check(result, sample, beam, cell):
    p = result["point"]
    ratio, design = model(p, cell)
    free = [j for j, row in enumerate(result["cov"]) if row[j] is not None]
    design = design[free]
    score = (sample - ratio * beam) / (1 + ratio)
    weight = (sample + beam) * ratio / (1 + ratio)**2
    information = (design * weight) @ design.T
    cov = np.linalg.inv(information)
    k = cov @ design
    factor = len(ratio) / (len(ratio) - len(free))
    for i, j in enumerate(free):
        target = result["sensitivity"]["targets"][j]
        h = k[i] * score
        padded = np.convolve(h, np.ones(3))
        reference = np.linalg.norm(padded) * np.sqrt(factor / 3)
        if np.linalg.cond(information) < 1e5:
            np.testing.assert_allclose(result["cov"][j][j], cov[i, i], rtol=1e-10)
            if target["robust_se"] is not None:
                np.testing.assert_allclose(target["robust_se"], reference, rtol=1e-10,
                                           atol=np.finfo(float).eps * np.linalg.norm(k[i]) * np.linalg.norm(score))
            elif reference > 0:
                raise AssertionError(target)
        if j in (0, 5):
            yield j, reference


def run(child, cell_index, law, level, repeats):
    cell = CELLS[cell_index]
    bins, span, depth = cell
    rng = np.random.default_rng([787, cell_index, law, level])
    truth = [1., 0., 0., 0., 0., 0.]
    ratio, _ = model(truth, cell)
    sparse = cell_index < 2
    flux = np.full(bins, level / 64 if sparse else level)
    results = {0: []} if sparse else {0: [], 5: []}
    failures, conditional, provisional = {}, 0, 0
    for _ in range(repeats):
        sample, beam = [generate(rng, mu, law) for mu in (ratio * flux, flux)]
        row = [span, depth, sparse, sample.tolist(), beam.tolist()]
        print(json.dumps(row), file=child.stdin, flush=True)
        for line in child.stdout:
            if "region-result " in line:
                result = json.loads(line.split("region-result ", 1)[1])
                break
        else:
            raise RuntimeError("Missing regional trial")
        if "failure" in result:
            msg = result["failure"]
            failures[msg] = failures.get(msg, 0) + 1
            continue
        s = result["sensitivity"]
        conditional += s["conditional"]
        provisional += s["provisional"]
        for j, reference in check(result, sample, beam, cell):
            t = s["targets"][j]
            if t["robust_se"] is not None:
                error = result["point"][j] - truth[j]
                results[j].append((error, np.sqrt(result["cov"][j][j]), t["robust_se"],
                                   reference, t["effective_bins"]))
    for j, rows in results.items():
        report = dict(cell=cell_index, law=law, level=level, parameter=j, trials=repeats,
                      failures=failures, conditional=conditional, provisional=provisional,
                      unavailable=repeats - len(rows) - sum(failures.values()), paired=len(rows))
        if rows:
            delta, nominal, robust, reference, effective = np.array(rows).T
            covered = [abs(delta) <= 2 * se for se in (nominal, robust, reference)]
            paired = np.zeros(repeats)
            paired[:len(rows)] = covered[1].astype(float) - covered[2]
            assert abs(paired.mean()) <= .002 + 3 * paired.std() / np.sqrt(repeats)
            report.update(coverage=[v.mean() for v in covered],
                          hits_per_trial=[v.sum() / repeats for v in covered],
                          effective=effective.mean(), in_band=bool(abs(covered[1].mean() - .9545) <= .02))
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("executable")
    parser.add_argument("--cell", type=int, choices=range(75))
    parser.add_argument("--trials", type=int, default=1500)
    args = parser.parse_args()
    cmd = [args.executable, "model_tests::region_control::paired_regions", "--ignored", "--exact", "--nocapture"]
    with subprocess.Popen(cmd, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          env={**os.environ, "NEREIDS_REGION_TRIALS": "1"}) as child:
        for index in range(75) if args.cell is None else [args.cell]:
            run(child, index // 15, index // 3 % 5, (3, 30, 300)[index % 3], args.trials)
        child.stdin.close()
        if child.wait():
            raise RuntimeError("Region controls failed.")

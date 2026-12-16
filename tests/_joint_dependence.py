"""Compare joint count errors with a conditional binomial inverse on frozen spectra."""

import argparse
from collections import Counter
import json
from time import perf_counter

import numpy as np

from _joint_draws import DENSITY, LAWS, LEVELS, moments, pair, solver


def reference(result, sample, beam):
    """Solve the complete scaled information matrix for all density contrasts."""
    p, b = sample.shape
    d = result["local"]
    free = np.asarray(result["free"])
    n = len(free)
    source = np.asarray(result["rows"]).reshape(p, b, -1)
    odds = source[:, :, 0]
    gradient = source[:, :, 1:] / odds[:, :, None]
    residual = (sample-beam*odds) / (1+odds)
    weight = (sample+beam)*odds / (1+odds)**2
    info = np.zeros((n, n))
    score = np.zeros((n, b))
    columns = []
    for i in range(p):
        col = np.r_[i*d:(i+1)*d, p*d:n]
        columns.append(col)
        info[np.ix_(col, col)] += (gradient[i].T * weight[i]) @ gradient[i]
        score[col] += gradient[i].T * residual[i]
    q = free.sum()
    factor = b/(b-1) * (p*b-1)/(p*b-q)
    np.testing.assert_allclose(result["factor"], factor, rtol=2e-15, atol=0)
    scale = np.sqrt(info.diagonal()[free])
    if not np.all(np.isfinite(scale) & (scale > 0)):
        raise np.linalg.LinAlgError("Zero information on the claimed free set.")
    normal = info[np.ix_(free, free)] / np.outer(scale, scale)
    condition = np.linalg.cond(normal)
    if not np.isfinite(condition) or condition*np.finfo(float).eps >= 1:
        raise np.linalg.LinAlgError("Singular scaled information.")
    units = np.eye(n)[np.arange(p)*d]
    targets = np.vstack((units, units.mean(0), units-units.mean(0)))
    rhs = targets[:, free] / scale
    u = np.zeros_like(targets)
    u[:, free] = np.linalg.solve(normal, rhs.T).T / scale
    nominal = np.sqrt((targets*u).sum(1))
    influence = u @ score
    # Full convolution retains the two incomplete windows at each end.
    padded = np.array([np.convolve(h, np.ones(3)) for h in influence])
    robust = np.linalg.norm(padded, axis=1) * np.sqrt(factor/3)
    rows = np.einsum("tij,ibj->tib", u[:, columns], gradient)
    mass = np.einsum("tib,ib->tb", rows**2, weight)
    lengths = np.linalg.norm(mass, axis=1)
    effective = np.divide(mass.sum(1), lengths, out=np.zeros_like(lengths), where=lengths>0)**2
    return condition, nominal, robust, effective


def assess(r, sample, beam):
    cond, poisson, oracle, effective = reference(r, sample, beam)
    entries = np.asarray(r["errors"], dtype=object)
    a, h, b = entries[:, [0, 1, 3]].T.astype(float)
    valid = np.isfinite(h)
    assert np.all(np.isfinite(a[valid])) and (h[valid] > 0).all()
    assert all((reason is None) == ok for reason, ok in zip(entries[:, 2], valid, strict=True))
    reliable = cond*np.finfo(float).eps <= 1e-11
    if reliable:
        for actual, expected in ((a, poisson), (h, oracle), (b, effective)):
            use = np.isfinite(actual)
            atol = 64*np.finfo(float).eps*np.max(np.abs(expected))
            np.testing.assert_allclose(actual[use], expected[use], rtol=1e-10, atol=atol)
    delta = np.array(r["point"]) - DENSITY
    residual = np.r_[delta, delta.mean(), delta-delta.mean()]
    stats = []
    for key, index in (("pixel", slice(64)), ("mean", slice(64, 65)), ("contrast", slice(65, None))):
        for method, se in (("poisson", a), ("robust", h)):
            use = np.isfinite(se[index])
            err = residual[index][use]
            z = err / se[index][use]
            hit = int(np.count_nonzero(abs(z) <= 2))
            ref = oracle if method == "robust" else poisson
            paired = int(np.count_nonzero(abs(err) <= 2*ref[index][use]))
            stats.append((key, method, [len(z), hit, paired, float(np.sum(z*z)), float(z.sum()),
                                        float(np.nansum(b[index][use])), int(np.isfinite(b[index][use]).sum())]))
    if not np.all(oracle[valid] > 0):
        raise AssertionError("An available error has zero reference variance.")
    relative = abs(h[valid]-oracle[valid]) / oracle[valid]
    return stats, reliable, float(cond), float(relative.max(initial=0.))


def summary(data, trials, width, smoke):
    x = np.zeros((trials, 7))
    for i, values in data:
        x[i] = values
    count, hits, reference_hits, squares, total, bins, have_bins = x.sum(0)
    diff = (x[:, 1]-x[:, 2])/width
    delta = float(diff.mean())
    se = float(diff.std(ddof=1)/np.sqrt(trials)) if trials > 1 else None
    coverage = hits/(width*trials)
    sd = np.sqrt(max(0., squares-total**2/count)/(count-1)) if count > 1 else None
    return dict(attempted=width*trials, available=int(count), covered=int(hits),
                covered_reference=int(reference_hits), coverage=coverage,
                available_coverage=hits/count if count else None, paired_delta=delta, mc_se=se,
                agreement=None if smoke or not count else bool(abs(delta) <= .002+3*se),
                scientific_coverage=None if smoke else bool(abs(coverage-.9545) <= .02),
                standardized_sd=sd, effective_bins=bins/have_bins if have_bins else None,
                spatial_sd=None if smoke or sd is None else bool(.90 <= sd <= 1.10))


def cell(fit, law, level, trials, smoke):
    start = perf_counter()
    controls = moments(law, level, 32 if smoke else 96, 256 if smoke else 4096)
    control_seconds = perf_counter()-start
    counts, stats, maximum = {}, {}, {}
    for mode in "DE":
        counts[mode] = Counter()
        stats[mode] = {(key, method): [] for key in ("pixel", "mean", "contrast")
                       for method in ("poisson", "robust")}
        maximum[mode] = dict(condition=0., relative=0.)
    for trial in range(trials):
        sample, beam = pair(law, level, trial)
        for mode in "DE":
            result = fit(mode, sample, beam)
            count = counts[mode]
            count["attempted"] += 1
            count["iterations"] += result["iterations"]
            if "failure" in result:
                count["failure "+result["failure"]] += 1
                continue
            count["conditional"] += int(result["conditional"])
            if "unavailable" in result:
                count["unavailable "+result["unavailable"]] += 1
                continue
            count[result["termination"]] += 1
            count["maximum "+result["maximum"]] += 1
            count.update("target "+x[2] for x in result["errors"] if x[2])
            try:
                rows, stable, cond, relative = assess(result, sample, beam)
            except np.linalg.LinAlgError:
                count["singular reference"] += 1
                continue
            count["well_conditioned" if stable else "ill_conditioned"] += 1
            maximum[mode]["condition"] = max(maximum[mode]["condition"], cond)
            maximum[mode]["relative"] = max(maximum[mode]["relative"], relative)
            for key, method, values in rows:
                stats[mode][key, method].append((trial, values))

    summaries = {}
    for mode, series in stats.items():
        for (key, method), data in series.items():
            result = summary(data, trials, 1 if key == "mean" else 64, smoke)
            if key != "contrast":
                del result["spatial_sd"]
            summaries[f"{mode} {key} {method}"] = result
    return dict(law=LAWS[law], level=level, trials=trials, smoke=smoke,
                controls=controls, counts=counts, maximum=maximum,
                results=summaries, control_seconds=control_seconds, seconds=perf_counter()-start)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("executable")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--smoke", action="store_true")
    group.add_argument("--cell", type=int, choices=range(15))
    args = parser.parse_args()
    failed = False
    with solver(args.executable) as fit:
        for i in (range(15) if args.smoke else [args.cell]):
            law, dose = divmod(i, len(LEVELS))
            record = cell(fit, law, LEVELS[dose], 1 if args.smoke else 1500, args.smoke)
            print(json.dumps(record, allow_nan=False), flush=True)
            failed |= any(not x["passed"] for x in record["controls"].values())
            failed |= any(x["agreement"] is False or not x["available"]
                          for x in record["results"].values())
            failed |= any(v["singular reference"] for v in record["counts"].values())
            failed |= any(v["well_conditioned"] == 0 for v in record["counts"].values())
    if failed:
        raise SystemExit("Inspect the moment, conditioning and paired comparisons.")


if __name__ == "__main__":
    main()

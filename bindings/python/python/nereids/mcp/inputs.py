import numpy as np


def declared_mask(sample, beam, inline):
    masks = [sample.dead_pixels, beam.dead_pixels, inline]
    masks = [np.asarray(m, dtype=bool) for m in masks if m is not None]
    if any(m.shape != sample.counts.shape[1:] for m in masks):
        raise ValueError("Pixel masks must match the detector dimensions.")
    return np.logical_or.reduce(masks) if masks else None


def text_columns(table, meta, used):
    roles = ["energy", "transmission"]
    if table.shape[1] > 2 or "uncertainty_column" in meta:
        roles.append("uncertainty")
    columns = {}
    for default, role in enumerate(roles):
        key = f"{role}_column"
        index = meta.get(key, default)
        if isinstance(index, str) and index.isascii() and index.isdecimal():
            index = int(index)
        if type(index) is not int or not 0 <= index < table.shape[1]:
            raise ValueError(f"{key} must be an integer from 0 through {table.shape[1] - 1}.")
        if index in columns.values():
            raise ValueError("Choose different columns for energy, transmission and uncertainty.")
        columns[role] = index
    used.update({f"{role}_column": i for role, i in columns.items()})
    return {("energies_ev" if key == "energy" else key): table[:, i] for key, i in columns.items()}


def count_roles(meta, arrays, options):
    ratios = []
    for source, key in [(meta, "pc_ratio"), (arrays, "pc_ratio"), (options, "c")]:
        if source.get(key) is None:
            continue
        value = np.asarray(source[key])
        if value.ndim or value.dtype.kind not in "iuf" or not np.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be a positive, finite exposure ratio.")
        ratios.append(float(value))
    if len(set(ratios)) > 1:
        raise ValueError("Supply the same exposure ratio in data.pc_ratio, the archive and fit.c.")
    if ratios:
        options["c"] = ratios[0]


def measured_arms(observed, report):
    counts = observed.counts
    if counts is None or np.any(~np.isfinite(counts) | (counts < 0) | (counts >= 2.0**64)):
        raise ValueError("Supply both measured count arrays in the uint64 range.")
    exact = np.asarray([report.counts.sample, report.counts.open], dtype=np.uint64)
    if not np.array_equal(counts.astype(np.uint64), exact) or not np.array_equal(exact, counts):
        raise ValueError("The selected counts cannot be saved exactly. Reduce the region size.")
    return dict(sample_counts=exact[0], open_beam_counts=exact[1],
                fit_excluded=~np.isfinite(report.residuals.values))

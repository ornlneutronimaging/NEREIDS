import numpy as np

from ..analysis import _boolean_mask


def masks_from_inputs(meta, arrays, options, used):
    key = meta.get("mask_key", "dead_pixels" if "dead_pixels" in arrays else "pixel_mask")
    masks = [_boolean_mask(section[name], f"{owner}.{name}") for owner, section, name in (
        ("data", meta, "dead_pixels"), ("data", meta, "pixel_mask"), ("fit", options, "dead_pixels")
    ) if name in section]
    if len(masks) + ("mask_key" in meta) > 1:
        raise ValueError("Choose one of data.mask_key, data.dead_pixels, data.pixel_mask or fit.dead_pixels.")
    if not masks and key in arrays:
        used["mask_key"] = key
        masks.append(_boolean_mask(arrays[key], key))
    options["dead_pixels"] = masks[0] if masks else None
    for name in ("excluded", "region_mask", "detected_pixels"):
        if name in options:
            options[name] = _boolean_mask(options[name], f"fit.{name}")
    if "detected_pixels" not in options:
        detected = meta.get("detected_dead_pixels", arrays.get("detected_dead_pixels"))
        options["detected_pixels"] = _boolean_mask(detected, "data.detected_dead_pixels")


def declared_mask(sample, beam, inline):
    masks = [sample.dead_pixels, beam.dead_pixels, inline]
    masks = [_boolean_mask(m, "data.dead_pixels") for m in masks if m is not None]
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
    if "proton_charges" in options:
        pair = options["proton_charges"]
        if (not isinstance(pair, (list, tuple)) or len(pair) != 2
                or any(type(v) not in (float, int) or not 0 < v <= np.finfo(float).max for v in pair)):
            raise ValueError("Supply two positive finite numbers in fit.proton_charges, sample then open beam.")
        options["proton_charges"] = tuple(pair)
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

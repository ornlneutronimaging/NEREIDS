"""Read analysis inputs from a workflow manifest."""

import math

import numpy as np

from .. import analysis as a
from ..analysis import Calibration, Param, Selection, defaults, _input
from ..nereids import _resolution

_policy = a._policy


def _parameter(value, *, preserve_triple=False):
    if isinstance(value, Param):
        return value
    if np.isscalar(value):
        return Param.fixed(value)
    start, lo, hi = value
    if lo == hi == start and not preserve_triple:
        return Param.fixed(start)
    return Param.free(start, None if lo == -np.inf else lo, None if hi == np.inf else hi)


def _edit(param, start, vary, bounds):
    if start is None:
        start = param.start
    if not vary:
        return Param.fixed(start)
    return _parameter((start, *(bounds if bounds is not None else (param.lower, param.upper))))


def _instrument(settings, time, path, resolution, family, shape, grid, reference, widths, calibrating):
    specified = any(w is not None for w in widths)
    if specified and (shape is not None or resolution is not None or family not in (None, "gaussian")):
        raise _input("Specify Gaussian widths or a resolution shape.")
    if time is not None and not np.isscalar(time):
        settings.time_zero_us = _parameter(time)
    if path is not None and not np.isscalar(path):
        settings.flight_path_m = _parameter(path)

    def parameters(values):
        return [_parameter(v, preserve_triple=calibrating) for v in values]

    if resolution is not None:
        saved = _resolution(resolution)
        if family == "tabulated" or (family is None and "Tabulated" in saved and shape is not None):
            if "Tabulated" not in saved:
                raise _input("Supply a tabulated resolution.")
            table = saved["Tabulated"]
            if shape is None:
                shape = _policy["table"]
            if len(shape) != 2:
                raise _input("Supply a scale and exponent for the tabulated shape.")
            width = parameters(shape)
            settings.instrument = {"Tabulated": dict(table, reference_ev=reference, width=width)}
        elif family in (None, "fixed") and (shape is None or len(shape) == 0):
            settings.instrument = {"Measured": saved}
        else:
            raise _input("Specify a resolution object or a parametric resolution family.")
    elif family == "none":
        if shape is not None or grid is not None:
            raise _input("Omit pulse parameters when choosing no broadening.")
        settings.instrument = "None"
    elif family == "moderator":
        if shape is None or len(shape) != 6 or any(v is None for v in shape):
            raise _input(_policy["moderator_input"])
        if grid is None:
            grid = defaults.moderator_grid
        if len(grid) != 4:
            raise _input("Supply minimum and maximum energy (eV), energy count and delay sample count.")
        settings.instrument = {"Moderator": dict(energy_bounds=grid[:2], grid_shape=grid[2:],
                                                 shape=parameters(shape))}
    elif family == "tabulated":
        raise _input("Supply a table for the tabulated family.")
    elif family not in (None, "gaussian"):
        raise _input("Supply a resolution object or a complete pulse family.")
    elif specified or shape is not None or family is not None:
        if shape is None:
            if not specified:
                raise _input(_policy["gaussian_input"])
            shape = [d if w is None else w for d, w in zip(_policy["gaussian"], widths)]
        if len(shape) != 3 or any(v is None for v in shape):
            raise _input(_policy["gaussian_input"])
        settings.instrument = {"Gaussian": parameters(shape)}


def detector_selection(shape, roi, max_pixels):
    if len(shape) == 1:
        if roi:
            raise ValueError("A region requires a detector cube.")
        return Selection.pixel(0, 0), None
    if len(shape) != 3:
        raise ValueError("Supply a spectrum or a detector cube.")
    bins, rows, columns = shape
    roi = roi or {}
    x, y = int(roi.get("x0", roi.get("x", 0))), int(roi.get("y0", roi.get("y", 0)))
    w, h = int(roi.get("width", columns - x)), int(roi.get("height", rows - y))
    if min(x, y) < 0 or min(w, h) <= 0 or y + h > rows or x + w > columns:
        raise ValueError("Select a region within the detector.")
    crop = None
    if max_pixels is not None and w * h > max_pixels:
        if max_pixels < 1:
            raise ValueError("max_pixels must be positive")
        original = [bins, h, w]
        h = min(h, math.isqrt(max_pixels))
        w = min(w, max_pixels // h)
        crop = dict(original_shape=original, cropped_shape=[bins, h, w], reason=f"max_pixels={max_pixels}")
    return Selection.region([(y, y + h, x, x + w)]), crop


def inputs(mode, path, values, other, axis, config, selection=None):
    options = dict(config)
    take = options.pop
    counts = path == "counts"
    isotopes, groups = take("isotopes", None), take("groups", None)
    c, proton_charges = take("c", None), take("proton_charges", None)
    initial_densities = take("initial_densities", None)
    density_bounds, density_free = take("density_bounds", None), take("density_free", None)
    fix_densities, fit_temperature = take("fix_densities", False), take("fit_temperature", False)
    temperature_k, normalization = take("temperature_k", None), take("normalization", None)
    t0_us, flight_path_m = take("t0_us", None), take("flight_path_m", None)
    resolution, family = take("resolution", None), take("family", None)
    nominal_time, nominal_path = take("nominal_time", None), take("nominal_path", None)
    calibration = take("calibration", None)
    shape, grid = take("shape", None), take("grid", None)
    bin_edges_us = take("bin_edges_us", None)
    if selection is None:
        selection = take("selection", None)
    calibrating = mode == "calibrate"
    if counts and other is None:
        raise _input("Supply paired sample and open-beam counts.")
    if counts and (axis is None or len(axis) != len(values) + 1):
        raise _input("Measured detector time-bin edges in microseconds are required.")
    if not counts and (c is not None or proton_charges is not None):
        raise _input("Supply exposure information with paired counts.")
    if take("fit_energy_scale", False):
        raise _input("Use calibrate_counts to fit the energy scale on a reference sample.")
    if (isotopes is None) == (groups is None):
        raise _input("Provide isotopes or groups.")
    if fix_densities and density_free is not None:
        raise _input("Specify fix_densities or density_free.")
    if calibrating and fit_temperature:
        raise _input("Reference calibration requires a known free-gas effective temperature.")
    widths = [take(k, None) for k in ("delta_t_us", "delta_l_m", "delta_e_us")]
    if calibration is not None:
        if calibrating or any(v is not None for v in (t0_us, flight_path_m, resolution, family, shape, grid, *widths)):
            raise _input("specify a calibration or instrument parameters")
        if isinstance(calibration, dict):
            calibration = Calibration.from_dict(calibration)
        if nominal_time is None:
            nominal_time = calibration.t0_us
        if nominal_path is None:
            nominal_path = calibration.flight_path_m
    if flight_path_m is None and resolution is not None:
        flight_path_m = resolution.flight_path_m
    if nominal_time is None and t0_us is not None:
        nominal_time = _parameter(t0_us).start
    if nominal_path is None and flight_path_m is not None:
        nominal_path = _parameter(flight_path_m).start
    if mode == "map" and np.ndim(values) != 3:
        raise _input("A map requires a three-dimensional detector cube.")
    if selection is None and mode != "map" and np.ndim(values) != 1:
        raise _input("Supply a one-dimensional spectrum or select a detector region.")
    data = a.Dataset(values, times_us=None if counts else axis, energies_ev=take("energies_ev", None),
                     bin_edges_us=axis if counts else bin_edges_us, t0_us=nominal_time,
                     flight_path_m=nominal_path, sigma=None if counts else other, unweighted=take("unweighted", False),
                     open_beam=other if counts else None, pixel_mask=take("dead_pixels", None), detected_pixels=take("detected_pixels", None), proton_charges=proton_charges,
                     exposure_ratio=c, incident_flux=take("incident_flux", None), detect_pixels=take("detect_pixels", _policy["detect_pixels"]), endf_library=take("endf_library", None))
    items = list(groups if isotopes is None else isotopes)
    settings = defaults.fit(data, items, path)
    spec = settings.spectrum
    n = len(spec.groups)
    for field in (density_bounds, density_free, initial_densities):
        if field is not None and len(field) != n:
            raise _input("Supply one density, bound pair and fit flag per component.")
    if calibrating:
        densities = [item[1] if isinstance(item, tuple) else None for item in items]
        if initial_densities is not None:
            densities = list(initial_densities)
        settings.reference = a._Record(temperature_k=temperature_k, densities=densities)
    for i, group in enumerate(spec.groups):
        vary = density_free[i] if density_free is not None else group.density.vary and not fix_densities
        group.density = _edit(group.density, None if initial_densities is None else initial_densities[i],
                              vary and not calibrating, None if density_bounds is None else density_bounds[i])
    temperature_bounds = take("temperature_bounds", None)
    if temperature_k is not None:
        base = a._wrap(_policy["free_temperature"]) if fit_temperature else spec.temperature
        spec.temperature = _edit(base, temperature_k, fit_temperature, temperature_bounds)
    baseline = take("baseline", False)
    if normalization is not None:
        spec.normalization = [_parameter(v) for v in normalization]
    for i in range(3):
        vary = take(f"fit_b{i}", True)
        start, bounds = take(f"b{i}_init", None), take(f"b{i}_bounds", None)
        if normalization is None:
            base = a._wrap(_policy["baseline"][i]) if baseline else spec.normalization[i]
            spec.normalization[i] = _edit(base, start, vary and base.vary, bounds)
    spec.reference_ev = take("reference_energy_ev", None)
    spec.energy_range_ev = take("fit_energy_range", None)
    excluded = take("excluded", None)
    if excluded is not None:
        if mode == "map" and np.ndim(excluded) == 3:
            settings._pixel_exclusions = np.asarray(excluded, dtype=bool)
        else:
            spec.excluded = np.asarray(excluded, dtype=bool)
    background = take("background", None)
    if background is not None:
        settings.background = [_parameter(v) for v in background]
    for i, arm in enumerate(("open_beam", "sample")):
        settings.background_shapes[i] = take(f"{arm}_background_shape", None)
        scale = take(f"{arm}_background_scale", None)
        if scale is not None:
            settings.background_scales[i] = _parameter(scale)
    for field in ("pre_origin_limit", "uniform_flux", "max_iter", "threads", "nodes_per_bin"):
        value = take(field, None)
        if value is not None:
            setattr(settings, "max_iterations" if field == "max_iter" else field, value)
    _instrument(settings, t0_us, flight_path_m, resolution, family, shape, grid,
                take("width_reference_ev", defaults.reference_ev), widths, calibrating)
    region_mask, region_parameters = take("region_mask", None), take("region_parameters", None)
    if options:
        raise TypeError(f"Unknown fit settings {sorted(options)}")
    if region_mask is not None:
        if region_parameters is None:
            region_parameters = _policy["regional"]
        names = ("normalization", "background", "temperature")
        if set(region_parameters) - set(names):
            raise _input("Unknown regional nuisance parameter.")
        settings.region_nuisance = dict(included=a._mask(region_mask), **{k: k in region_parameters for k in names})
    if selection is None:
        selection = Selection.region([]) if mode == "map" else Selection.pixel(0, 0)
    return data, selection, items, settings, calibration


def _role(name, groups):
    for i, group in enumerate(groups):
        if name == "density of " + group.name:
            return f"Density({i})"
    for prefix, role in (("normalization coefficient", "Normalization"), ("background coefficient", "Background"),
                         ("resolution parameter", "Resolution")):
        if name.startswith(prefix):
            return f"{role}({int(name.split()[-1]) - 1})"
    return {"time origin": "TimeZero", "flight path": "FlightPath"}.get(name, name.title().replace(" ", ""))

"""Read analysis inputs from a workflow manifest."""

import math

import numpy as np

from .. import analysis as a
from ..analysis import Calibration, Param, Selection, defaults, _input
from ..nereids import _resolution
from .manifest import _aliases, _one

_policy = a._policy


def check_options(options, *, data=False):
    switches = {"detect_pixels", "unweighted"}
    if not data:
        switches.update({"fit_temperature", "fix_densities", "baseline", "fit_b0", "fit_b1", "fit_b2",
                         "fit_energy_scale", "uniform_flux", "keep_map_spectra", "dry_run"})
    for key, value in options.items():
        if value is None and key in {"detect_pixels", "unweighted"}:
            continue  # Optional dataset flags use the archive value when absent.
        if key in switches and not isinstance(value, bool):
            raise ValueError(f"{key} must be true or false.")
        if data or value is None:
            continue
        if options.get("normalization") is not None and (
            key in ("baseline", "fit_b0", "fit_b1", "fit_b2") or key.startswith(("b0_", "b1_", "b2_"))
        ):
            raise ValueError(f"Supply normalization or {key}, not both.")
        if key == "density_free":
            if not isinstance(value, list) or not all(isinstance(v, bool) for v in value):
                raise ValueError("Supply true or false for each density_free entry.")
        if key in {"excluded", "region_mask"} and np.asarray(value).dtype.kind not in "biu":
            raise ValueError(f"Supply true or false for each {key} entry.")


def ratio(value):
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        raise ValueError("Supply a number for data.pc_ratio or fit.c.") from None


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
    x, y = (int(_aliases(roi, k + "0", k, default=0)) for k in ("x", "y"))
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
    if selection is not None:
        return _prepare(mode, path, values, other, axis, selection=selection, **config)
    return _prepare(mode, path, values, other, axis, **config)


def _prepare(mode, path, values, other, axis, isotopes=None, *, groups=None, initial_densities=None,
             density_bounds=None, density_free=None, fix_densities=False, temperature_k=None,
             fit_temperature=False, temperature_bounds=None, normalization=None, reference_energy_ev=None,
             background=None, t0_us=None, flight_path_m=None, resolution=None, family=None, shape=None,
             grid=None, pre_origin_limit=None, width_reference_ev=defaults.reference_ev, delta_t_us=None, delta_l_m=None,
             delta_e_us=None, calibration=None, excluded=None, fit_energy_range=None, dead_pixels=None, detected_pixels=None,
             bin_edges_us=None, incident_flux=None, region_mask=None, region_parameters=None,
             baseline=False, fit_b0=True, fit_b1=True, fit_b2=True, b0_init=None, b1_init=None, b2_init=None,
             b0_bounds=None, b1_bounds=None, b2_bounds=None, fit_energy_scale=False, c=None,
             uniform_flux=None, max_iter=None, threads=None, nodes_per_bin=None,
             open_beam_background_shape=None, open_beam_background_scale=None, sample_background_shape=None,
             sample_background_scale=None, unweighted=False, energies_ev=None, proton_charges=None,
             detect_pixels=_policy["detect_pixels"], selection=None, nominal_time=None, nominal_path=None, endf_library=None):
    counts = path == "counts"
    calibrating = mode == "calibrate"
    if counts and other is None:
        raise _input("Supply paired sample and open-beam counts.")
    if counts and (axis is None or len(axis) != len(values) + 1):
        raise _input("Measured detector time-bin edges in microseconds are required.")
    if not counts and (c is not None or proton_charges is not None):
        raise _input("Supply exposure information with paired counts.")
    if fit_energy_scale:
        raise _input("Use calibrate_counts to fit the energy scale on a reference sample.")
    if (isotopes is None) == (groups is None):
        raise _input("Provide isotopes or groups.")
    if fix_densities and density_free is not None:
        raise _input("Specify fix_densities or density_free.")
    if density_bounds is not None:
        for i, pair in enumerate(density_bounds):
            if isinstance(pair, dict):
                raise ValueError(f"Supply density_bounds[{i}] as [lower, upper], got {pair}.")
    if calibrating and fit_temperature:
        raise _input("Reference calibration requires a known free-gas effective temperature.")
    widths = delta_t_us, delta_l_m, delta_e_us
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
    if t0_us is not None:
        nominal_time = _one({"nominal_time": nominal_time, "t0_us": _parameter(t0_us).start}, exact=True)
    if nominal_path is None and flight_path_m is not None:
        nominal_path = _parameter(flight_path_m).start
    if mode == "map" and np.ndim(values) != 3:
        raise _input("A map requires a three-dimensional detector cube.")
    if selection is None and mode != "map" and np.ndim(values) != 1:
        raise _input("Supply a one-dimensional spectrum or select a detector region.")
    data = a.Dataset(values, times_us=None if counts else axis, energies_ev=energies_ev,
                     bin_edges_us=axis if counts else bin_edges_us, t0_us=nominal_time,
                     flight_path_m=nominal_path, sigma=None if counts else other, unweighted=unweighted,
                     open_beam=other if counts else None, pixel_mask=dead_pixels, detected_pixels=detected_pixels, proton_charges=proton_charges,
                     exposure_ratio=ratio(c), incident_flux=incident_flux, detect_pixels=detect_pixels, endf_library=endf_library)
    items = list(groups if isotopes is None else isotopes)
    settings = defaults.fit(data, items, path)
    spec = settings.spectrum
    n = len(spec.groups)
    for options in (density_bounds, density_free, initial_densities):
        if options is not None and len(options) != n:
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
    if temperature_k is not None:
        base = a._wrap(_policy["free_temperature"]) if fit_temperature else spec.temperature
        spec.temperature = _edit(base, temperature_k, fit_temperature, temperature_bounds)
    if normalization is not None:
        spec.normalization = [_parameter(v) for v in normalization]
    else:
        for i, (vary, start, bounds) in enumerate(zip((fit_b0, fit_b1, fit_b2), (b0_init, b1_init, b2_init),
                                                     (b0_bounds, b1_bounds, b2_bounds))):
            base = a._wrap(_policy["baseline"][i]) if baseline else spec.normalization[i]
            spec.normalization[i] = _edit(base, start, vary and base.vary, bounds)
    spec.reference_ev = reference_energy_ev
    spec.energy_range_ev = fit_energy_range
    if excluded is not None:
        spec.excluded = np.asarray(excluded, dtype=bool)
    if background is not None:
        settings.background = [_parameter(v) for v in background]
    settings.background_shapes = [open_beam_background_shape, sample_background_shape]
    for i, scale in enumerate((open_beam_background_scale, sample_background_scale)):
        if scale is not None:
            settings.background_scales[i] = _parameter(scale)
    for field, value in dict(pre_origin_limit=pre_origin_limit, uniform_flux=uniform_flux, max_iterations=max_iter, threads=threads,
                             nodes_per_bin=nodes_per_bin).items():
        if value is not None:
            setattr(settings, field, value)
    _instrument(settings, t0_us, flight_path_m, resolution, family, shape, grid,
                width_reference_ev, widths, calibrating)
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

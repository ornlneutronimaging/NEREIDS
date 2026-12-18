"""Translate the public fitting keywords to analysis records."""

import inspect
import math

import numpy as np

from . import analysis as a
from .analysis import AnalysisError, Calibration, Param, Selection, defaults, _input
from .nereids import _resolution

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
    if bounds is None and param.vary:
        return Param.free(start, param.lower, param.upper, bound_source=param.bound_source)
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
        settings.automatic_moderator_grid = grid is None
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


def detector_selection(shape, roi, max_pixels, *, crop_to_max_pixels=False):
    if max_pixels is not None and max_pixels < 1:
        raise ValueError("max_pixels must be positive")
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
        if not crop_to_max_pixels:
            raise ValueError(f"The selected region has {w * h} pixels. Increase max_pixels={max_pixels} "
                             "or request crop_to_max_pixels=True to crop at the region origin.")
        original = [bins, h, w]
        h = min(h, math.isqrt(max_pixels))
        w = min(w, max_pixels // h)
        crop = dict(original_shape=original, cropped_shape=[bins, h, w], reason=f"max_pixels={max_pixels}")
    return Selection.region([(y, y + h, x, x + w)]), crop


def prepare(mode, path, values, other, axis, isotopes=None, *, groups=None, initial_densities=None,
            density_bounds=None, density_free=None, fix_densities=False, temperature_k=None,
            reference_sensitivities=False, reference_density_uncertainties=None, reference_temperature_uncertainty_k=None,
            fit_temperature=False, temperature_bounds=None, normalization=None, reference_energy_ev=None,
            background=None, t0_us=None, flight_path_m=None, resolution=None, family=None, shape=None,
            grid=None, pre_origin_limit=None, width_reference_ev=defaults.reference_ev, delta_t_us=None, delta_l_m=None,
            delta_e_us=None, calibration=None, excluded=None, fit_energy_range=None, dead_pixels=None, detected_pixels=None,
            bin_edges_us=None, incident_flux=None, region_mask=None, region_parameters=None,
            baseline=False, fit_b0=True, fit_b1=True, fit_b2=True, b0_init=None, b1_init=None, b2_init=None,
            b0_bounds=None, b1_bounds=None, b2_bounds=None, fit_energy_scale=False, c=None,
            uniform_flux=None, extend_flux_nearest=None, extend_response_nearest=None, max_iter=None, threads=None, nodes_per_bin=None,
            open_beam_background_shape=None, open_beam_background_scale=None, sample_background_shape=None,
            sample_background_scale=None, unweighted=False, energies_ev=None, proton_charges=None,
            detect_pixels=None, selection=None, nominal_time=None, nominal_path=None, endf_library=None):
    excluded = a._boolean_mask(excluded, "excluded")
    dead_pixels = a._boolean_mask(dead_pixels, "dead_pixels")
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
    if nominal_time is None and t0_us is not None:
        nominal_time = _parameter(t0_us).start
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
                     exposure_ratio=c, incident_flux=incident_flux, detect_pixels=detect_pixels, endf_library=endf_library)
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
        settings.reference = a._Record(temperature_k=temperature_k, densities=densities, sensitivities=reference_sensitivities,
            density_uncertainties=[] if reference_density_uncertainties is None else list(reference_density_uncertainties),
            temperature_uncertainty_k=reference_temperature_uncertainty_k)
    elif reference_sensitivities or reference_density_uncertainties is not None or reference_temperature_uncertainty_k is not None:
        raise _input("Supply reference uncertainties when calibrating the reference.")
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
        if mode == "map" and np.ndim(excluded) == 3:
            settings._pixel_exclusions = excluded
        else:
            spec.excluded = excluded
    if background is not None:
        settings.background = [_parameter(v) for v in background]
    settings.background_shapes = [open_beam_background_shape, sample_background_shape]
    for i, scale in enumerate((open_beam_background_scale, sample_background_scale)):
        if scale is not None:
            settings.background_scales[i] = _parameter(scale)
    for field, value in dict(pre_origin_limit=pre_origin_limit, uniform_flux=uniform_flux,
                             extend_flux_nearest=extend_flux_nearest, max_iterations=max_iter, threads=threads,
                             nodes_per_bin=nodes_per_bin).items():
        if value is not None:
            setattr(settings, field, value)
    settings.extend_response_nearest = (getattr(resolution, "extend_response_nearest", False)
                                        if extend_response_nearest is None else extend_response_nearest)
    _instrument(settings, t0_us, flight_path_m, resolution, family, shape, grid,
                width_reference_ev, widths, calibrating)
    if region_mask is not None:
        if region_parameters is None:
            region_parameters = _policy["regional"]
        names = ("normalization", "background", "temperature")
        if set(region_parameters) - set(names):
            raise _input("Unknown regional nuisance parameter.")
        settings.region_nuisance = dict(included=a._mask(region_mask, "region_mask"), **{k: k in region_parameters for k in names})
    if selection is None:
        selection = Selection.region([]) if mode == "map" else Selection.pixel(0, 0)
    return data, selection, items, settings, calibration


def run(mode, path, values, other, axis, isotopes, *, progress=None, keep_map_spectra=False, prediction=None, **kwargs):
    if path == "counts" and "energies" in kwargs:
        raise _input("Measured detector time-bin edges in microseconds are required.")
    data, selection, items, settings, calibration = prepare(mode, path, values, other, axis, isotopes, **kwargs)
    callback = progress
    if mode == "map" and progress is not None:
        try:
            inspect.signature(progress).bind(0, 0, None)
        except (TypeError, ValueError):
            callback = lambda done, total, statistic: progress(done, total)
    if mode == "predict":
        values, provenance = a._run(mode, data, selection, items, settings, calibration, callback, prediction)
        values = np.asarray(values)
        result = (values.reshape(2, -1) if path == "counts" else values).view(a._Prediction)
        result.provenance = provenance
        return result
    if mode == "calibrate":
        report = a.calibrate(data, selection, items, settings, callback, calibration=calibration)
        key = "chi_square" if report.statistic_kind == "ChiSquare" else "deviance"
        return report.calibration, {"result_notes": report.result_notes.as_dict(),
            "provenance": report.provenance.as_dict(), key: report.statistic,
            "degrees_of_freedom": report.degrees_of_freedom,
            "default_bound_parameters": report.default_bound_parameters,
            "bound_parameters": report.bound_parameters, "errors_conditional": report.errors_conditional,
            **({"stop_message": report.stop_message} if getattr(report, "stop_message", None) else {}),
            "termination": report.termination, "iterations": report.iterations, "threads_used": report.threads_used,
            "flux_weighting": report.flux_weighting, "uniform_fallback_bins": report.grid.uniform_fallback_bins,
            "max_pre_origin_fraction": report.grid.max_pre_origin_fraction,
            "refinement_level": report.grid.level, "max_grid_shift": report.grid.max_shift,
            "reference_energy_ev": report.reference_energy_ev,
            "weight_warning": report.weight_warning,
            "errors_scaled_by_residual_variance": report.errors_scaled_by_residual_variance,
            "exposure_source": report.exposure_source, "detected_count": report.detected_count}
    if mode == "map":
        report = a.map(data, selection, items, settings, calibration, callback)
        return legacy_map(report, keep_map_spectra, data)
    return legacy_fit(a.fit(data, selection, items, settings, calibration, callback))


def _role(name, groups):
    for i, group in enumerate(groups):
        if name == "density of " + group.name:
            return f"Density({i})"
    for prefix, role in (("normalization coefficient", "Normalization"), ("background coefficient", "Background"),
                         ("resolution parameter", "Resolution")):
        if name.startswith(prefix):
            return f"{role}({int(name.split()[-1]) - 1})"
    return {"time origin": "TimeZero", "flight path": "FlightPath"}.get(name, name.title().replace(" ", ""))


def legacy_fit(report, keep=True):
    from .counts import CountsFit
    from .transmission import TransmissionFit

    counts = report.counts
    result = CountsFit() if counts else TransmissionFit()
    result._report = report
    result.result_notes = report.result_notes.as_dict()
    result.provenance = report.provenance
    result.extensions = [x.as_dict() for x in report.provenance.extensions]
    groups = report.provenance.settings.spectrum.groups
    estimates = report.estimates
    result.roles = report.parameter_names or [e.name for e in estimates]
    named = {_role(e.name, groups): e for e in estimates}
    result.densities = [e.value for e in estimates[:len(groups)]]
    result.uncertainties = [e.standard_error for e in estimates[:len(groups)]]
    result.temperature_k = named["Temperature"].value
    result.temperature_uncertainty = named["Temperature"].standard_error
    result.normalization = [named[f"Normalization({i})"].value for i in range(3)]
    result.background = [named[f"Background({i})"].value for i in range(5)]
    result.covariance = None if report.covariance is None else report.covariance.tolist()
    result.exposure_source = report.exposure_source
    result.detected_count = report.detected_count
    result.refinement_level = report.grid.level
    result.max_grid_shift = report.grid.max_shift
    result.max_pre_origin_fraction = report.grid.max_pre_origin_fraction
    result.statistic = report.statistic
    result.degrees_of_freedom = report.degrees_of_freedom
    result.iterations = report.iterations
    result.reference_energy_ev = report.reference_energy_ev
    if counts:
        result.fitted_calibration = report.fitted_calibration
        result.half_deviance = counts.half_deviance
        result.flux_weighting = report.provenance.flux_weighting
        result.uniform_fallback_bins = report.grid.uniform_fallback_bins
        result.residuals = report.residuals.values.tolist() if keep else []
        result.expected_open = counts.expected_open.tolist() if keep else []
        result.expected_sample = counts.expected_sample.tolist() if keep else []
        result.fitted_background = [named[k].value if k in named else None for k in ("OpenBackground", "SampleBackground")]

    else:
        result.region_warning = report.region_warning
        result.weight_warning = report.weight_warning
        result.low_count_warning = report.low_count_warning
        result.errors_scaled_by_residual_variance = report.errors_scaled_by_residual_variance

        result.values = [e.value for e in estimates]
        result.chi_square = report.statistic
        result.predicted = report.predicted.tolist()
        result.bin_averaged = report.grid.bin_averaged
        result.t0_us = named["TimeZero"].value
        result.flight_path_m = named["FlightPath"].value
        result.undetermined = [name for e, name in zip(estimates, result.roles) if e.name in report.undetermined]
        result.dropped_infinite_sigma = report.dropped_bins
    result.stop_message = getattr(report, "stop_message", None)
    result.termination = _policy["termination"][report.termination]
    result.active_bounds = [e.bound.lower() for e in estimates]
    result.default_bound_parameters = report.default_bound_parameters
    result.bound_parameters = report.bound_parameters
    result.errors_conditional = report.errors_conditional
    result.pixel_checks = report.pixel_checks.as_dict() if report.pixel_checks else None
    result.error_notes = report.error_notes
    return result


def legacy_map(report, keep, data):
    from .counts import CountsMap
    from .transmission import TransmissionMap

    cls = CountsMap if hasattr(report, "half_deviance") else TransmissionMap
    result = cls._from_report(report, keep)
    if cls is CountsMap and keep:
        result._dataset = data
    return result


class _Map:
    def __repr__(self):
        if "_report" not in vars(self):
            return f"{type(self).__name__}(shape={self.fits.shape}, complete={self.complete})"
        return (f"{type(self).__name__}(shape={self._report.status.shape}, "
                f"status_counts={self._report.status_counts.as_dict()})")

    def _masked(self, plane):
        return np.where(self._report.fitted, plane, np.nan)

    @classmethod
    def _from_report(cls, report, keep):
        obj = cls.__new__(cls)
        obj._report, obj._keep = report, keep
        obj.provenance = report.provenance
        obj.result_notes = report.result_notes.as_dict()
        obj.error_summary = report.error_summary.as_dict()
        obj.extensions = [x.as_dict() for x in report.provenance.extensions]
        obj.complete = report.complete
        obj.default_bound_parameters = report.default_bound_parameters
        obj.threads_used = report.threads_used
        obj.exposure_source = report.exposure_source
        obj.detected_count = report.detected_count
        obj._groups = report.provenance.settings.spectrum.groups
        obj._planes = {_role(k, obj._groups): v for k, v in report.estimates.items()}
        return obj

    def _plane(self, key, field="value"):
        if key not in self._planes:
            return np.full(self._report.status.shape, np.nan)
        return getattr(self._planes[key], field)

    def _stack(self, role, size, field="value"):
        if not size:
            return np.empty((0, *self.converged_map.shape))
        return np.stack([self._plane(f"{role}({i})", field) for i in range(size)])

    def __getattr__(self, name):
        if name not in ("fits", "errors", "error_details") or "_report" not in vars(self):
            raise AttributeError(name)
        status = self._report.status
        values = np.full(status.shape, None, dtype=object)
        if name == "fits":
            for p in zip(*np.nonzero(self._report.fitted)):
                values[p] = legacy_fit(self._report.pixel(*p, dataset=vars(self).get("_dataset")), self._keep)
        else:
            self.errors = values
            self.error_details = np.full(status.shape, None, dtype=object)
            for p in zip(*np.nonzero(self._report.failed)):
                try:
                    self._report.pixel(*p)
                except AnalysisError as exc:
                    values[p] = str(exc)
                    self.error_details[p] = exc.detail
            return vars(self)[name]
        setattr(self, name, values)
        return values

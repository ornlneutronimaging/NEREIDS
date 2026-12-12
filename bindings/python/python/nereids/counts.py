"""Fit raw counts on measured detector time bins."""

from dataclasses import dataclass

import numpy as np

from .nereids import CountsFitError, _counts


def _integers(values):
    values = np.asarray(values)
    if values.dtype.kind not in "iuf" or np.any(values < 0):
        raise CountsFitError("detector counts must be nonnegative integers")
    if values.dtype.kind == "f" and (
        not np.all(np.isfinite(values))
        or np.any(values != np.floor(values))
        or np.any(values >= float(2**64))
    ):
        raise CountsFitError("detector counts must be finite integers in the uint64 range")
    return values.astype(np.uint64, copy=False)


def _parameter(value, free, bounds):
    return (value, *bounds) if free else (value, value, value)


def _run(
    mode, sample, open_beam, edges, isotopes, *, groups=None, initial_densities=None,
    density_free=None, density_bounds=None, fix_densities=False,
    temperature_k=293.6, fit_temperature=False, temperature_bounds=(0.0, np.inf),
    c=1.0, excluded=None, background,
    fixed_log_beam=None, interior_knots=0, max_iter=200, nodes_per_bin=4, shared_beam_shape=False,
    pre_origin_limit=1e-6, reference_energy_ev=None,
    baseline=False, fit_b0=True, fit_b1=True, fit_b2=True,
    b0_init=1.0, b1_init=0.0, b2_init=0.0, b0_bounds=(0.9, 1.1),
    b1_bounds=(-0.05, 0.05), b2_bounds=(-0.05, 0.05), fit_energy_scale=False,
    fit_energy_range=None, t0_us=None, flight_path_m=None, resolution=None,
    delta_t_us=None, delta_l_m=None, delta_e_us=None, calibration=None, reference=None,
    normalization=None, progress=None, keep_map_spectra=False, family=None, shape=None, grid=None, prediction=None,
):
    if edges is None or len(edges) == sample.shape[-1]:
        raise CountsFitError("measured detector time-bin edges in microseconds are required")
    if sample.shape != open_beam.shape:
        raise CountsFitError("open and sample counts must have the same shape")
    if (isotopes is None) == (groups is None):
        raise CountsFitError("provide isotopes or groups")
    if isotopes is not None:
        defaults = [p[1] for p in isotopes]
        isotopes = [p[0] for p in isotopes]
    else:
        defaults = [0.001] * len(groups)
    size = len(defaults)
    if fix_densities and density_free is not None:
        raise CountsFitError("specify fix_densities or density_free")
    values = defaults if initial_densities is None else initial_densities
    flags = [not fix_densities] * size if density_free is None else density_free
    bounds = [(0.0, np.inf)] * size if density_bounds is None else density_bounds
    if len(values) != size or len(flags) != size or len(bounds) != size:
        raise CountsFitError("one density, bound pair and fit flag per component are required")
    densities = [_parameter(v, f, b) for v, f, b in zip(values, flags, bounds)]
    norm = [
        _parameter(b0_init, baseline and fit_b0, b0_bounds),
        _parameter(b1_init, baseline and fit_b1, b1_bounds),
        _parameter(b2_init, baseline and fit_b2, b2_bounds),
    ]
    if normalization is not None:
        from .transmission import _limits
        norm = list(map(_limits, normalization))
    from .transmission import _check_calibration
    _check_calibration("calibrate" if reference is not None else "fit", calibration, fit_temperature,
                       t0_us, flight_path_m, resolution, delta_t_us, delta_l_m, delta_e_us)
    moderator = None
    if family is not None or shape is not None or grid is not None:
        from .transmission import _limits, _resolution_shape
        if family != "moderator" or grid is None or calibration is not None:
            raise CountsFitError("a moderator fit requires family='moderator', a shape and a synthesis grid")
        _, shape = _resolution_shape(mode, family, resolution, shape, (delta_t_us, delta_l_m, delta_e_us))
        moderator = (grid, [_limits(p) for p in shape])
    if t0_us is None:
        t0_us = 0.
    if isinstance(calibration, dict):
        from .nereids import Calibration
        calibration = Calibration.from_dict(calibration)
    if fixed_log_beam is not None:
        if not isinstance(fixed_log_beam, dict) or not {"knots_us", "coefficients"} <= fixed_log_beam.keys():
            raise CountsFitError("Fixed beam shape requires knots_us and coefficients. Refit the open-beam shape.")
        fixed_log_beam = fixed_log_beam["knots_us"], fixed_log_beam["coefficients"]
    return _counts(
        mode, sample, open_beam, edges, c, excluded,
        background[0], background[1], isotopes, groups, densities,
        _parameter(temperature_k, fit_temperature, temperature_bounds),
        fixed_log_beam, interior_knots, nodes_per_bin, max_iter, norm, reference_energy_ev, shared_beam_shape, t0_us,
        flight_path_m, delta_t_us, delta_l_m, delta_e_us, resolution, fit_energy_range, calibration, reference, progress, keep_map_spectra, pre_origin_limit, moderator, prediction,
    )


def _background(open_shape, open_scale, sample_shape, sample_scale):
    from .transmission import _limits
    return (open_shape, sample_shape), (_limits(open_scale), _limits(sample_scale))


def _check_axes(edges, kwargs):
    if edges is None or "energies" in kwargs:
        raise CountsFitError("measured detector time-bin edges in microseconds are required")
    if kwargs.get("fit_energy_scale"):
        raise CountsFitError("use calibrate_counts to fit the energy scale on a reference sample")


def predict_counts(bin_edges_us, beam_coefficients, isotopes=None, *, refinement_level=0,
                   open_beam_background_shape=None, open_beam_background_scale=1.,
                   sample_background_shape=None, sample_background_scale=1., **kwargs):
    """Predict the open and sample count spectra at the supplied beam and geometry.

    Coefficients describe the log beam on the included bins. With a supplied beam shape,
    supply its single log gain instead. Grid levels range from zero through three.
    """
    bins = np.zeros((1, len(bin_edges_us) - 1), dtype=np.uint64)
    means = _run("predict", bins, bins, bin_edges_us, isotopes, prediction=(beam_coefficients, refinement_level),
                 background=_background(open_beam_background_shape, open_beam_background_scale,
                                        sample_background_shape, sample_background_scale), **kwargs)
    return np.asarray(means).reshape(2, -1)


def fit_counts(sample_counts, open_beam_counts, bin_edges_us=None, isotopes=None, *,
               open_beam_background_shape=None, open_beam_background_scale=1.,
               sample_background_shape=None, sample_background_scale=1., max_iter=200, progress=None, **kwargs):
    """Fit paired one-dimensional count spectra in increasing detector-time order."""
    _check_axes(bin_edges_us, kwargs)
    sample, open_beam = map(_integers, (sample_counts, open_beam_counts))
    if sample.ndim != 1 or open_beam.ndim != 1:
        raise CountsFitError("one-dimensional spectra are required")
    return _run("fit", sample[None, :], open_beam[None, :], bin_edges_us, isotopes,
                max_iter=max_iter, progress=progress, background=_background(open_beam_background_shape, open_beam_background_scale,
                                       sample_background_shape, sample_background_scale), **kwargs)[0][0]


@dataclass
class CountsMap:
    """Spatial estimates and the fit or failure for each included pixel."""

    density_maps: np.ndarray
    uncertainty_maps: np.ndarray
    half_deviance_map: np.ndarray
    degrees_of_freedom_map: np.ndarray
    temperature_map: np.ndarray
    temperature_uncertainty_map: np.ndarray
    refinement_level_map: np.ndarray
    max_grid_shift_map: np.ndarray
    converged_map: np.ndarray
    fits: np.ndarray
    errors: np.ndarray
    complete: bool = True

    @property
    def beam_shape_held_map(self):
        return np.array([f is not None and f.beam_shape_held for f in self.fits.flat],
                        dtype=bool).reshape(self.fits.shape)

    @property
    def statistic_map(self):
        return 2 * self.half_deviance_map

    @property
    def n_converged(self):
        return int(self.converged_map.sum())

    @property
    def n_failed(self):
        return sum(value is not None for value in self.errors.flat)

    @property
    def n_total(self):
        return self.n_converged + self.n_failed


def map_counts(sample_counts, open_beam_counts, bin_edges_us=None, isotopes=None, *, dead_pixels=None, progress=None, keep_map_spectra=False,
               open_beam_background_shape=None, open_beam_background_scale=1.,
               sample_background_shape=None, sample_background_scale=1., **kwargs):
    """Fit paired cubes with axes (time bin, row, column)."""
    _check_axes(bin_edges_us, kwargs)
    sample, open_beam = map(_integers, (sample_counts, open_beam_counts))
    if sample.ndim != 3 or open_beam.shape != sample.shape:
        raise CountsFitError("paired three-dimensional cubes of equal shape are required")
    shape = sample.shape[1:]
    live = np.ones(shape, dtype=bool) if dead_pixels is None else ~np.asarray(dead_pixels, dtype=bool)
    if live.shape != shape:
        raise CountsFitError("the dead-pixel mask must have detector dimensions")
    def spectra(cube):
        if live.all():
            return cube.reshape((cube.shape[0], -1)).T
        return cube[:, live].T
    rows, complete = [], True
    if live.any():
        rows, complete = _run("map", spectra(sample), spectra(open_beam), bin_edges_us, isotopes,
                              background=_background(open_beam_background_shape, open_beam_background_scale,
                                                     sample_background_shape, sample_background_scale),
                              progress=progress, keep_map_spectra=keep_map_spectra, **kwargs)
    size = len(kwargs["groups"]) if isotopes is None else len(isotopes)
    densities = np.full((size, *shape), np.nan)
    errors = np.full_like(densities, np.nan)
    result = CountsMap(densities, errors, np.full(shape, np.nan), np.zeros(shape, dtype=int),
                       np.full(shape, np.nan), np.full(shape, np.nan),
                       np.full(shape, np.nan), np.full(shape, np.nan),
                       np.zeros(shape, dtype=bool), np.full(shape, None), np.full(shape, None), complete)
    for (y, x), (fit, error) in zip(zip(*np.nonzero(live)), rows):
        result.fits[y, x] = fit
        result.errors[y, x] = error
        if fit is not None:
            result.refinement_level_map[y, x] = fit.refinement_level
            result.max_grid_shift_map[y, x] = fit.max_grid_shift
            result.converged_map[y, x] = True
            result.density_maps[:, y, x] = fit.densities
            result.uncertainty_maps[:, y, x] = fit.uncertainties
            result.temperature_map[y, x] = fit.temperature_k
            result.temperature_uncertainty_map[y, x] = fit.temperature_uncertainty
            result.half_deviance_map[y, x] = fit.half_deviance
            result.degrees_of_freedom_map[y, x] = fit.degrees_of_freedom
    return result


def calibrate_counts(sample_counts, open_beam_counts, bin_edges_us, isotopes=None, *,
                     t0_us, flight_path_m=None, family=None, shape=None,
                     grid=None, width_reference_ev=1.0,
                     open_beam_background_shape=None, open_beam_background_scale=1.,
                     sample_background_shape=None, sample_background_scale=1., max_iter=200, progress=None, **kwargs):
    """Fit an instrument to reference counts on measured time-bin edges."""
    from .transmission import _check_calibration, _limits, _resolution_shape

    sample, open_beam = map(_integers, (sample_counts, open_beam_counts))
    if sample.ndim != 1 or open_beam.ndim != 1:
        raise CountsFitError("one-dimensional spectra are required")
    resolution = kwargs.get("resolution")
    _check_calibration("calibrate", kwargs.get("calibration"), kwargs.get("fit_temperature", False))
    if flight_path_m is None:
        if resolution is None:
            raise ValueError("detector times require a flight path or reference calibration")
        flight_path_m = resolution.flight_path_m
    widths = tuple(kwargs.pop(key, None) for key in ("delta_t_us", "delta_l_m", "delta_e_us"))
    family, shape = _resolution_shape("calibrate", family, resolution, shape, widths)
    t0, path = _limits(t0_us), _limits(flight_path_m)
    reference = (t0, path, family, [_limits(p) for p in shape], grid, width_reference_ev)
    kwargs.setdefault("fix_densities", "density_free" not in kwargs)
    return _run("calibrate", sample[None, :], open_beam[None, :], bin_edges_us, isotopes,
                t0_us=t0[0], flight_path_m=None if kwargs.get("resolution") else path[0],
                reference=reference, max_iter=max_iter, progress=progress, background=_background(open_beam_background_shape, open_beam_background_scale,
                                       sample_background_shape, sample_background_scale), **kwargs)


def fit_open_beam_shape(open_beam_counts, bin_edges_us, *, flight_path_m=None, t0_us=None,
                        calibration=None, resolution=None, delta_t_us=None, delta_l_m=None,
                        delta_e_us=None, interior_knots=0, nodes_per_bin=4, max_iter=200,
                        progress=None, excluded=None, pre_origin_limit=1e-6,
                        open_beam_background_shape=None, open_beam_background_scale=1.):
    """Estimate log-beam coefficients and flight-time knots from one open-beam spectrum."""
    beam = _integers(open_beam_counts)
    if beam.ndim != 1:
        raise CountsFitError("one-dimensional open-beam counts are required")
    return _run("open", beam[None, :], beam[None, :], bin_edges_us, [], flight_path_m=flight_path_m,
                t0_us=t0_us, calibration=calibration, resolution=resolution, delta_t_us=delta_t_us,
                delta_l_m=delta_l_m, delta_e_us=delta_e_us, interior_knots=interior_knots,
                nodes_per_bin=nodes_per_bin, max_iter=max_iter, progress=progress, excluded=excluded,
                pre_origin_limit=pre_origin_limit,
                background=_background(open_beam_background_shape, open_beam_background_scale, None, 1.))

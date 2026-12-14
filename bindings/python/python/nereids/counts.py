"""Fit raw counts on measured detector time bins."""

from dataclasses import dataclass, field

import numpy as np

from ._adapters import _Map, run
from .analysis import defaults, _policy


class CountsFit:
    """Poisson fit estimates, uncertainties and expected counts in acquisition order, with covariance None on replay."""
    __slots__ = (
        "max_pre_origin_fraction", "fitted_calibration", "_report", "detected_count", "exposure_source", "refinement_level", "max_grid_shift", "beam_shape_held",
        "active_bounds", "beam_knots_us", "beam_coefficients", "covariance", "roles",
        "statistic", "degrees_of_freedom", "densities", "expected_open",
        "expected_sample", "fitted_background", "half_deviance", "iterations",
        "normalization", "reference_energy_ev", "temperature_k", "temperature_uncertainty",
        "uncertainties", "termination",
    )


@dataclass(repr=False, eq=False)
class CountsMap(_Map):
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
    exposure_source: str | None = field(init=False, default=None)
    detected_count: int = field(init=False, default=0)
    threads_used: int | None = field(init=False, default=None)
    fits: np.ndarray = field(repr=False, compare=False)
    errors: np.ndarray = field(repr=False, compare=False)
    complete: bool = True

    @classmethod
    def _from_report(cls, report, keep):
        obj = super()._from_report(report, keep)
        obj.half_deviance_map = report.half_deviance
        obj.converged_map = report.fitted
        obj.degrees_of_freedom_map = obj._masked(report.degrees_of_freedom)
        obj.refinement_level_map = obj._masked(report.refinement_level)
        obj.max_grid_shift_map = report.max_shift
        obj.density_maps = obj._stack("Density", len(obj._groups))
        obj.uncertainty_maps = obj._stack("Density", len(obj._groups), "standard_error")
        obj.temperature_map = obj._plane("Temperature")
        obj.temperature_uncertainty_map = obj._plane("Temperature", "standard_error")
        return obj

    @property
    def beam_shape_held_map(self):
        if hasattr(self, "_report"):
            return self.converged_map & (self._report.shared_beam is not None)
        return np.array([f is not None and f.beam_shape_held for f in self.fits.flat],
                        dtype=bool).reshape(self.fits.shape)

    @property
    def statistic_map(self):
        if hasattr(self, "_report"):
            return self._report.statistic
        return 2 * self.half_deviance_map

    @property
    def n_converged(self):
        return int(self.converged_map.sum())

    @property
    def n_failed(self):
        if hasattr(self, "_report"):
            return int(self._report.failed.sum())
        return sum(value is not None for value in self.errors.flat)

    @property
    def n_total(self):
        return self.n_converged + self.n_failed


_counts = _policy["counts"]
_open, _sample = (p["Fixed"] for p in _counts["background_scales"])


def fit_counts(sample_counts, open_beam_counts, bin_edges_us=None, isotopes=None, *,
               open_beam_background_shape=None, open_beam_background_scale=_open,
               sample_background_shape=None, sample_background_scale=_sample, max_iter=_counts["max_iterations"], progress=None, **kwargs):
    """Fit paired one-dimensional count spectra in increasing detector-time order."""
    return run("fit", "counts", sample_counts, open_beam_counts, bin_edges_us, isotopes,
               open_beam_background_shape=open_beam_background_shape,
               open_beam_background_scale=open_beam_background_scale,
               sample_background_shape=sample_background_shape,
               sample_background_scale=sample_background_scale, max_iter=max_iter, progress=progress, **kwargs)


def map_counts(sample_counts, open_beam_counts, bin_edges_us=None, isotopes=None, *, dead_pixels=None, progress=None, keep_map_spectra=False,
               open_beam_background_shape=None, open_beam_background_scale=_open,
               sample_background_shape=None, sample_background_scale=_sample, max_iter=_counts["max_iterations"], **kwargs):
    """Fit paired cubes with axes (time bin, row, column)."""
    return run("map", "counts", sample_counts, open_beam_counts, bin_edges_us, isotopes,
               dead_pixels=dead_pixels, keep_map_spectra=keep_map_spectra,
               open_beam_background_shape=open_beam_background_shape,
               open_beam_background_scale=open_beam_background_scale,
               sample_background_shape=sample_background_shape,
               sample_background_scale=sample_background_scale, max_iter=max_iter, progress=progress, **kwargs)


def calibrate_counts(sample_counts, open_beam_counts, bin_edges_us, isotopes=None, *,
                     t0_us, flight_path_m=None, family=None, shape=None,
                     grid=None, width_reference_ev=defaults.reference_ev,
                     open_beam_background_shape=None, open_beam_background_scale=_open,
                     sample_background_shape=None, sample_background_scale=_sample, max_iter=_counts["max_iterations"], progress=None, threads=None, **kwargs):
    """Fit an instrument to reference counts on measured time-bin edges."""
    return run("calibrate", "counts", sample_counts, open_beam_counts, bin_edges_us, isotopes,
               t0_us=t0_us, flight_path_m=flight_path_m, family=family, shape=shape, grid=grid,
               width_reference_ev=width_reference_ev,
               open_beam_background_shape=open_beam_background_shape,
               open_beam_background_scale=open_beam_background_scale,
               sample_background_shape=sample_background_shape,
               sample_background_scale=sample_background_scale, max_iter=max_iter, progress=progress, threads=threads, **kwargs)


def fit_open_beam_shape(open_beam_counts, bin_edges_us, *, flight_path_m=None, t0_us=None,
                        calibration=None, resolution=None, delta_t_us=None, delta_l_m=None,
                        delta_e_us=None, interior_knots=_counts["interior_knots"], nodes_per_bin=_counts["nodes_per_bin"],
                        max_iter=_counts["max_iterations"],
                        pre_origin_limit=_counts["pre_origin_limit"], progress=None, excluded=None, open_beam_background_shape=None, open_beam_background_scale=_open):
    """Estimate flight-time knots and log-flux coefficients from one open-beam spectrum."""
    return run("open", "counts", open_beam_counts, open_beam_counts, bin_edges_us, [],
               flight_path_m=flight_path_m, t0_us=t0_us, calibration=calibration, resolution=resolution,
               delta_t_us=delta_t_us, delta_l_m=delta_l_m, delta_e_us=delta_e_us,
               interior_knots=interior_knots, nodes_per_bin=nodes_per_bin, max_iter=max_iter, progress=progress,
               pre_origin_limit=pre_origin_limit, excluded=excluded, open_beam_background_shape=open_beam_background_shape,
               open_beam_background_scale=open_beam_background_scale)


def predict_counts(bin_edges_us, beam_coefficients, isotopes=None, *, refinement_level=0,
                   open_beam_background_shape=None, open_beam_background_scale=_open,
                   sample_background_shape=None, sample_background_scale=_sample, **kwargs):
    """Predict the open and sample count spectra at the supplied beam and geometry.

    Coefficients describe the log beam on the included bins. With a supplied beam shape,
    supply its single log gain instead. Grid levels range from zero through three.
    """
    bins = np.zeros(len(bin_edges_us) - 1, dtype=np.uint64)
    means = run("predict", "counts", bins, bins, bin_edges_us, isotopes,
                prediction=(beam_coefficients, refinement_level),
                open_beam_background_shape=open_beam_background_shape,
                open_beam_background_scale=open_beam_background_scale,
                sample_background_shape=sample_background_shape,
                sample_background_scale=sample_background_scale, **kwargs)
    return np.asarray(means).reshape(2, -1)

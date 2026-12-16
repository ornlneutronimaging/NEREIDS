"""Fit raw counts on measured detector time bins.

All temperatures and their uncertainties refer to the free-gas effective temperature in kelvin.
"""

from dataclasses import dataclass, field

import numpy as np

from ._adapters import _Map, run
from .analysis import defaults, _policy


class CountsFit:
    """Poisson fit estimates, uncertainties and expected counts in acquisition order, with covariance None on replay.

    The temperature and its uncertainty are in kelvin for the free-gas model.
    """

    @property
    def error_summary(self):
        """Return both standard errors, availability and fit cautions for each estimate."""
        return self._report.error_summary

    __slots__ = (
        "result_notes", "pixel_checks", "error_notes", "bound_parameters", "default_bound_parameters", "errors_conditional", "extensions",
        "provenance",
        "max_pre_origin_fraction", "fitted_calibration", "_report", "detected_count", "exposure_source", "refinement_level", "max_grid_shift", "flux_weighting",
        "active_bounds", "uniform_fallback_bins", "residuals", "covariance", "roles",
        "statistic", "degrees_of_freedom", "densities", "expected_open",
        "expected_sample", "fitted_background", "half_deviance", "iterations",
        "normalization", "background", "reference_energy_ev", "temperature_k", "temperature_uncertainty",
        "uncertainties", "termination", "stop_message",
    )


@dataclass(repr=False, eq=False)
class CountsMap(_Map):
    """Spatial estimates and the fit or failure for each included pixel.

    The temperature and its uncertainty are in kelvin for the free-gas model.
    """

    density_maps: np.ndarray
    uncertainty_maps: np.ndarray
    half_deviance_map: np.ndarray
    degrees_of_freedom_map: np.ndarray
    temperature_map: np.ndarray
    temperature_uncertainty_map: np.ndarray
    refinement_level_map: np.ndarray
    max_grid_shift_map: np.ndarray
    converged_map: np.ndarray
    provenance: object = field(init=False, default=None)
    exposure_source: str | None = field(init=False, default=None)
    error_summary: dict | None = field(init=False, default=None)
    result_notes: dict | None = field(init=False, default=None)
    default_bound_parameters: list[str] = field(init=False, default_factory=list)
    extensions: list[dict[str, str | float]] = field(init=False, default_factory=list)
    detected_count: int = field(init=False, default=0)
    flux_weighting: str = field(init=False, default="open")
    uniform_fallback_bins_map: np.ndarray = field(init=False, default=None)
    threads_used: int | None = field(init=False, default=None)
    fits: np.ndarray = field(repr=False, compare=False)
    errors: np.ndarray = field(repr=False, compare=False)
    complete: bool = True

    @classmethod
    def _from_report(cls, report, keep):
        obj = super()._from_report(report, keep)
        obj.flux_weighting = report.provenance.flux_weighting
        obj.uniform_fallback_bins_map = report.uniform_fallback_bins
        obj.half_deviance_map = report.half_deviance
        fitted = report.fitted
        obj.converged_map = report._converged
        obj.degrees_of_freedom_map = np.where(fitted, report.degrees_of_freedom, np.nan)
        obj.refinement_level_map = np.where(fitted, report.refinement_level, np.nan)
        obj.max_grid_shift_map = report.max_shift
        obj.density_maps = obj._stack("Density", len(obj._groups))
        obj.uncertainty_maps = obj._stack("Density", len(obj._groups), "standard_error")
        obj.temperature_map = obj._plane("Temperature")
        obj.temperature_uncertainty_map = obj._plane("Temperature", "standard_error")
        return obj

    @property
    def background_maps(self):
        return self._stack("Background", 5)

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
        if hasattr(self, "_report"):
            return int(self._report.fitted.sum()) + self.n_failed
        return sum(f is not None for f in self.fits.flat) + self.n_failed


_counts = _policy["counts"]
_open, _sample = (p["Fixed"] for p in _counts["background_scales"])


def fit_counts(sample_counts, open_beam_counts, bin_edges_us=None, isotopes=None, *,
               background=None, open_beam_background_shape=None, open_beam_background_scale=_open,
               sample_background_shape=None, sample_background_scale=_sample, max_iter=_counts["max_iterations"], progress=None, **kwargs):
    """Fit paired one-dimensional count spectra in increasing detector-time order."""
    return run("fit", "counts", sample_counts, open_beam_counts, bin_edges_us, isotopes,
               background=background, open_beam_background_shape=open_beam_background_shape,
               open_beam_background_scale=open_beam_background_scale,
               sample_background_shape=sample_background_shape,
               sample_background_scale=sample_background_scale, max_iter=max_iter, progress=progress, **kwargs)


def map_counts(sample_counts, open_beam_counts, bin_edges_us=None, isotopes=None, *, dead_pixels=None, progress=None, keep_map_spectra=False,
               background=None, open_beam_background_shape=None, open_beam_background_scale=_open,
               sample_background_shape=None, sample_background_scale=_sample, max_iter=_counts["max_iterations"], **kwargs):
    """Fit paired cubes with axes (time bin, row, column)."""
    return run("map", "counts", sample_counts, open_beam_counts, bin_edges_us, isotopes,
               dead_pixels=dead_pixels, keep_map_spectra=keep_map_spectra,
               background=background, open_beam_background_shape=open_beam_background_shape,
               open_beam_background_scale=open_beam_background_scale,
               sample_background_shape=sample_background_shape,
               sample_background_scale=sample_background_scale, max_iter=max_iter, progress=progress, **kwargs)


def calibrate_counts(sample_counts, open_beam_counts, bin_edges_us, isotopes=None, *,
                     t0_us, flight_path_m=None, family=None, shape=None,
                     grid=None, width_reference_ev=defaults.reference_ev,
                     background=None, open_beam_background_shape=None, open_beam_background_scale=_open,
                     sample_background_shape=None, sample_background_scale=_sample, max_iter=_counts["max_iterations"], progress=None, threads=None, **kwargs):
    """Fit an instrument to reference counts on measured time-bin edges."""
    return run("calibrate", "counts", sample_counts, open_beam_counts, bin_edges_us, isotopes,
               t0_us=t0_us, flight_path_m=flight_path_m, family=family, shape=shape, grid=grid,
               width_reference_ev=width_reference_ev,
               background=background, open_beam_background_shape=open_beam_background_shape,
               open_beam_background_scale=open_beam_background_scale,
               sample_background_shape=sample_background_shape,
               sample_background_scale=sample_background_scale, max_iter=max_iter, progress=progress, threads=threads, **kwargs)


def predict_counts(bin_edges_us, expected_open, isotopes=None, *, refinement_level=0,
                   background=None, open_beam_background_shape=None, open_beam_background_scale=_open,
                   sample_background_shape=None, sample_background_scale=_sample, **kwargs):
    """Predict the open and sample count spectra at the supplied beam and geometry.

    Supply the expected open counts before background in each bin. Grid levels range from zero through three.
    """
    bins = np.zeros(len(bin_edges_us) - 1, dtype=np.uint64)
    means = run("predict", "counts", bins, bins, bin_edges_us, isotopes,
                prediction=(expected_open, refinement_level),
                background=background, open_beam_background_shape=open_beam_background_shape,
                open_beam_background_scale=open_beam_background_scale,
                sample_background_shape=sample_background_shape,
                sample_background_scale=sample_background_scale, **kwargs)
    return means.reshape(2, -1)

"""Fit transmission spectra on detector time axes in microseconds.

All temperatures and their uncertainties refer to the free-gas effective temperature in kelvin.
"""

from dataclasses import dataclass, field

import numpy as np

from ._adapters import _Map, run, legacy_fit
from .analysis import _policy

_limit = _policy["transmission"]["max_iterations"]


class TransmissionFit:
    """Transmission estimates with covariance for a spectrum and None for a replayed map pixel.

    The temperature and its uncertainty are in kelvin for the free-gas model.
    """

    @property
    def error_summary(self):
        """Return both standard errors, availability and fit cautions for each estimate."""
        return self._report.error_summary

    __slots__ = (
        "result_notes", "pixel_checks", "error_notes", "bound_parameters", "default_bound_parameters", "errors_conditional", "extensions",
        "provenance",
        "max_pre_origin_fraction", "_report", "detected_count", "exposure_source", "errors_scaled_by_residual_variance", "undetermined", "dropped_infinite_sigma", "bin_averaged",
        "refinement_level", "max_grid_shift", "active_bounds", "background",
        "statistic", "chi_square", "covariance", "degrees_of_freedom",
        "densities", "flight_path_m", "iterations", "normalization",
        "predicted", "reference_energy_ev", "roles", "t0_us",
        "temperature_k", "temperature_uncertainty", "termination", "stop_message", "uncertainties",
        "values", "region_warning", "weight_warning", "low_count_warning",
    )


@dataclass(repr=False, eq=False)
class TransmissionMap(_Map):
    """Per-pixel fits, failures and cancellation status in detector coordinates.

    The temperature and its uncertainty are in kelvin for the free-gas model.
    """

    provenance: object = field(init=False, default=None)
    exposure_source: str | None = field(init=False, default=None)
    error_summary: dict | None = field(init=False, default=None)
    result_notes: dict | None = field(init=False, default=None)
    default_bound_parameters: list[str] = field(init=False, default_factory=list)
    extensions: list[dict[str, str | float]] = field(init=False, default_factory=list)
    detected_count: int = field(init=False, default=0)
    threads_used: int | None = field(init=False, default=None)
    fits: np.ndarray = field(repr=False, compare=False)
    errors: np.ndarray = field(repr=False, compare=False)
    complete: bool
    n_groups: int
    region_fit: object = None
    held_nuisance: tuple = ()
    held_default_bound_parameters: list[str] = field(init=False, default_factory=list)
    held_bound_parameters: list[str] = field(init=False, default_factory=list)

    @classmethod
    def _from_report(cls, report, keep):
        obj = super()._from_report(report, keep)
        obj.n_groups = len(obj._groups)
        obj.held_default_bound_parameters = report.held_default_bound_parameters
        obj.held_bound_parameters = report.held_bound_parameters
        obj.region_fit = legacy_fit(report.region_fit) if report.region_fit else None
        obj.held_nuisance = tuple(
            (name, bound.lower(), determined)
            for name, bound, determined in report.held_nuisance
        )
        return obj

    @property
    def weight_warning(self):
        return self._report.weight_warning if hasattr(self, "_report") else None

    @property
    def errors_scaled_by_residual_variance(self):
        return self._report.unweighted if hasattr(self, "_report") else False

    def _field(self, name, size=None):
        if hasattr(self, "_report"):
            report = self._report
            if name in ("statistic", "chi_square"):
                return report.statistic
            if name == "degrees_of_freedom":
                return self._masked(report.degrees_of_freedom)
            if name == "refinement_level":
                return self._masked(report.refinement_level)
            if name == "max_grid_shift":
                return report.max_shift
            if name == "dropped_infinite_sigma":
                return self._masked(report.dropped_bins)
            field = "standard_error" if name in ("uncertainties", "temperature_uncertainty") else "value"
            role = {"densities": "Density", "uncertainties": "Density", "temperature_k": "Temperature",
                    "temperature_uncertainty": "Temperature", "t0_us": "TimeZero",
                    "flight_path_m": "FlightPath"}.get(name, name.title())
            return self._stack(role, size, field) if size is not None else self._plane(role, field)
        result = np.full(self.fits.shape if size is None else (size, *self.fits.shape), np.nan)
        for p in zip(*np.nonzero(self._fitted)):
            result[(..., *p)] = getattr(self.fits[p], name)
        return result

    @property
    def density_maps(self):
        return self._field("densities", self.n_groups)

    @property
    def uncertainty_maps(self):
        return self._field("uncertainties", self.n_groups)

    @property
    def chi_squared_map(self):
        return self._field("chi_square")

    @property
    def dropped_infinite_sigma_map(self):
        return self._field("dropped_infinite_sigma")

    @property
    def undetermined_map(self):
        roles = np.full(self._fitted.shape, None, dtype=object)
        if hasattr(self, "_report"):
            for p in zip(*np.nonzero(self._fitted)):
                roles[p] = [k for k, plane in self._planes.items() if not plane.determined[p]]
            return roles
        for p in zip(*np.nonzero(self._fitted)):
            roles[p] = self.fits[p].undetermined
        return roles

    @property
    def statistic_map(self):
        return self._field("statistic")

    @property
    def degrees_of_freedom_map(self):
        return self._field("degrees_of_freedom")

    @property
    def refinement_level_map(self):
        return self._field("refinement_level")

    @property
    def max_grid_shift_map(self):
        return self._field("max_grid_shift")

    @property
    def temperature_map(self):
        return self._field("temperature_k")

    @property
    def temperature_uncertainty_map(self):
        return self._field("temperature_uncertainty")

    @property
    def normalization_maps(self):
        return self._field("normalization", 3)

    @property
    def background_maps(self):
        return self._field("background", 5)

    @property
    def _fitted(self):
        if hasattr(self, "_report"):
            return self._report._converged
        return self.fits != None  # noqa: E711

    @property
    def converged_map(self):
        if hasattr(self, "_report"):
            return self._report.fitted & (self._report.termination != _policy["roundoff_code"])
        return np.array([f is not None and getattr(f, "termination", None) != "roundoff" for f in self.fits.flat],
                        dtype=bool).reshape(self.fits.shape)

    @property
    def n_converged(self):
        return int(self.converged_map.sum())

    @property
    def n_failed(self):
        if hasattr(self, "_report"):
            return int(self._report.failed.sum())
        return sum(e is not None for e in self.errors.flat)

    @property
    def n_total(self):
        return int(self._fitted.sum()) + self.n_failed


def fit_transmission(times_us, transmission, sigma, isotopes=None, *, max_iter=_limit, progress=None, **kwargs):
    """Fit a transmission spectrum with its measured standard deviations."""
    return run("fit", "transmission", transmission, sigma, times_us, isotopes, max_iter=max_iter, progress=progress, **kwargs)


def map_transmission(times_us, transmission, sigma, isotopes=None, *, max_iter=_limit, progress=None, **kwargs):
    """Fit a (time, row, column) cube with optional progress and cancellation.

    Bins with infinite uncertainty throughout the cube are excluded from the model.
    With region_mask, pixel errors omit regional estimation uncertainty.
    Each held_nuisance entry gives the role, regional bound and whether an interior standard error exists.
    """
    return run("map", "transmission", transmission, sigma, times_us, isotopes, max_iter=max_iter, progress=progress, **kwargs)


def calibrate_transmission(times_us, transmission, sigma, isotopes=None, *, max_iter=_limit, progress=None, **kwargs):
    """Fit energy scale and resolution to a reference of known density and free-gas effective temperature."""
    return run("calibrate", "transmission", transmission, sigma, times_us, isotopes, max_iter=max_iter, progress=progress, **kwargs)


def predict_binned_transmission(bin_edges_us, isotopes=None, *, refinement_level=0, **kwargs):
    """Predict the mean transmission in each detector bin at the supplied geometry.

    Grid levels range from zero through five. Incident flux, when supplied, weights the
    transmission within each bin.
    """
    bins = np.ones(len(bin_edges_us) - 1)
    return run("predict", "transmission", bins, bins, None, isotopes,
               prediction=([], refinement_level), bin_edges_us=bin_edges_us, **kwargs)

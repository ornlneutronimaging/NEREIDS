"""Fit transmission spectra on detector time axes in microseconds."""

from dataclasses import dataclass

import numpy as np

from ._adapters import _Map, run, legacy_fit


class TransmissionFit:
    """Weighted transmission fit with parameter estimates and covariance."""
    __slots__ = (
        "_report", "errors_scaled_by_residual_variance", "undetermined", "dropped_infinite_sigma", "bin_averaged",
        "refinement_level", "max_grid_shift", "active_bounds", "background",
        "statistic", "chi_square", "covariance", "degrees_of_freedom",
        "densities", "flight_path_m", "iterations", "normalization",
        "predicted", "reference_energy_ev", "roles", "t0_us",
        "temperature_k", "temperature_uncertainty", "termination", "uncertainties",
        "values",
    )


@dataclass
class TransmissionMap(_Map):
    """Per-pixel fits, failures and cancellation status in detector coordinates."""

    fits: np.ndarray
    errors: np.ndarray
    complete: bool
    n_groups: int
    region_fit: object = None
    held_nuisance: tuple = ()

    @classmethod
    def _from_report(cls, report, keep):
        obj = super()._from_report(report, keep)
        obj.n_groups = len(obj._groups)
        obj.region_fit = legacy_fit(report.region_fit) if report.region_fit else None
        obj.held_nuisance = ()
        if obj.region_fit:
            options = report.provenance.settings.region_nuisance
            obj.held_nuisance = tuple(
                (role, estimate.bound, estimate.standard_error is not None)
                for role, estimate in zip(obj.region_fit.roles, report.region_fit.estimates)
                if estimate.bound != "Fixed" and getattr(options, role.split("(")[0].lower(), False)
            )
        return obj

    @property
    def errors_scaled_by_residual_variance(self):
        return self._report.unweighted if hasattr(self, "_report") else False

    def _field(self, name, size=None):
        if hasattr(self, "_report"):
            report = self._report
            if name in ("statistic", "chi_square"):
                return report.statistic
            if name == "degrees_of_freedom":
                return report.degrees_of_freedom
            if name == "refinement_level":
                return report.refinement_level
            if name == "max_grid_shift":
                return report.max_shift
            if name == "dropped_infinite_sigma":
                return report.dropped_bins
            field = "standard_error" if name in ("uncertainties", "temperature_uncertainty") else "value"
            role = {"densities": "Density", "uncertainties": "Density", "temperature_k": "Temperature",
                    "temperature_uncertainty": "Temperature", "t0_us": "TimeZero",
                    "flight_path_m": "FlightPath"}.get(name, name.title())
            return self._stack(role, size, field) if size is not None else self._plane(role, field)
        result = np.full(self.fits.shape if size is None else (size, *self.fits.shape), np.nan)
        for p in zip(*np.nonzero(self.converged_map)):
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
        roles = np.full(self.converged_map.shape, None, dtype=object)
        if hasattr(self, "_report"):
            for p in zip(*np.nonzero(self.converged_map)):
                roles[p] = [k for k, plane in self._planes.items() if not plane.determined[p]]
            return roles
        for p in zip(*np.nonzero(self.converged_map)):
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
    def converged_map(self):
        if hasattr(self, "_report"):
            return self._report.status == 1
        return self.fits != None  # noqa: E711

    @property
    def n_converged(self):
        return int(self.converged_map.sum())

    @property
    def n_failed(self):
        if hasattr(self, "_report"):
            return int(((self._report.status > 1) & (self._report.status < 8)).sum())
        return sum(e is not None for e in self.errors.flat)

    @property
    def n_total(self):
        return self.n_converged + self.n_failed


def fit_transmission(times_us, transmission, sigma, isotopes=None, **kwargs):
    """Fit a transmission spectrum with its measured standard deviations."""
    return run("fit", "transmission", transmission, sigma, times_us, isotopes, **kwargs)


def map_transmission(times_us, transmission, sigma, isotopes=None, **kwargs):
    """Fit a (time, row, column) cube with optional progress and cancellation.

    Bins with infinite uncertainty throughout the cube are excluded from the model.
    With region_mask, pixel errors omit regional estimation uncertainty.
    Each held_nuisance entry gives the role, regional bound and whether an interior standard error exists.
    """
    return run("map", "transmission", transmission, sigma, times_us, isotopes, **kwargs)


def calibrate_transmission(times_us, transmission, sigma, isotopes=None, **kwargs):
    """Fit energy scale and resolution to a reference of known density and temperature."""
    return run("calibrate", "transmission", transmission, sigma, times_us, isotopes, **kwargs)

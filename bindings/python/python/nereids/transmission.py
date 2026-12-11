"""Fit transmission spectra on detector time axes in microseconds."""

from dataclasses import dataclass

import numpy as np

from .nereids import Calibration, _transmission, tof_to_energy


def _limits(p):
    if np.isscalar(p):
        return (p, p, p)
    if len(p) != 3:
        raise ValueError("expected a value or (initial, lower, upper)")
    return tuple(p)


def _run(mode, times, transmission, sigma, isotopes, *, groups=None, initial_densities=None,
         density_bounds=None, density_free=None, fix_densities=False, temperature_k=293.6,
         fit_temperature=False, temperature_bounds=(0., np.inf), normalization=(1., 0., 0.),
         reference_energy_ev=None, background=(0., 0., 0., 0., 0.), t0_us=0., flight_path_m=None,
         resolution=None, family=None, shape=None, grid=None, width_reference_ev=1.,
         delta_t_us=0., delta_l_m=0., delta_e_us=0., calibration=None, excluded=None,
         fit_energy_range=None, progress=None, dead_pixels=None, bin_edges_us=None, incident_flux=None,
         region_mask=None, region_parameters=("normalization", "background")):
    if (isotopes is None) == (groups is None):
        raise ValueError("provide isotopes or groups")
    if isotopes is None:
        starts = [0.001] * len(groups)
    else:
        starts = [density for _, density in isotopes]
        isotopes = [data for data, _ in isotopes]
    n = len(starts)
    if initial_densities is not None:
        starts = initial_densities
    if density_free is not None and fix_densities:
        raise ValueError("specify fix_densities or density_free")
    flags = [not fix_densities] * n if density_free is None else density_free
    bounds = [(0., np.inf)] * n if density_bounds is None else density_bounds
    densities = [(v, *b) if f else _limits(v) for v, f, b in zip(starts, flags, bounds, strict=True)]
    if len(densities) != n:
        raise ValueError("one density per group is required")
    if times is None and bin_edges_us is not None:
        edges = np.asarray(bin_edges_us, dtype=float)
        if edges.ndim != 1 or edges.size < 2:
            raise ValueError("bin_edges_us must be a one-dimensional axis with at least two edges")
        times = edges[:-1] + np.diff(edges) / 2
    if incident_flux is not None:
        incident_flux = [tuple(pair) for pair in incident_flux]
    times = np.asarray(times, dtype=float)
    values = np.asarray(transmission, dtype=float)
    errors = np.asarray(sigma, dtype=float)
    if times.ndim != 1 or values.ndim != (3 if mode == "map" else 1) or values.shape != errors.shape or values.shape[0] != times.size:
        raise ValueError("time, transmission and sigma dimensions must agree")
    if isinstance(calibration, dict):
        calibration = Calibration.from_dict(calibration)
    if calibration is not None and (mode == "calibrate" or resolution is not None or shape is not None or flight_path_m is not None):
        raise ValueError("specify a calibration or instrument parameters")
    if flight_path_m is None:
        if calibration is None and resolution is None:
            raise ValueError("detector times require a flight path or reference calibration")
        flight_path_m = (calibration or resolution).flight_path_m
    path = _limits(flight_path_m)
    t0 = _limits(calibration.t0_us if calibration else t0_us)
    family = family or ("fixed" if resolution is not None else "gaussian")
    if family in {"fixed", "tabulated"} and any((delta_t_us, delta_l_m, delta_e_us)):
        raise ValueError("specify a resolution object or Gaussian widths")
    if mode == "calibrate" and fit_temperature:
        raise ValueError("reference calibration requires a known temperature")
    if shape is None:
        shape = () if family == "fixed" else (delta_t_us, delta_l_m, delta_e_us)
    options = dict(region=None, bin_edges_us=bin_edges_us, incident_flux=incident_flux, densities=densities, temperature=(temperature_k, *temperature_bounds) if fit_temperature else _limits(temperature_k),
                   normalization=list(map(_limits, normalization)), reference_energy_ev=reference_energy_ev,
                   background=list(map(_limits, background)), t0_us=t0, flight_path_m=path, family=family,
                   shape=list(map(_limits, shape)), grid=grid, width_reference_ev=width_reference_ev)
    mask = np.zeros(values.shape, dtype=bool)
    if excluded is not None:
        supplied = np.asarray(excluded, dtype=bool)
        if supplied.shape == times.shape and mode == "map":
            supplied = supplied[:, None, None]
        mask |= supplied
    if fit_energy_range is not None:
        lo, hi = fit_energy_range
        if not 0 < lo <= hi or not np.isfinite(hi):
            raise ValueError("invalid fit energy range")
        outside = np.array([t <= t0[0] or not lo <= tof_to_energy(t - t0[0], path[0]) <= hi for t in times])
        mask |= outside[:, None, None] if mode == "map" else outside
    args = (isotopes, groups, options, resolution, calibration, progress)
    if mode != "map":
        if region_mask is not None:
            raise ValueError("region_mask requires a transmission map")
        return _transmission(mode, times, values, errors, mask, 1, 1, *args)
    rows, columns = values.shape[1:]
    live = np.ones((rows, columns), dtype=bool) if dead_pixels is None else ~np.asarray(dead_pixels, dtype=bool)
    if live.shape != (rows, columns):
        raise ValueError("dead-pixel mask must have detector dimensions")
    fits = np.full(live.shape, None)
    failures = np.full(live.shape, None)
    complete = True
    region_fit, held_nuisance = None, ()
    if region_mask is not None:
        region = np.asarray(region_mask, dtype=bool)
        if region.shape != live.shape or not (region & live).any():
            raise ValueError("region_mask must select live detector pixels")
        names = ("normalization", "background", "temperature")
        if set(region_parameters) - set(names):
            raise ValueError("unknown regional nuisance parameter")
        options["region"] = (region[live].tolist(), *(name in region_parameters for name in names))
    if live.any():
        flattened = [array[:, live].T.ravel() for array in (values, errors, mask)]
        results, complete, region_fit, held_nuisance = _transmission(mode, times, *flattened, 1, int(live.sum()), *args)
        for (y, x), (fit, error) in zip(zip(*np.nonzero(live)), results):
            fits[y, x], failures[y, x] = fit, error
    return TransmissionMap(fits, failures, complete, n, region_fit, tuple(held_nuisance))


@dataclass
class TransmissionMap:
    """Per-pixel fits, failures and cancellation status in detector coordinates."""

    fits: np.ndarray
    errors: np.ndarray
    complete: bool
    n_groups: int
    region_fit: object = None
    held_nuisance: tuple = ()

    def _field(self, name, size=None):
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
        cost = self._field("chi_square")
        dof = self._field("degrees_of_freedom")
        return np.divide(cost, dof, out=np.full_like(cost, np.nan), where=dof > 0)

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
        return self.fits != None  # noqa: E711

    @property
    def n_converged(self):
        return int(self.converged_map.sum())

    @property
    def n_failed(self):
        return sum(e is not None for e in self.errors.flat)

    @property
    def n_total(self):
        return self.n_converged + self.n_failed


def fit_transmission(times_us, transmission, sigma, isotopes=None, **kwargs):
    """Fit a transmission spectrum with its measured standard deviations."""
    return _run("fit", times_us, transmission, sigma, isotopes, **kwargs)


def map_transmission(times_us, transmission, sigma, isotopes=None, **kwargs):
    """Fit a (time, row, column) cube with optional progress and cancellation.

    Bins with infinite uncertainty in every pixel are excluded from the model domain.
    With region_mask, pixel errors omit the uncertainty of held regional estimates.
    Each held_nuisance entry identifies the role, its regional bound and whether it
    has an interior standard error.
    """
    return _run("map", times_us, transmission, sigma, isotopes, **kwargs)


def calibrate_transmission(times_us, transmission, sigma, isotopes=None, **kwargs):
    """Fit energy scale and resolution to a reference of known density and temperature."""
    return _run("calibrate", times_us, transmission, sigma, isotopes, **kwargs)

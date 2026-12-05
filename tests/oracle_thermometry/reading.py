"""The reading of a foil's temperature in Python: the reference of the reading parity case."""

from __future__ import annotations

import dataclasses
import math
import warnings
from typing import Any

import numpy as np
from numpy.typing import NDArray

import nereids
from nereids.thermometry import FoilCalibration, FoilRegion, Pooled, Reading

# Fewest time bins of a window that is fitted.
MIN_BINS = 100
# Relative margin on each side of a reading's window within which resonances carry their File 32 covariance.
COVARIANCE_MARGIN = 0.1
# Temperature in K of the tabulated density and the stated thickness.
ROOM_TEMPERATURE_K = 293.15
# Linear thermal expansion dL/L = a (T - T0) + b (T - T0)^2 by element: (T0 in K, a in 1/K, b in 1/K^2).
# Ta: A. G. Worthing, Phys. Rev. 28, 190 (1926), 300-2700 K, as tabulated in P. Hidnert, Bur. Stand. J. Res. 2, 887 (1929), Table 1.
THERMAL_EXPANSION = {"Ta": (300.0, 6.60e-6, 5.2e-10)}
# Change of the density prior's scale, relative, below which a reading is not read again at its own temperature.
PRIOR_SCALE_TOLERANCE = 1e-5
# Pull of a measured quantity, in prior sd, above which the result warns.
PULL_WARNING = 3.0
# Energy span of the pulse's storage fraction, in eV.
PULSE_SPAN_EV = (1.0, 2400.0)
_INSTRUMENT = ("t0_us", "flight_path_m", "alpha0", "beta0", "r", "fwhm_squared_us2")


def _window(pair: Pooled, upper_energy_ev: float, flight_path_m: float) -> slice:
    edges = np.asarray(pair.time_edges_us, dtype=float)
    if edges.ndim != 1 or len(edges) < 2 or not np.all(np.isfinite(edges)) or not np.all(np.diff(edges) > 0):
        raise ValueError("the time edges must be finite and increasing")
    bins = len(edges) - 1
    for name in ("open_counts", "sample_counts", "open_live", "sample_live"):
        array = getattr(pair, name)
        if array is not None and np.shape(array) != (bins,):
            raise ValueError(f"{name} has shape {np.shape(array)} and the edges make {bins} bins")
    first = int(np.searchsorted(edges[:-1], nereids.energy_to_tof(upper_energy_ev, flight_path_m), side="left"))
    if bins - first < MIN_BINS:
        raise ValueError(
            f"{bins - first} time bins lie below {upper_energy_ev:g} eV at {flight_path_m:g} m; "
            f"a fit needs {MIN_BINS}"
        )
    return slice(first, bins)


def _measurement(pair: Pooled, window: slice, material: Any) -> Any:
    def part(array: NDArray[np.float64] | None) -> list[float] | None:
        return None if array is None else [float(v) for v in np.asarray(array)[window]]

    region = nereids.Region(
        open_counts=part(pair.open_counts),
        sample_counts=part(pair.sample_counts),
        pixels=float(pair.pixels),
        background=[nereids.Value.known(0.0)] * 3,
        gamma_transmission=nereids.Value.known(1.0),
        material=material,
        open_live=part(pair.open_live),
        sample_live=part(pair.sample_live),
    )
    edges = np.asarray(pair.time_edges_us, dtype=float)[window.start : window.stop + 1]
    return nereids.Measurement(
        time_edges_us=[float(v) for v in edges],
        charge_ratio=float(pair.charge_ratio),
        normalization=nereids.Value.fitted(1.0),
        regions=[region],
    )


def _density_scale(names: tuple[str, ...], temperature_k: float) -> float | None:
    """Areal density at `temperature_k` over that at ROOM_TEMPERATURE_K, ((1 + e(T_room)) / (1 + e(T)))^2.

    `e` is the element's linear expansion; None when THERMAL_EXPANSION has no law for the element of `names`.
    """
    elements = {name.split("-")[0] for name in names}
    law = THERMAL_EXPANSION.get(next(iter(elements))) if len(elements) == 1 else None
    if law is None:
        return None
    origin, linear, quadratic = law

    def strain(t: float) -> float:
        return linear * (t - origin) + quadratic * (t - origin) ** 2

    return ((1 + strain(ROOM_TEMPERATURE_K)) / (1 + strain(temperature_k))) ** 2


def _nuclear_data(
    isotopes: tuple[Any, ...], names: tuple[str, ...], window_ev: tuple[float, float], library: str
) -> tuple[list[tuple[int, Any]], str | None]:
    """Each isotope's File 32 covariance over `window_ev` from its `library` evaluation, and why any is left out."""
    carried: list[tuple[int, Any]] = []
    missing: list[str] = []
    for index, (data, name) in enumerate(zip(isotopes, names)):
        try:
            covariance = nereids.load_resonance_covariance(data, window_ev, library=library)
        except ValueError as error:
            missing.append(f"{name}: the {library} File 32 is not one the fit can use ({error})")
            continue
        if covariance is None:
            missing.append(
                f"{name}: the {library} evaluation has no resonance-parameter covariance (File 32) "
                f"in {window_ev[0]:.4g}-{window_ev[1]:.4g} eV"
            )
        else:
            carried.append((index, covariance))
    return carried, "; ".join(missing) or None


def _pulse(numbers: tuple[Any, Any, Any, Any]) -> Any:
    known = nereids.Value.known
    return nereids.Pulse(
        alpha0=numbers[0],
        alpha1=known(0.0),
        beta0=numbers[1],
        beta1=known(0.0),
        r=numbers[2],
        fwhm_squared_us2=numbers[3],
        energy_span_ev=PULSE_SPAN_EV,
    )


def _read_fit(fit: Any, names: list[str]) -> tuple[dict[str, float | None], tuple[str, ...]]:
    """The sd and the bound flag of each named fitted quantity, in the fit's own order."""
    on_bound = list(fit.on_bound)
    if len(on_bound) != len(names):
        raise RuntimeError(f"the fit holds {len(on_bound)} fitted quantities and the workflow names {len(names)}")
    sd: dict[str, float | None] = dict.fromkeys(names)
    if fit.covariance is not None:
        covariance = np.asarray(fit.covariance)
        if covariance.shape != (len(names), len(names)):
            raise RuntimeError(f"the fit's covariance is {covariance.shape} for {len(names)} named quantities")
        for name, variance in zip(names, np.diag(covariance)):
            sd[name] = float(math.sqrt(variance)) if math.isfinite(variance) and variance > 0 else None
    return sd, tuple(name for name, flag in zip(names, on_bound) if flag)


def _pulls(densities: tuple[float, ...], stated: tuple[float, ...], density_sd: float) -> tuple[float, ...]:
    return tuple((fitted - value) / (density_sd * value) for fitted, value in zip(densities, stated))


def _pulled(names: tuple[str, ...], pulls: tuple[float, ...]) -> tuple[str, ...]:
    return tuple(name for name, pull in zip(names, pulls) if abs(pull) > PULL_WARNING)


def _warn_pulled(what: str, names: tuple[str, ...], pulls: tuple[float, ...], stacklevel: int = 3) -> tuple[str, ...]:
    pulled = _pulled(names, pulls)
    for name, pull in zip(names, pulls):
        if abs(pull) > PULL_WARNING:
            warnings.warn(
                f"{what}: the fitted density of {name} is {pull:+.2f} prior sd from its stated value",
                UserWarning,
                stacklevel=stacklevel,
            )
    return pulled


def _unusable(calibration: FoilCalibration) -> str:
    missing = [name for name, sd in calibration.sd.items() if sd is None]
    return (
        (f" it did not converge ({calibration.unconverged});" if not calibration.converged else "")
        + (f" on a bound: {', '.join(calibration.on_bound)};" if calibration.on_bound else "")
        + (f" no sd: {', '.join(missing)}" if missing else "")
    )


def _require_usable(calibration: FoilCalibration) -> None:
    if calibration.usable:
        return
    raise ValueError("the calibration does not fix the instrument:" + _unusable(calibration))


def read_pooled(calibration: FoilCalibration, pair: Pooled, *, region: FoilRegion | None = None) -> Reading:
    """Read a foil's temperature from pooled counts with the calibrated instrument held.

    The temperature, the normalization and each isotope's density are fitted
    below the calibration's reading energy. The calibration fit's instrument
    covariance enters the sd through one more read per instrument quantity.
    Under the zero-gap rule a read at the nearby trial's flight path adds the
    flight path's share.

    Parameters
    ----------
    calibration : FoilCalibration
        A usable calibration of the same instrument and foil.
    pair : Pooled
        Counts of the foil's region in the sample pair.
    region : FoilRegion, optional
        The pixels pooled, kept with the result.

    Returns
    -------
    Reading
        The temperature, its sd, and the fit's convergence, bounds, pulls and deviance.

    Raises
    ------
    ValueError
        If the calibration is not usable, the window holds too few bins, a
        fit refuses its input, or one converges without an sd for the temperature.
    """
    reading = _settled_read(calibration, pair, region, nuclear=True)
    _warn_pulled("reading", calibration.defaults["isotopes"], reading.density_pulls, 3)
    if not reading.converged:
        return reading
    prior_k = reading.density_prior_temperature_k
    from_instrument = _instrument_sd(calibration, pair, reading.temperature_k, prior_k)
    nearby, sd_m = calibration.nearby, calibration.sd.get("flight_path_m")
    from_length, slope = None, None
    if nearby is not None and sd_m is not None:
        try:
            other = _read(nearby, pair, None, False, nuclear=False, prior_k=prior_k)
        except ValueError as error:
            raise ValueError(f"the reading at the nearby flight path failed: {error}") from error
        if not other.converged:
            raise ValueError(f"the reading at the nearby flight path did not converge ({other.unconverged})")
        slope = (other.temperature_k - reading.temperature_k) / (
            nearby.values["flight_path_m"] - calibration.values["flight_path_m"]
        )
        from_length = abs(slope) * sd_m
    if from_instrument is None and from_length is None:
        return reading
    return dataclasses.replace(
        reading,
        sigma_k=math.hypot(reading.sigma_fit_k, reading.sigma_nuclear_k or 0.0, from_length or 0.0, from_instrument or 0.0),
        sigma_flight_path_k=from_length,
        slope_k_per_m=slope,
        sigma_instrument_k=from_instrument,
    )


def _settled_read(calibration: FoilCalibration, pair: Pooled, region: FoilRegion | None, *, nuclear: bool) -> Reading:
    """A reading whose density priors are expanded to its own temperature, within PRIOR_SCALE_TOLERANCE.

    The pair is read with the priors at the calibration's temperature, and read again at the reading's
    own temperature when that moves the priors' scale by more than PRIOR_SCALE_TOLERANCE.
    """
    reading = _read(calibration, pair, region, False, nuclear=nuclear)
    if reading.converged and reading.density_prior_temperature_k is not None:
        again = _density_scale(calibration.defaults["isotopes"], reading.temperature_k)
        if again is not None and abs(again / reading.density_prior_scale - 1) > PRIOR_SCALE_TOLERANCE:
            reading = _read(calibration, pair, region, False, nuclear=nuclear, prior_k=reading.temperature_k)
    return reading


def _instrument_sd(
    calibration: FoilCalibration, pair: Pooled, temperature_k: float, prior_k: float | None = None
) -> float | None:
    """The reading's sd in K from the calibration fit's instrument covariance, linearly propagated.

    The pair is read again one sd along each principal axis of the covariance in sd units; the
    squared changes of the temperature sum to its variance. None when the calibration holds no covariance.
    """
    covariance, names = calibration.instrument_covariance, calibration.instrument_names
    if covariance is None or not names:
        return None
    scale = np.sqrt(np.diag(covariance))
    if not np.all(scale > 0):
        raise ValueError(f"the calibration's instrument covariance has a non-positive variance: {dict(zip(names, scale**2))}")
    variances, axes = np.linalg.eigh(covariance / np.outer(scale, scale))
    total = 0.0
    for variance, axis in zip(variances, axes.T):
        if variance <= 0:
            continue
        values, fraction = _instrument_shift(calibration.values, names, scale * axis * math.sqrt(variance))
        try:
            other = _read(dataclasses.replace(calibration, values=values), pair, None, False, nuclear=False, prior_k=prior_k)
        except ValueError as error:
            raise ValueError(f"the reading at a shifted instrument failed: {error}") from error
        if not other.converged:
            raise ValueError(f"the reading at a shifted instrument did not converge ({other.unconverged})")
        total += ((other.temperature_k - temperature_k) / fraction) ** 2
    return math.sqrt(total)


def _instrument_shift(
    values: dict[str, float], names: tuple[str, ...], step: NDArray[np.float64]
) -> tuple[dict[str, float], float]:
    """Instrument values moved by `step`, or by its opposite, halved until one lies inside the domains.

    Returns the moved values and the fraction of `step` taken. Raises ValueError when no fraction
    down to 2**-30 lies inside.
    """
    fraction = 1.0
    for _ in range(31):
        for sign in (1.0, -1.0):
            moved = dict(values)
            for name, change in zip(names, step):
                moved[name] += sign * fraction * change
            if _instrument_valid(moved):
                return moved, fraction
        fraction /= 2.0
    raise ValueError(f"no shift along an instrument covariance axis stays inside the pulse's domains: {dict(zip(names, step))}")


def _instrument_valid(values: dict[str, float]) -> bool:
    """Whether instrument values lie inside the pulse's and flight path's domains."""
    return (
        values["flight_path_m"] > 0
        and values["alpha0"] >= 1e-9
        and values["beta0"] >= 1e-9
        and 0.0 <= values["r"] <= 1.0
        and values["fwhm_squared_us2"] >= 0.0
    )


def _read(
    calibration: FoilCalibration,
    pair: Pooled,
    region: FoilRegion | None,
    warn: bool,
    *,
    nuclear: bool,
    prior_k: float | None = None,
) -> Reading:
    """`read_pooled`'s reading; `warn` warns of pulled densities, `nuclear` carries the File 32 covariances.

    The density priors are expanded to `prior_k`, the calibration's temperature by default.
    """
    _require_usable(calibration)
    settings = calibration.defaults
    density_sd = settings["density_sd"]
    window = _window(
        pair, settings.get("read_upper_energy_ev", settings["upper_energy_ev"]), settings["flight_path_start_m"]
    )
    value = nereids.Value
    held = calibration.values
    prior_temperature = calibration.temperature_k if prior_k is None else float(prior_k)
    expanded = _density_scale(settings["isotopes"], prior_temperature)
    scale = 1.0 if expanded is None else expanded
    centres = tuple(scale * n for n in calibration.stated_densities)
    instrument = nereids.Calibration(
        t0_us=value.known(held["t0_us"]),
        flight_path_m=value.known(held["flight_path_m"]),
        pulse=_pulse(tuple(value.known(held[name]) for name in _INSTRUMENT[2:])),
    )
    carried: list[tuple[int, Any]] = []
    note = "the reading was made without the resonance-parameter covariance"
    if nuclear:
        edges = np.asarray(pair.time_edges_us, dtype=float)[window.start : window.stop + 1]
        lowest, highest = nereids.grid_energy_span([float(t) for t in edges], instrument)
        window_ev = ((1 - COVARIANCE_MARGIN) * lowest, (1 + COVARIANCE_MARGIN) * highest)
        carried, note = _nuclear_data(calibration.isotopes, settings["isotopes"], window_ev, settings["library"])
    solid = nereids.Material(
        isotopes=[(data, value.measured(n, density_sd * n)) for data, n in zip(calibration.isotopes, centres)],
        temperature_k=value.fitted(calibration.temperature_k),
        library=settings["library"],
        lattice=calibration.lattice,
        covariances=carried,
    )
    fit = nereids.fit_counts(_measurement(pair, window, solid), instrument)
    fitted = fit.regions[0]
    densities = tuple(float(n) for n in fitted.densities)
    temperature = float(fitted.temperature_k)
    names = [f"density[{name}]" for name in settings["isotopes"]] + ["temperature_k", "normalization"]
    sd, on_bound = _read_fit(fit, names)
    pulls = _pulls(densities, centres, density_sd)
    sigma = sd["temperature_k"]
    # The covariance is the counts' covariance plus the File 32 term, under the same bounds.
    sigma_counts, sigma_nuclear = sigma, None
    if carried and sigma is not None and fit.nuclear_covariance is not None:
        added = float(np.asarray(fit.nuclear_covariance)[names.index("temperature_k"), names.index("temperature_k")])
        if math.isfinite(added) and added >= 0:
            sigma_nuclear = math.sqrt(added)
            sigma_counts = math.sqrt(max(sigma**2 - added, 0.0))
    converged = bool(fit.converged)
    if converged and (sigma is None or "temperature_k" in on_bound):
        raise ValueError(
            f"the fit converged at {temperature:.2f} K and gives the temperature no standard deviation"
            + (f"; on a bound: {', '.join(on_bound)}" if on_bound else "")
        )
    return Reading(
        converged=converged,
        unconverged=fit.unconverged,
        temperature_k=temperature,
        sigma_k=float("nan") if sigma is None else sigma,
        sigma_fit_k=float("nan") if sigma_counts is None else sigma_counts,
        sigma_nuclear_k=sigma_nuclear,
        nuclear_data_included=bool(carried) and note is None,
        nuclear_data_note=note,
        density_prior_scale=scale,
        density_prior_temperature_k=None if expanded is None else prior_temperature,
        on_bound=on_bound,
        densities=densities,
        density_pulls=pulls,
        pulled=_warn_pulled("reading", settings["isotopes"], pulls, 4) if warn else _pulled(settings["isotopes"], pulls),
        normalization=float(fit.normalization),
        deviance=float(fit.deviance),
        overdispersion=tuple(fitted.overdispersion),
        bins=window.stop - window.start,
        region=region,
        chunks=pair.chunks,
        predicted_open=np.asarray(fitted.predicted_open, dtype=float),
        predicted_sample=np.asarray(fitted.predicted_sample, dtype=float),
    )

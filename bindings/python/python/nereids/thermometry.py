"""Foil temperatures from resonance counts, with the instrument calibrated on a reference run."""

from __future__ import annotations

import dataclasses
import math
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

import nereids

from ._region import FoilRegion, foil_region

# Evaluated nuclear data library of the resonance parameters.
LIBRARY = "jendl5"
# Highest neutron energy fitted, in eV.
UPPER_ENERGY_EV = 200.0
# Start of the fitted flight path in m, the VENUS nominal of NEREIDS.
FLIGHT_PATH_M = 25.0
# Starts of the fitted alpha0 and beta0 in 1/(us eV^0.5), of R, and of h squared in us squared.
PULSE_START = (0.35, 0.25, 0.15, 0.1225)
# Energy span of the pulse's storage fraction, in eV.
PULSE_SPAN_EV = (1.0, 2400.0)
# Relative sd of the areal density: an assumed 10 % thickness tolerance, taken as uniform.
DENSITY_SD = 0.1 / math.sqrt(3.0)
# Least natural abundance of an isotope that is fitted.
MIN_ABUNDANCE = 1e-3
# Values of the Debye phonon spectrum.
DEBYE_POINTS = 1000
# Pull of a measured quantity, in prior sd, above which the result warns.
PULL_WARNING = 3.0
# Fewest time bins of a window that is fitted.
MIN_BINS = 100

_INSTRUMENT = ("t0_us", "flight_path_m", "alpha0", "beta0", "r", "fwhm_squared_us2")


@dataclass(frozen=True)
class Pooled:
    """The counts of one region in a sample run and its open-beam run."""

    time_edges_us: NDArray[np.float64]
    """Time-bin edges in us, one more than the bins."""
    open_counts: NDArray[np.float64]
    """Raw open-beam counts of the region per bin."""
    sample_counts: NDArray[np.float64]
    """Raw sample counts of the region per bin."""
    charge_ratio: float
    """Proton charge of the sample run over the open-beam run."""
    pixels: float
    """Pixels pooled."""
    open_live: NDArray[np.float64] | None = None
    """Live fraction of the region per bin in the open-beam run; None for 1."""
    sample_live: NDArray[np.float64] | None = None
    """Live fraction of the region per bin in the sample run; None for 1."""
    chunks: tuple[str, str] | None = None
    """Chunk loaded of the sample run and of the open-beam run; None for counts that came from no run folder."""


@dataclass(frozen=True)
class FoilCalibration:
    """The instrument fitted on a reference foil of known temperature, and the foil's material."""

    converged: bool
    """Whether the fit converged."""
    unconverged: str | None
    """The rule that ended a fit that did not converge."""
    usable: bool
    """Whether the fit converged with nothing on a bound and an sd for every fitted quantity."""
    values: dict[str, float]
    """Fitted t0_us, flight_path_m, alpha0, beta0, r, fwhm_squared_us2 and normalization."""
    sd: dict[str, float | None]
    """Standard deviation of each fitted quantity; None where the fit gives none."""
    on_bound: tuple[str, ...]
    """Fitted quantities that ended on a bound."""
    densities: tuple[float, ...]
    """Fitted areal density of each isotope in atoms/barn."""
    density_pulls: tuple[float, ...]
    """Each fitted density less its stated value, in prior sd."""
    pulled: tuple[str, ...]
    """Measured quantities more than three prior sd from their stated values."""
    temperature_k: float
    """The reference temperature held in the fit."""
    deviance: float
    """Sum over the two runs of the half deviance over the overdispersion it was weighted with."""
    overdispersion: tuple[float | None, float | None]
    """Overdispersion of the open-beam and the sample run."""
    bins: int
    """Time bins fitted."""
    region: FoilRegion | None
    """The pixels pooled, when they were found from the runs."""
    defaults: dict[str, Any]
    """Every setting the calibration applied."""
    isotopes: tuple[Any, ...]
    """Resonance data of each fitted isotope."""
    stated_densities: tuple[float, ...]
    """Stated areal density of each isotope in atoms/barn."""
    lattice: Any
    """The phonon spectrum of the foil."""
    chunks: tuple[str, str] | None = None
    """Chunk loaded of the sample run and of the open-beam run; None for pooled counts."""
    predicted_open: NDArray[np.float64] | None = None
    """Counts the fit expects in each fitted bin of the open-beam run, the last bins of the pair."""
    predicted_sample: NDArray[np.float64] | None = None
    """Counts the fit expects in each fitted bin of the sample run, the last bins of the pair."""


@dataclass(frozen=True)
class Reading:
    """A foil's temperature read from one sample run with the calibrated instrument."""

    converged: bool
    """Whether the fit converged."""
    unconverged: str | None
    """The rule that ended a fit that did not converge."""
    temperature_k: float
    """The foil's temperature in K."""
    sigma_k: float
    """The fit's sd of the temperature in K, instrument and nuclear data taken as exact; NaN where it gives none."""
    on_bound: tuple[str, ...]
    """Fitted quantities that ended on a bound."""
    densities: tuple[float, ...]
    """Fitted areal density of each isotope in atoms/barn."""
    density_pulls: tuple[float, ...]
    """Each fitted density less its stated value, in prior sd."""
    pulled: tuple[str, ...]
    """Measured quantities more than three prior sd from their stated values."""
    normalization: float
    """The fitted normalization of the sample run."""
    deviance: float
    """Sum over the two runs of the half deviance over the overdispersion it was weighted with."""
    overdispersion: tuple[float | None, float | None]
    """Overdispersion of the open-beam and the sample run."""
    bins: int
    """Time bins fitted."""
    region: FoilRegion | None
    """The pixels pooled, when they were found from the runs."""
    region_shift: tuple[float, float] | None = None
    """Centre of the region less the calibration's, in (row, column) pixels; None unless both were found."""
    chunks: tuple[str, str] | None = None
    """Chunk loaded of the sample run and of the open-beam run; None for pooled counts."""
    predicted_open: NDArray[np.float64] | None = None
    """Counts the fit expects in each fitted bin of the open-beam run, the last bins of the pair."""
    predicted_sample: NDArray[np.float64] | None = None
    """Counts the fit expects in each fitted bin of the sample run, the last bins of the pair."""


def _foil(material: str, thickness_mm: float, library: str) -> dict[str, Any]:
    z = nereids.element_z(material)
    if z is None:
        raise ValueError(f"{material!r} is not an element symbol")
    if not (math.isfinite(thickness_mm) and thickness_mm > 0):
        raise ValueError(f"the thickness must be finite and above 0 mm, got {thickness_mm}")
    density = nereids.foil_areal_density(z, thickness_mm)
    if density is None:
        raise ValueError(f"no areal density for {material} at {thickness_mm} mm: the element has no tabulated density")
    theta = nereids.debye_temperature(z)
    if theta is None:
        raise ValueError(f"no phonon spectrum is tabulated for {material}")
    natural = nereids.natural_isotopes(z)
    kept = [((zz, a), share) for (zz, a), share in natural if share >= MIN_ABUNDANCE]
    if not kept:
        raise ValueError(f"{material} has no isotope of natural abundance {MIN_ABUNDANCE:g} or more")
    return {
        "z": z,
        "isotopes": tuple(nereids.load_endf(zz, a, library=library) for (zz, a), _ in kept),
        "stated": tuple(density * share for _, share in kept),
        "names": tuple(f"{material}-{a}" for (_, a), _ in kept),
        "left_out": tuple(f"{material}-{a}" for (_, a), share in natural if share < MIN_ABUNDANCE),
        "debye_k": theta,
        "lattice": nereids.PhononSpectrum.debye(theta, DEBYE_POINTS),
    }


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


def _warn_pulled(what: str, names: tuple[str, ...], pulls: tuple[float, ...]) -> tuple[str, ...]:
    pulled = tuple(name for name, pull in zip(names, pulls) if abs(pull) > PULL_WARNING)
    for name, pull in zip(names, pulls):
        if abs(pull) > PULL_WARNING:
            warnings.warn(
                f"{what}: the fitted density of {name} is {pull:+.2f} prior sd from its stated value",
                UserWarning,
                stacklevel=3,
            )
    return pulled


def _require_usable(calibration: FoilCalibration) -> None:
    if calibration.usable:
        return
    missing = [name for name, sd in calibration.sd.items() if sd is None]
    raise ValueError(
        "the calibration does not fix the instrument:"
        + (f" it did not converge ({calibration.unconverged});" if not calibration.converged else "")
        + (f" on a bound: {', '.join(calibration.on_bound)};" if calibration.on_bound else "")
        + (f" no sd: {', '.join(missing)}" if missing else "")
    )


def calibrate_pooled(
    pair: Pooled,
    material: str,
    thickness_mm: float,
    temperature_k: float,
    *,
    flight_path_m: float = FLIGHT_PATH_M,
    upper_energy_ev: float = UPPER_ENERGY_EV,
    density_sd: float = DENSITY_SD,
    region: FoilRegion | None = None,
) -> FoilCalibration:
    """Fit the instrument to the pooled counts of a reference foil of known temperature.

    The foil's temperature is held. t0 and the flight path are fitted first with
    the pulse at its start, since one fit can end with R on a bound; then they,
    four pulse numbers, the normalization and each density.

    Parameters
    ----------
    pair : Pooled
        Counts of the foil's region in the reference pair.
    material : str
        Element symbol of the foil.
    thickness_mm : float
        Foil thickness in mm.
    temperature_k : float
        The foil's temperature in K.
    flight_path_m : float
        Start of the fitted flight path in m.
    upper_energy_ev : float
        Highest neutron energy fitted, in eV.
    density_sd : float
        Relative sd of the prior on each isotope's areal density.
    region : FoilRegion, optional
        The pixels pooled, kept with the result.

    Returns
    -------
    FoilCalibration
        The fit, usable or not.

    Raises
    ------
    ValueError
        If the element has no tabulated density or phonon spectrum, the window
        holds too few bins, or the fit refuses its input.
    """
    foil = _foil(material, thickness_mm, LIBRARY)
    window = _window(pair, upper_energy_ev, flight_path_m)
    value = nereids.Value
    solid = nereids.Material(
        isotopes=[(data, value.measured(n, density_sd * n)) for data, n in zip(foil["isotopes"], foil["stated"])],
        temperature_k=value.known(float(temperature_k)),
        library=LIBRARY,
        lattice=foil["lattice"],
    )
    measurement = _measurement(pair, window, solid)
    # Two fits: one fit from this start can end with R on its bound and beta0 without an sd.
    aligned = nereids.fit_counts(
        measurement,
        nereids.Calibration(
            t0_us=value.fitted(0.0),
            flight_path_m=value.fitted(float(flight_path_m)),
            pulse=_pulse(tuple(value.known(start) for start in PULSE_START)),
        ),
    )
    instrument = nereids.Calibration(
        t0_us=value.fitted(float(aligned.t0_us)),
        flight_path_m=value.fitted(float(aligned.flight_path_m)),
        pulse=_pulse(tuple(value.fitted(start) for start in PULSE_START)),
    )
    fit = nereids.fit_counts(measurement, instrument)
    fitted = fit.regions[0]
    densities = tuple(float(n) for n in fitted.densities)
    values = {
        "normalization": float(fit.normalization),
        "t0_us": float(fit.t0_us),
        "flight_path_m": float(fit.flight_path_m),
        "alpha0": float(fit.alpha[0]),
        "beta0": float(fit.beta[0]),
        "r": float(fit.r),
        "fwhm_squared_us2": float(fit.fwhm_squared_us2),
    }
    names = [f"density[{name}]" for name in foil["names"]] + list(values)
    sd, on_bound = _read_fit(fit, names)
    pulls = _pulls(densities, foil["stated"], density_sd)
    converged = bool(fit.converged)
    return FoilCalibration(
        converged=converged,
        unconverged=fit.unconverged,
        usable=converged and not on_bound and all(v is not None for v in sd.values()),
        values=values,
        sd=sd,
        on_bound=on_bound,
        densities=densities,
        density_pulls=pulls,
        pulled=_warn_pulled("calibration", foil["names"], pulls),
        temperature_k=float(temperature_k),
        deviance=float(fit.deviance),
        overdispersion=tuple(fitted.overdispersion),
        bins=window.stop - window.start,
        region=region,
        defaults={
            "library": LIBRARY,
            "isotopes": foil["names"],
            "isotopes_left_out": foil["left_out"],
            "debye_temperature_k": foil["debye_k"],
            "debye_points": DEBYE_POINTS,
            "density_sd": density_sd,
            "upper_energy_ev": upper_energy_ev,
            "flight_path_start_m": flight_path_m,
            "pulse_start": PULSE_START,
            "aligned_start": {
                "t0_us": float(aligned.t0_us),
                "flight_path_m": float(aligned.flight_path_m),
                "converged": bool(aligned.converged),
            },
            "pulse_span_ev": PULSE_SPAN_EV,
            "background": "known 0",
            "law": "Poisson with live fractions",
        },
        isotopes=foil["isotopes"],
        stated_densities=foil["stated"],
        lattice=foil["lattice"],
        chunks=pair.chunks,
        predicted_open=np.asarray(fitted.predicted_open, dtype=float),
        predicted_sample=np.asarray(fitted.predicted_sample, dtype=float),
    )


def read_pooled(calibration: FoilCalibration, pair: Pooled, *, region: FoilRegion | None = None) -> Reading:
    """Read a foil's temperature from pooled counts with the calibrated instrument held.

    The temperature, the normalization and each isotope's density under its
    prior are fitted. The sd is the fit's, with the instrument and the nuclear
    data taken as exact: it is not the error of a real reading.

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
        If the calibration is not usable, the window holds too few bins, the
        fit refuses its input, or it converges without an sd for the temperature.
    """
    _require_usable(calibration)
    settings = calibration.defaults
    density_sd = settings["density_sd"]
    window = _window(pair, settings["upper_energy_ev"], settings["flight_path_start_m"])
    value = nereids.Value
    solid = nereids.Material(
        isotopes=[
            (data, value.measured(n, density_sd * n))
            for data, n in zip(calibration.isotopes, calibration.stated_densities)
        ],
        temperature_k=value.fitted(calibration.temperature_k),
        library=settings["library"],
        lattice=calibration.lattice,
    )
    held = calibration.values
    instrument = nereids.Calibration(
        t0_us=value.known(held["t0_us"]),
        flight_path_m=value.known(held["flight_path_m"]),
        pulse=_pulse(tuple(value.known(held[name]) for name in _INSTRUMENT[2:])),
    )
    fit = nereids.fit_counts(_measurement(pair, window, solid), instrument)
    fitted = fit.regions[0]
    densities = tuple(float(n) for n in fitted.densities)
    temperature = float(fitted.temperature_k)
    names = [f"density[{name}]" for name in settings["isotopes"]] + ["temperature_k", "normalization"]
    sd, on_bound = _read_fit(fit, names)
    pulls = _pulls(densities, calibration.stated_densities, density_sd)
    sigma = sd["temperature_k"]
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
        on_bound=on_bound,
        densities=densities,
        density_pulls=pulls,
        pulled=_warn_pulled("reading", settings["isotopes"], pulls),
        normalization=float(fit.normalization),
        deviance=float(fit.deviance),
        overdispersion=tuple(fitted.overdispersion),
        bins=window.stop - window.start,
        region=region,
        chunks=pair.chunks,
        predicted_open=np.asarray(fitted.predicted_open, dtype=float),
        predicted_sample=np.asarray(fitted.predicted_sample, dtype=float),
    )


def _load(run: tuple[str, str]) -> tuple[NDArray[np.float64], NDArray[np.float64], Any, float, str]:
    folder, log = run
    record = nereids.read_run_log(str(log), "proton_charge")
    charge = np.asarray(record.values, dtype=float)
    if record.n_dropped_corrupt:
        raise ValueError(f"{log} lost {record.n_dropped_corrupt} corrupt proton-charge entries")
    if not np.all(np.isfinite(charge)) or (len(charge) and charge.min() < 0):
        raise ValueError(f"{log} holds a proton charge that is negative or not finite")
    pulses = float(np.count_nonzero(charge > 0))
    total = float(charge.sum())
    if not (pulses > 0 and total > 0):
        raise ValueError(f"{log} holds no proton charge")
    # With no chunk named the loader reads the first, sorted as text.
    chunk = nereids.fits_run_chunks(str(folder))[0]
    counts, edges, shutters = nereids.load_fits_run(str(folder), beam_pulses=pulses)
    return counts, np.asarray(edges, dtype=float), shutters, total, chunk


@dataclass(frozen=True)
class _Pair:
    """A raw sample and open-beam pair as loaded."""

    sample_counts: NDArray[np.float64]
    open_counts: NDArray[np.float64]
    time_edges_us: NDArray[np.float64]
    sample_shutters: Any
    open_shutters: Any
    charge_ratio: float
    bad: NDArray[np.bool_]
    chunks: tuple[str, str]


def _load_pair(sample: tuple[str, str], open_beam: tuple[str, str]) -> _Pair:
    sample_counts, edges, sample_shutters, sample_charge, sample_chunk = _load(sample)
    open_counts, open_edges, open_shutters, open_charge, open_chunk = _load(open_beam)
    if sample_counts.shape != open_counts.shape or not np.array_equal(edges, open_edges):
        raise ValueError("the sample and open-beam runs do not share time bins and pixels")
    return _Pair(
        sample_counts=sample_counts,
        open_counts=open_counts,
        time_edges_us=edges,
        sample_shutters=sample_shutters,
        open_shutters=open_shutters,
        charge_ratio=sample_charge / open_charge,
        bad=np.asarray(nereids.detect_bad_pixels(sample_counts, open_beam=open_counts), dtype=bool),
        chunks=(sample_chunk, open_chunk),
    )


def _pooled(pair: _Pair, mask: NDArray[np.bool_]) -> Pooled:
    """The counts and live fractions of the masked pixels, bad pixels left out."""
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != pair.sample_counts.shape[1:]:
        raise ValueError(f"region is {mask.shape} and the detector {pair.sample_counts.shape[1:]}")
    mask = mask & ~pair.bad
    rows, cols = np.nonzero(mask)
    if len(rows) == 0:
        raise ValueError("no pixel is left in the region")
    box = (slice(rows.min(), rows.max() + 1), slice(cols.min(), cols.max() + 1))
    inside = mask[box]
    cells = [(int(r), int(c)) for r, c in zip(*np.nonzero(inside))]
    edges = [float(v) for v in pair.time_edges_us]

    def pooled(counts: NDArray[np.float64], shutters: Any) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        cut = counts[(slice(None),) + box].copy()
        # A pixel outside the region gets no counts, so it cannot fail the live fractions.
        cut[:, ~inside] = 0.0
        live = nereids.live_fractions(cut, edges, shutters)
        return cut[:, inside].sum(axis=1), np.asarray(nereids.region_live(cut, live, cells), dtype=float)

    sample_sum, sample_live = pooled(pair.sample_counts, pair.sample_shutters)
    open_sum, open_live = pooled(pair.open_counts, pair.open_shutters)
    return Pooled(
        time_edges_us=pair.time_edges_us,
        open_counts=open_sum,
        sample_counts=sample_sum,
        charge_ratio=pair.charge_ratio,
        pixels=float(len(cells)),
        open_live=open_live,
        sample_live=sample_live,
        chunks=pair.chunks,
    )


def pool(
    sample: tuple[str, str],
    open_beam: tuple[str, str],
    region: NDArray[np.bool_] | None = None,
) -> tuple[Pooled, FoilRegion | None]:
    """Pool the counts of the pixels behind the foil in a raw Timepix-1 sample and open-beam pair.

    Beam pulses are the charge-log entries with charge, at most 0.07 % above the
    pulses the camera exposed in the runs this was measured on.

    Parameters
    ----------
    sample, open_beam : tuple of str
        Each run's frame folder and the NeXus file that holds its charge log.
    region : ndarray of bool, optional
        The pixels to pool, in (row, column). None finds them from the pair.

    Returns
    -------
    tuple
        The pooled counts with live fractions, and the found region or None.

    Raises
    ------
    ValueError
        If the two runs differ in bins or pixels, a charge log is empty, lost
        entries or holds a negative charge, no pixel is left, or the region
        cannot be found.
    """
    pair = _load_pair(sample, open_beam)
    if region is not None:
        return _pooled(pair, region), None
    found = foil_region(pair.sample_counts, pair.open_counts, pair.charge_ratio, excluded=pair.bad)
    return _pooled(pair, found.pixels), found


def calibrate(
    sample: tuple[str, str],
    open_beam: tuple[str, str],
    material: str,
    thickness_mm: float,
    temperature_k: float,
    *,
    region: NDArray[np.bool_] | None = None,
    flight_path_m: float = FLIGHT_PATH_M,
) -> FoilCalibration:
    """Calibrate the instrument on a raw reference pair of a foil of known temperature.

    The resonance data are read from the ENDF cache or downloaded. A host the
    data service refuses (HTTP 403) needs ``NEREIDS_ENDF_CACHE`` set to a
    folder that holds the file.

    Parameters
    ----------
    sample, open_beam : tuple of str
        Each run's frame folder and the NeXus file that holds its charge log.
    material : str
        Element symbol of the foil.
    thickness_mm : float
        Foil thickness in mm.
    temperature_k : float
        The foil's temperature in K.
    region : ndarray of bool, optional
        The pixels behind the foil alone. None finds them from the pair.
    flight_path_m : float
        Start of the fitted flight path in m; it also places the window. The
        default is the VENUS nominal.

    Returns
    -------
    FoilCalibration
        The fit, usable or not.

    Raises
    ------
    ValueError
        If the runs cannot be pooled or :func:`calibrate_pooled` refuses.
    """
    pair, found = pool(sample, open_beam, region)
    return calibrate_pooled(
        pair, material, thickness_mm, temperature_k, flight_path_m=flight_path_m, region=found
    )


def read_temperature(
    calibration: FoilCalibration,
    sample: tuple[str, str],
    open_beam: tuple[str, str],
    *,
    region: NDArray[np.bool_] | None = None,
) -> Reading:
    """Read the foil's temperature from a raw sample pair with the calibrated instrument.

    The sd returned is the fit's, with the instrument and the nuclear data taken
    as exact: it is not the error of a real reading.

    Parameters
    ----------
    calibration : FoilCalibration
        A usable calibration of the same instrument and foil.
    sample, open_beam : tuple of str
        Each run's frame folder and the NeXus file that holds its charge log.
    region : ndarray of bool, optional
        The pixels behind the foil alone. None finds them from the pair.

    Returns
    -------
    Reading
        The temperature, its sd, and the fit's convergence, bounds, pulls and deviance.

    Raises
    ------
    ValueError
        If the runs cannot be pooled or :func:`read_pooled` refuses.
    """
    _require_usable(calibration)
    pair, found = pool(sample, open_beam, region)
    reading = read_pooled(calibration, pair, region=found)
    if found is None or calibration.region is None:
        return reading
    shift = tuple(
        float(np.mean(here) - np.mean(there))
        for here, there in zip(np.nonzero(found.pixels), np.nonzero(calibration.region.pixels))
    )
    return dataclasses.replace(reading, region_shift=shift)

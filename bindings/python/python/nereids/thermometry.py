"""Foil temperatures from resonance counts, with the instrument calibrated on a reference run."""

from __future__ import annotations

import dataclasses
import math
import sys
import warnings
from collections.abc import Callable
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
# Highest neutron energy read, in eV: Doppler sensitivity sits below it; above ~95 eV the April Ta foil reads T far low.
READ_UPPER_ENERGY_EV = 44.0
# DASlogs PVs of the foil thermocouples of the VENUS furnace, in degrees C.
FOIL_THERMOCOUPLES = tuple(f"BL10:CS:GenIO2:E1262:TC{i}User" for i in range(4))
# Rules for the calibrated flight path: held where the reference reads its temperature, or fitted.
FLIGHT_PATH_RULES = ("zero_gap", "fitted")
# Largest reference gap accepted, in sd of the reference's reading.
GAP_TOLERANCE = 0.1
# First step of the flight-path search, relative to the freely fitted flight path.
LENGTH_PROBE = 2e-4
# Largest secant step of the search, relative.
LENGTH_STEP = 1.6e-3
# Farthest the search goes from the freely fitted flight path, relative.
LENGTH_REACH = 4e-3
# Narrowest bracket of the search, relative.
LENGTH_RESOLUTION = 1e-7
# Most trial calibrations of the search.
MAX_TRIALS = 10
# Half-width, in m, about the bracket's anchor of the trials whose straight line gives the gap's slope, root and noise.
GAP_LINE_HALF_WIDTH_M = 0.015
# A trial is within tolerance when its gap is at most this many times the line's scatter.
GAP_NOISE_FACTOR = 2.0
# Fewest trials whose scatter about the line sets the noise tolerance, two more than a parabola's coefficients.
GAP_NOISE_TRIALS = 5
# 0.90 quantiles of F(1, n − 3) for n = 4..10 trials: above it a parabola explains the scatter better than a line.
GAP_CURVATURE_F = (39.86, 8.53, 5.54, 4.54, 4.06, 3.78, 3.59)
# 0.999 quantiles of the same F: a gap's slope line drops trials only for curvature beyond chance in its noise.
GAP_SLOPE_CURVATURE_F = (405284.07, 998.5, 167.03, 74.14, 47.18, 35.51, 29.25)
# Start of the fitted flight path in m, the VENUS nominal of NEREIDS.
FLIGHT_PATH_M = 25.0
# Starts of the fitted alpha0 and beta0 in 1/(us eV^0.5), of R, and of h squared in us squared.
PULSE_START = (0.35, 0.25, 0.15, 0.1225)
# Energy span of the pulse's storage fraction, in eV.
PULSE_SPAN_EV = (1.0, 2400.0)
# Half-deviance rise allowed when a fit with R on a bound drops the storage term:
# half the 0.90 quantile of chi-squared with 2 degrees of freedom, those of R and beta0.
STORAGE_HALF_DEVIANCE = math.log(10.0)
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
# Relative margin on each side of a reading's window within which resonances carry their File 32 covariance.
COVARIANCE_MARGIN = 0.1
# Temperature in K of the tabulated density and the stated thickness.
ROOM_TEMPERATURE_K = 293.15
# Linear thermal expansion dL/L = a (T - T0) + b (T - T0)^2 by element: (T0 in K, a in 1/K, b in 1/K^2).
# Ta: A. G. Worthing, Phys. Rev. 28, 190 (1926), 300-2700 K, as tabulated in P. Hidnert, Bur. Stand. J. Res. 2, 887 (1929), Table 1.
THERMAL_EXPANSION = {"Ta": (300.0, 6.60e-6, 5.2e-10)}
# Change of the density prior's scale, relative, below which a reading is not read again at its own temperature.
PRIOR_SCALE_TOLERANCE = 1e-5
# Most mean arrivals per pixel per trigger in one bin that pooled counts take; there a pixel records 0.975
# of its arrivals, and pooling gives every pixel the region's mean fraction.
MAX_ARRIVALS_PER_TRIGGER = 0.05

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
    """Whether the fit converged and, under the zero-gap rule, a flight path was found."""
    unconverged: str | None
    """The rule that ended a fit that did not converge, or why no flight path was found."""
    usable: bool
    """Whether the fit converged with nothing on a bound and an sd for every fitted quantity."""
    values: dict[str, float]
    """Calibrated t0_us, flight_path_m, alpha0, beta0, r, fwhm_squared_us2 and normalization."""
    sd: dict[str, float | None]
    """Standard deviation of each fitted quantity, under the zero-gap rule with the flight path's share; None where the fit gives none."""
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
    """Stated areal density of each isotope in atoms/barn, at ROOM_TEMPERATURE_K."""
    lattice: Any
    """The phonon spectrum of the foil."""
    chunks: tuple[str, str] | None = None
    """Chunk loaded of the sample run and of the open-beam run; None for pooled counts."""
    predicted_open: NDArray[np.float64] | None = None
    """Counts the fit expects in each fitted bin of the open-beam run, the last bins of the pair."""
    predicted_sample: NDArray[np.float64] | None = None
    """Counts the fit expects in each fitted bin of the sample run, the last bins of the pair."""
    gap_k: float | None = None
    """The reference's reading less its temperature at the calibrated flight path; None unless zero-gap."""
    gap_trials: tuple[tuple[float, float, float], ...] = ()
    """Each flight path tried in m, the reference's gap there in K and that reading's sd in K."""
    reference: Reading | None = None
    """The reference read with the calibrated instrument, its sd the fit's alone; None unless zero-gap."""
    temperature_sd_k: float = 0.0
    """The sd of the reference temperature in K, from the spread of its thermocouples."""
    nearby: FoilCalibration | None = None
    """The trial calibration at the flight path nearest the chosen one; None unless zero-gap."""
    gap_line: dict[str, float] | None = None
    """The line (`_gap_line`) that kept the chosen trial on the gap's scatter, else the one about it; None for fewer than two trials."""
    instrument_names: tuple[str, ...] = ()
    """Instrument quantities the calibration fitted, in the order of `instrument_covariance`."""
    instrument_covariance: NDArray[np.float64] | None = None
    """The calibration fit's covariance of `instrument_names`, its flight path held; None where the fit gives none."""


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
    """The sd of the temperature in K: the fit's, the resonance parameters', the instrument's and the flight path's in quadrature; NaN where the fit gives none."""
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
    sigma_fit_k: float = math.nan
    """The fit's sd of the temperature in K, instrument and nuclear data taken as exact."""
    sigma_flight_path_k: float | None = None
    """The temperature's sd in K from the calibrated flight path's sd; None unless zero-gap."""
    slope_k_per_m: float | None = None
    """Change of this reading with the calibrated flight path, in K per m; None unless zero-gap."""
    sigma_nuclear_k: float | None = None
    """The temperature's sd in K from the evaluation's resonance-parameter covariance (File 32); None when none is carried."""
    nuclear_data_included: bool = False
    """Whether `sigma_k` carries the resonance-parameter covariance of every fitted isotope."""
    nuclear_data_note: str | None = None
    """Why an isotope's resonance-parameter covariance is not in `sigma_k`; None when every one is."""
    density_prior_scale: float = 1.0
    """Each density prior's centre over its stated room-temperature value, from the foil's thermal expansion."""
    density_prior_temperature_k: float | None = None
    """The temperature in K the density priors were expanded to; None when the element has no expansion law."""
    sigma_instrument_k: float | None = None
    """The temperature's sd in K from the calibration fit's instrument covariance; None when the calibration holds none."""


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


def _gap_line(
    trials: list[tuple[float, float, float]], center_m: float, half_width_m: float = GAP_LINE_HALF_WIDTH_M
) -> dict[str, float] | None:
    """The straight line of gap against flight path through the read trials within `half_width_m` of `center_m`.

    Returns
    -------
    dict or None
        Slope (K/m) and its sd, root (m), scatter (K), root sd (m), trial count, and the
        F of a parabola against the line (0 below four trials); None for under two trials
        or a flat line.
    """
    # The margin keeps a trial a full half width away, up to rounding, inside.
    reach = half_width_m * (1 + 1e-9)
    points = [(length, gap) for length, gap, _ in trials if math.isfinite(gap) and abs(length - center_m) <= reach]
    n = len(points)
    if n < 2:
        return None
    mean_l = sum(length for length, _ in points) / n
    mean_g = sum(gap for _, gap in points) / n
    sxx = sum((length - mean_l) ** 2 for length, _ in points)
    if sxx == 0:
        return None
    slope = sum((length - mean_l) * (gap - mean_g) for length, gap in points) / sxx
    if slope == 0 or not math.isfinite(slope):
        return None
    root = mean_l - mean_g / slope
    left_line = [gap - mean_g - slope * (length - mean_l) for length, gap in points]
    residuals = sum(r * r for r in left_line)
    noise = math.sqrt(residuals / (n - 2)) if n > 2 else 0.0
    # The sd of the abscissa where a fitted line reaches 0 (inverse prediction).
    root_sd = noise / abs(slope) * math.sqrt(1 / n + (root - mean_l) ** 2 / sxx)
    curvature = 0.0
    scale = max(abs(gap) for _, gap in points)
    # Scatter at rounding level is no evidence of curvature.
    if n > 3 and residuals > n * (1e3 * sys.float_info.epsilon * scale) ** 2:
        # The quadratic term adds the part of x² orthogonal to 1 and x.
        x = [(length - mean_l) / GAP_LINE_HALF_WIDTH_M for length, _ in points]
        sx2, sx3 = sum(v * v for v in x), sum(v**3 for v in x)
        q = [v * v - sx2 / n - v * sx3 / sx2 for v in x]
        qq = sum(w * w for w in q)
        if qq > 0:
            share = sum(w * r for w, r in zip(q, left_line)) / qq
            left = sum((r - share * w) ** 2 for w, r in zip(q, left_line))
            explained = share * share * qq
            curvature = explained / (left / (n - 3)) if left > 0 else (math.inf if explained > 0 else 0.0)
    return {
        "slope_k_per_m": slope,
        "slope_sd_k_per_m": noise / math.sqrt(sxx),
        "root_m": root,
        "noise_k": noise,
        "root_sd_m": root_sd,
        "trials": float(n),
        "curvature_f": curvature,
    }


def _curved(line: dict[str, float], quantiles: tuple[float, ...] = GAP_CURVATURE_F) -> bool:
    """Whether a parabola fits `line`'s trials better than the line, above the F quantiles for n = 4..10 trials."""
    n = int(line["trials"])
    return n > 3 and line["curvature_f"] > quantiles[min(n, 10) - 4]


def _slope_line(trials: list[tuple[float, float, float]], length: float) -> dict[str, float] | None:
    """The line giving the gap's slope at `length`: through the most read trials nearest it not decisively curved.

    None when no such line has three trials.
    """
    nearest = sorted((t for t in trials if math.isfinite(t[1])), key=lambda t: abs(t[0] - length))
    for n in range(len(nearest), 2, -1):
        line = _gap_line(nearest[:n], length, math.inf)
        if line is not None and not _curved(line, GAP_SLOPE_CURVATURE_F):
            return line
    return None


def _gap_slope(trials: list[tuple[float, float, float]], chosen: int) -> float:
    """The gap's slope at the kept trial in K/m: its slope line's, else the secant to the nearest other read trial."""
    length, gap, _ = trials[chosen]
    line = _slope_line(trials, length)
    if line is not None:
        return line["slope_k_per_m"]
    other = min((t for i, t in enumerate(trials) if i != chosen and math.isfinite(t[1])), key=lambda t: abs(t[0] - length))
    return (other[1] - gap) / (other[0] - length)


def _flight_path_sd(trials: list[tuple[float, float, float]], chosen: int, temperature_sd_k: float) -> float | None:
    """The flight path's sd in m at the kept trial; None for a flat gap.

    The kept reading's sd with `temperature_sd_k`, over the gap's slope, combined with the slope line's root sd
    and the kept trial's distance from that root.
    """
    length, _, sigma = trials[chosen]
    slope = _gap_slope(trials, chosen)
    if slope == 0 or not math.isfinite(slope):
        return None
    line = _slope_line(trials, length)
    root_sd, offset = (line["root_sd_m"], length - line["root_m"]) if line is not None else (0.0, 0.0)
    return math.hypot(math.hypot(sigma, temperature_sd_k) / abs(slope), root_sd, offset)


def _zero_gap(
    gap_of: Callable[[float], tuple[float, float] | str], start_m: float
) -> tuple[list[tuple[float, float, float]], int | None, str | None, dict[str, float] | None]:
    """Search the flight path at which the reference's reading equals its temperature.

    `gap_of(L)` gives the gap and its sd in K, or why it cannot read; such a trial
    is kept with a NaN gap and stepped past. At most `MAX_TRIALS` trials are made,
    each within `LENGTH_REACH` of `start_m`.

    Returns
    -------
    tuple
        Trials (L in m, gap and sd in K), the kept index or None, why none is, and the
        line that kept it, else the line within `GAP_LINE_HALF_WIDTH_M` of it (None if none kept).
    """
    trials: list[tuple[float, float, float]] = []
    failures: list[str] = []
    low, high = start_m * (1 - LENGTH_REACH), start_m * (1 + LENGTH_REACH)
    resolution = LENGTH_RESOLUTION * start_m
    window = GAP_LINE_HALF_WIDTH_M

    def run(length: float) -> bool:
        result = gap_of(length)
        if isinstance(result, str):
            trials.append((length, math.nan, math.nan))
            failures.append(f"at {length:.6f} m {result}")
            return False
        trials.append((length, float(result[0]), float(result[1])))
        return True

    def tried(length: float) -> bool:
        return any(abs(trial[0] - length) <= resolution for trial in trials)

    def read() -> list[int]:
        return [i for i, trial in enumerate(trials) if math.isfinite(trial[1])]

    def blocked(length: float) -> bool:
        # Between two failed trials with no read trial nearer on either side.
        left = max((t for t in trials if t[0] < length), key=lambda t: t[0], default=None)
        right = min((t for t in trials if t[0] > length), key=lambda t: t[0], default=None)
        return left is not None and right is not None and math.isnan(left[1]) and math.isnan(right[1])

    def bracket() -> tuple[int, int] | None:
        ordered = sorted(read(), key=lambda i: trials[i][0])
        pairs = [(i, j) for i, j in zip(ordered, ordered[1:]) if trials[i][1] * trials[j][1] <= 0]
        return min(pairs, key=lambda p: abs(trials[p[0]][0] + trials[p[1]][0] - 2 * start_m), default=None)

    def anchor(pair: tuple[int, int]) -> int:
        return min(pair, key=lambda i: abs(trials[i][1]))

    def line_in(pair: tuple[int, int]) -> dict[str, float] | None:
        # A line through three or more trials about the anchor, sloping as the bracket does.
        line = _gap_line(trials, trials[anchor(pair)][0])
        (llo, glo, _), (lhi, ghi, _) = trials[pair[0]], trials[pair[1]]
        if line is None or line["trials"] < 3 or line["slope_k_per_m"] * (ghi - glo) <= 0:
            return None
        return line

    def finish(
        index: int, line: dict[str, float] | None = None
    ) -> tuple[list[tuple[float, float, float]], int, None, dict[str, float] | None]:
        return trials, index, None, line if line is not None else _gap_line(trials, trials[index][0])

    def ended(reason: str) -> tuple[list[tuple[float, float, float]], None, str, None]:
        return trials, None, reason + ("; trials that could not read: " + "; ".join(failures) if failures else ""), None

    def accept() -> tuple[list[tuple[float, float, float]], int, None, dict[str, float] | None] | bool:
        """The search's result when a trial is within tolerance, True after a read at the line's root."""
        own = [i for i in read() if abs(trials[i][1]) <= GAP_TOLERANCE * trials[i][2]]
        if own:
            return finish(min(own, key=lambda i: abs(trials[i][1]) / trials[i][2] if trials[i][2] > 0 else 0.0))
        pair = bracket()
        line = None if pair is None else line_in(pair)
        if pair is None or line is None:
            return False
        (llo, _, _), (lhi, _, _) = trials[pair[0]], trials[pair[1]]
        root, center = line["root_m"], trials[anchor(pair)][0]
        reach = max(resolution, line["root_sd_m"])
        # A bracket narrower than the root sd does not place the root: the root need only lie within its sd of it.
        if not llo - reach <= root <= lhi + reach:
            return False
        if line["trials"] < GAP_NOISE_TRIALS or _curved(line):
            return False
        tolerance = GAP_NOISE_FACTOR * line["noise_k"]
        at_root = [i for i in read() if abs(trials[i][0] - root) <= reach and llo <= trials[i][0] <= lhi]
        kept = [i for i in at_root if abs(trials[i][1]) <= tolerance]
        if kept:
            return finish(min(kept, key=lambda i: abs(trials[i][0] - root)), line)
        if (
            not at_root
            and len(trials) < MAX_TRIALS
            and low <= root <= high
            and not tried(root)
            and abs(root - center) <= window
        ):
            run(root)
            return True
        return False

    def widest(pair: tuple[int, int], center: float) -> float | None:
        # The middle of the widest interval between trials inside the bracket, readable or not.
        (llo, _, _), (lhi, _, _) = trials[pair[0]], trials[pair[1]]
        inside = sorted({trial[0] for trial in trials if llo <= trial[0] <= lhi})
        for width, left, right in sorted(((r - l, l, r) for l, r in zip(inside, inside[1:])), reverse=True):
            length = min(center + window, max(center - window, 0.5 * (left + right)))
            if width > 2 * resolution and not tried(length) and not blocked(length):
                return length
        return None

    # The start, then steps to either side until two trials read.
    def halve_to_failures(most: int) -> None:
        for _ in range(most):
            if len(read()) != 1 or len(trials) >= MAX_TRIALS or not any(math.isnan(t[1]) for t in trials):
                return
            # One trial read: the next is halfway to the nearest failure.
            here = trials[read()[0]][0]
            failure = min((t[0] for t in trials if math.isnan(t[1])), key=lambda length: abs(length - here))
            if tried(0.5 * (here + failure)):
                return
            run(0.5 * (here + failure))

    offsets = (0.0, LENGTH_PROBE, -LENGTH_PROBE, LENGTH_STEP, -LENGTH_STEP, 2 * LENGTH_STEP, -2 * LENGTH_STEP, LENGTH_REACH, -LENGTH_REACH)
    for k, offset in enumerate(offsets):
        if k == 3:
            # Two halvings toward the probes' failures before the larger steps.
            halve_to_failures(2)
        if len(read()) >= 2 or len(trials) >= MAX_TRIALS:
            break
        length = start_m * (1 + offset)
        if not tried(length):
            run(length)
    if len(read()) < 2:
        return ended(f"{len(read())} of {len(trials)} trials read the reference")
    failed = False
    while True:
        result = accept()
        if result is True:
            failed = not math.isfinite(trials[-1][1])
            continue
        if result:
            return result
        if len(trials) >= MAX_TRIALS:
            break
        pair = bracket()
        length = None
        if pair is not None:
            # Inside a bracket every step stays in it and within the window of its anchor.
            b = anchor(pair)
            lb, gb, _ = trials[b]
            (llo, glo, _), (lhi, ghi, _) = trials[pair[0]], trials[pair[1]]
            line = line_in(pair)
            near = _gap_line(trials, lb)
            last = max(read())
            lost = [trial[0] for trial in trials[last + 1 :] if llo < trial[0] < lhi]
            if len(lost) == 1:
                # After one failed read, a secant step from the anchor stopping halfway to it.
                other = pair[1] if b == pair[0] else pair[0]
                step = -gb * (trials[other][0] - lb) / (trials[other][1] - gb)
                if step * (lost[0] - lb) > 0:
                    step = math.copysign(min(abs(step), 0.5 * abs(lost[0] - lb)), step)
                length = min(lhi, max(llo, lb + max(-window, min(window, step))))
                if not llo < length < lhi or tried(length):
                    length = None
            elif lost:
                # After more, the next read passes the farthest failure toward the bracket's far end.
                far = lhi if b == pair[0] else llo
                farthest = max(lost, key=lambda length: abs(length - lb))
                length = min(lb + window, max(lb - window, 0.5 * (farthest + far)))
                if tried(length) or blocked(length):
                    length = None
            else:
                # A straight line's slope while its root lies in the bracket, else the bracket's secant.
                inside = line is not None and llo <= line["root_m"] <= lhi and not _curved(line)
                other = pair[1] if b == pair[0] else pair[0]
                # Anderson and Björck (1973): each anchor-side read that leaves the far end in place
                # scales its gap by 1 - g_new / g_old, or by 1/2 when that is not positive.
                since = [trials[i][1] for i in read() if i > other and trials[i][1] * trials[other][1] < 0]
                far_gap = trials[other][1]
                for before, after in zip(since, since[1:]):
                    far_gap *= 1 - after / before if after / before < 1 else 0.5
                slope = line["slope_k_per_m"] if inside else (far_gap - gb) / (trials[other][0] - lb)
                length = lb + max(-window, min(window, -gb / slope))
                if not inside and near is not None:
                    # A secant point within the gap's tolerance width of a read trial adds nothing.
                    width = GAP_TOLERANCE * trials[b][2] / abs(slope)
                    if any(abs(trials[i][0] - length) <= width for i in read()):
                        length = lb
                if any(abs(t[0] - length) <= resolution and math.isnan(t[1]) for t in trials):
                    # A Newton point that failed before is moved a quarter of the way to the anchor.
                    length += 0.25 * (lb - length)
                if not llo < length < lhi or tried(length):
                    length = None
            if length is None:
                length = widest(pair, lb)
                if length is None:
                    return ended(f"the gap changes sign between {llo:.6f} and {lhi:.6f} m without nearing 0")
        else:
            b = min(read(), key=lambda i: abs(trials[i][1]))
            lb, gb, _ = trials[b]
            if failed:
                # A step that could not read is halved toward the best trial, or mirrored past it.
                lf = trials[-1][0]
                options = (0.5 * (lb + lf), lb - 0.5 * (lf - lb))
                length = next((x for x in options if low <= x <= high and not tried(x) and not blocked(x)), None)
            else:
                line = _gap_line(trials, lb)
                if line is not None:
                    slope = line["slope_k_per_m"]
                else:
                    nearest = min((i for i in read() if i != b), key=lambda i: abs(trials[i][0] - lb))
                    slope = (trials[nearest][1] - gb) / (trials[nearest][0] - lb)
                aim = -gb / slope if math.isfinite(slope) and slope != 0 else math.nan
                root_line = _slope_line(trials, lb) or line
                if root_line is not None and math.isfinite(aim):
                    # The farther of the Newton point and the line's root when both lie ahead, to cross the root.
                    to_root = root_line["root_m"] - lb
                    aim = max(aim, to_root, key=abs) if aim * to_root > 0 else aim
                if math.isfinite(slope) and slope != 0:
                    step = max(-LENGTH_STEP * start_m, min(LENGTH_STEP * start_m, aim))
                    length = min(high, max(low, lb + step))
                    if any(abs(t[0] - length) <= resolution and math.isnan(t[1]) for t in trials):
                        length += 0.25 * (lb - length)
            if length is None or tried(length):
                untried = [end for end in (low, high) if not tried(end)]
                if not untried:
                    break
                length = untried[0]
        failed = not run(length)
    if bracket() is None:
        values = [trials[i][1] for i in read()]
        if max(values) == min(values):
            return ended(f"the gap did not change across {len(values)} trials ({values[0]:+.2f} K)")
        lengths = [trials[i][0] for i in read()]
        both = low in lengths and high in lengths
        return ended(
            f"the gap kept its sign in {len(values)} trials from {min(lengths):.6f} to {max(lengths):.6f} m"
            + (", both ends of the reach" if both else "")
            + f" (gaps {min(values):+.2f} to {max(values):+.2f} K)"
        )
    return ended(f"no trial came within tolerance of the temperature in {MAX_TRIALS} trials")


def _instrument_fit(
    measurement: Any,
    t0_us: float,
    flight_path_m: float,
    fit_length: bool,
    starts: tuple[float, float, float, float],
    storage: bool,
) -> tuple[Any, bool]:
    """The counts fit of the instrument from t0, the flight path and the pulse's `starts`, and whether it fits R and beta0.

    Without the storage term R is 0 and beta0, which then moves no count, stays at its start. A fit ending with R on a
    bound is refitted without it, kept if converged within `STORAGE_HALF_DEVIANCE` of the first's half count
    deviance, each run weighted as in the first.
    """
    value = nereids.Value

    def fit(t0: float, length: float, pulse: tuple[Any, Any, Any, Any]) -> Any:
        flight_path = value.fitted(length) if fit_length else value.known(length)
        calibration = nereids.Calibration(t0_us=value.fitted(t0), flight_path_m=flight_path, pulse=_pulse(pulse))
        return nereids.fit_counts(measurement, calibration)

    def prompt(t0: float, length: float, alpha0: float, fwhm_squared_us2: float) -> Any:
        pulse = (value.fitted(alpha0), value.known(PULSE_START[1]), value.known(0.0), value.fitted(fwhm_squared_us2))
        return fit(t0, length, pulse)

    if not storage:
        return prompt(t0_us, flight_path_m, starts[0], starts[3]), False
    full = fit(t0_us, flight_path_m, tuple(value.fitted(start) for start in starts))
    if float(full.r) not in (0.0, 1.0):
        return full, True
    without = prompt(float(full.t0_us), float(full.flight_path_m), float(full.alpha[0]), float(full.fwhm_squared_us2))
    if without.converged and _half_deviance_rise(without, full) <= STORAGE_HALF_DEVIANCE:
        return without, False
    return full, True


def _half_deviance_rise(fit: Any, nesting: Any) -> float:
    """How far `fit`'s half count deviance lies above that of `nesting`, the fit it is nested in."""
    # Each run is weighted with the nesting fit's dispersion, the larger model's, as in a quasi-likelihood test.
    rise = 0.0
    for region, at, beside in zip(nesting.regions, fit.half_deviances(nesting), nesting.half_deviances(fit)):
        rise += sum(w * (a - b) for w, a, b in zip(region.likelihood_weights, at, beside))
    return rise


def _calibration(
    fit: Any, foil: dict[str, Any], temperature_k: float, density_sd: float, bins: int, warn: bool, **kept: Any
) -> FoilCalibration:
    """The calibration that `fit` gives, its flight path fitted or known, its storage term fitted or left out.

    `warn` warns of pulled densities.
    """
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
    held = set() if kept["defaults"]["storage_term"] else {"beta0", "r"}
    if not kept["defaults"]["fitted_flight_path"]:
        held.add("flight_path_m")
    quantities = [name for name in values if name not in held]
    names = [f"density[{name}]" for name in foil["names"]] + quantities
    sd, on_bound = _read_fit(fit, names)
    scale = _density_scale(foil["names"], float(temperature_k)) or 1.0
    pulls = _pulls(densities, tuple(scale * n for n in foil["stated"]), density_sd)
    converged = bool(fit.converged)
    instrument = tuple(name for name in quantities if name in _INSTRUMENT)
    covariance = None
    if fit.covariance is not None:
        at = [names.index(name) for name in instrument]
        covariance = np.asarray(fit.covariance, dtype=float)[np.ix_(at, at)]
        if not np.all(np.isfinite(covariance)):
            covariance = None
    kept.setdefault("instrument_names", instrument)
    kept.setdefault("instrument_covariance", covariance)
    return FoilCalibration(
        converged=converged,
        unconverged=fit.unconverged,
        usable=converged and not on_bound and all(v is not None for v in sd.values()),
        values=values,
        sd=sd,
        on_bound=on_bound,
        densities=densities,
        density_pulls=pulls,
        pulled=_warn_pulled("calibration", foil["names"], pulls, 4) if warn else _pulled(foil["names"], pulls),
        temperature_k=float(temperature_k),
        deviance=float(fit.deviance),
        overdispersion=tuple(fitted.overdispersion),
        bins=bins,
        isotopes=foil["isotopes"],
        stated_densities=foil["stated"],
        lattice=foil["lattice"],
        predicted_open=np.asarray(fitted.predicted_open, dtype=float),
        predicted_sample=np.asarray(fitted.predicted_sample, dtype=float),
        **kept,
    )


def calibrate_pooled(
    pair: Pooled,
    material: str,
    thickness_mm: float,
    temperature_k: float,
    *,
    flight_path_m: float = FLIGHT_PATH_M,
    upper_energy_ev: float = UPPER_ENERGY_EV,
    read_upper_energy_ev: float = READ_UPPER_ENERGY_EV,
    density_sd: float = DENSITY_SD,
    flight_path_rule: str = "zero_gap",
    temperature_sd_k: float = 0.0,
    region: FoilRegion | None = None,
) -> FoilCalibration:
    """Fit the instrument to the pooled counts of a reference foil of known temperature.

    A free fit with the temperature held gives t0, the flight path and the pulse.
    The zero-gap rule then holds the flight path where the reference, read as a
    sample, reads its temperature, and refits t0 and the pulse.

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
    read_upper_energy_ev : float
        Highest neutron energy read for a temperature, in eV; above 0 and at
        most `upper_energy_ev`.
    density_sd : float
        Relative sd of the prior on each isotope's areal density.
    flight_path_rule : str
        ``"zero_gap"`` holds the flight path where the reference reads its
        temperature, within ``GAP_TOLERANCE`` sd or twice the gap's scatter;
        ``"fitted"`` keeps the free fit.
    temperature_sd_k : float
        The sd of the reference temperature in K. With the reference reading's sd
        over the flattest slope the trials give, the gap line's root sd, and the
        kept trial's distance from that root, it gives the flight path's sd.
        Must be 0 under ``"fitted"``, which holds the reference temperature exact.
    region : FoilRegion, optional
        The pixels pooled, kept with the result.

    Returns
    -------
    FoilCalibration
        The calibration, usable or not; under the zero-gap rule it is not
        converged when no flight path within ``LENGTH_REACH`` gives that reading.

    Raises
    ------
    ValueError
        If the rule or the reading energy is invalid, an sd is given for the
        reference temperature under the fitted rule, the element has no
        tabulated density or phonon spectrum, a window holds too few bins, or
        the free fit refuses its input.
    """
    if flight_path_rule not in FLIGHT_PATH_RULES:
        raise ValueError(f"flight_path_rule must be one of {FLIGHT_PATH_RULES}, got {flight_path_rule!r}")
    if not (math.isfinite(temperature_sd_k) and temperature_sd_k >= 0):
        raise ValueError(f"the reference temperature's sd must be finite and 0 or more, got {temperature_sd_k}")
    if flight_path_rule == "fitted" and temperature_sd_k > 0:
        raise ValueError(
            f"the fitted rule holds the reference temperature exact; it cannot use an sd of {temperature_sd_k} K"
        )
    if not (math.isfinite(read_upper_energy_ev) and 0 < read_upper_energy_ev <= upper_energy_ev):
        raise ValueError(
            f"the reading energy must be above 0 and at most the fitted {upper_energy_ev:g} eV, got {read_upper_energy_ev}"
        )
    foil = _foil(material, thickness_mm, LIBRARY)
    window = _window(pair, upper_energy_ev, flight_path_m)
    if flight_path_rule == "zero_gap":
        _window(pair, read_upper_energy_ev, flight_path_m)
    value = nereids.Value
    scale = _density_scale(foil["names"], float(temperature_k)) or 1.0
    solid = nereids.Material(
        isotopes=[
            (data, value.measured(scale * n, density_sd * scale * n))
            for data, n in zip(foil["isotopes"], foil["stated"])
        ],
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
    free_fit, storage = _instrument_fit(
        measurement, float(aligned.t0_us), float(aligned.flight_path_m), True, PULSE_START, True
    )
    defaults = {
        "library": LIBRARY,
        "isotopes": foil["names"],
        "isotopes_left_out": foil["left_out"],
        "debye_temperature_k": foil["debye_k"],
        "debye_points": DEBYE_POINTS,
        "density_sd": density_sd,
        "room_temperature_k": ROOM_TEMPERATURE_K,
        "thermal_expansion": THERMAL_EXPANSION.get(material),
        "upper_energy_ev": upper_energy_ev,
        "read_upper_energy_ev": read_upper_energy_ev,
        "flight_path_start_m": flight_path_m,
        "flight_path_rule": flight_path_rule,
        "fitted_flight_path": True,
        "storage_term": storage,
        "pulse_start": PULSE_START,
        "aligned_start": {
            "t0_us": float(aligned.t0_us),
            "flight_path_m": float(aligned.flight_path_m),
            "converged": bool(aligned.converged),
        },
        "pulse_span_ev": PULSE_SPAN_EV,
        "background": "known 0",
        "law": "Poisson with live fractions",
    }
    kept = {"region": region, "chunks": pair.chunks, "temperature_sd_k": float(temperature_sd_k)}
    bins = window.stop - window.start
    fitted_rule = flight_path_rule == "fitted"
    free = _calibration(
        free_fit,
        foil,
        temperature_k,
        density_sd,
        bins,
        fitted_rule,
        defaults=defaults,
        **kept,
    )
    if fitted_rule:
        return free
    search = {
        "gap_tolerance_sd": GAP_TOLERANCE,
        "length_probe": LENGTH_PROBE,
        "length_step": LENGTH_STEP,
        "length_reach": LENGTH_REACH,
        "max_trials": MAX_TRIALS,
    }
    if not free.usable:
        _warn_pulled("calibration", foil["names"], free.density_pulls)
        return dataclasses.replace(
            free,
            converged=False,
            unconverged="the free fit does not fix the instrument:" + _unusable(free),
            defaults={**defaults, **search},
        )
    held_defaults = {
        **defaults,
        **search,
        "fitted_flight_path": False,
        "free_fit": {name: free.values[name] for name in _INSTRUMENT},
    }
    found: dict[float, tuple[FoilCalibration, Reading]] = {}

    def gap_of(length: float) -> tuple[float, float] | str:
        starts = tuple(free.values[name] for name in _INSTRUMENT[2:])
        # The free fit has fitted every bin of both windows, so a ValueError here is the fit's, not the data's.
        try:
            held_fit, held_storage = _instrument_fit(
                measurement, free.values["t0_us"], float(length), False, starts, storage
            )
        except ValueError as error:
            return f"the calibration failed: {error}"
        trial_defaults = {**held_defaults, "storage_term": held_storage}
        trial = _calibration(held_fit, foil, temperature_k, density_sd, bins, False, defaults=trial_defaults, **kept)
        if not trial.usable:
            return "the calibration does not fix the instrument:" + _unusable(trial)
        try:
            reading = _settled_read(trial, pair, None, nuclear=False)
        except ValueError as error:
            return f"the reference reading failed: {error}"
        if not reading.converged or reading.on_bound:
            return f"the reference reading did not converge off its bounds ({reading.unconverged or reading.on_bound})"
        found[length] = (trial, reading)
        return reading.temperature_k - float(temperature_k), reading.sigma_k

    trials, chosen, reason, line = _zero_gap(gap_of, free.values["flight_path_m"])
    if chosen is None:
        _warn_pulled("calibration", foil["names"], free.density_pulls)
        return dataclasses.replace(
            free,
            converged=False,
            usable=False,
            unconverged=f"the flight-path search ended without a zero gap: {reason}",
            defaults={**defaults, **search},
            gap_trials=tuple(trials),
        )
    length, gap, sigma = trials[chosen]
    trial, reading = found[length]
    other = min((t for i, t in enumerate(trials) if i != chosen and math.isfinite(t[1])), key=lambda t: abs(t[0] - length))
    nearby = found[other[0]][0]
    sd = _with_flight_path_share(trial, nearby, foil["names"], _flight_path_sd(trials, chosen, temperature_sd_k))
    _warn_pulled("calibration", foil["names"], trial.density_pulls)
    _warn_pulled("reference reading", foil["names"], reading.density_pulls)
    return dataclasses.replace(
        trial,
        sd=sd,
        usable=trial.usable and sd["flight_path_m"] is not None,
        gap_k=gap,
        gap_trials=tuple(trials),
        reference=reading,
        nearby=nearby,
        gap_line=line,
    )


def _with_flight_path_share(
    trial: FoilCalibration, nearby: FoilCalibration, names: tuple[str, ...], sd_m: float | None
) -> dict[str, float | None]:
    """The held trial's sd of each quantity with the flight path's share added, `sd_m` its sd in m.

    Each quantity's change between the two trials over the change of flight path, times `sd_m`, adds in quadrature.
    """
    sd: dict[str, float | None] = {**trial.sd, "flight_path_m": sd_m}
    if sd_m is None:
        return sd
    step = nearby.values["flight_path_m"] - trial.values["flight_path_m"]
    moved = {name: nearby.values[name] - trial.values[name] for name in trial.values if name != "flight_path_m"}
    moved |= {f"density[{n}]": b - a for n, a, b in zip(names, trial.densities, nearby.densities)}
    for name, change in moved.items():
        if sd.get(name) is not None:
            sd[name] = math.hypot(sd[name], change / step * sd_m)
    return sd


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
    chunks = nereids.fits_run_chunks(str(folder))
    if not chunks:
        raise ValueError(f"{folder} holds no FITS frames")
    # The first chunk, sorted as text, is the one the loader reads when none is named.
    chunk = chunks[0]
    counts, edges, camera = nereids.load_fits_run(str(folder))
    triggers = [float(shutter[2]) for shutter in camera]
    # The run log opens before the camera and closes after it, so it may hold more entries, never fewer.
    if len(charge) < max(triggers):
        raise ValueError(
            f"{log} holds {len(charge)} proton-charge entries for {max(triggers):.0f} camera triggers in {folder}"
        )
    if pulses > min(triggers):
        raise ValueError(f"{log} holds {pulses:.0f} charged pulses for {min(triggers):.0f} camera triggers in {folder}")
    shutters = [(start, end, pulses) for start, end, _ in camera]
    return counts, np.asarray(edges, dtype=float), shutters, total, chunk


def _thermocouple_sd(log: str) -> float:
    """The sd, n - 1 weighted, of the foil thermocouples' time-weighted means over a run, in K."""
    means = []
    for pv in FOIL_THERMOCOUPLES:
        try:
            record = nereids.read_run_log(str(log), pv)
        except (OSError, KeyError, ValueError) as error:
            raise ValueError(f"{log} has no foil thermocouple log {pv}; pass temperature_sd_k") from error
        times, values = np.asarray(record.times, dtype=float), np.asarray(record.values, dtype=float)
        duration = float(record.duration_s)
        if record.n_dropped_corrupt or len(values) == 0 or not np.all(np.isfinite(values)) or not np.all(np.isfinite(times)):
            raise ValueError(f"the log {pv} of {log} is empty or corrupt")
        if not (math.isfinite(duration) and duration > 0) or np.any(np.diff(times) < 0):
            raise ValueError(f"the log {pv} of {log} is out of order or its run has no duration")
        if times[0] > 0:
            raise ValueError(
                f"the log {pv} of {log} starts {times[0]:.3g} s after the run, so its mean misses the start; "
                "pass temperature_sd_k"
            )
        # Each value holds from its time to the next; only the part inside the run, 0 to its duration, counts.
        spans = np.clip(np.append(times[1:], duration), 0.0, duration) - np.clip(times, 0.0, duration)
        if not np.sum(spans) > 0:
            raise ValueError(f"the log {pv} of {log} records nothing during the run")
        means.append(float(np.sum(values * spans) / np.sum(spans)))
    return float(np.std(means, ddof=1))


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


def _bin_triggers(edges: list[float], shutters: Any) -> NDArray[np.float64]:
    """Each bin's triggers: those of the last shutter opening by the bin's left edge, as the live fractions assign them."""
    left = np.asarray(edges[:-1], dtype=float)
    slack = 1e-6 * float(np.min(np.diff(edges)))
    triggers = np.zeros_like(left)
    for start, end, count in shutters:
        # Later shutters overwrite earlier ones, so each bin keeps the last that opened by its left edge.
        triggers[(left >= start - slack) & (left < end)] = float(count)
    return triggers


def _first_hit_live(
    counts: NDArray[np.float64], live: NDArray[np.float64], triggers: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Each pixel's live fraction times the share q/λ of its arrivals that it records.

    A live pixel records a bin with chance q = 1 − e^(−λ) for λ mean arrivals per trigger.
    `counts` and `live` are in (bin, pixel). Raises ValueError when a pixel's λ in a bin exceeds
    MAX_ARRIVALS_PER_TRIGGER.
    """
    exposed = triggers[:, None] * live
    q = np.minimum(np.divide(counts, exposed, out=np.zeros_like(counts), where=exposed > 0), 1.0)
    with np.errstate(divide="ignore"):
        arrivals = -np.log1p(-q)
    if np.any(arrivals > MAX_ARRIVALS_PER_TRIGGER):
        bin_index, pixel = np.unravel_index(int(np.argmax(arrivals)), arrivals.shape)
        raise ValueError(
            f"pixel {pixel} of the region holds {float(arrivals[bin_index, pixel]):.3g} mean arrivals per trigger in "
            f"bin {bin_index}, above the {MAX_ARRIVALS_PER_TRIGGER} that pooled first-hit counts represent; fit its pixels singly"
        )
    return live * np.divide(q, arrivals, out=np.ones_like(q), where=arrivals > 0)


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
        live = np.array(nereids.live_fractions(cut, edges, shutters), dtype=float)
        live[:, inside] = _first_hit_live(cut[:, inside], live[:, inside], _bin_triggers(edges, shutters))
        # Σ C / Σ (C / (L q/λ)) is the region's counts over its arrivals.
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
    flight_path_rule: str = "zero_gap",
    temperature_sd_k: float | None = None,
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
    flight_path_rule : str
        ``"zero_gap"`` holds the flight path where the reference reads its
        temperature; ``"fitted"`` keeps the free fit.
    temperature_sd_k : float, optional
        The sd of the reference temperature in K. None takes, under the zero-gap
        rule, the sd, n - 1 weighted, of the time-weighted means over the run of
        the reference run's foil thermocouple logs, `FOIL_THERMOCOUPLES`.

    Returns
    -------
    FoilCalibration
        The fit, usable or not.

    Raises
    ------
    ValueError
        If the runs cannot be pooled, a foil thermocouple log is missing while
        `temperature_sd_k` is None, or :func:`calibrate_pooled` refuses.
    """
    if temperature_sd_k is None:
        temperature_sd_k = _thermocouple_sd(sample[1]) if flight_path_rule == "zero_gap" else 0.0
    pair, found = pool(sample, open_beam, region)
    return calibrate_pooled(
        pair,
        material,
        thickness_mm,
        temperature_k,
        flight_path_m=flight_path_m,
        flight_path_rule=flight_path_rule,
        temperature_sd_k=temperature_sd_k,
        region=found,
    )


def read_temperature(
    calibration: FoilCalibration,
    sample: tuple[str, str],
    open_beam: tuple[str, str],
    *,
    region: NDArray[np.bool_] | None = None,
) -> Reading:
    """Read the foil's temperature from a raw sample pair with the calibrated instrument.

    The sd adds the fit's, the File 32 resonance covariance where `nuclear_data_included`
    says so (`nuclear_data_note` names what is left out), the calibration's instrument
    covariance, and under the zero-gap rule the flight path's. Model errors are not in it.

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

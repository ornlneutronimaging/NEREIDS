"""Foil temperatures from resonance counts, with the instrument calibrated on a reference run."""

from __future__ import annotations

import dataclasses
import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

import nereids

from . import nereids as _native
from ._region import FoilRegion, _bits, foil_region

# Evaluated nuclear data library of the resonance parameters.
LIBRARY = "jendl5"
# Highest neutron energy fitted, in eV.
UPPER_ENERGY_EV: float = _native._UPPER_ENERGY_EV
# Highest neutron energy read, in eV: Doppler sensitivity sits below it; above ~95 eV the April Ta foil reads T far low.
READ_UPPER_ENERGY_EV: float = _native._READ_UPPER_ENERGY_EV
# DASlogs PVs of the foil thermocouples of the VENUS furnace, in degrees C.
FOIL_THERMOCOUPLES = tuple(f"BL10:CS:GenIO2:E1262:TC{i}User" for i in range(4))
# Rules for the calibrated flight path: held where the reference reads its temperature, or fitted.
FLIGHT_PATH_RULES: tuple[str, ...] = tuple(_native._FLIGHT_PATH_RULES)
# Largest reference gap accepted, in sd of the reference's reading.
GAP_TOLERANCE: float = _native._GAP_TOLERANCE
# First step of the flight-path search, relative to the freely fitted flight path.
LENGTH_PROBE: float = _native._LENGTH_PROBE
# Largest secant step of the search, relative.
LENGTH_STEP: float = _native._LENGTH_STEP
# Farthest the search goes from the freely fitted flight path, relative.
LENGTH_REACH: float = _native._LENGTH_REACH
# Narrowest bracket of the search, relative.
LENGTH_RESOLUTION: float = _native._LENGTH_RESOLUTION
# Most trial calibrations of the search.
MAX_TRIALS: int = _native._MAX_TRIALS
# Half-width, in m, about the bracket's anchor of the trials whose straight line gives the gap's slope, root and noise.
GAP_LINE_HALF_WIDTH_M: float = _native._GAP_LINE_HALF_WIDTH_M
# A trial is within tolerance when its gap is at most this many times the line's scatter.
GAP_NOISE_FACTOR: float = _native._GAP_NOISE_FACTOR
# Fewest trials whose scatter about the line sets the noise tolerance, two more than a parabola's coefficients.
GAP_NOISE_TRIALS: int = _native._GAP_NOISE_TRIALS
# 0.90 quantiles of F(1, n − 3) for n = 4..10 trials: above it a parabola explains the scatter better than a line.
GAP_CURVATURE_F: tuple[float, ...] = tuple(_native._GAP_CURVATURE_F)
# 0.999 quantiles of the same F: a gap's slope line drops trials only for curvature beyond chance in its noise.
GAP_SLOPE_CURVATURE_F: tuple[float, ...] = tuple(_native._GAP_SLOPE_CURVATURE_F)
# Start of the fitted flight path in m, the VENUS nominal of NEREIDS.
FLIGHT_PATH_M = 25.0
# Starts of the fitted alpha0 and beta0 in 1/(us eV^0.5), of R, and of h squared in us squared.
PULSE_START: tuple[float, ...] = tuple(_native._PULSE_START)
# Energy span of the pulse's storage fraction, in eV.
PULSE_SPAN_EV = _native._PULSE_SPAN_EV
# Half-deviance rise allowed when a fit with R on a bound drops the storage term:
# half the 0.90 quantile of chi-squared with 2 degrees of freedom, those of R and beta0.
STORAGE_HALF_DEVIANCE: float = _native._STORAGE_HALF_DEVIANCE
# Relative sd of the areal density: an assumed 10 % thickness tolerance, taken as uniform.
DENSITY_SD: float = _native._DENSITY_SD
# Least natural abundance of an isotope that is fitted.
MIN_ABUNDANCE: float = _native._MIN_ABUNDANCE
# Values of the Debye phonon spectrum.
DEBYE_POINTS: int = _native._DEBYE_POINTS
# Pull of a measured quantity, in prior sd, above which the result warns.
PULL_WARNING = _native._PULL_WARNING
# Fewest time bins of a window that is fitted.
MIN_BINS = _native._MIN_BINS
# Relative margin on each side of a reading's window within which resonances carry their File 32 covariance.
COVARIANCE_MARGIN = _native._COVARIANCE_MARGIN
# Temperature in K of the tabulated density and the stated thickness.
ROOM_TEMPERATURE_K = _native._ROOM_TEMPERATURE_K
# Change of the density prior's scale, relative, below which a reading is not read again at its own temperature.
PRIOR_SCALE_TOLERANCE = _native._PRIOR_SCALE_TOLERANCE
# Most mean arrivals per pixel per trigger in one bin that pooled counts take; there a pixel records 0.975
# of its arrivals, and pooling gives every pixel the region's mean fraction.
MAX_ARRIVALS_PER_TRIGGER: float = _native._MAX_ARRIVALS_PER_TRIGGER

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
    plan = _native._foil_plan(material, thickness_mm)
    return {
        "material": material,
        "z": plan["z"],
        "isotopes": tuple(nereids.load_endf(z, a, library=library) for z, a in plan["isotopes"]),
        "stated": plan["stated"],
        "names": plan["names"],
        "left_out": plan["left_out"],
        "debye_k": plan["debye_k"],
        "lattice": nereids.PhononSpectrum.debye(plan["debye_k"], DEBYE_POINTS),
    }


def _window(pair: Pooled, upper_energy_ev: float, flight_path_m: float) -> slice:
    first, bins = _native._window(pair, upper_energy_ev, flight_path_m)
    return slice(first, bins)


def _density_scale(names: tuple[str, ...], temperature_k: float) -> float | None:
    """Areal density at `temperature_k` over that at ROOM_TEMPERATURE_K, ((1 + e(T_room)) / (1 + e(T)))^2.

    `e` is the element's linear expansion; None when the element of `names` has no tabulated law.
    """
    scale: float | None = _native._density_scale(list(names), float(temperature_k))
    return scale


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
    line: dict[str, float] | None = _native._gap_line(trials, center_m, half_width_m)
    return line


def _curved(line: dict[str, float], quantiles: tuple[float, ...] = GAP_CURVATURE_F) -> bool:
    """Whether a parabola fits `line`'s trials better than the line, above the F quantiles for n = 4..10 trials."""
    curved: bool = _native._curved(int(line["trials"]), line["curvature_f"], list(quantiles))
    return curved


def _slope_line(trials: list[tuple[float, float, float]], length: float) -> dict[str, float] | None:
    """The line giving the gap's slope at `length`: through the most read trials nearest it not decisively curved.

    None when no such line has three trials.
    """
    line: dict[str, float] | None = _native._slope_line(trials, length)
    return line


def _gap_slope(trials: list[tuple[float, float, float]], chosen: int) -> float:
    """The gap's slope at the kept trial in K/m: its slope line's, else the secant to the nearest other read trial."""
    slope: float = _native._gap_slope(trials, chosen)
    return slope


def _flight_path_sd(trials: list[tuple[float, float, float]], chosen: int, temperature_sd_k: float) -> float | None:
    """The flight path's sd in m at the kept trial; None for a flat gap.

    The kept reading's sd with `temperature_sd_k`, over the gap's slope, combined with the slope line's root sd
    and the kept trial's distance from that root.
    """
    sd: float | None = _native._flight_path_sd(trials, chosen, temperature_sd_k)
    return sd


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
    trials, chosen, reason, line = _native._zero_gap(gap_of, start_m)
    return trials, chosen, reason, line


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
    return _calibrate_pooled(
        pair,
        material,
        thickness_mm,
        temperature_k,
        flight_path_m=flight_path_m,
        upper_energy_ev=upper_energy_ev,
        read_upper_energy_ev=read_upper_energy_ev,
        density_sd=density_sd,
        flight_path_rule=flight_path_rule,
        temperature_sd_k=temperature_sd_k,
        region=region,
    )


def _calibrate_pooled(
    pair: Pooled,
    material: str,
    thickness_mm: float,
    temperature_k: float,
    *,
    flight_path_m: float,
    upper_energy_ev: float,
    read_upper_energy_ev: float,
    density_sd: float,
    flight_path_rule: str,
    temperature_sd_k: float,
    region: FoilRegion | None,
    search_start_m: float | None = None,
) -> FoilCalibration:
    """The calibration of `calibrate_pooled`; `search_start_m` starts the zero-gap search there, None at the free fit's flight path."""
    # The rules are checked before the evaluations are fetched.
    _native._check_rules(flight_path_rule, temperature_sd_k, read_upper_energy_ev, upper_energy_ev, search_start_m)
    foil = _foil(material, thickness_mm, LIBRARY)
    fields = _native._calibrate_pooled(
        pair,
        foil,
        LIBRARY,
        temperature_k,
        flight_path_m,
        upper_energy_ev,
        read_upper_energy_ev,
        density_sd,
        flight_path_rule,
        temperature_sd_k,
        search_start_m,
    )
    calibration = _calibration_of(fields, foil, region)
    _warn_pulled("calibration", foil["names"], calibration.density_pulls, 4)
    if calibration.reference is not None:
        _warn_pulled("reference reading", foil["names"], calibration.reference.density_pulls, 4)
    return calibration


def _calibration_of(fields: dict[str, Any], foil: dict[str, Any], region: FoilRegion | None) -> FoilCalibration:
    """The calibration of the core's `fields`, with the foil's isotopes and lattice and the region given."""
    nearby, reference = fields["nearby"], fields["reference"]
    held = {"isotopes": foil["isotopes"], "lattice": foil["lattice"], "region": region}
    return FoilCalibration(
        **{
            **fields,
            **held,
            "nearby": None if nearby is None else _calibration_of(nearby, foil, region),
            "reference": None if reference is None else Reading(**reference),
        }
    )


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
    _require_usable(calibration)
    held = _held(calibration)
    _readable(calibration, pair, held)
    nearby, sd_m = calibration.nearby, calibration.sd.get("flight_path_m")
    names, covariance = calibration.instrument_names, calibration.instrument_covariance
    fields = _native._read_pooled(
        held,
        pair,
        _evaluations(calibration),
        # The core reads the covariance in place, which needs float64 values at aligned addresses.
        None if covariance is None or not names else (list(names), np.require(covariance, dtype=np.float64, requirements="A")),
        None if nearby is None or sd_m is None else (_held(nearby), sd_m),
    )
    reading = Reading(**{**fields, "region": region})
    _warn_pulled("reading", calibration.defaults["isotopes"], reading.density_pulls, 3)
    return reading


def _settled_read(calibration: FoilCalibration, pair: Pooled, region: FoilRegion | None, *, nuclear: bool) -> Reading:
    """A reading whose density priors are expanded to its own temperature, within PRIOR_SCALE_TOLERANCE.

    The pair is read with the priors at the calibration's temperature, and read again at the reading's
    own temperature when that moves the priors' scale by more than PRIOR_SCALE_TOLERANCE.
    """
    _require_usable(calibration)
    held = _held(calibration)
    if nuclear:
        _readable(calibration, pair, held)
    else:
        _window(pair, held["read_upper_energy_ev"], held["window_flight_path_m"])
    fields = _native._settled_read(held, pair, _evaluations(calibration) if nuclear else None)
    return Reading(**{**fields, "region": region})


def _readable(calibration: FoilCalibration, pair: Pooled, held: dict[str, Any]) -> None:
    """Refuse a pair whose window or energy grid the calibration cannot read, before an evaluation is fetched."""
    window = _window(pair, held["read_upper_energy_ev"], held["window_flight_path_m"])
    known, values = nereids.Value.known, calibration.values
    instrument = nereids.Calibration(
        t0_us=known(values["t0_us"]),
        flight_path_m=known(values["flight_path_m"]),
        pulse=_pulse(tuple(known(values[name]) for name in _INSTRUMENT[2:])),
    )
    edges = np.asarray(pair.time_edges_us, dtype=float)[window.start : window.stop + 1]
    nereids.grid_energy_span([float(t) for t in edges], instrument)


def _held(calibration: FoilCalibration) -> dict[str, Any]:
    """What a reading holds of a calibration, as the core takes it."""
    settings = calibration.defaults
    return {
        "values": calibration.values,
        "temperature_k": calibration.temperature_k,
        "names": settings["isotopes"],
        "isotopes": calibration.isotopes,
        "stated_densities": calibration.stated_densities,
        "lattice": calibration.lattice,
        "library": settings["library"],
        "density_sd": settings["density_sd"],
        "read_upper_energy_ev": settings.get("read_upper_energy_ev", settings["upper_energy_ev"]),
        "window_flight_path_m": settings["flight_path_start_m"],
        "unusable": None if calibration.usable else _unusable(calibration),
    }


def _evaluations(calibration: FoilCalibration) -> list[tuple[bool, str]]:
    """Each isotope's evaluation file as (True, its text), or (False, why none can be named), for its File 32."""
    found = []
    for data in calibration.isotopes:
        try:
            found.append((True, _native._endf_text(data, calibration.defaults["library"])))
        except ValueError as error:
            found.append((False, str(error)))
    return found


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


def _pooled(pair: _Pair, mask: NDArray[np.bool_]) -> Pooled:
    """The counts and live fractions of the masked pixels, bad pixels left out."""
    return Pooled(
        **_native._pooled(
            # The core reads float64 counts in place, which needs them at aligned addresses.
            np.require(pair.sample_counts, requirements="A"),
            np.require(pair.open_counts, requirements="A"),
            [float(v) for v in pair.time_edges_us],
            pair.sample_shutters,
            pair.open_shutters,
            pair.charge_ratio,
            _bits(pair.bad),
            _bits(mask),
            pair.chunks,
        )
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

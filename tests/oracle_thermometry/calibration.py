"""The calibration of the instrument on a reference foil in Python: the reference of the calibration parity case."""

from __future__ import annotations

import dataclasses
import math
import sys
from collections.abc import Callable
from typing import Any

import numpy as np

import nereids
from nereids import nereids as _native
from nereids.thermometry import FoilCalibration, FoilRegion, Pooled, Reading

from .reading import (
    _INSTRUMENT,
    PULSE_SPAN_EV,
    ROOM_TEMPERATURE_K,
    THERMAL_EXPANSION,
    _density_scale,
    _measurement,
    _pulled,
    _pulls,
    _pulse,
    _read_fit,
    _settled_read,
    _unusable,
    _warn_pulled,
    _window,
)

# Evaluated nuclear data library of the resonance parameters.
LIBRARY = "jendl5"
# Highest neutron energy fitted, in eV.
UPPER_ENERGY_EV = 200.0
# Highest neutron energy read, in eV: Doppler sensitivity sits below it; above ~95 eV the April Ta foil reads T far low.
READ_UPPER_ENERGY_EV = 44.0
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
# Intervals of the first capped beam tried when a free fit is restarted: the open-beam ladder's first rung.
START_BEAM_INTERVALS = 1
# Half-deviance rise allowed when a fit with R on a bound drops the storage term:
# half the 0.90 quantile of chi-squared with 2 degrees of freedom, those of R and beta0.
STORAGE_HALF_DEVIANCE = math.log(10.0)
# Relative sd of the areal density: an assumed 10 % thickness tolerance, taken as uniform.
DENSITY_SD = 0.1 / math.sqrt(3.0)
# Least natural abundance of an isotope that is fitted.
MIN_ABUNDANCE = 1e-3
# Values of the Debye phonon spectrum.
DEBYE_POINTS = 1000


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


def _fixes_the_instrument(fit: Any) -> bool:
    """Whether `fit` converged off every bound with a finite positive variance for each fitted quantity."""
    if not fit.converged or any(fit.on_bound) or fit.covariance is None:
        return False
    variances = np.diag(np.asarray(fit.covariance, dtype=float))
    return len(variances) == len(fit.on_bound) and bool(np.all(np.isfinite(variances) & (variances > 0)))


def _restarted(measurement: Any, aligned: Any, finest: int) -> tuple[Any, bool, int] | None:
    """The free fit from where the coarsest capped beam whose fit fixes the instrument places it, and that beam's intervals.

    Beams of at most `START_BEAM_INTERVALS` intervals, doubling, are fitted with `aligned` as their start while
    coarser than `finest`. A capped fit that is refused, or does not fix the instrument, gives no start. None if none
    gives one or the free fit is refused.
    """
    value = nereids.Value
    calibration = nereids.Calibration(
        t0_us=value.fitted(float(aligned.t0_us)),
        flight_path_m=value.fitted(float(aligned.flight_path_m)),
        pulse=_pulse(tuple(value.fitted(start) for start in PULSE_START)),
    )
    intervals = START_BEAM_INTERVALS
    while True:
        if intervals >= finest:
            return None
        try:
            capped = _native._fit_counts_with_beam_at_most(measurement, calibration, intervals)
        except Exception:  # noqa: BLE001
            capped = None
        if capped is not None and _fixes_the_instrument(capped):
            break
        intervals *= 2
    starts = (float(capped.alpha[0]), float(capped.beta[0]), float(capped.r), float(capped.fwhm_squared_us2))
    try:
        fit, storage = _instrument_fit(
            measurement, float(capped.t0_us), float(capped.flight_path_m), True, starts, True
        )
    except Exception:  # noqa: BLE001
        return None
    return fit, storage, intervals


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

        Only a free fit that is unconverged, on a bound or without an sd is
        restarted, from the coarsest capped beam whose fit has none of these. The
        restart is kept only if it has none; no deviances are compared.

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
    restart_beam_intervals = None
    if not _fixes_the_instrument(free_fit):
        # Only a restart that fixes the instrument replaces a free fit that does not; no deviances are compared.
        restart = _restarted(measurement, aligned, int(free_fit.regions[0].beam.intervals))
        if restart is not None and _fixes_the_instrument(restart[0]):
            free_fit, storage, restart_beam_intervals = restart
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
        "restart_beam_intervals": restart_beam_intervals,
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

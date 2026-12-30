"""Measure temperatures of one Debye solid across paired counts runs."""

from dataclasses import dataclass
from math import hypot

import numpy as np

from . import analysis as a
from . import nereids as _native
from .solver_errors import CountsDidNotConverge, CountsPreOriginLimitError


@dataclass(frozen=True)
class Spectrum:
    data: a.Dataset
    background: a.DetectorBackground
    index: int
    shapes: np.ndarray
    flight_path_m: a.Param
    t0_us: a.Param
    window_ev: tuple


@dataclass(frozen=True)
class Calibration:
    reference: Spectrum
    report: a.CalibrationReport
    material: tuple
    debye_k: float
    lines: tuple
    probes: tuple
    note: str


@dataclass(frozen=True)
class Reading:
    sample_k: float
    error_k: float | None
    interval_k: tuple | None
    note: str
    fit: a.FitReport
    conversion: object
    effective_errors_k: dict


def _blocks(image, block):
    n, rows, cols = image.shape
    if not n or np.ma.isMaskedArray(image):
        raise a._input("Supply unmasked count images divisible into whole square blocks.")
    out = np.empty((n, rows // block, cols // block))
    for start in range(0, n, 16):
        chunk = np.asarray(image[start:start + 16])
        if (chunk.dtype.kind not in "iuf" or not np.isfinite(chunk).all() or
                (chunk < 0).any() or (chunk.dtype.kind == "f" and (chunk != np.floor(chunk)).any()) or
                chunk.max() > 2**53 // (rows * cols)):
            raise a._input("Supply finite nonnegative whole counts that sum exactly in double precision.")
        out[start:start + 16] = chunk.reshape(
            len(chunk), rows // block, block, cols // block, block
        ).sum((2, 4), dtype=float)
    return out


def spectra(pairs, *, block, pixel_pitch_mm, margin, depth_mm, energy_exponent,
            flight_path_m, t0_us, window_ev):
    """Pool a detector return across runs and sum one foil spectrum per pair.

    Each pair supplies sample, open, sample edges, open edges, exposure ratio,
    empty mask and foil mask. Use boolean block masks, margins in blocks, pixel pitch
    before summing, and Param values for flight path and time origin.
    """
    if not isinstance(block, (int, np.integer)) or isinstance(block, bool) or block < 1:
        raise a._input("Supply a positive integer block width.")
    block = int(block)
    samples, opens, ratios, clear, regions = [], [], [], [], []
    for sample, beam, edges, open_edges, ratio, empty, region in pairs:
        _native.require_matching_edges(edges, open_edges)
        if not samples:
            axis = np.ascontiguousarray(edges, dtype=float).copy()
        _native.require_matching_edges(axis, edges)
        empty, region = np.asanyarray(empty), np.asanyarray(region)
        if (empty.ndim != 2 or region.shape != empty.shape or not empty.size or
                (clear and clear[0].shape != empty.shape) or sample.shape != beam.shape or
                sample.shape != (len(axis) - 1, *(block * x for x in empty.shape))):
            raise a._input("Check the image shape, block masks and time edges for each pair.")
        if not empty.any() or not region.any():
            area = "empty" if not empty.any() else "foil"
            raise a._input(f"Pair {len(clear) + 1} has no blocks in the {area} mask.")
        samples.append(_blocks(sample, block))
        opens.append(_blocks(beam, block))
        ratios.append(ratio)
        clear.append(empty.copy())
        regions.append(region.copy())
    if not samples:
        raise a._input("Supply a reference and sample pairs.")
    geometry = dict(flight_path_m=flight_path_m.start, t0_us=t0_us.start)
    energies = _native.tof_to_energy_centers(axis, flight_path_m.start, delay_us=t0_us.start)[::-1]
    lo, hi = window_ev
    indices = np.flatnonzero((energies >= lo) & (energies <= hi))
    if not len(indices) or not 0 < lo <= hi < np.inf:
        raise a._input("Supply a positive energy window containing measured bins.")
    # Freeze the same measured bins for calibration, sample and uncertainty probes.
    start, stop = indices[0], indices[-1] + 1
    bg = a.detector_background(samples, opens, axis, ratios, clear, regions,
                               pixel_pitch_mm=pixel_pitch_mm * block, depth_mm=depth_mm,
                               energy_exponent=energy_exponent, margin=margin, **geometry)
    result = []
    for i, mask in enumerate(regions):
        s, o = (cube[start:stop, mask].sum(1) for cube in (samples[i], opens[i]))
        data = a.Dataset.counts(s, o, axis[start:stop + 1], exposure_ratio=ratios[i], **geometry)
        shapes = np.asarray(bg.background_shapes[i])[:, start:stop] * mask.sum()
        result.append(Spectrum(data, bg, i, shapes, flight_path_m, t0_us, (lo, hi)))
    return result


def _shift(calibration, step):
    record = calibration.as_dict()
    values = np.asarray(record["values"]) + step
    record["values"] = values.tolist()
    pulse = record.get("moderator")
    for role, value in zip(record["covariance_roles"], record["values"], strict=True):
        if role in ("TimeZero", "FlightPath"):
            record["t0_us" if role == "TimeZero" else "flight_path_m"] = value
        elif role in ("AlphaSqrt", "AlphaConstant"):
            pulse[0][1][int(role == "AlphaConstant")] = value
        elif role == "StorageFraction":
            pulse[2][1][0] = value
        elif role in ("Beta", "BurstSigma", "ChannelFwhm"):
            pulse[{"Beta": 1, "BurstSigma": 3, "ChannelFwhm": 4}[role]] = value
        elif role in ("TimingWidth", "PathWidth", "DecayTime"):
            record["gaussian"][("TimingWidth", "PathWidth", "DecayTime").index(role)] = value
        else:
            raise ValueError(f"Cannot propagate {role}. Supply a measured response or moderator.")
    return a.Calibration.from_dict(record)


def _check_bounds(report, label):
    if report.bound_parameters:
        cal = report.calibration
        bounds = dict(zip(cal.covariance_roles, cal.active_bounds, strict=True))
        bounds.update((d.name, d.bound.lower()) for d in report.reference_densities)
        names = [f"{name} ({bounds[name]})" if name in bounds else name for name in report.bound_parameters]
        raise ValueError(f"{label} at a bound on " + ", ".join(names))


def _probes(report, background, solve, reference_k, error):
    _check_bounds(report, "Calibration")
    cal = report.calibration
    cov = np.asarray(cal.covariance, dtype=float)
    if not cov.size or not np.isfinite(cov).all():
        raise ValueError("Missing calibration covariance")
    if not report.degrees_of_freedom:
        raise ValueError("No residual degrees of freedom in the calibration")
    scale = max(1., report.statistic / report.degrees_of_freedom)
    for direction in np.linalg.cholesky(cov * scale).T:
        yield "calibration", [(_shift(cal, sign * direction), 1.) for sign in (-1, 1)]
    if background.strength <= background.standard_error:
        raise ValueError("The detector strength interval reaches zero")
    for name, dt, ds in (("reference", error, 0.),
                         ("strength", 0., background.standard_error / background.strength)):
        if not dt and not ds:
            continue
        pair = []
        for sign in (-1, 1):
            scale = 1. + sign * ds
            shifted = solve(reference_k + sign * dt, scale, name)
            _check_bounds(shifted, f"{name} probe")
            if shifted.termination != "stationary":
                raise ValueError(f"The {name} calibration probe was not stationary ({shifted.termination}).")
            pair.append((shifted.calibration, scale))
        yield name, pair


def _free_pulse(instrument):
    pulse = a._plain(instrument)
    if not isinstance(pulse, dict):
        return False
    params = (pulse.get("Gaussian") or pulse.get("Moderator", {}).get("shape")
              or pulse.get("Tabulated", {}).get("width", ()))
    return any("Free" in param for param in params)


def calibrate(reference, material, density, *, instrument, debye_k,
              reference_k, reference_error_k):
    """Calibrate on a known sample temperature and prepare shared uncertainty probes.

    Supply a known or finitely bounded density Param in atoms/barn,
    one standard error in kelvin and a loaded isotope or isotope group.
    Use the same solid for all runs.
    """
    if not np.isfinite(reference_error_k) or reference_error_k < 0:
        raise a._input("Supply a finite nonnegative reference temperature error in kelvin.")
    group = ((material, density.start),)
    lo, hi = reference.window_ev
    lines = tuple(line for isotope in a._isotopes(group)
                  for line in _native._resolved_poles(isotope) if lo <= line[0] <= hi)
    data = reference.data
    settings = a.defaults.calibration(data, group)
    settings.instrument = instrument
    settings.flight_path_m = reference.flight_path_m
    settings.time_zero_us = reference.t0_us
    settings.reference.densities = [density]
    pixel = a.Selection.pixel(0, 0)

    def solve(t, scale, probe=None):
        settings.reference.temperature_k = _native._effective_temperature(t, debye_k)
        settings.background_shapes = reference.shapes * scale
        try:
            return a.calibrate(data, pixel, group, settings)
        except (CountsDidNotConverge, CountsPreOriginLimitError) as exc:
            if getattr(exc, "cancelled", False):
                raise
            limit = isinstance(exc, CountsPreOriginLimitError) or getattr(exc, "omission_limit_reached", False)
            reason = "reached the pre-origin limit" if limit else "did not converge"
            if probe:
                raise ValueError(f"The {probe} refit {reason}.") from None
            advice = "Check the masks first, then the starting pulse." if _free_pulse(instrument) else "Check the masks."
            exc.message = exc.summary = exc.detail = f"Calibration {reason}. {advice}"
            exc.args = (exc.message,)
            raise exc from None

    a.sample_temperature(_native._effective_temperature(reference_k, debye_k), debye_k, lines)
    report = solve(reference_k, 1.)
    try:
        probes = tuple(_probes(report, reference.background, solve, reference_k, reference_error_k))
        note = ""
    except (ValueError, a.AnalysisError, np.linalg.LinAlgError) as exc:
        probes, note = (), f"Error estimate failed. No combined interval. {exc}"
    return Calibration(reference, report, group, debye_k, lines, probes, note)


def _temperature(fit, probe=None):
    if probe and fit.termination_code != "stationary":
        raise ValueError(f"The {probe} reading probe was not stationary ({fit.termination_code}).")
    estimate = next(e for e in fit.estimates if e.name == "temperature")
    limits = [e.name for e in fit.estimates if e.bound in ("Lower", "Upper")]
    if limits or estimate.standard_error is None:
        raise ValueError("Sample fit at a bound or undetermined. " + ", ".join(limits))
    return estimate.value


def read(run, calibration, *, temperature):
    """Read a sample temperature and an approximate one-standard-error interval in kelvin.

    The interval omits shared model bias. Check the Debye caution, fit,
    effective error components and note. A missing interval means the
    combined error could not be estimated.
    """
    if run.background is not calibration.reference.background or run.index == calibration.reference.index:
        raise a._input("Use another pair from the same spectra call as the reference.")
    settings = a.defaults.fit(run.data, calibration.material)
    if not temperature.vary:
        raise a._input("Supply a free effective temperature in kelvin.")
    settings.spectrum.temperature = temperature

    def solve(cal, scale):
        settings.background_shapes = run.shapes * scale
        return a.fit(run.data, a.Selection.pixel(0, 0), calibration.material, settings, calibration=cal)

    cal = calibration.report.calibration
    fit = solve(cal, 1.)
    t = _temperature(fit)

    def convert(value):
        return a.sample_temperature(value, calibration.debye_k, calibration.lines)

    sample = convert(t)
    sensitivity = fit.counts.sensitivity
    energy = _native.tof_to_energy_centers(run.data.axis.values, cal.flight_path_m, cal.t0_us)[::-1]
    for dip in sensitivity.dip_temperatures:
        dip.energy_ev = float(energy[dip.bin])
    scatter = sensitivity.temperature_error_with_scatter
    errors = dict(scatter=scatter, calibration=0., reference=0., strength=0.)
    note = calibration.note
    interval = error = None
    if scatter is None:
        note += " Too few informative dips or singular dip contrast. No combined interval."
    if not note:
        try:
            for name, pair in calibration.probes:
                low, high = (_temperature(solve(*probe), name) for probe in pair)
                errors[name] = hypot(errors[name], (high - low) / 2)
            width = hypot(*errors.values())
            lower = t - width
            if lower <= 0.375 * calibration.debye_k:
                note = "The interval reaches the Debye floor and has no positive lower bound."
            interval = (None if note else convert(lower).sample_k, convert(t + width).sample_k)
            if not note:
                error = (interval[1] - interval[0]) / 2
        except (ValueError, a.AnalysisError) as exc:
            note = f"Error estimate failed. No combined interval. {exc}"
    if interval is None:
        errors = dict(scatter=scatter)
    ref = calibration.report
    if ref.termination != "stationary":
        note += f" Calibration was not stationary ({ref.termination})."
    if fit.termination_code != "stationary":
        note += f" Sample fit was not stationary ({fit.termination_code})."
    if (fit.degrees_of_freedom and ref.degrees_of_freedom and
            fit.statistic / fit.degrees_of_freedom > 2 * ref.statistic / ref.degrees_of_freedom):
        note += " Run deviance per degree of freedom exceeds twice the reference's. Check the masks and setup."
    return Reading(sample.sample_k, error, interval, note.strip(), fit, sample, errors)

"""Measure temperatures of one Debye solid across paired counts runs.

Editing returned diagnostics does not change the spectra or calibration
used for later readings.
"""

from dataclasses import dataclass, field

import numpy as np

from . import analysis as a
from . import nereids as _native


@dataclass(frozen=True)
class Spectrum:
    data: a.Dataset
    background: a.DetectorBackground
    index: int
    shapes: np.ndarray
    flight_path_m: a.Param
    t0_us: a.Param
    window_ev: tuple
    _run: object = field(default=None, repr=False, compare=False, kw_only=True)


@dataclass(frozen=True)
class Calibration:
    reference: Spectrum
    report: a.CalibrationReport
    material: tuple
    debye_k: float
    lines: tuple
    probes: tuple
    note: str
    _thermometer: object = field(default=None, repr=False, compare=False, kw_only=True)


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
        raise a._input(a._policy["image_input"])
    out = np.empty((n, rows // block, cols // block))
    for start in range(0, n, 16):
        chunk = np.asarray(image[start:start + 16])
        if chunk.dtype.kind not in "iuf":
            raise a._input(a._policy["counts_input"])
        _native._block_sums(np.asarray(chunk, dtype=float), block, out[start:start + 16])
    return out


def _pairs(pairs, block, flight_path_m, t0_us):
    if not isinstance(block, (int, np.integer)) or isinstance(block, bool) or block < 1:
        raise a._input(a._policy["block_input"])
    block = int(block)
    data, masks, ratios = [], [], []
    geometry = dict(flight_path_m=flight_path_m.start, t0_us=t0_us.start)
    for sample, beam, edges, open_edges, ratio, empty, region in pairs:
        _native.require_matching_edges(edges, open_edges)
        if not data:
            axis = np.ascontiguousarray(edges, dtype=float).copy()
        try:
            _native.require_matching_edges(axis, edges)
        except _native.EdgeMismatchError:
            raise _native.EdgeMismatchError(
                f"Pair {len(data) + 1} has different time edges from pair 1. Supply matching time edges."
            ) from None
        empty, region = np.asanyarray(empty), np.asanyarray(region)
        if (empty.ndim != 2 or region.shape != empty.shape or not empty.size or
                (masks and masks[0][0].shape != empty.shape) or sample.shape != beam.shape or
                sample.shape != (len(axis) - 1, *(block * x for x in empty.shape))):
            raise a._input(a._policy["shape_input"])
        if any(m.dtype != bool or np.ma.isMaskedArray(m) for m in (empty, region)):
            raise a._input("Supply unmasked boolean arrays for the empty area and region.")
        data.append(a.Dataset.counts(_blocks(sample, block), _blocks(beam, block), axis,
                                     exposure_ratio=ratio, detect_pixels=False, **geometry)._data)
        ratios.append(ratio)
        masks.append((empty.copy(), region.copy()))
    return data, masks, ratios, geometry


def spectra(pairs, *, block, pixel_pitch_mm, margin, depth_mm, energy_exponent,
            flight_path_m, t0_us, window_ev):
    """Pool a detector return across runs and sum one foil spectrum per pair.

    Each pair supplies sample, open, sample edges, open edges, exposure ratio,
    empty mask and foil mask. Use boolean block masks, margins in blocks, pixel pitch
    before summing, and Param values for flight path and time origin.
    """
    data, masks, ratios, geometry = _pairs(pairs, block, flight_path_m, t0_us)
    model = (pixel_pitch_mm * block, tuple(margin), depth_mm, energy_exponent)
    window_ev = tuple(window_ev)
    bg, runs = _native._thermometry_spectra(
        data, masks, model, a._json((flight_path_m, t0_us)), window_ev)
    background = a.DetectorBackground(**bg)
    result = []
    for i, ((s, o), edges, shapes, handle) in enumerate(runs):
        dataset = a.Dataset.counts(s, o, edges, exposure_ratio=ratios[i], **geometry)
        result.append(Spectrum(dataset, background, i, np.asarray(shapes), flight_path_m,
                               t0_us, window_ev, _run=handle))
    return result


def calibrate(reference, material, density, *, instrument, debye_k,
              reference_k, reference_error_k):
    """Calibrate on a known sample temperature and prepare shared uncertainty probes.

    Supply a known or finitely bounded density Param in atoms/barn,
    one standard error in kelvin and a loaded isotope or isotope group.
    Use the same solid for all runs.
    """
    group = ((material, density.start),)
    settings = a.defaults.fit(reference.data, group)
    settings.spectrum.groups[0].density = density
    settings.instrument = instrument
    fields = a._settings(reference.data, group, settings, None)
    report, lines, probes, note, handle = reference._run.calibrate(
        list(a._isotopes(group)), a._json(fields), (debye_k, reference_k, reference_error_k))
    report = a.CalibrationReport(**report, detected_count=reference.data.detected_count,
                                 exposure_source=reference.data.exposure_source)
    return Calibration(reference, report, group, debye_k, tuple(lines), tuple(probes), note,
                       _thermometer=handle)


def read(run, calibration, *, temperature):
    """Read a sample temperature and an approximate one-standard-error interval in kelvin.

    The interval omits shared model bias. Check the Debye caution, fit,
    effective error components and note. A missing interval means the
    combined error could not be estimated.
    """
    return _reading(calibration._thermometer.read(run._run, a._json(temperature)))


def _reading(result):
    error, interval, note, report, conversion, errors = result
    fit = a.FitReport(**report)
    for dip in fit.counts.sensitivity.dip_temperatures:
        dip.energy_ev = float(fit.energies_ev[dip.bin])
    conversion = a._wrap(conversion)
    return Reading(conversion.sample_k, error, interval, note, fit, conversion, errors)


@dataclass(frozen=True)
class TemperatureMap:
    whole: Reading
    sample_k: np.ndarray
    counting_error_k: np.ndarray
    scatter_error_k: np.ndarray
    status: np.ndarray
    complete: bool
    spread_between_squares_k: float | None
    rms_counting_error_k: float | None
    ratio: float | None


def map(run, pair, calibration, *, block, side, temperature, progress=None):
    """Fit full squares of side blocks using the original pair and block size.

    Local errors are in sample kelvin. Shared errors are in whole.effective_errors_k.
    Return true from progress(done, total, None) to stop.
    """
    if not isinstance(side, (int, np.integer)) or isinstance(side, bool) or side < 1:
        raise a._input("Supply a positive square side in blocks.")
    data, masks, _, _ = _pairs([pair], block, run.flight_path_m, run.t0_us)
    whole, sample, counting, scatter, status, *summary = calibration._thermometer.map(
        run._run, (data[0], masks[0]), int(side), a._json(temperature), progress)
    return TemperatureMap(_reading(whole), sample, counting, scatter, np.asarray(status), *summary)

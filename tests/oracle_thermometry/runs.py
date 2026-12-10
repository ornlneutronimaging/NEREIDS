"""The rules on a raw run's logs and shutters in Python: the reference of the run-rules parity case."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

import nereids
from oracle_thermometry.pooling import _Pair

# DASlogs PVs of the foil thermocouples of the VENUS furnace, in degrees C.
FOIL_THERMOCOUPLES = tuple(f"BL10:CS:GenIO2:E1262:TC{i}User" for i in range(4))


def _window_charge(values):
    """Sum the exposure window in pairs of eight-aligned blocks."""
    if len(values) <= 128:
        return float(values.sum())
    half = 8 * (len(values) // 16)
    return _window_charge(values[:half]) + _window_charge(values[half:])


def _load(run: tuple[str, str]) -> tuple[NDArray[np.float64], NDArray[np.float64], Any, float, str]:
    folder, log = run
    prefix = f"the exposure cannot be placed in {log}: "
    try:
        record = nereids.read_run_log(str(log), "proton_charge")
    except (ValueError, OSError) as error:
        raise type(error)(f"{prefix}cannot read proton_charge: {error}") from error
    charge = np.asarray(record.values, dtype=float)
    if record.n_dropped_corrupt:
        raise ValueError(f"{prefix}lost {record.n_dropped_corrupt} corrupt proton-charge entries")
    if not np.all(np.isfinite(charge)) or (len(charge) and charge.min() < 0):
        raise ValueError(f"{prefix}a proton charge is negative or not finite")
    if not np.any(charge > 0):
        raise ValueError(f"{prefix}the log holds no proton charge")
    state = nereids.read_run_log(str(log), "BL10:Det:PIXELMAN:ACQ:ACTIVE")
    on = state.times[np.flatnonzero(state.values)[0]]
    window = charge[record.times >= on]
    total = _window_charge(window)
    chunks = nereids.fits_run_chunks(str(folder))
    if not chunks:
        raise ValueError(f"{folder} holds no FITS frames")
    # The first chunk, sorted as text, is the one the loader reads when none is named.
    chunk = chunks[0]
    counts, edges, camera = nereids.load_fits_run(str(folder))
    triggers = [float(shutter[2]) for shutter in camera]
    if len(window) < max(triggers):
        raise ValueError(
            f"{prefix}the window holds {len(window)} proton-charge entries for {max(triggers):.0f} camera triggers in {folder}"
        )
    pulses = min(min(triggers), float(np.count_nonzero(window)))
    shutters = [(start, end, pulses) for start, end, _ in camera]
    return counts, np.asarray(edges, dtype=float), shutters, total, chunk


# Span in degrees C outside which no thermocouple type reads.
_THERMOCOUPLE_RANGE_C = (-270.0, 2500.0)
_OTHER_WAY = "pass temperature_sd_k if the reference temperature was measured another way"


def _thermocouple_sd(log: str, temperature_k: float) -> float:
    """The sd, n - 1 weighted, of the foil thermocouples' time-weighted means over a run, in K.

    Their mean must lie within max(2.5, 0.0075 |t|) K, or their sd if larger, of `temperature_k`.
    """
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
        mean = float(np.sum(values * spans) / np.sum(spans))
        low, high = _THERMOCOUPLE_RANGE_C
        if not low <= mean <= high:
            raise ValueError(
                f"the log {pv} of {log} reads {mean:.15g} °C over the run, outside the {low:.15g} to {high:.15g} °C "
                f"that any thermocouple reads, so it holds no reading; {_OTHER_WAY}"
            )
        means.append(mean)
    spread = float(np.std(means, ddof=1))
    level_c = float(np.mean(means))
    level_k = level_c + 273.15
    tolerance_k = max(0.0075 * abs(level_c), 2.5, spread)
    if not abs(level_k - temperature_k) <= tolerance_k:
        raise ValueError(
            f"the foil thermocouples of {log} read {level_k:.2f} K over the run and the given reference temperature "
            f"is {temperature_k:.15g} K, more than their tolerance of {tolerance_k:.2f} K apart; give the temperature "
            f"they read, or {_OTHER_WAY}"
        )
    return spread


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

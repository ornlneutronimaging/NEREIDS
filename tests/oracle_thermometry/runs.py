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

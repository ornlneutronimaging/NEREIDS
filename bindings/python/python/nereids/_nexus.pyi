from __future__ import annotations
from typing import Literal

import numpy as np
from numpy.typing import NDArray

class BankSpectrum:
    """A 1-D TOF spectrum from one NXevent_data bank, with pulse/event retention statistics."""
    @property
    def counts(self) -> NDArray[np.uint64]:
        """Event counts per TOF bin (length = n_bins)."""
        ...
    @property
    def dropped_non_finite(self) -> int:
        """Events on kept pulses dropped for non-finite TOF."""
        ...
    @property
    def dropped_tof_range(self) -> int:
        """Events on kept pulses dropped for TOF outside the window."""
        ...
    @property
    def events_kept(self) -> int:
        """Events on kept pulses inside the TOF window."""
        ...
    @property
    def events_total(self) -> int:
        """Total events recorded in the bank."""
        ...
    @property
    def pulse_time_offset_iso(self) -> str | None:
        """ISO-8601 epoch of the pulse clock when recorded."""
        ...
    @property
    def pulses_kept(self) -> int:
        """Pulses inside keep_intervals (= pulses_total when unfiltered)."""
        ...
    @property
    def pulses_total(self) -> int:
        """Total pulses recorded in the bank."""
        ...
    @property
    def tof_edges_us(self) -> NDArray[np.float64]:
        """TOF bin edges in microseconds (length = n_bins + 1)."""
        ...

class NexusData:
    """Result of loading NeXus histogram or event data."""
    @property
    def time_unit(self) -> str: ...
    @property
    def applied_offset_us(self) -> float | None: ...
    @property
    def counts(self) -> NDArray[np.float64]:
        """3D counts array with shape (n_tof, height, width)."""
        ...
    @property
    def dead_pixels(self) -> NDArray[np.bool_] | None:
        """Detector mask with true for dead pixels."""
        ...
    @property
    def event_kept(self) -> int | None:
        """Events kept after filtering (event data only)."""
        ...
    @property
    def event_total(self) -> int | None:
        """Total events before filtering (event data only)."""
        ...
    @property
    def flight_path_m(self) -> float | None:
        """Flight path in metres from file metadata, if present."""
        ...
    @property
    def n_rotation_angles(self) -> int:
        """Number of rotation angles summed (1 for single-angle data)."""
        ...
    @property
    def tof_axis_kind(self) -> Literal["edges", "centers"]:
        """Time-axis representation, either edges or centers."""
        ...
    @property
    def tof_centers_us(self) -> NDArray[np.float64] | None:
        """Measured TOF bin centers in microseconds when present."""
        ...
    @property
    def tof_edges_us(self) -> NDArray[np.float64] | None:
        """Measured TOF bin edges in microseconds when present."""
        ...
class NexusMetadata:
    """Result of probing a NeXus file for available data."""
    @property
    def flight_path_m(self) -> float | None:
        """Flight path in metres from file metadata, if present."""
        ...
    @property
    def has_events(self) -> bool:
        """Whether the file contains event data."""
        ...
    @property
    def has_histogram(self) -> bool:
        """Whether the file contains a pre-histogrammed dataset."""
        ...
    @property
    def histogram_shape(self) -> list[int] | None:
        """Shape of the histogram dataset as (rotation, y, x, tof), if present."""
        ...
    @property
    def n_events(self) -> int | None:
        """Number of neutron events, if present."""
        ...
    @property
    def tof_offset_ns(self) -> float | None:
        """TOF offset in nanoseconds, if present."""
        ...

class RunHealth:
    """DASlogs-based run-health summary."""
    @property
    def beam_dip_fraction(self) -> float | None:
        """Time-weighted fraction of the run below the beam-power threshold."""
        ...
    @property
    def duration_s(self) -> float | None:
        """Run duration in seconds (`/entry/duration`, or the latest log timestamp as a lower bound), if determinable."""
        ...
    @property
    def median_power(self) -> float | None:
        """Sample median of the power PV entries (not time-weighted), if present."""
        ...
    @property
    def n_pause_entries(self) -> int:
        """Number of pause-PV log entries read (0 when absent)."""
        ...
    @property
    def n_power_entries(self) -> int:
        """Number of power-PV log entries read (0 when absent)."""
        ...
    @property
    def pause_fraction(self) -> float | None:
        """Time-weighted fraction of the run spent paused, if the pause PV is present."""
        ...
class RunLog:
    """Transition log for a slow-control PV at `/entry/DASlogs/<pv>`."""
    @property
    def duration_s(self) -> float:
        """Total run duration in seconds (`/entry/duration`)."""
        ...
    @property
    def n_dropped_corrupt(self) -> int:
        """Number of dropped records with backward timestamps or subnormal values."""
        ...
    @property
    def offset_iso(self) -> str | None:
        """ISO-8601 epoch of the time axis when recorded."""
        ...
    @property
    def times(self) -> NDArray[np.float64]:
        """Transition times in seconds relative to run start (ascending)."""
        ...
    @property
    def values(self) -> NDArray[np.float64]:
        """Value taking effect at the matching `times` entry."""
        ...

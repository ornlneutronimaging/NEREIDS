"""Type stubs for the NEREIDS Python bindings (PEP 561)."""

from __future__ import annotations

from typing import Any, Literal, overload

import numpy as np
from numpy.typing import NDArray

# ---------------------------------------------------------------------------
# Classes
# ---------------------------------------------------------------------------

class NexusMetadata:
    """Metadata from probing a NeXus/HDF5 file."""

    @property
    def has_histogram(self) -> bool: ...
    @property
    def has_events(self) -> bool: ...
    @property
    def histogram_shape(self) -> tuple[int, int, int, int] | None: ...
    @property
    def n_events(self) -> int | None: ...
    @property
    def flight_path_m(self) -> float | None: ...
    @property
    def tof_offset_ns(self) -> float | None: ...

class RunHealth:
    """DASlogs-based run-health summary (``None`` = cannot compute:
    PV absent or empty, or the dip threshold is undefined)."""

    @property
    def pause_fraction(self) -> float | None:
        """Time-weighted fraction of the run spent paused."""
        ...
    @property
    def beam_dip_fraction(self) -> float | None:
        """Time-weighted fraction with power below the dip threshold.

        ``None`` when the power PV is absent or empty, or when the dip
        threshold is undefined because the sample median of the power
        entries is non-positive (e.g. beam off for at least half the
        entries) — check ``median_power``, which is co-reported.
        """
        ...
    @property
    def median_power(self) -> float | None:
        """Sample median of the power PV entries (not time-weighted)."""
        ...
    @property
    def duration_s(self) -> float | None:
        """Run duration in seconds (file value, or last-timestamp lower bound)."""
        ...
    @property
    def n_pause_entries(self) -> int: ...
    @property
    def n_power_entries(self) -> int: ...

class NexusData:
    """Result of loading NeXus histogram or event data."""

    @property
    def counts(self) -> NDArray[np.float64]:
        """3D counts array (n_tof, height, width)."""
        ...
    @property
    def tof_edges_us(self) -> NDArray[np.float64]:
        """TOF bin edges in microseconds (length = n_tof + 1)."""
        ...
    @property
    def flight_path_m(self) -> float | None: ...
    @property
    def dead_pixels(self) -> NDArray[np.bool_] | None:
        """Dead pixel mask (height, width). True = dead."""
        ...
    @property
    def n_rotation_angles(self) -> int: ...
    @property
    def event_total(self) -> int | None:
        """Total events before filtering (event data only)."""
        ...
    @property
    def event_kept(self) -> int | None:
        """Events kept after filtering (event data only)."""
        ...

class ResonanceData:
    """ENDF resonance data for an isotope."""

    @property
    def z(self) -> int:
        """Atomic number."""
        ...

    @property
    def a(self) -> int:
        """Mass number."""
        ...

    @property
    def awr(self) -> float:
        """Atomic weight ratio (target mass / neutron mass)."""
        ...

    @property
    def n_resonances(self) -> int:
        """Total number of resonances across all ranges and formalisms.

        Formalism-aware: counts LRF=1/2/3 L-group resonances *and* LRF=7
        R-matrix-limited spin-group resonances (which previously reported 0).
        """
        ...

    @property
    def total_resonance_count(self) -> int:
        """Total resonance count across all ranges and formalisms.

        Explicit alias for :attr:`n_resonances`; both delegate to the
        formalism-aware Rust ``ResonanceData::total_resonance_count()``.
        """
        ...

    @property
    def target_spin(self) -> float:
        """Target nuclear spin (I) of the first resonance range."""
        ...

    @property
    def scattering_radius(self) -> float:
        """Effective scattering radius in fm."""
        ...

    @property
    def l_values(self) -> list[int]:
        """Orbital angular momentum values (L) present in the data."""
        ...


class TabulatedResolution:
    """Tabulated instrument resolution function."""

    @property
    def n_energies(self) -> int:
        """Number of reference energies."""
        ...

    @property
    def energy_range(self) -> tuple[float, float]:
        """Energy range (min, max) of the reference kernels in eV."""
        ...

    @property
    def flight_path_m(self) -> float:
        """Flight path length in meters."""
        ...

    @property
    def points_per_kernel(self) -> int:
        """Number of points per kernel."""
        ...

class EnergyLaw:
    """Energy-dependence law for an Ikeda-Carpenter parameter.

    Build via the static constructors; pass to :class:`IkedaCarpenter`.
    """

    @staticmethod
    def const(value: float) -> EnergyLaw:
        """Energy-independent constant value."""
        ...

    @staticmethod
    def sqrt_e(a0: float, a1: float) -> EnergyLaw:
        """``a0*sqrt(E[eV]) + a1`` — leading epithermal scaling of alpha(E)."""
        ...

    @staticmethod
    def inverse_lambda(a0: float, a1: float) -> EnergyLaw:
        """Mantid IC form ``1/(a0 + a1*lambda)`` (alpha ~ sqrt(E) low-E)."""
        ...

    @staticmethod
    def exp_mev(kappa: float) -> EnergyLaw:
        """``exp(-E[meV]/kappa)`` — storage fraction R(E), ->0 in the eV regime."""
        ...

    def eval(self, energy_ev: float) -> float:
        """Evaluate the law at ``energy_ev`` (eV)."""
        ...

class IkedaCarpenter:
    """Moderator resolution on the emission clock, with optional burst and channel broadening."""

    def __init__(
        self,
        flight_path_m: float,
        e_min_ev: float,
        e_max_ev: float,
        alpha: EnergyLaw,
        beta: float,
        r: EnergyLaw,
        n_energies: int = 64,
        n_tau: int = 600,
        burst_sigma_us: float | None = None,
        channel_fwhm_us: float | None = None,
    ) -> None: ...
    def as_tabulated(self) -> TabulatedResolution:
        """The synthesized tabulated kernel (usable as a resolution file)."""
        ...

    def kernel_at(self, energy_ev: float) -> tuple[list[float], list[float]]:
        """Emission delays in microseconds and pulse densities in inverse microseconds.

        Symmetric burst or channel broadening can give negative offsets.
        """
        ...

    @property
    def flight_path_m(self) -> float:
        """Flight path length in meters."""
        ...

    @property
    def n_energies(self) -> int:
        """Number of synthesized reference energies."""
        ...


class IsotopeGroup:
    """A group of isotopes sharing one fitted density parameter.

    Members have fixed fractional ratios summing to 1.0. During fitting,
    the effective cross-section sigma_eff(E) = sum(f_i * sigma_i(E)) reduces
    the group to a single virtual isotope with one free density parameter.
    """

    @staticmethod
    def from_data(name: str, members: list[tuple[ResonanceData, float]]) -> IsotopeGroup: ...

    @staticmethod
    def natural(z: int) -> IsotopeGroup:
        """Create a group from all natural isotopes of element Z at IUPAC abundances."""
        ...

    @staticmethod
    def subset(z: int, mass_numbers: list[int]) -> IsotopeGroup:
        """Create a group from a subset of natural isotopes, re-normalized."""
        ...

    @staticmethod
    def custom(name: str, members: list[tuple[int, int, float]]) -> IsotopeGroup:
        """Create a group with arbitrary isotope/ratio pairs.

        Args:
            name: Display name for the group.
            members: List of (z, a, ratio) tuples. Ratios must sum to 1.0.
        """
        ...

    def load_endf(self, library: str | None = None) -> None:
        """Fetch and validate ENDF data for all members.

        Raises ConnectionError for an unavailable service, OSError for cache access, and ValueError for an invalid isotope or evaluation.

        Args:
            library: ENDF library name (default "endf8.1").
        """
        ...

    @property
    def name(self) -> str:
        """Group display name (e.g., 'W (nat)', 'Eu-151/153')."""
        ...

    @property
    def n_members(self) -> int:
        """Number of member isotopes."""
        ...

    @property
    def members(self) -> list[tuple[tuple[int, int], float]]:
        """Member isotopes with their fractional ratios as ((z, a), ratio) tuples."""
        ...

    @property
    def is_loaded(self) -> bool:
        """Whether ENDF data has been loaded for all members."""
        ...

    @property
    def resonance_data(self) -> list[ResonanceData]:
        """Get loaded resonance data for all members.

        Raises:
            ValueError: If not all members have loaded ENDF data.
        """
        ...


class TraceDetectabilityReport:
    """Result of a trace-detectability analysis."""

    @property
    def peak_delta_t_per_ppm(self) -> float:
        """Peak |DeltaT| per ppm concentration at the most sensitive energy."""
        ...

    @property
    def peak_energy_ev(self) -> float:
        """Energy at which peak contrast occurs (eV)."""
        ...

    @property
    def peak_snr(self) -> float:
        """Estimated peak SNR at the given concentration and I0."""
        ...

    @property
    def detectable(self) -> bool:
        """Whether the combination is detectable (SNR > threshold)."""
        ...

    @property
    def delta_t_spectrum(self) -> NDArray[np.float64]:
        """Energy-resolved |DeltaT| spectrum for the given concentration."""
        ...

    @property
    def energies(self) -> NDArray[np.float64]:
        """Energies used (eV)."""
        ...

    @property
    def opaque_fraction(self) -> float:
        """Fraction of energy bins where matrix baseline is opaque (T < 1e-15)."""
        ...

# ---------------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------------

def cross_sections(
    energies: NDArray[np.float64],
    data: ResonanceData,
) -> dict[str, NDArray[np.float64]]:
    """Compute cross-sections at given energies for an isotope.

    Returns total, elastic, capture, fission, and reaction cross sections in barns.
    Raises ValueError for an unsupported range at a requested energy.
    """
    ...

def forward_model(
    energies: NDArray[np.float64],
    isotopes: list[tuple[ResonanceData, float]] | None = None,
    temperature_k: float = 293.6,
    flight_path_m: float | None = None,
    delta_t_us: float | None = None,
    delta_l_m: float | None = None,
    resolution: TabulatedResolution | IkedaCarpenter | None = None,
    delta_e_us: float | None = None,
    groups: list[tuple[IsotopeGroup, float]] | None = None,
) -> NDArray[np.float64]:
    """Compute theoretical transmission spectrum.

    Either ``isotopes`` or ``groups`` must be provided, but not both.
    When ``groups`` is provided, each group is expanded into its members
    with effective densities = group_density * member_ratio.
    """
    ...


def tof_to_energy(tof_us: float, flight_path_m: float) -> float:
    """Convert time-of-flight (us) to energy (eV).

    Raises ``ValueError`` if ``tof_us`` or ``flight_path_m`` is non-positive
    or non-finite.
    """
    ...

def energy_to_tof(energy_ev: float, flight_path_m: float) -> float:
    """Convert energy (eV) to time-of-flight (us).

    Raises ``ValueError`` if ``energy_ev`` or ``flight_path_m`` is
    non-positive or non-finite.
    """
    ...

def load_endf(
    z: int,
    a: int,
    library: str = "endf8.1",
    mat: int | None = None,
) -> ResonanceData:
    """Load the selected library evaluation and verify its isotope.

    Raises ConnectionError for an unavailable service, OSError for cache access, and ValueError for an invalid isotope or evaluation.
    """
    ...

def load_endf_file(path: str) -> ResonanceData:
    """Load a local ENDF text file or ZIP archive.

    Raises OSError if the file cannot be read and ValueError if the evaluation is invalid.
    """
    ...

def create_resonance_data(
    z: int,
    a: int,
    awr: float,
    scattering_radius: float,
    resonances: list[tuple[float, float, float, float]],
    target_spin: float = 0.0,
    l_groups: list[tuple[int, list[tuple[float, float, float, float]]]] | None = None,
    formalism: str | None = None,
) -> ResonanceData:
    """Create ResonanceData from parameters (for testing/custom isotopes)."""
    ...

def beer_lambert(
    cross_sections: NDArray[np.float64],
    thickness: float,
) -> NDArray[np.float64]:
    """Beer-Lambert transmission: T = exp(-thickness * sigma)."""
    ...

def doppler_broaden(
    energies: NDArray[np.float64],
    data: ResonanceData,
    temperature_k: float,
    channel: str = "total",
) -> NDArray[np.float64]:
    """Return the broadened total, elastic, capture, fission, or reaction cross section in barns."""
    ...

def resolution_broaden(
    energies: NDArray[np.float64],
    cross_sections: NDArray[np.float64],
    flight_path_m: float,
    delta_t_us: float,
    delta_l_m: float,
    delta_e_us: float = 0.0,
) -> NDArray[np.float64]:
    """Apply resolution broadening (Gaussian, or Gaussian+exponential tail) to a cross-section or spectrum array."""
    ...

def load_resolution(
    path: str,
    flight_path_m: float,
) -> TabulatedResolution:
    """Load a tabulated resolution function from a VENUS/FTS-format file."""
    ...

def apply_resolution(
    energies: NDArray[np.float64],
    spectrum: NDArray[np.float64],
    resolution: TabulatedResolution | IkedaCarpenter,
) -> NDArray[np.float64]:
    """Apply tabulated or moderator resolution broadening to a spectrum."""
    ...

def load_tiff_stack(
    path: str,
    pixel_policy: str = "reject",
) -> NDArray[np.float64]:
    """Load a multi-frame TIFF file into a 3D numpy array.

    ``pixel_policy``: ``"reject"`` (default) errors on negative or
    non-finite pixels; ``"clip"`` clamps negatives to 0.0 (NaN still
    errors); ``"allow"`` passes values through verbatim (pre-normalized
    transmission stacks).

    Raises ``FileNotFoundError`` when ``path`` does not exist,
    ``ValueError`` for bad pixel values or an invalid policy, and
    ``OSError`` for other I/O failures (e.g. permission denied).
    """
    ...

@overload
def load_tiff_folder(
    folder: str,
    pattern: str | None = None,
    sum_chunks: bool = True,
    pixel_policy: str = "reject",
    *,
    return_info: Literal[False] = False,
) -> NDArray[np.float64]:
    """Load a folder of single-frame TIFFs into a 3D numpy array.

    Chunked VENUS folders (``<prefix>_<chunk>_<frame>.tif``) are detected
    automatically and summed element-wise across chunks by default
    (``sum_chunks=True``, with a ``UserWarning`` naming the chunks); ragged
    or duplicated chunks are an error on the summing path, but with
    ``sum_chunks=False`` they load as the lexicographic concatenation and
    are flagged via ``chunk_inconsistent`` (with a ``UserWarning``) instead
    of raising.  ``sum_chunks`` otherwise only affects folders with two
    or more chunks — a *consistent* single-chunk (or non-chunk-patterned)
    folder loads identically either way; an internally inconsistent one
    (e.g. an accidental ``.tif``/``.tiff`` duplicate) still raises under
    ``sum_chunks=True`` but concatenates under ``sum_chunks=False``.  A
    *mixed* folder (chunk-patterned names
    alongside non-conforming files) loads lexicographically with a
    ``UserWarning`` counting the files that disabled chunk detection.  The
    heuristic assumes one acquisition per folder; use ``pattern`` (or
    ``sum_chunks=False``) when a folder may hold multiple same-prefix
    runs.  ``pixel_policy`` is ``"reject"`` | ``"clip"`` | ``"allow"`` as
    in ``load_tiff_stack``.  With ``return_info=True`` (keyword-only),
    returns ``(array, info)`` where ``info`` has keys ``n_files``,
    ``n_chunks``, ``chunk_ids``, ``chunks_summed``, ``n_clipped_pixels``,
    ``n_unrecognized_files`` (files that broke chunk detection in a mixed
    folder; 0 otherwise), ``unrecognized_examples`` (up to three of their
    names), and ``chunk_inconsistent`` (``True`` when inconsistent chunks
    were concatenated under ``sum_chunks=False`` instead of raising).
    """
    ...

@overload
def load_tiff_folder(
    folder: str,
    pattern: str | None = None,
    sum_chunks: bool = True,
    pixel_policy: str = "reject",
    *,
    return_info: Literal[True],
) -> tuple[NDArray[np.float64], dict[str, Any]]: ...

def read_tof_sidecar(
    path: str,
    n_frames: int | None = None,
) -> NDArray[np.float64]:
    """Read a VENUS ``*_Spectra.txt`` sidecar into TOF bin edges (µs).

    Column 0 holds each frame's start time in seconds — the frame START
    (left bin edge; verified on measured VENUS autoreduce output, where
    every value is an exact integer multiple of the bin width).  The
    result is the N+1 ascending microsecond edges expected by
    ``tof_to_energy_centers`` (the closing edge extrapolates the last
    frame width).  When ``n_frames`` is given, the edge count is
    validated against it.  If the first edge is exactly 0, crop the
    first frame from both stack and edges (``stack[1:]``, ``edges[1:]``)
    before energy conversion.

    Raises ``FileNotFoundError`` only when the file genuinely does not
    exist; other open failures (e.g. permission denied) raise
    ``OSError``, and malformed content raises ``ValueError``.
    """
    ...

def probe_nexus(path: str) -> NexusMetadata:
    """Probe a NeXus/HDF5 file for available data without loading it."""
    ...

def run_health(
    path: str,
    pause_pv: str = "pause",
    power_pv: str = "proton_charge",
    power_dip_fraction: float = 0.5,
) -> RunHealth:
    """Compute a run-health summary from ``/entry/DASlogs``.

    DASlogs PVs log transitions, so statistics use last-value-held
    time-weighted integration over the run window, never entry means.
    The PV-name defaults are the SNS ones; other facilities pass their
    own.  Absent PVs and present-but-empty PVs (zero entries logged)
    yield ``None`` fields, not errors; ``beam_dip_fraction`` is also
    ``None`` when the median power is non-positive (dip threshold
    undefined — see ``RunHealth.beam_dip_fraction``).
    """
    ...

def load_nexus_histogram(
    path: str,
    multi_angle_mode: str = "error",
    angle_index: int = 0,
) -> NexusData:
    """Load pre-histogrammed counts from a NeXus/HDF5 file.

    Reads ``/entry/histogram/counts`` (4D: ``rot × y × x × tof``) and
    returns a ``NexusData`` with shape ``(n_tof, height, width)``.

    **Issue #430**: by default this function refuses multi-angle files
    (``n_rot > 1``).  Silently summing over rotation angles at load
    time destroys projection-resolved information; callers must
    choose explicitly via ``multi_angle_mode``:

    - ``"error"`` (default): reject multi-angle files with a clear
      ``ValueError``.
    - ``"sum"``: sum over all rotation angles into a single
      ``(tof, y, x)`` volume (legacy behaviour, now opt-in).
    - ``"select"``: extract a single projection at ``angle_index``.
    """
    ...

class RunLog:
    """A slow-control PV from ``/entry/DASlogs/<pv>`` as a transition log.

    ``values[i]`` takes effect at ``times[i]`` and persists until the next
    entry (the last value persists to ``duration_s``).  Do NOT average
    ``values`` directly — use :func:`intervals_where` (issue #637).
    """

    @property
    def times(self) -> NDArray[np.float64]: ...
    @property
    def values(self) -> NDArray[np.float64]: ...
    @property
    def duration_s(self) -> float: ...
    @property
    def offset_iso(self) -> str | None: ...
    @property
    def n_dropped_corrupt(self) -> int: ...

class BankSpectrum:
    """1-D TOF spectrum from one NXevent_data bank plus retention stats."""

    @property
    def tof_edges_us(self) -> NDArray[np.float64]: ...
    @property
    def counts(self) -> NDArray[np.uint64]: ...
    @property
    def pulses_total(self) -> int: ...
    @property
    def pulses_kept(self) -> int: ...
    @property
    def events_total(self) -> int: ...
    @property
    def events_kept(self) -> int: ...
    @property
    def dropped_tof_range(self) -> int: ...
    @property
    def dropped_non_finite(self) -> int: ...
    @property
    def pulse_time_offset_iso(self) -> str | None: ...

def load_nexus_events(
    path: str,
    n_bins: int,
    tof_min_us: float,
    tof_max_us: float,
    height: int,
    width: int,
) -> NexusData:
    """Load event data from a NeXus/HDF5 file, histogramming into TOF bins.

    Reads ``/entry/neutrons/event_time_offset``, ``/x``, ``/y`` and bins
    events into a linear TOF grid.
    """
    ...

def read_run_log(path: str, pv: str) -> RunLog:
    """Read a DASlogs PV from a NeXus file as a transition log (issue #637).

    SNS DASlogs record TRANSITIONS, not uniform samples: on a real VENUS
    run the entry-mean of the ``pause`` log read 0.43 while the
    time-weighted truth was 0.90.  Derive intervals with
    :func:`intervals_where` instead of averaging ``values``.
    """
    ...

def intervals_where(
    times: NDArray[np.float64] | list[float],
    values: NDArray[np.float64] | list[float],
    duration_s: float,
    min_value: float | None = None,
    max_value: float | None = None,
) -> list[tuple[float, float]]:
    """Intervals where ``min_value <= value <= max_value`` under correct
    step-function semantics (issue #637).  Time before the first log entry
    never matches; NaN never matches; adjacent segments merge.
    """
    ...

def intervals_intersect(
    a: list[tuple[float, float]],
    b: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Intersect two interval lists, e.g. pause==0 AND power>1.5 MW.

    Inputs may be unsorted/overlapping (normalised by sort+merge first);
    every pair must be finite with t_end > t_start.
    """
    ...

def load_nexus_bank_spectrum(
    path: str,
    bank: str,
    n_bins: int,
    tof_min_us: float,
    tof_max_us: float,
    keep_intervals: list[tuple[float, float]] | None = None,
) -> BankSpectrum:
    """Load one NXevent_data bank (e.g. ``"monitor1"``) as a 1-D TOF
    spectrum, keeping only pulses inside ``keep_intervals`` (seconds on the
    pulse clock = DASlogs clock at SNS).  Empty banks load gracefully to a
    zero spectrum; ``units`` attrs are required on both event datasets
    (issue #637).
    """
    ...

def normalize(
    sample: NDArray[np.float64],
    open_beam: NDArray[np.float64],
    pc_sample: float,
    pc_ob: float,
    dark_current: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Normalize raw sample and open-beam data to transmission."""
    ...

def tof_to_energy_centers(
    tof_edges: NDArray[np.float64],
    flight_path_m: float,
    delay_us: float = 0.0,
) -> NDArray[np.float64]:
    """Convert TOF bin edges to energy bin centers."""
    ...

def element_symbol(z: int) -> str | None:
    """Get the element symbol for a given atomic number Z."""
    ...

def element_name(z: int) -> str | None:
    """Get the element name for a given atomic number Z."""
    ...

def parse_isotope_str(s: str) -> tuple[int, int] | None:
    """Parse an isotope string like 'U-238' into (Z, A)."""
    ...

def natural_abundance(z: int, a: int) -> float | None:
    """Get the natural isotopic abundance for a specific isotope."""
    ...

def natural_isotopes(z: int) -> list[tuple[tuple[int, int], float]]:
    """Get all naturally occurring isotopes for an element."""
    ...

def trace_detectability(
    matrix: ResonanceData,
    matrix_density: float,
    trace: ResonanceData,
    trace_ppm: float,
    energies: NDArray[np.float64],
    i0: float,
    temperature_k: float = 293.6,
    flight_path_m: float | None = None,
    delta_t_us: float | None = None,
    delta_l_m: float | None = None,
    resolution: TabulatedResolution | IkedaCarpenter | None = None,
    delta_e_us: float | None = None,
    snr_threshold: float = 3.0,
) -> TraceDetectabilityReport:
    """Compute trace-detectability for a matrix + trace isotope pair."""
    ...

def trace_detectability_survey(
    matrix: ResonanceData,
    matrix_density: float,
    trace_candidates: list[ResonanceData],
    trace_ppm: float,
    energies: NDArray[np.float64],
    i0: float,
    temperature_k: float = 293.6,
    flight_path_m: float | None = None,
    delta_t_us: float | None = None,
    delta_l_m: float | None = None,
    resolution: TabulatedResolution | IkedaCarpenter | None = None,
    delta_e_us: float | None = None,
    snr_threshold: float = 3.0,
) -> list[tuple[str, TraceDetectabilityReport]]:
    """Survey multiple trace candidates against a single matrix."""
    ...


def detect_dead_pixels(
    data: NDArray[np.float64],
) -> NDArray[np.bool_]:
    """Detect dead pixels (all-zero across the spectral axis).

    Pixel masks are a pipeline-integrity screen only — they exclude pixels
    whose data stream is broken (dead, hot/railed), never low-count or
    poorly covered pixels.  Low-count pixels are alive and must be kept.
    Prefer ``detect_bad_pixels()`` (validating, unions sample and open-beam,
    optional hot screen); see also ``detect_hot_pixels()`` and
    ``detect_dead_pixels_chunked()``.

    Parameters
    ----------
    data :
        3D NumPy array with shape ``(n_frames, height, width)``. The spectral
        axis corresponds to the first dimension (``n_frames``).

    Returns
    -------
    NDArray[np.bool_]
        2D boolean mask with shape ``(height, width)``, where ``True`` marks
        a dead pixel (all-zero across the spectral axis).
    """
    ...

def detect_hot_pixels(
    data: NDArray[np.float64],
    k_mad: float = 6.0,
) -> NDArray[np.bool_]:
    """Detect hot (railed / runaway) pixels — two-stage screen.

    Stage 1 (global): robust one-sided cut on per-pixel total counts — a
    pixel is a candidate when ``ln(total) > median + k_mad * sigma``, with
    median and MAD taken over the live (``total > 0``) pixels only and
    ``sigma`` floored by the Poisson counting noise of the median total.
    Stage 2 (local), iterated to a fixpoint: a candidate is flagged only if
    its total also exceeds 10x the median of its 8-neighborhood reference
    sample — live unflagged neighbors contribute their totals,
    already-flagged neighbors contribute 0 (a known defect cannot vouch for
    its neighbors), dead neighbors are omitted; edge pixels use whatever
    neighbors exist, and a candidate with no live neighbor keeps the global
    verdict.  Passes repeat until no new flag is added (bounded by
    ``height * width`` passes; in practice ~the defect-cluster radius),
    eroding railed CLUSTERS from the boundary inward — a single pass would
    miss the interior of clusters >= 2 px wide, whose neighbors are railed
    too.  Clusters up to 3 px wide are fully consumed PROVIDED they expose
    at least one end cap or convex corner to normal-scene neighbors
    (erosion must seed somewhere): an EDGE-TO-EDGE railed band >= 2 px
    wide, spanning the full detector width or height with both ends
    off-detector, has no seed and is NOT caught — deliberately, because a
    slit-aperture open beam produces a genuine full-width bright scene
    band pixel-for-pixel indistinguishable from it, and a full-span screen
    would mask that scene (the bimodal failure).  Declare such full-span
    detector pathologies in a file mask.  A full-span width-1 railed line
    IS caught (each pixel keeps >= 4 normal neighbors).  The local
    confirmation keeps bimodal scenes honest: with a dark majority (a
    sample covering >50% of the field of view, or an aperture-limited open
    beam), the global statistics describe only the dark population and the
    entire bright region would otherwise be masked — a contiguous bright
    region is scene, not a defect.  Upper tail only — stuck-low pixels are
    indistinguishable from low-count-alive pixels and are kept (masks are
    pipeline-integrity only, never a low-count screen).

    Bright SCENE regions never erode: a boundary pixel of a contiguous
    bright region >= 2 px wide keeps >= 4 same-side neighbors for any
    straight or diagonal edge, so its reference median stays bright and
    scene gradients (<= 2-3x across real edges) never reach the 10x factor
    — the erosion has no seed.  Documented width-1 limitation (accepted
    trade-off): a 1-px-wide bright scene line at >= 10x local contrast is
    spatially indistinguishable from a railed line and IS masked; real
    scene features on VENUS are PSF-blurred over >= 2 px, so >= 10x
    single-pixel scene contrast is physically rare, and contiguous bright
    regions of width >= 2 are safe from the local stage.

    ``data`` must be RAW detected counts (unscaled): the Poisson floor
    assumes ``Var[N] = N``.  Scaled inputs silently distort the floor —
    down-scaling (proton-charge-normalized rates << 1, gain division)
    inflates it and can suppress real flags; up-scaling (event weights > 1)
    deflates it below true counting noise.  Detect on raw counts and
    normalize afterwards.

    Parameters
    ----------
    data :
        3D NumPy array of raw counts with shape ``(n_frames, height, width)``.
    k_mad :
        Robust-sigma multiplier for the stage-1 upper-tail cut. The default
        6.0 corresponds to a one-sided Gaussian tail of ~1e-9 — on a
        unimodal image it essentially never flags a statistically plausible
        pixel.

    Returns
    -------
    NDArray[np.bool_]
        2D boolean mask with shape ``(height, width)``, where ``True`` marks
        a hot pixel.

    Raises
    ------
    ValueError
        If ``data`` contains non-finite or negative values or has zero
        frames (``shape[0] == 0``), or ``k_mad`` is not finite and positive.
    """
    ...

def detect_dead_pixels_chunked(
    chunks: list[NDArray[np.float64]],
) -> NDArray[np.bool_]:
    """Detect dead pixels across acquisition chunks (dead in ANY chunk).

    Catches intermittent deadness invisible to ``detect_dead_pixels()`` on
    the summed stack: a pixel dead for one acquisition chunk but alive in
    another has nonzero summed counts, yet its dead-chunk data corrupts the
    combined spectrum.  Chunk the acquisition so each live pixel has an
    expected >= 20 total counts per chunk (misflag probability per live
    pixel is ``m * exp(-lambda)`` over ``m`` chunks).

    Parameters
    ----------
    chunks :
        List of 3D NumPy arrays, one per acquisition chunk, each with shape
        ``(n_frames_i, height, width)``.  Frame counts may differ between
        chunks (ragged event re-histogramming is fine); spatial dimensions
        must agree.

    Returns
    -------
    NDArray[np.bool_]
        2D boolean mask with shape ``(height, width)``, where ``True`` marks
        a pixel that is all-zero in at least one chunk.

    Raises
    ------
    ValueError
        If ``chunks`` is empty, any chunk has zero frames
        (``shape[0] == 0`` — its all-zero test would vacuously mark every
        pixel dead), any chunk contains non-finite or negative values, or
        the spatial dimensions differ between chunks.
    """
    ...

def detect_bad_pixels(
    sample: NDArray[np.float64],
    open_beam: NDArray[np.float64] | None = None,
    hot_k_mad: float | None = 6.0,
) -> NDArray[np.bool_]:
    """Detect all pipeline-corrupting pixels: dead + hot, sample and OB.

    The validating entry point.  Deadness/hotness is per-acquisition — a
    pixel dead only in the open-beam run still corrupts every transmission
    ratio computed from it — so the masks of both stacks are unioned:
    ``dead(sample) | hot(sample) [| dead(open_beam) | hot(open_beam)]``.
    Frame counts may differ between the stacks; spatial dimensions must
    agree.  The result can be passed to ``map_transmission(dead_pixels=...)``.

    Both stacks must be RAW detected counts (unscaled) — see
    ``detect_hot_pixels()``: scaling distorts the Poisson floor of the hot
    screen.  Detect on raw counts, before any normalization.

    Parameters
    ----------
    sample :
        3D NumPy array of raw counts with shape ``(n_frames, height, width)``.
    open_beam :
        Optional 3D NumPy array of raw counts with shape
        ``(n_frames2, height, width)``.
    hot_k_mad :
        Robust-sigma multiplier for the hot-pixel screen (default 6.0), or
        ``None`` to disable it (dead-only detection).

    Returns
    -------
    NDArray[np.bool_]
        2D boolean mask with shape ``(height, width)``, where ``True`` marks
        a pixel to exclude from fitting.

    Raises
    ------
    ValueError
        If either stack contains non-finite or negative values or has zero
        frames (``shape[0] == 0``), the spatial dimensions differ, or
        ``hot_k_mad`` is not finite and positive.
    """
    ...


class CountsFitError(ValueError): ...

class CountsFit:
    refinement_level: int
    max_grid_shift: float
    expected_open: list[float]
    expected_sample: list[float]
    densities: list[float]
    uncertainties: list[float | None]
    temperature_k: float
    temperature_uncertainty: float | None
    beam_coefficients: list[float]
    normalization: list[float]
    reference_energy_ev: float
    fitted_background: list[float | None]
    covariance: list[list[float | None]]
    half_deviance: float
    degrees_of_freedom: int
    active_bounds: list[str | None]
    iterations: int

class CountsMap:
    refinement_level_map: np.ndarray
    max_grid_shift_map: np.ndarray
    density_maps: np.ndarray
    uncertainty_maps: np.ndarray
    half_deviance_map: np.ndarray
    degrees_of_freedom_map: np.ndarray
    temperature_map: np.ndarray
    temperature_uncertainty_map: np.ndarray
    converged_map: np.ndarray
    fits: np.ndarray
    errors: np.ndarray
    n_converged: int
    n_failed: int
    n_total: int

def fit_counts(sample_counts, open_beam_counts, bin_edges_us=None, isotopes=None, **kwargs) -> CountsFit: ...

def map_counts(sample_counts, open_beam_counts, bin_edges_us=None, isotopes=None, *, dead_pixels=None, **kwargs) -> CountsMap: ...

class Calibration:
    t0_us: float
    flight_path_m: float
    covariance_roles: list[str]
    values: list[float]
    covariance: list[list[float | None]]
    active_bounds: list[str | None]
    def as_dict(self) -> dict: ...
    @staticmethod
    def from_dict(d: dict) -> Calibration: ...

class TransmissionFit:
    bin_averaged: bool
    refinement_level: int
    max_grid_shift: float | None
    dropped_infinite_sigma: int
    undetermined: list[str]
    termination: str
    predicted: list[float]
    densities: list[float]
    uncertainties: list[float | None]
    normalization: list[float]
    background: list[float]
    reference_energy_ev: float
    temperature_k: float
    temperature_uncertainty: float | None
    chi_square: float
    degrees_of_freedom: int
    iterations: int
    covariance: list[list[float]]
    roles: list[str]
    values: list[float]
    active_bounds: list[str]
    t0_us: float
    flight_path_m: float

class TransmissionMap:
    region_fit: TransmissionFit | None
    held_nuisance: tuple[tuple[str, str, bool], ...]
    refinement_level_map: np.ndarray
    max_grid_shift_map: np.ndarray
    density_maps: np.ndarray
    uncertainty_maps: np.ndarray
    chi_squared_map: np.ndarray
    temperature_map: np.ndarray
    temperature_uncertainty_map: np.ndarray
    normalization_maps: np.ndarray
    background_maps: np.ndarray
    converged_map: np.ndarray
    fits: np.ndarray
    errors: np.ndarray
    complete: bool
    n_converged: int
    n_failed: int
    n_total: int

def fit_transmission(times_us, transmission, sigma, isotopes=None, **kwargs) -> TransmissionFit: ...
def map_transmission(times_us, transmission, sigma, isotopes=None, **kwargs) -> TransmissionMap: ...
def calibrate_transmission(times_us, transmission, sigma, isotopes=None, **kwargs) -> tuple[Calibration, dict]: ...
def calibrate_counts(sample_counts, open_beam_counts, bin_edges_us, isotopes=None, *, t0_us, flight_path_m, family="gaussian", shape=(0.,0.,0.), grid=None, width_reference_ev=1., **kwargs) -> tuple[Calibration, dict]: ...

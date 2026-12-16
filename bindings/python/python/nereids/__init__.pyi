"""Neutron resonance imaging and isotope density fitting.

All temperatures and their uncertainties refer to the free-gas effective temperature in kelvin.
"""

from __future__ import annotations
from typing import Any, Callable, Literal
import numpy as np
from numpy.typing import ArrayLike, NDArray
class BankSpectrum:
    """A 1-D TOF spectrum from one NXevent_data bank, with pulse/event retention statistics."""
    @property
    def counts(self) -> NDArray[np.uint64]:
        """Event counts per TOF bin (length = n_bins)."""
    @property
    def dropped_non_finite(self) -> int:
        """Events on kept pulses dropped for non-finite TOF."""
    @property
    def dropped_tof_range(self) -> int:
        """Events on kept pulses dropped for TOF outside the window."""
    @property
    def events_kept(self) -> int:
        """Events on kept pulses inside the TOF window."""
    @property
    def events_total(self) -> int:
        """Total events recorded in the bank."""
    @property
    def pulse_time_offset_iso(self) -> str | None:
        """ISO-8601 epoch of the pulse clock when recorded."""
    @property
    def pulses_kept(self) -> int:
        """Pulses inside keep_intervals (= pulses_total when unfiltered)."""
    @property
    def pulses_total(self) -> int:
        """Total pulses recorded in the bank."""
    @property
    def tof_edges_us(self) -> NDArray[np.float64]:
        """TOF bin edges in microseconds (length = n_bins + 1)."""
class Calibration:
    """Reference geometry, instrument resolution and their fitted covariance."""
    @property
    def active_bounds(self) -> list[str]: ...
    def as_dict(self, /) -> dict:
        """Return a calibration record suitable for JSON storage."""
    @property
    def covariance(self) -> list[list[float | None]]: ...
    @property
    def covariance_roles(self) -> list[str]: ...
    @property
    def flight_path_m(self) -> float: ...
    @staticmethod
    def from_dict(d: dict) -> Calibration:
        """Read a geometry and resolution record with its covariance."""
        ...
    @property
    def t0_us(self) -> float: ...
    @property
    def values(self) -> list[float]: ...
class CountsFit:
    """Poisson fit estimates, uncertainties and expected counts in acquisition order, with covariance None on replay."""
    extensions: list[dict[str, str | float]]
    bound_parameters: list[str]
    default_bound_parameters: list[str]
    errors_conditional: bool
    provenance: Any
    pixel_checks: dict | None
    error_notes: list[str]
    fitted_calibration: Calibration | None
    detected_count: int
    exposure_source: str | None
    @property
    def max_pre_origin_fraction(self) -> float: ...
    @property
    def refinement_level(self) -> int: ...
    @property
    def max_grid_shift(self) -> float | None: ...
    flux_weighting: str
    @property
    def termination(self) -> str: ...
    stop_message: str | None
    @property
    def active_bounds(self) -> list[str]: ...
    uniform_fallback_bins: int
    residuals: list[float]
    @property
    def covariance(self) -> list[list[float]] | None: ...
    @property
    def roles(self) -> list[str]: ...
    @property
    def statistic(self) -> float: ...
    @property
    def degrees_of_freedom(self) -> int: ...
    @property
    def densities(self) -> list[float]: ...
    @property
    def expected_open(self) -> list[float]: ...
    @property
    def expected_sample(self) -> list[float]: ...
    @property
    def fitted_background(self) -> list[float | None]: ...
    @property
    def background(self) -> list[float]: ...
    @property
    def half_deviance(self) -> float: ...
    @property
    def iterations(self) -> int: ...
    @property
    def normalization(self) -> list[float]: ...
    @property
    def reference_energy_ev(self) -> float: ...
    @property
    def temperature_k(self) -> float: ...
    @property
    def temperature_uncertainty(self) -> float | None: ...
    @property
    def uncertainties(self) -> list[float | None]: ...
class AnalysisError(ValueError): ...
CountsFitError = AnalysisError
class CountsPreOriginLimitError(AnalysisError): ...
class TransmissionPreOriginLimitError(AnalysisError): ...
class FitDidNotConverge(AnalysisError):
    no_progress: bool
    refinement_level: int
    parameters: list[float]
    parameter_names: list[str]
    active_bounds: list[str]
    moving: list[str]
    insensitive: list[str]
    statistic: float | None
    iterations: int
    cancelled: bool
class CountsDidNotConverge(FitDidNotConverge):
    max_pre_origin_fraction: float | None
    pre_origin_limit: float | None
    omission_repeats: int | None
    omission_limit_reached: bool
class TransmissionDidNotConverge(FitDidNotConverge): ...
class CountsMap:
    """Spatial estimates and the fit or failure for each included pixel."""
    provenance: Any
    error_summary: dict | None
    default_bound_parameters: list[str]
    extensions: list[dict[str, str | float]]
    def __init__(
        self, density_maps: np.ndarray, uncertainty_maps: np.ndarray, half_deviance_map: np.ndarray,
        degrees_of_freedom_map: np.ndarray, temperature_map: np.ndarray, temperature_uncertainty_map: np.ndarray,
        refinement_level_map: np.ndarray, max_grid_shift_map: np.ndarray,
        converged_map: np.ndarray, fits: np.ndarray, errors: np.ndarray, complete: bool = True,
    ) -> None: ...
    refinement_level_map: np.ndarray
    max_grid_shift_map: np.ndarray
    density_maps: np.ndarray
    uncertainty_maps: np.ndarray
    half_deviance_map: np.ndarray
    degrees_of_freedom_map: np.ndarray
    temperature_map: np.ndarray
    temperature_uncertainty_map: np.ndarray
    converged_map: np.ndarray
    exposure_source: str | None
    detected_count: int
    fits: np.ndarray
    errors: np.ndarray
    complete: bool
    threads_used: int | None
    flux_weighting: str
    uniform_fallback_bins_map: np.ndarray
    @property
    def background_maps(self) -> np.ndarray: ...
    @property
    def statistic_map(self) -> np.ndarray: ...
    @property
    def n_converged(self) -> int: ...
    @property
    def n_failed(self) -> int: ...
    @property
    def n_total(self) -> int: ...
class EdgeMismatchError(ValueError): ...

class EnergyLaw:
    """Energy-dependence law for an Ikeda–Carpenter parameter."""
    @staticmethod
    def const(value: float) -> EnergyLaw:
        """Energy-independent constant value."""
        ...
    def eval(self, /, energy_ev: float) -> float:
        """Evaluate the law at `energy_ev` (eV)."""
        ...
    @staticmethod
    def exp_mev(kappa: float) -> EnergyLaw:
        """`exp(−E[meV]/kappa)` — storage fraction R(E), → 0 in the eV regime."""
        ...
    @staticmethod
    def inverse_lambda(a0: float, a1: float) -> EnergyLaw:
        """Mantid IC form `1/(a0 + a1·λ)`, λ[Å] ∝ 1/√E (α ∝ √E low-E, → 1/a0 high-E)."""
        ...
    @staticmethod
    def sqrt_e(a0: float, a1: float) -> EnergyLaw:
        """`a0·√(E[eV]) + a1` — leading epithermal scaling of the fast rate α(E)."""
        ...
class IkedaCarpenter:
    """Moderator resolution on the emission clock, with optional burst and channel broadening."""
    def __init__(
        self, flight_path_m: float, e_min_ev: float, e_max_ev: float, alpha: EnergyLaw, beta: float,
        r: EnergyLaw, n_energies: int = 64, n_tau: int = 600, burst_sigma_us: float | None = None,
        channel_fwhm_us: float | None = None, *, extend_response_nearest: bool = False,
    ) -> None: ...
    @property
    def extend_response_nearest(self) -> bool: ...
    def as_tabulated(self, /) -> TabulatedResolution:
        """The synthesized tabulated kernel — pass this anywhere a loaded resolution file (`TabulatedResolution`) is accepted."""
        ...
    @property
    def flight_path_m(self) -> float:
        """Flight path length in meters."""
        ...
    def kernel_at(self, /, energy_ev: float) -> tuple[list[float], list[float]]:
        """Sample emission delays in microseconds and densities in inverse microseconds."""
        ...
    @property
    def n_energies(self) -> int:
        """Number of synthesized reference energies."""
        ...
class IsotopeGroup:
    """Isotopes sharing one areal density in specified fractional proportions."""
    @staticmethod
    def custom(name: str, members: list[tuple[int, int, float]]) -> IsotopeGroup:
        """Create a group with arbitrary isotope/ratio pairs."""
    @staticmethod
    def from_data(name: str, members: list[tuple[ResonanceData, float]]) -> IsotopeGroup:
        """Build a group from loaded isotope evaluations and their specified fractions."""
    @property
    def is_loaded(self) -> bool:
        """Whether ENDF data has been loaded for all members."""
    def load_endf(self, /, library: str | None = None) -> None:
        """Fetch and validate ENDF data for all members."""
    @property
    def members(self) -> list[tuple[tuple[int, int], float]]:
        """Member isotopes with their fractional ratios."""
    @property
    def n_members(self) -> int:
        """Number of member isotopes."""
    @property
    def name(self) -> str:
        """Group display name."""
    @staticmethod
    def natural(z: int) -> IsotopeGroup:
        """Create a group from all natural isotopes of element Z at IUPAC abundances."""
    @property
    def resonance_data(self) -> list[ResonanceData]:
        """Get loaded resonance data for all members."""
    @staticmethod
    def subset(z: int, mass_numbers: list[int], mode: Literal["natural", "renormalized"]) -> IsotopeGroup:
        """Select isotopes at their natural shares or renormalize them to the entire material."""
    @property
    def subset_info(self) -> dict[str, Any] | None:
        """Subset mode, omitted (Z, A) pairs and retained natural fraction."""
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
class ResonanceData:
    """Evaluated resonance parameters for one isotope."""
    @property
    def endf_library(self) -> str | None: ...
    @property
    def evaluation(self) -> dict[str, Any]:
        """Source, library, ENDF identifiers and SHA-256 of the input text when available."""
    @property
    def a(self) -> int:
        """Mass number."""
    @property
    def awr(self) -> float:
        """Atomic weight ratio."""
    @property
    def l_values(self) -> list[int]:
        """Orbital angular momentum values (L) present in the data."""
    @property
    def n_resonances(self) -> int:
        """Number of resonances (across all ranges and all formalisms)."""
    @property
    def scattering_radius(self) -> float:
        """Effective scattering radius (fm)."""
    @property
    def target_spin(self) -> float:
        """Target spin (I) of the first resonance range."""
    @property
    def total_resonance_count(self) -> int:
        """Total resonance count across all ranges and formalisms."""
    @property
    def z(self) -> int:
        """Atomic number."""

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
class TabulatedResolution:
    """Resolution kernels tabulated at reference energies."""
    @property
    def extend_response_nearest(self) -> bool: ...
    @property
    def energy_range(self) -> tuple[float, float]:
        """Energy range (min, max) of the reference kernels in eV."""
        ...
    @property
    def flight_path_m(self) -> float:
        """Flight path length in meters."""
        ...
    @property
    def n_energies(self) -> int:
        """Number of reference energies."""
        ...
    @property
    def points_per_kernel(self) -> int:
        """Number of points per kernel."""
        ...
class TraceDetectabilityReport:
    """Result of a trace-detectability analysis."""
    @property
    def provenance(self) -> dict: ...
    @property
    def delta_t_spectrum(self) -> NDArray[np.float64]:
        """Energy-resolved |ΔT| spectrum for the given concentration."""
        ...
    @property
    def detectable(self) -> bool:
        """Whether the combination is detectable (SNR > threshold)."""
        ...
    @property
    def energies(self) -> NDArray[np.float64]:
        """Energies used (eV)."""
        ...
    @property
    def opaque_fraction(self) -> float:
        """Fraction of energy bins where the matrix baseline is opaque (T < 1e-15)."""
        ...
    @property
    def peak_delta_t_per_ppm(self) -> float:
        """Peak |ΔT| per ppm concentration at the most sensitive energy."""
        ...
    @property
    def peak_energy_ev(self) -> float:
        """Energy at which peak contrast occurs (eV)."""
        ...
    @property
    def peak_snr(self) -> float:
        """Estimated peak SNR at the given concentration and I₀."""
        ...
class TransmissionFit:
    """Transmission estimates with covariance for a spectrum and None for a replayed map pixel."""
    extensions: list[dict[str, str | float]]
    bound_parameters: list[str]
    default_bound_parameters: list[str]
    errors_conditional: bool
    provenance: Any
    pixel_checks: dict | None
    error_notes: list[str]
    detected_count: int
    exposure_source: str | None
    errors_scaled_by_residual_variance: bool
    region_warning: str | None
    low_count_warning: str | None
    @property
    def undetermined(self) -> list[str]: ...
    @property
    def dropped_infinite_sigma(self) -> int: ...
    @property
    def bin_averaged(self) -> bool: ...
    @property
    def max_pre_origin_fraction(self) -> float: ...
    @property
    def refinement_level(self) -> int: ...
    @property
    def max_grid_shift(self) -> float | None: ...
    @property
    def active_bounds(self) -> list[str]: ...
    @property
    def background(self) -> list[float]: ...
    @property
    def statistic(self) -> float: ...
    @property
    def chi_square(self) -> float: ...
    @property
    def covariance(self) -> list[list[float]] | None: ...
    @property
    def degrees_of_freedom(self) -> int: ...
    @property
    def densities(self) -> list[float]: ...
    @property
    def flight_path_m(self) -> float: ...
    @property
    def iterations(self) -> int: ...
    @property
    def normalization(self) -> list[float]: ...
    @property
    def predicted(self) -> list[float]: ...
    @property
    def reference_energy_ev(self) -> float: ...
    @property
    def roles(self) -> list[str]: ...
    @property
    def t0_us(self) -> float: ...
    @property
    def temperature_k(self) -> float: ...
    @property
    def temperature_uncertainty(self) -> float | None: ...
    @property
    def termination(self) -> str: ...
    stop_message: str | None
    @property
    def uncertainties(self) -> list[float | None]: ...
    @property
    def values(self) -> list[float]: ...
class TransmissionMap:
    """Per-pixel fits, failures and cancellation status in detector coordinates."""
    provenance: Any
    error_summary: dict | None
    default_bound_parameters: list[str]
    extensions: list[dict[str, str | float]]
    @property
    def errors_scaled_by_residual_variance(self) -> bool: ...
    def __init__(self, fits: np.ndarray, errors: np.ndarray, complete: bool, n_groups: int, region_fit: TransmissionFit | None=None, held_nuisance: tuple[tuple[str, str, bool], ...]=()) -> None: ...
    exposure_source: str | None
    detected_count: int
    fits: np.ndarray
    errors: np.ndarray
    complete: bool
    threads_used: int | None
    n_groups: int
    region_fit: TransmissionFit | None
    held_nuisance: tuple[tuple[str, str, bool], ...]
    held_default_bound_parameters: list[str]
    held_bound_parameters: list[str]
    @property
    def max_grid_shift_map(self) -> np.ndarray: ...
    @property
    def refinement_level_map(self) -> np.ndarray: ...
    @property
    def background_maps(self) -> np.ndarray: ...
    @property
    def dropped_infinite_sigma_map(self) -> np.ndarray: ...
    @property
    def undetermined_map(self) -> np.ndarray: ...
    @property
    def statistic_map(self) -> np.ndarray: ...
    @property
    def degrees_of_freedom_map(self) -> np.ndarray: ...
    @property
    def chi_squared_map(self) -> np.ndarray: ...
    @property
    def converged_map(self) -> np.ndarray: ...
    @property
    def density_maps(self) -> np.ndarray: ...
    @property
    def n_converged(self) -> int: ...
    @property
    def n_failed(self) -> int: ...
    @property
    def n_total(self) -> int: ...
    @property
    def normalization_maps(self) -> np.ndarray: ...
    @property
    def temperature_map(self) -> np.ndarray: ...
    @property
    def temperature_uncertainty_map(self) -> np.ndarray: ...
    @property
    def uncertainty_maps(self) -> np.ndarray: ...

def apply_resolution(
    energies: NDArray[np.float64], spectrum: NDArray[np.float64],
    resolution: TabulatedResolution | IkedaCarpenter, *, ends: str,
) -> NDArray[np.float64]:
    """Apply tabulated resolution broadening to a spectrum."""
    ...
def beer_lambert(cross_sections: NDArray[np.float64], thickness: float) -> NDArray[np.float64]:
    """Beer-Lambert transmission: T = exp(-thickness * sigma)."""
    ...
def calibrate_counts(
    sample_counts: ArrayLike, open_beam_counts: ArrayLike, bin_edges_us: ArrayLike | None,
    isotopes: list[tuple[ResonanceData, float]] | None=None, *, t0_us: float | tuple[float, float, float],
    flight_path_m: float | tuple[float, float, float] | None=None, family: str | None=None, shape=None,
    grid: tuple[float, float, int, int] | None=None, width_reference_ev: float=1.0, background: list[float | tuple[float, float, float]] | None=None,
    open_beam_background_shape: ArrayLike | None=None,
    open_beam_background_scale: float | tuple[float, float, float]=1., sample_background_shape: ArrayLike | None=None,
    sample_background_scale: float | tuple[float, float, float]=1., max_iter: int=200, progress: Callable[[int, int, float], bool] | None=None, threads: int | None=None, **kwargs: Any,
) -> tuple[Calibration, dict[str, Any]]:
    """Fit an instrument to reference counts on measured time-bin edges."""
    ...
def calibrate_transmission(
    times_us: ArrayLike, transmission: ArrayLike, sigma: ArrayLike | None,
    isotopes: list[tuple[ResonanceData, float]] | None=None, *, max_iter: int=500, progress: Callable[[int, int, float], bool] | None=None, **kwargs: Any,
) -> tuple[Calibration, dict[str, Any]]:
    """Fit energy scale and resolution to a reference of known density and free-gas effective temperature."""
    ...
def create_resonance_data(
    z: int, a: int, awr: float, scattering_radius: float, resonances: list[tuple[float, float, float, float]],
    target_spin: float = 0.0, l_groups: list[tuple[int, list[tuple[float, float, float, float]]]] | None = None,
    formalism: str | None = None,
) -> ResonanceData:
    """Create ResonanceData from parameters (for testing/custom isotopes)."""
    ...
def cross_sections(energies: NDArray[np.float64], data: ResonanceData) -> dict[str, NDArray[np.float64]]:
    """Compute cross-sections at given energies for an isotope."""
    ...
def detect_bad_pixels(
    sample: NDArray[np.float64], open_beam: NDArray[np.float64] | None = None, hot_k_mad: float | None = 6.0,
) -> NDArray[np.bool_]:
    """Combine dead and hot pixel masks from the sample and optional open beam."""
    ...
def detect_dead_pixels(data: NDArray[np.float64]) -> NDArray[np.bool_]:
    """Find detector pixels with zero counts in every bin."""
    ...
def detect_dead_pixels_chunked(chunks: list[NDArray[np.float64]]) -> NDArray[np.bool_]:
    """Find pixels with zero counts throughout any acquisition chunk."""
    ...
def detect_hot_pixels(data: NDArray[np.float64], k_mad: float = 6.0) -> NDArray[np.bool_]:
    """Detect isolated hot pixels using neighborhood and detector-wide count statistics."""
    ...
def doppler_broaden(
    energies: NDArray[np.float64], data: ResonanceData, temperature_k: float, channel: str = 'total',
) -> NDArray[np.float64]:
    """Integrate the free-gas cross section for one isotope and reaction channel."""
    ...
def element_name(z: int) -> str | None:
    """Get the element name for a given atomic number Z."""
    ...
def element_symbol(z: int) -> str | None:
    """Get the element symbol for a given atomic number Z."""
    ...
def energy_to_tof(energy_ev: float, flight_path_m: float) -> float:
    """Convert energy (eV) to time-of-flight (μs)."""
    ...
def predict_counts(bin_edges_us, expected_open, isotopes=None, *, refinement_level=0,
                   background=None, open_beam_background_shape=None, open_beam_background_scale=1.,
                   sample_background_shape=None, sample_background_scale=1., **kwargs) -> np.ndarray:
    """Predict the open and sample count spectra at the supplied beam and geometry."""
    ...
def predict_binned_transmission(bin_edges_us, isotopes=None, *, refinement_level=0, **kwargs) -> np.ndarray:
    """Predict the mean transmission in each detector bin at the supplied geometry."""
    ...
def fit_counts(
    sample_counts: ArrayLike, open_beam_counts: ArrayLike, bin_edges_us: ArrayLike | None=None,
    isotopes: list[tuple[ResonanceData, float]] | None=None, *, background: list[float | tuple[float, float, float]] | None=None,
    open_beam_background_shape: ArrayLike | None=None,
    open_beam_background_scale: float | tuple[float, float, float]=1., sample_background_shape: ArrayLike | None=None,
    sample_background_scale: float | tuple[float, float, float]=1., max_iter: int=200, progress: Callable[[int, int, float], bool] | None=None, **kwargs: Any,
) -> CountsFit:
    """Fit paired one-dimensional count spectra in increasing detector-time order."""
    ...
def fit_transmission(
    times_us: ArrayLike, transmission: ArrayLike, sigma: ArrayLike | None,
    isotopes: list[tuple[ResonanceData, float]] | None=None, *, max_iter: int=500, progress: Callable[[int, int, float], bool] | None=None, **kwargs: Any,
) -> TransmissionFit:
    """Fit a transmission spectrum with its measured standard deviations."""
    ...
def forward_model(
    energies: NDArray[np.float64], isotopes: list[tuple[ResonanceData, float]] | None = None,
    temperature_k: float = ..., flight_path_m: float | None = None, delta_t_us: float | None = None,
    delta_l_m: float | None = None, resolution: TabulatedResolution | IkedaCarpenter | Literal["none"] | None = None,
    delta_e_us: float | None = None, groups: list[tuple[IsotopeGroup, float]] | None = None,
) -> NDArray[np.float64]:
    """Compute transmission for a sample of isotopes or isotope groups."""
    ...
def intervals_intersect(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Intersect two lists of half-open time intervals."""
    ...
def intervals_where(
    times: NDArray[np.float64] | list[float], values: NDArray[np.float64] | list[float], duration_s: float,
    min_value: float | None = None, max_value: float | None = None,
) -> list[tuple[float, float]]:
    """Find the intervals where a transition log lies within the inclusive thresholds."""
    ...
def load_endf(z: int, a: int, library: str | None = None, mat: int | None = None) -> ResonanceData:
    """Load the selected library evaluation and verify its isotope."""
    ...
def load_endf_file(path: str) -> ResonanceData:
    """Load a local ENDF text file or ZIP archive."""
    ...
def load_nexus_bank_spectrum(
    path: str, bank: str, n_bins: int, tof_min_us: float, tof_max_us: float,
    keep_intervals: list[tuple[float, float]] | None = None,
) -> BankSpectrum:
    """Histogram one event bank on a detector time axis in microseconds."""
    ...
def load_nexus_events(
    path: str, n_bins: int, tof_min_us: float, tof_max_us: float, height: int, width: int, *, tof_unit: str | None = None,
) -> NexusData:
    """Load event data from a NeXus/HDF5 file, histogramming into TOF bins."""
    ...
def load_nexus_histogram(path: str, multi_angle_mode: str = 'error', angle_index: int = 0, *, tof_unit: str | None = None) -> NexusData:
    """Load detector histograms and measured time-bin edges from NeXus."""
    ...
def load_resolution(path: str, flight_path_m: float, *, extend_response_nearest: bool = False) -> TabulatedResolution:
    """Load a tabulated resolution function from a VENUS/FTS-format file."""
    ...
def load_tiff_folder(
    folder: str, pattern: str | None = None, sum_chunks: bool = True, pixel_policy: str = 'reject', *,
    return_info: bool = False,
) -> NDArray[np.float64] | tuple[NDArray[np.float64], dict[str, Any]]:
    """Load single-frame TIFFs in detector frame order."""
    ...
def load_tiff_stack(path: str, pixel_policy: str = 'reject') -> NDArray[np.float64]:
    """Load a multi-frame TIFF file in (frame, row, column) order."""
    ...
def map_counts(
    sample_counts: ArrayLike, open_beam_counts: ArrayLike, bin_edges_us: ArrayLike | None=None,
    isotopes: list[tuple[ResonanceData, float]] | None=None, *, dead_pixels: ArrayLike | None=None, progress: Callable[[int, int, None], bool] | Callable[[int, int], bool] | None=None, keep_map_spectra: bool=False,
    background: list[float | tuple[float, float, float]] | None=None,
    open_beam_background_shape: ArrayLike | None=None,
    open_beam_background_scale: float | tuple[float, float, float]=1., sample_background_shape: ArrayLike | None=None,
    sample_background_scale: float | tuple[float, float, float]=1., max_iter: int=200, **kwargs: Any,
) -> CountsMap:
    """Fit paired cubes with axes (time bin, row, column)."""
    ...
def map_transmission(
    times_us: ArrayLike, transmission: ArrayLike, sigma: ArrayLike | None,
    isotopes: list[tuple[ResonanceData, float]] | None=None, *, max_iter: int=500, progress: Callable[[int, int, None], bool] | Callable[[int, int], bool] | None=None, **kwargs: Any,
) -> TransmissionMap:
    """Fit a (time, row, column) cube with optional progress and cancellation."""
    ...
def natural_abundance(z: int, a: int) -> float | None:
    """Get the natural isotopic abundance for a specific isotope."""
    ...
def natural_isotopes(z: int) -> list[tuple[tuple[int, int], float]]:
    """Get all naturally occurring isotopes for an element."""
    ...
def normalize(
    sample: NDArray[np.float64], open_beam: NDArray[np.float64], pc_sample: float, pc_ob: float,
    dark_current: NDArray[np.float64] | None = None,
    dark_scales: tuple[float, float] = (1., 1.),
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Normalize raw sample and open-beam data to transmission."""
    ...
def parse_isotope_str(s: str) -> tuple[int, int] | None:
    """Parse an isotope string like "U-238" into (Z, A)."""
    ...
def probe_nexus(path: str) -> NexusMetadata:
    """Probe a NeXus/HDF5 file for available data without loading it."""
    ...
def read_run_log(path: str, pv: str) -> RunLog:
    """Read a DASlogs process variable as a transition log."""
    ...
def read_tof_sidecar(path: str, n_frames: int | None = None) -> NDArray[np.float64]:
    """Read frame starts in seconds and return microsecond edges with the final frame width repeated."""
    ...
def require_matching_edges(sample: ArrayLike, open_beam: ArrayLike) -> None:
    """Require identical measured detector time-bin edges for both arms."""
    ...
def resolution_broaden(
    energies: NDArray[np.float64], cross_sections: NDArray[np.float64], flight_path_m: float, delta_t_us: float,
    delta_l_m: float, delta_e_us: float = 0.0, *, ends: str,
) -> NDArray[np.float64]:
    """Apply Gaussian resolution broadening to a cross-section or spectrum array."""
    ...
def run_health(
    path: str, pause_pv: str = 'pause', power_pv: str = 'proton_charge', power_dip_fraction: float = 0.5,
) -> RunHealth:
    """Summarize pause and beam-power logs from a NeXus acquisition."""
    ...
def tof_to_energy(tof_us: float, flight_path_m: float) -> float:
    """Convert time-of-flight (μs) to energy (eV)."""
    ...
def tof_to_energy_centers(
    tof_edges: NDArray[np.float64], flight_path_m: float, delay_us: float,
) -> NDArray[np.float64]:
    """Convert TOF bin edges to energy bin centers."""
    ...
def trace_detectability(
    matrix: ResonanceData, matrix_density: float, trace: ResonanceData, trace_ppm: float,
    energies: NDArray[np.float64], i0: float, temperature_k: float = ..., flight_path_m: float | None = None,
    delta_t_us: float | None = None, delta_l_m: float | None = None,
    resolution: TabulatedResolution | IkedaCarpenter | Literal["none"] | None = None, delta_e_us: float | None = None,
    snr_threshold: float = ...,
) -> TraceDetectabilityReport:
    """Estimate the detectability of a trace isotope in a matrix."""
    ...
def trace_detectability_survey(
    matrix: ResonanceData, matrix_density: float, trace_candidates: list[ResonanceData], trace_ppm: float,
    energies: NDArray[np.float64], i0: float, temperature_k: float = ..., flight_path_m: float | None = None,
    delta_t_us: float | None = None, delta_l_m: float | None = None,
    resolution: TabulatedResolution | IkedaCarpenter | Literal["none"] | None = None, delta_e_us: float | None = None,
    snr_threshold: float = ...,
) -> list[tuple[str, TraceDetectabilityReport]]:
    """Estimate detectability for each trace isotope in a common matrix."""
    ...

mod dataset;
pub use dataset::*;
mod axis;
mod calibration_record;
mod settings;
pub use axis::*;
use ndarray::Array2;
use serde::{Deserialize, Serialize};
pub use settings::*;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub enum EvaluationSource {
    Synthetic,
    Text,
    Local,
    Library,
    #[default]
    #[serde(other)]
    Unknown,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct Evaluation {
    pub source: EvaluationSource,
    pub embedded: bool,
    pub library: Option<String>,
    pub sha256: Option<String>,
    pub mat: Option<u32>,
    pub nlib: Option<u32>,
    pub nmod: Option<u32>,
    pub lis: Option<u32>,
    pub liso: Option<u32>,
    pub nfor: Option<u32>,
    pub nver: Option<u32>,
    pub lrel: Option<u32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MemberEvaluation {
    pub isotope: crate::types::Isotope,
    pub evaluation: Evaluation,
}

pub const TEMPERATURE_MODEL: &str = "free-gas effective temperature";

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ScatteringLimit {
    pub minimum_ev: f64,
    pub warning: String,
}

impl ScatteringLimit {
    /// Preserve exact warning thresholds when detector times round-trip through energy.
    pub fn energy_at(scale: crate::units::EnergyScale, time_us: f64) -> f64 {
        [1., 5.]
            .into_iter()
            .find(|&e| scale.tof_us(e) == time_us)
            .unwrap_or_else(|| scale.energy_ev(time_us))
    }

    pub fn at(minimum_ev: f64) -> Option<Self> {
        (minimum_ev < 5.).then(|| {
            let caution = if minimum_ev <= 1. {
                "At or below 1 eV, the free-atom model can give large errors for solids."
            } else {
                "Check the free-atom approximation for solids below 5 eV."
            };
            let energy = if minimum_ev.abs() < 1e-4 && minimum_ev != 0. {
                format!("{minimum_ev:.5e}")
            } else {
                format!("{minimum_ev:.6}").trim_end_matches('0').trim_end_matches('.').to_owned()
            };
            Self {
                minimum_ev,
                warning: format!(
                    "{caution} Minimum energy: {energy} eV. Bound-atom and coherent scattering are not modelled (ENDF-102 §7.1)."
                ),
            }
        })
    }
}

fn temperature_model() -> String {
    TEMPERATURE_MODEL.into()
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TableExtension {
    pub table: String,
    pub start: f64,
    pub end: f64,
    pub unit: String,
}

impl std::fmt::Display for TableExtension {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Nearest {} used from {} to {} {}.",
            self.table, self.start, self.end, self.unit
        )
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Provenance {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub light_time_note: Option<String>,
    #[serde(default)]
    pub first_collision: Option<FirstCollision>,
    #[serde(default)]
    pub thickness: Thickness,
    #[serde(default)]
    pub residual_screen: ResidualScreen,
    #[serde(default)]
    pub calibration_transfer: CalibrationTransfer,
    #[serde(default)]
    pub calibration_coverage: CalibrationCoverage,
    #[serde(default = "temperature_model")]
    pub temperature_model: String,
    #[serde(default)]
    pub scattering_limit: Option<ScatteringLimit>,
    #[serde(default)]
    pub evaluations: Vec<MemberEvaluation>,
    #[serde(default)]
    pub library_spread_assessed: bool,
    #[serde(default)]
    pub extensions: Vec<TableExtension>,
    #[serde(default)]
    pub flux_weighting: String,
    #[serde(default)]
    pub incident_flux: Option<Vec<(f64, f64)>>,
    #[serde(default)]
    pub detected_count: usize,
    #[serde(default)]
    pub endf_library: Option<String>,
    #[serde(default)]
    pub exposure: Option<RecordedExposure>,
    pub axis: Axis,
    pub settings: FitSettings,
    pub geometry: Geometry,
    pub calibration: Option<SavedCalibration>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Statistic {
    ChiSquare(f64),
    Deviance(f64),
}

impl Statistic {
    pub fn half_deviance(self) -> Option<f64> {
        match self {
            Self::Deviance(v) => Some(v * 0.5),
            Self::ChiSquare(_) => None,
        }
    }

    pub fn reduced(self, dof: usize) -> Option<f64> {
        let (Self::ChiSquare(v) | Self::Deviance(v)) = self;
        (dof > 0 && v.is_finite() && v >= 0.).then(|| v / dof as f64)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Estimate {
    pub name: String,
    pub value: f64,
    pub standard_error: Option<f64>,
    pub bound: Bound,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum Bound {
    Free,
    Lower,
    Upper,
    Fixed,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct GridDiagnostics {
    #[serde(default)]
    pub uniform_fallback_bins: usize,
    pub bin_averaged: bool,
    pub level: usize,
    pub max_shift: Option<f64>,
    pub max_pre_origin_fraction: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Residuals {
    pub values: Vec<Option<f64>>,
    pub mean: Option<f64>,
    pub rms: Option<f64>,
    pub max_abs: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FitReport {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// Absent when pixel diagnostics were not evaluated.
    pub pixel_checks: Option<PixelChecks>,
    #[serde(default)]
    pub default_bound_parameters: Vec<String>,
    #[serde(default)]
    pub region_warning: Option<String>,
    #[serde(default)]
    pub weight_warning: Option<String>,
    #[serde(default)]
    pub low_count_warning: Option<String>,
    #[serde(default)]
    pub fitted_calibration: Option<SavedCalibration>,
    #[serde(default)]
    pub parameter_names: Vec<String>,
    pub selection: Selection,
    pub provenance: Arc<Provenance>,
    #[serde(flatten, with = "fit_estimates")]
    pub estimates: Vec<Estimate>,
    pub statistic: Statistic,
    pub degrees_of_freedom: usize,
    pub termination: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_message: Option<String>,
    pub iterations: usize,
    pub grid: GridDiagnostics,
    pub undetermined: Vec<String>,
    pub dropped_bins: usize,
    pub predicted: Vec<f64>,
    pub residuals: Residuals,
    #[serde(default)]
    pub standardized_residuals: Option<Residuals>,
    #[serde(default)]
    pub covariance_names: Vec<String>,
    pub covariance: Vec<Vec<Option<f64>>>,
    pub reference_energy_ev: f64,
    pub errors_scaled_by_residual_variance: bool,
    pub counts: Option<Arc<CountSpectra>>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CountSpectra {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sensitivity: Option<CountSensitivity>,
    pub expected_open: Vec<f64>,
    pub expected_sample: Vec<f64>,
    pub open: Vec<u64>,
    pub sample: Vec<u64>,
    pub densities: Vec<f64>,
    pub half_deviance: f64,
    pub degrees_of_freedom: usize,
    pub iterations: usize,
    pub observed_transmission: Vec<f64>,
    pub scaled_open: Vec<f64>,
}

impl CountSpectra {
    /// Empty observed arrays indicate unavailable counts, including in excluded bins.
    pub fn clear_observations(&mut self) {
        self.sample.clear();
        self.open.clear();
        self.observed_transmission.clear();
        self.scaled_open.clear();
    }
}

mod limits;
pub use limits::*;
mod shape;
pub use shape::*;
mod map;
pub use map::*;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CalibrationReport {
    #[serde(default)]
    pub default_bound_parameters: Vec<String>,
    #[serde(default)]
    pub region_warning: Option<String>,
    #[serde(default)]
    pub weight_warning: Option<String>,
    #[serde(default)]
    pub provenance: Option<Arc<Provenance>>,
    #[serde(default)]
    pub bound_parameters: Vec<String>,
    #[serde(default)]
    pub errors_conditional: bool,
    #[serde(default)]
    pub flux_weighting: String,
    #[serde(default)]
    pub threads_used: Option<usize>,
    pub errors_scaled_by_residual_variance: bool,
    pub calibration: SavedCalibration,
    pub standard_errors: Vec<Option<f64>>,
    pub statistic: Statistic,
    pub degrees_of_freedom: usize,
    pub termination: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_message: Option<String>,
    pub iterations: usize,
    pub grid: GridDiagnostics,
    pub reference_energy_ev: f64,
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Serialize, Deserialize)]
pub struct Geometry {
    pub time_zero_us: Option<f64>,
    pub flight_path_m: Option<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Rect {
    pub y_start: usize,
    pub y_end: usize,
    pub x_start: usize,
    pub x_end: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum Selection {
    Pixel(usize, usize),
    Region(Vec<Rect>),
    /// True selects the pixel at the corresponding row and column.
    Map(Array2<bool>),
}

#[derive(Clone, Debug, thiserror::Error)]
pub enum RecordError {
    #[error("{0}")]
    Input(String),
    #[error("{0}")]
    Geometry(String),
}

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize, thiserror::Error)]
pub enum PixelFailure {
    #[error("Unknown pixel status {0}.")]
    InvalidStatus(u8),
    #[error("Check the pixel inputs.")]
    Input,
    #[error("Check the flight path and time origin.")]
    Geometry,
    #[error("Check the model and parameter bounds.")]
    Model,
    #[error("Check the detector data.")]
    Io,
    #[error("Adjust the starts and repeat the fit.")]
    Convergence,
    #[error("Run the map again to finish.")]
    Cancelled,
}

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum Exposure {
    Override(f64),
    ProtonCharges { sample: f64, open: f64 },
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum RecordedExposure {
    /// Equal exposures assumed without a user-supplied ratio.
    Equal,
    Override(f64),
    ProtonCharges {
        sample: f64,
        open: f64,
    },
}

impl From<Exposure> for RecordedExposure {
    fn from(value: Exposure) -> Self {
        match value {
            Exposure::Override(ratio) => Self::Override(ratio),
            Exposure::ProtonCharges { sample, open } => Self::ProtonCharges { sample, open },
        }
    }
}

impl RecordedExposure {
    /// Reconstruct the exposure used for a stored prediction.
    pub fn for_replay(self) -> Exposure {
        match self {
            Self::Equal => Exposure::Override(1.),
            Self::Override(ratio) => Exposure::Override(ratio),
            Self::ProtonCharges { sample, open } => Exposure::ProtonCharges { sample, open },
        }
    }
}

impl Exposure {
    pub fn ratio(self) -> f64 {
        match self {
            Self::Override(ratio) => ratio,
            Self::ProtonCharges { sample, open } => sample / open,
        }
    }
}

#[derive(Clone, Copy)]
pub enum EstimateRole<'a> {
    Density(&'a FitGroup),
    /// Free-gas effective temperature in kelvin.
    Temperature,
    Normalization(usize),
    Background(usize),
    TimeOrigin,
    FlightPath,
    Resolution(usize),
}

impl EstimateRole<'_> {
    pub fn name(self) -> String {
        match self {
            Self::Density(g) => g.density_name(),
            Self::Temperature => "temperature".into(),
            Self::Normalization(i) => format!("normalization coefficient {}", i + 1),
            Self::Background(i) => format!("background coefficient {}", i + 1),
            Self::TimeOrigin => "time origin".into(),
            Self::FlightPath => "flight path".into(),
            Self::Resolution(i) => format!("resolution parameter {}", i + 1),
        }
    }
}

mod fit_estimates {
    use super::*;

    pub(super) fn bound_names(estimates: &[Estimate]) -> impl Iterator<Item = &str> {
        estimates
            .iter()
            .filter(|e| matches!(e.bound, Bound::Lower | Bound::Upper))
            .map(|e| e.name.as_str())
    }

    pub(super) fn serialize<S: serde::Serializer>(
        estimates: &[Estimate],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        struct Fields<'a> {
            estimates: &'a [Estimate],
            bound_parameters: Vec<&'a str>,
            errors_conditional: bool,
        }
        let bound_parameters = bound_names(estimates).collect::<Vec<_>>();
        Fields {
            estimates,
            errors_conditional: !bound_parameters.is_empty(),
            bound_parameters,
        }
        .serialize(serializer)
    }

    pub(super) fn deserialize<'de, D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<Estimate>, D::Error> {
        #[derive(Deserialize)]
        struct Fields {
            estimates: Vec<Estimate>,
        }
        Ok(Fields::deserialize(deserializer)?.estimates)
    }
}

impl FitReport {
    pub fn bound_parameters(&self) -> impl Iterator<Item = &str> {
        fit_estimates::bound_names(&self.estimates)
    }

    pub fn errors_conditional(&self) -> bool {
        self.bound_parameters().next().is_some()
    }

    pub fn estimate(&self, role: EstimateRole<'_>) -> Option<&Estimate> {
        let name = role.name();
        self.estimates.iter().find(|e| e.name == name)
    }
}

impl MapReport {
    pub fn estimate(&self, role: EstimateRole<'_>) -> Option<&EstimateMap> {
        self.estimates.get(&role.name())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PredictionProvenance {
    #[serde(default)]
    pub temperature_k: Option<f64>,
    #[serde(default = "temperature_model")]
    pub temperature_model: String,
    #[serde(default)]
    pub scattering_limit: Option<ScatteringLimit>,
    #[serde(default)]
    pub evaluations: Vec<MemberEvaluation>,
    #[serde(default)]
    pub library_spread_assessed: bool,
    #[serde(default)]
    pub extensions: Vec<TableExtension>,
    pub instrument: TransmissionInstrument,
    pub flight_path_m: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PredictionReport<P = PredictionProvenance> {
    pub predicted: Vec<f64>,
    pub provenance: P,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DetectabilityReport {
    pub provenance: PredictionProvenance,
    pub energies: Vec<f64>,
    pub delta_t_spectrum: Vec<f64>,
    pub peak_delta_t_per_ppm: f64,
    pub peak_energy_ev: f64,
    pub peak_snr: f64,
    pub detectable: bool,
    pub opaque_fraction: f64,
    pub threshold: f64,
    pub opaque: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EnergySupport {
    pub intervals_ev: Vec<[f64; 2]>,
    pub gaps_ev: Vec<[f64; 2]>,
    pub response_ev: Vec<[f64; 2]>,
    #[serde(default)]
    pub minimum_response_share: Option<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LineResidual {
    pub energy_ev: f64,
    pub z: u32,
    pub a: u32,
    pub bins: usize,
    pub mean: Option<f64>,
    pub rms: Option<f64>,
    pub max_abs: Option<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReferenceSupport {
    #[serde(default)]
    pub terms: Vec<ReferenceSensitivity>,
    pub window: EnergySupport,
    pub weighting: String,
    pub lines: Vec<LineResidual>,
    pub width_reference_ev: Option<f64>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(tag = "status")]
pub enum CalibrationCoverage {
    #[default]
    Unknown,
    Unused,
    Compared {
        sample: EnergySupport,
        extrapolated: bool,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CalibrationError {
    pub name: String,
    pub standard_error: f64,
    #[serde(default)]
    pub mean_shift: f64,
    #[serde(default)]
    pub shifts: Vec<[f64; 2]>,
    /// Central changes per unit in calibration covariance order.
    pub sensitivity: Vec<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CalibrationTransfer {
    #[serde(default)]
    pub reference_terms: Vec<ReferenceEffect>,
    pub status: String,
    pub errors: Vec<CalibrationError>,
    #[serde(default)]
    pub covariance: Vec<Vec<f64>>,
    #[serde(default)]
    pub directions: Vec<Vec<f64>>,
}

impl Default for CalibrationTransfer {
    fn default() -> Self {
        Self {
            reference_terms: vec![],
            status: "not included: no recorded fit sensitivity".into(),
            errors: vec![],
            covariance: vec![],
            directions: vec![],
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ReferenceSensitivity {
    pub source: String,
    pub step: f64,
    pub uncertainty: Option<f64>,
    pub minus: Vec<f64>,
    pub plus: Vec<f64>,
    pub status: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ReferenceEffect {
    pub source: String,
    pub name: String,
    pub shift: Option<f64>,
    /// Signed sample change per negative reference step.
    pub minus: Option<f64>,
    /// Signed sample change per positive reference step.
    pub plus: Option<f64>,
    /// Sample change at the full negative reference increment.
    pub refit_minus: Option<f64>,
    /// Sample change at the full positive reference increment.
    pub refit_plus: Option<f64>,
    pub standard_error: Option<f64>,
    pub status: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ResidualScreen {
    pub status: String,
    pub units: String,
    pub trials: usize,
    pub deficit: Option<Deficit>,
    #[serde(default)]
    pub independent_gaussian_union_bound: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Deficit {
    pub first_bin: usize,
    pub bins: usize,
    pub interval_ev: [f64; 2],
    pub response_ev: Option<[f64; 2]>,
    #[serde(default)]
    pub minimum_response_share: Option<f64>,
    pub mean: f64,
    pub score: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Thickness {
    pub status: String,
    pub pixels: usize,
    pub density_sd: Vec<DensitySpread>,
    pub shifts: Vec<DensityBias>,
}
impl Default for Thickness {
    fn default() -> Self {
        Self {
            status: "Region not checked for uneven thickness: no fitted map.".into(),
            pixels: 0,
            density_sd: vec![],
            shifts: vec![],
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DensityBias {
    pub name: String,
    pub shift: f64,
    pub statistical_sd: f64,
    pub flagged: bool,
}
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DensitySpread {
    pub mean: f64,
    pub noise_variance: f64,
    pub excess_sd: f64,
    pub variance_se: f64,
    pub significant: bool,
    pub limited: bool,
    pub name: String,
    pub sd: f64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct FirstCollision {
    pub scope: String,
    pub bins: Vec<usize>,
    pub energy_ev: Vec<f64>,
    pub direct: Vec<f64>,
    pub removed: Vec<f64>,
    pub elastic_share: Vec<Option<f64>>,
    pub incident_fraction: Vec<f64>,
    pub relative_to_direct: Vec<Option<f64>>,
    pub max_elastic_share: Option<CollisionPeak>,
    pub max_incident_fraction: Option<CollisionPeak>,
    pub max_relative_to_direct: Option<CollisionPeak>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CollisionPeak {
    pub bin: usize,
    pub energy_ev: f64,
    pub value: f64,
}

mod sensitivity;
pub use sensitivity::*;

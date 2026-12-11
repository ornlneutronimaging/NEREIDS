use crate::settings::{FitSettings, SavedCalibration};
use ndarray::Array2;
use nereids_core::units::EnergyScale;
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, sync::Arc};
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, thiserror::Error)]
pub enum AnalysisError {
    #[error("Analysis cancelled. Run again to finish.")]
    Cancelled,
    #[error("{0}")]
    Input(String),
    #[error("{0}")]
    Geometry(String),
    #[error("{message}")]
    Model {
        message: String,
        bin: Option<usize>,
        time_us: Option<f64>,
        energy_ev: Option<f64>,
        parameter: Option<String>,
    },
    #[error("{message}")]
    Convergence {
        message: String,
        parameters: Vec<f64>,
        statistic: Option<Statistic>,
        iterations: usize,
    },
    #[error("{0}")]
    Io(String),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Provenance {
    pub axis: crate::axis::Axis,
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
    pub selection: Selection,
    pub provenance: Arc<Provenance>,
    pub estimates: Vec<Estimate>,
    pub statistic: Statistic,
    pub degrees_of_freedom: usize,
    pub termination: String,
    pub iterations: usize,
    pub grid: GridDiagnostics,
    pub undetermined: Vec<String>,
    pub dropped_bins: usize,
    pub predicted: Vec<f64>,
    pub residuals: Residuals,
    #[serde(default)]
    pub covariance_names: Vec<String>,
    pub covariance: Vec<Vec<Option<f64>>>,
    pub reference_energy_ev: f64,
    pub errors_scaled_by_residual_variance: bool,
    pub counts: Option<Arc<CountSpectra>>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CountSpectra {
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
    pub open_residuals: Residuals,
    pub sample_residuals: Residuals,
    pub beam_coefficients: Vec<f64>,
    pub beam_shape_held: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EstimateMap {
    pub value: Array2<Option<f64>>,
    pub standard_error: Array2<Option<f64>>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MapReport {
    #[serde(default = "complete_map")]
    pub complete: bool,
    pub provenance: Arc<Provenance>,
    pub estimates: BTreeMap<String, EstimateMap>,
    pub pixels: Array2<Option<Result<Arc<FitReport>, AnalysisError>>>,
    pub statistic: Array2<Option<Statistic>>,
    pub degrees_of_freedom: Array2<Option<usize>>,
    pub status_counts: BTreeMap<String, usize>,
}

fn complete_map() -> bool {
    true
}

impl MapReport {
    pub fn pixel(
        &self,
        row: usize,
        column: usize,
    ) -> Option<&Result<Arc<FitReport>, AnalysisError>> {
        self.pixels.get((row, column))?.as_ref()
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CalibrationReport {
    pub errors_scaled_by_residual_variance: bool,
    pub calibration: SavedCalibration,
    pub standard_errors: Vec<Option<f64>>,
    pub statistic: Statistic,
    pub degrees_of_freedom: usize,
    pub termination: String,
    pub iterations: usize,
    pub grid: GridDiagnostics,
    pub reference_energy_ev: f64,
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Serialize, Deserialize)]
pub struct Geometry {
    pub time_zero_us: Option<f64>,
    pub flight_path_m: Option<f64>,
}

impl Geometry {
    pub fn scale(self, physical: bool) -> Result<EnergyScale, AnalysisError> {
        if !physical && (self.flight_path_m.is_none() || self.time_zero_us.is_none()) {
            return Ok(EnergyScale::nominal(1.));
        }
        match (self.time_zero_us, self.flight_path_m) {
            (Some(t), Some(l)) if t.is_finite() && l.is_finite() && l > 0. => Ok(EnergyScale {
                t0_us: t,
                flight_path_m: l,
            }),
            _ => Err(AnalysisError::Geometry(
                "Enter a time origin and a positive flight path.".into(),
            )),
        }
    }
}

impl From<crate::error::IoError> for AnalysisError {
    fn from(error: crate::error::IoError) -> Self {
        Self::Io(format!("Check the input data. {error}"))
    }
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

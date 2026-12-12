use crate::{PixelFailure, Statistic};
use serde::{Deserialize, Serialize};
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

impl From<nereids_io::error::IoError> for AnalysisError {
    fn from(error: nereids_io::error::IoError) -> Self {
        Self::Io(format!("Check the input data. {error}"))
    }
}

impl From<nereids_core::records::RecordError> for AnalysisError {
    fn from(error: nereids_core::records::RecordError) -> Self {
        use nereids_core::records::RecordError;
        match error {
            RecordError::Input(message) => Self::Input(message),
            RecordError::Geometry(message) => Self::Geometry(message),
        }
    }
}

impl From<AnalysisError> for PixelFailure {
    fn from(error: AnalysisError) -> Self {
        match error {
            AnalysisError::Input(_) => Self::Input,
            AnalysisError::Geometry(_) => Self::Geometry,
            AnalysisError::Model { .. } => Self::Model,
            AnalysisError::Convergence { .. } => Self::Convergence,
            AnalysisError::Io(_) => Self::Io,
            AnalysisError::Cancelled => Self::Cancelled,
        }
    }
}

impl From<nereids_physics::resolution::ResolutionError> for AnalysisError {
    fn from(error: nereids_physics::resolution::ResolutionError) -> Self {
        use nereids_physics::resolution::ResolutionError::*;
        match error {
            InvalidFlightPath => {
                AnalysisError::Geometry("Supply a finite positive flight path.".into())
            }
            InvalidTime | FlightGrid(_) => {
                AnalysisError::Geometry(format!("Check the detector times and bin edges. {error}"))
            }
            _ => AnalysisError::Input(format!(
                "Check the pulse shape and resolution grid. {error}"
            )),
        }
    }
}

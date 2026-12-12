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
        use nereids_io::error::IoError;
        let message = match error {
            IoError::BadPixelValue {
                frame,
                index,
                value,
                ..
            } => format!(
                "Frame {frame} has an invalid intensity of {value} at pixel {index}. Mask the pixel or supply corrected data."
            ),
            IoError::FileNotFound(path, _) => {
                format!("Check the file path and read access for {path}.")
            }
            IoError::NotADirectory(path) => format!("Select an input directory for {path}."),
            IoError::TiffDecode(detail) => format!("Supply a readable TIFF image. {detail}"),
            IoError::TiffEncode(detail) | IoError::WriteError(detail) => {
                format!("Check the destination and write access. {detail}")
            }
            IoError::Hdf5Error(detail) => format!("Check the HDF5 archive. {detail}"),
            IoError::NoMatchingFiles { directory, pattern } => {
                format!("Choose a directory containing files matching {pattern} in {directory}.")
            }
            IoError::DimensionMismatch {
                expected,
                got,
                frame,
            } => format!(
                "Frame {frame} has dimensions {} × {}. Supply frames of {} × {}.",
                got.0, got.1, expected.0, expected.1
            ),
            IoError::EdgeMismatch { index, .. } => {
                format!("Supply matching sample and open-beam edges at bin {index}.")
            }
            IoError::ChunkMismatch { details, .. } => {
                format!("Check the input frame sequence. {details}")
            }
            _ => format!("Check the input data. {error}"),
        };
        Self::Io(message)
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

impl AnalysisError {
    pub fn missing_spectrum() -> Self {
        Self::Input("Load normalized data for this spectrum.".into())
    }
    pub fn missing_axis() -> Self {
        Self::Input("Supply the measured spectrum axis.".into())
    }
    pub fn missing_reference_pixel() -> Self {
        Self::Input("Select a reference pixel for calibration.".into())
    }
    pub fn missing_isotope(z: u32, a: u32) -> Self {
        Self::Input(format!("Load resonance data for Z={z}, A={a}."))
    }
}

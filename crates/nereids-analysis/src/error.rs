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
    Io(#[source] IoFailure),
    #[error("{summary} {detail}")]
    Data { summary: String, detail: String },
}

#[derive(Clone, Debug, Serialize, Deserialize, thiserror::Error)]
#[serde(transparent)]
#[error("{message}")]
pub struct IoFailure {
    message: String,
    #[source]
    #[serde(skip)]
    pub source: Option<std::sync::Arc<nereids_io::error::IoError>>,
}

impl PartialEq for IoFailure {
    fn eq(&self, other: &Self) -> bool {
        self.message == other.message
    }
}

impl From<String> for IoFailure {
    fn from(message: String) -> Self {
        Self {
            message,
            source: None,
        }
    }
}

impl From<nereids_io::error::IoError> for AnalysisError {
    fn from(error: nereids_io::error::IoError) -> Self {
        use nereids_io::error::IoError;
        let message = match &error {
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
        Self::Io(IoFailure {
            message,
            source: Some(std::sync::Arc::new(error)),
        })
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
            AnalysisError::Input(_) | AnalysisError::Data { .. } => Self::Input,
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

impl AnalysisError {
    pub fn summary(&self) -> String {
        match self {
            Self::Convergence { iterations: 1, .. } =>
                "The fit stopped after one iteration. Increase the iteration limit.".into(),
            Self::Convergence { iterations, .. } if *iterations > 1 =>
                format!("The fit stopped after {iterations} iterations. Increase the iteration limit or adjust the starting values."),
            Self::Convergence { .. } =>
                "The fit did not converge. Adjust the starting values or increase the iteration limit.".into(),
            Self::Data {summary,..} => summary.clone(),
            _ => self.to_string(),
        }
    }

    pub fn missing_sample() -> Self {
        Self::Input("Sample data are missing. Load the sample frames.".into())
    }
    pub fn unmatched_beam(sample: &[usize], beam: &[usize]) -> Self {
        let dimensions = |shape: &[usize]| {
            shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(" × ")
        };
        Self::Data {
            summary: "Sample and open beam dimensions differ. Supply matching stacks.".into(),
            detail: format!(
                "Sample dimensions {} differ from open-beam dimensions {}.",
                dimensions(sample),
                dimensions(beam)
            ),
        }
    }
    pub fn invalid_bin_count(bins: usize, frames: usize) -> Self {
        Self::Input(format!(
            "The energy grid has {bins} points for {frames} frames. Check the spectrum units and bin edges."
        ))
    }
    pub fn missing_pulse() -> Self {
        Self::Input("The pulse data are missing. Load a tabulated pulse file.".into())
    }
    pub fn missing_report() -> Self {
        Self::Input("This project has no fit report. Run the fit again.".into())
    }
    pub fn missing_uncertainties() -> Self {
        Self::Input("Supply the original uncertainties or fit the map again.".into())
    }
    pub fn rebin_counts() -> Self {
        Self::Input("Sample and open-beam counts are required. Load both stacks.".into())
    }
    pub fn rebin_shape() -> Self {
        Self::Input("Check that sample, open beam and bin edges have matching dimensions.".into())
    }
    pub fn missing_matrix() -> Self {
        Self::Input(
            "The matrix has no usable isotope data. Load nuclear data for a matrix isotope.".into(),
        )
    }
    pub fn missing_trace() -> Self {
        Self::Input("No trace isotope has data. Load nuclear data for a trace isotope.".into())
    }
    pub fn trace_failure(detail: String) -> Self {
        Self::Data { summary:"Some trace concentrations could not be evaluated. Check the isotope data and energy range.".into(), detail }
    }
    pub fn incomplete_group(library: &str) -> Self {
        Self::Input(format!(
            "{library} lacks some naturally occurring isotopes. Choose another library or individual isotopes."
        ))
    }
    pub fn unselected_isotope(label: &str) -> Self {
        Self::Input(format!(
            "The file contains data for {label}. Add that isotope or choose a matching file."
        ))
    }

    pub fn unavailable_isotope(symbol: &str) -> Self {
        Self::Input(format!(
            "The selected library has no data for {symbol}. Choose another library or remove the isotope."
        ))
    }

    pub fn project_warning() -> Self {
        Self::Input("The project needs attention. Review its inputs.".into())
    }

    pub fn fetch_failed(symbols: &str) -> Self {
        Self::Input(format!(
            "Nuclear data could not be retrieved for {symbols}. Retry or choose another library."
        ))
    }

    pub fn missing_beam() -> Self {
        Self::Input(
            "An open beam is required to normalize and fit counts. Load an open beam.".into(),
        )
    }

    pub fn missing_edges() -> Self {
        Self::Input("Rebinning requires bin edges. Supply the edges instead of the centers.".into())
    }

    pub fn missing_widths() -> Self {
        Self::Input(
            "The Gaussian pulse widths are incomplete. Enter both timing and path widths.".into(),
        )
    }
}

pub fn map_failure(report: &crate::MapReport) -> Option<String> {
    let causes = [
        ("input", "invalid measurements"),
        ("geometry", "invalid geometry"),
        ("model", "invalid predictions"),
        ("io", "unreadable data"),
        ("convergence", "lack of convergence"),
    ];
    let counts = causes.map(|(key, cause)| {
        (
            report.status_counts.get(key).copied().unwrap_or_default(),
            cause,
        )
    });
    let total: usize = counts.iter().map(|c| c.0).sum();
    let (_, cause) = counts.into_iter().max_by_key(|c| c.0)?;
    (total > 0).then(||format!("Failed pixels total {total}, most often due to {cause}. Check the failed pixels and adjust the fit range."))
}

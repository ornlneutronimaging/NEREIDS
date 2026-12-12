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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operation {
    Tiff,
    Nexus,
    Events,
    Beam,
    Axis,
    Uncertainty,
    Rebin,
    Normalize,
    Pixel,
    Region,
    Map,
    Calibrate,
    Forward,
    Detect,
    Fetch,
    Pulse,
    Export,
    Open,
    Save,
    Crash,
    Inspect,
}

impl Operation {
    pub fn failure(self) -> &'static str {
        match self {
            Self::Tiff => {
                "The image stack could not be read. Choose a complete set of matching TIFF frames."
            }
            Self::Nexus => {
                "The histogram could not be read. Choose a NeXus file with histogram data."
            }
            Self::Events => {
                "The events could not be binned. Check the time range and detector dimensions."
            }
            Self::Beam => {
                "The open beam could not be paired. Choose a beam with matching dimensions and time bins."
            }
            Self::Axis => {
                "The spectrum does not match the images. Supply one center per frame or the bin edges."
            }
            Self::Uncertainty => {
                "The uncertainties could not be used. Supply one positive uncertainty per observation."
            }
            Self::Rebin => "The frames could not be combined. Check the bin edges and factor.",
            Self::Normalize => {
                "Normalization failed. Check the sample, open beam and exposure values."
            }
            Self::Pixel => {
                "The pixel could not be fitted. Check the fit range and starting values."
            }
            Self::Region => {
                "The region could not be fitted. Select a region with valid measurements."
            }
            Self::Map => "The map could not be fitted. Check the selected area and fit settings.",
            Self::Calibrate => {
                "Calibration failed. Check the reference pixel, flight path and time origin."
            }
            Self::Forward => {
                "The spectrum could not be predicted. Check the isotopes and pulse settings."
            }
            Self::Detect => {
                "Detectability could not be calculated. Check the trace data and energy range."
            }
            Self::Fetch => {
                "Nuclear data are unavailable. Retry the download or choose another library."
            }
            Self::Pulse => "The pulse could not be loaded. Check the pulse file and flight path.",
            Self::Export => "The result could not be exported. Choose an empty writable folder.",
            Self::Open => {
                "The project could not be opened. Check the project file and its linked data."
            }
            Self::Save => "The project could not be saved. Check free space and write access.",
            Self::Crash => "The application stopped unexpectedly. Reopen your last saved project.",
            Self::Inspect => {
                "The fitted curve is unavailable. Check the source data and isotope selection."
            }
        }
    }
}

impl AnalysisError {
    pub fn summary(&self, action: Operation) -> String {
        let message = match self {
            Self::Cancelled => "Analysis cancelled. Run again to finish.",
            Self::Io(_) if action == Operation::Open => {
                "The project archive could not be read. Choose an intact project file."
            }
            Self::Convergence { iterations: 1, .. } => {
                "The fit stopped after one iteration. Increase the iteration limit."
            }
            Self::Convergence { iterations, .. } if *iterations > 1 => {
                return format!(
                    "The fit stopped after {iterations} iterations. Increase the iteration limit or adjust the starting values."
                );
            }
            Self::Convergence { .. } => {
                "The fit did not converge. Adjust the starting values or increase the iteration limit."
            }
            Self::Geometry(s) | Self::Input(s) | Self::Model { message: s, .. }
                if actionable(s) =>
            {
                s
            }
            Self::Geometry(_) => {
                "The geometry is invalid. Check the flight path and time origin in Set up."
            }
            Self::Model { .. } => {
                "The model could not predict the measurements. Check the fit range and pulse settings."
            }
            _ => action.failure(),
        };
        message.to_owned()
    }

    pub fn unavailable_isotope(symbol: &str) -> Self {
        Self::Input(format!(
            "The selected library has no data for {symbol}. Choose another library or remove the isotope."
        ))
    }

    pub fn worker_stopped() -> Self {
        Self::Input(
            "The worker stopped unexpectedly. Retry the operation or reopen the project.".into(),
        )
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

fn actionable(s: &str) -> bool {
    s.len() <= 190
        && s.split(". ").count() <= 2
        && s.ends_with('.')
        && !s.contains(['{', '}', '/', '\\', '\n', '#', ':'])
        && ![
            "Some(",
            "Err(",
            "Error(",
            "Method ",
            "MAT number",
            "Stationary Poisson",
        ]
        .iter()
        .any(|v| s.contains(v))
        && s.split(". ").any(|sentence| {
            [
                "Retry ",
                "Review ",
                "Run ",
                "Check ",
                "Free ",
                "Enter ",
                "Use ",
                "Increase ",
                "Reduce ",
                "Fix ",
                "Widen ",
                "Supply ",
                "Select ",
                "Choose ",
                "Include ",
                "Adjust ",
                "Load ",
                "Narrow ",
            ]
            .iter()
            .any(|verb| sentence.starts_with(verb))
        })
}

impl Operation {
    pub fn io_summary(self, error: &nereids_io::error::IoError) -> &'static str {
        use nereids_io::error::IoError::*;
        match (self, error) {
            (Self::Beam, ShapeMismatch(_)) => {
                "The open beam and sample have different dimensions. Choose an open beam with the same shape."
            }
            (Self::Axis, ShapeMismatch(_)) => {
                "The spectrum length does not match the frame count. Supply one center per frame or all bin edges."
            }
            (Self::Uncertainty, ShapeMismatch(_)) => {
                "The uncertainty stack has a different shape. Supply one uncertainty per observation."
            }
            (Self::Pulse, InvalidParameter(_)) => {
                "The pulse file has invalid data. Choose a valid tabulated pulse file."
            }
            (Self::Events, FileNotFound(_, e)) if e.kind() == std::io::ErrorKind::NotFound => {
                "The event file is missing. Choose the event file again before binning."
            }
            (Self::Nexus, Hdf5Error(_)) => {
                "The NeXus archive could not be read. Choose an intact NeXus file."
            }
            _ => error.summary(),
        }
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

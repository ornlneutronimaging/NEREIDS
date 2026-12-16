use crate::{FitStop, ModelContext, PixelFailure};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Remedy {
    WidenFitRange,
    AdjustParameters,
    SupplySpectrum,
    SupplyPulse,
    ReviewInputs,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, thiserror::Error)]
#[serde(transparent)]
#[error("{message}")]
pub struct Diagnostic {
    message: String,
    #[serde(skip)]
    pub context: Option<Box<ModelContext>>,
    #[serde(skip)]
    detail: Option<String>,
    #[serde(skip)]
    remedy: Option<Remedy>,
}

impl From<String> for Diagnostic {
    fn from(message: String) -> Self {
        Self {
            message,
            detail: None,
            remedy: None,
            context: None,
        }
    }
}

impl From<&str> for Diagnostic {
    fn from(message: &str) -> Self {
        message.to_owned().into()
    }
}

impl Diagnostic {
    pub fn explained(summary: impl Into<String>, reason: impl std::fmt::Display) -> Self {
        Self {
            message: summary.into(),
            detail: Some(reason.to_string()),
            remedy: None,
            context: None,
        }
    }

    pub(crate) fn with_context(mut self, context: ModelContext) -> Self {
        self.context = Some(Box::new(context));
        self
    }

    pub fn with_remedy(mut self, remedy: Remedy) -> Self {
        self.remedy = Some(remedy);
        self
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, thiserror::Error)]
pub enum AnalysisError {
    #[error("Analysis cancelled. Run again to finish.")]
    Cancelled,
    #[error("{0}")]
    Input(Diagnostic),
    #[error("{0}")]
    Geometry(Diagnostic),
    #[error("{message}")]
    Model {
        message: Diagnostic,
        #[serde(flatten)]
        context: Box<ModelContext>,
    },
    #[error("{}", stop_summary(.last))]
    Convergence {
        message: String,
        #[serde(flatten)]
        last: Box<FitStop>,
    },
    #[error("{0}")]
    Io(#[source] IoFailure),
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

impl From<nereids_core::solver::PixelWorkerStopped> for AnalysisError {
    fn from(error: nereids_core::solver::PixelWorkerStopped) -> Self {
        Self::Model {
            message: error.to_string().into(),
            context: Box::default(),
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
            IoError::Schema(message) => message.clone(),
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
            RecordError::Input(message) => Self::Input(message.into()),
            RecordError::Geometry(message) => Self::Geometry(message.into()),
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

pub(crate) fn pre_origin(
    e: nereids_physics::resolution::ResolutionError,
    path: crate::FitPath,
) -> AnalysisError {
    let mut err = AnalysisError::from(e);
    if let AnalysisError::Model { message, context } = &mut err {
        context.pre_origin_stop = Some(path);
        message.message = "The fit is pressing against the pre-origin limit. Narrow the pulse or change the fit window.".into();
        message.detail = message
            .detail
            .as_ref()
            .map(|s| format!("The fit is pressing against the pre-origin limit. {s}"));
    }
    err
}

impl From<nereids_physics::resolution::ResolutionError> for AnalysisError {
    fn from(error: nereids_physics::resolution::ResolutionError) -> Self {
        use nereids_physics::resolution::ResolutionError::*;
        match error {
            PreOrigin {
                low,
                high,
                energy,
                fraction,
                limit,
                cutoff,
                ..
            } => Self::Model {
                message: Diagnostic::explained(
                    "Too much of the pulse falls outside the usable flight times. Narrow the pulse or change the fit window.",
                    error,
                ),
                context: Box::new(ModelContext {
                    time_us: Some(low),
                    bin_end_us: Some(high),
                    energy_ev: Some(energy),
                    fraction: Some(fraction),
                    pre_origin_limit: Some(limit),
                    cutoff_us: Some(cutoff),
                    ..Default::default()
                }),
            },
            ResponseSize { needed, limit } => Self::Model {
                message: Diagnostic::explained(
                    "The detector response is too large. Narrow the time window or use a coarser grid.",
                    error,
                ),
                context: Box::new(ModelContext {
                    needed: Some(needed),
                    limit: Some(limit),
                    ..Default::default()
                }),
            },
            Coverage(message) => AnalysisError::Input(message.into()),
            InvalidFlightPath => {
                AnalysisError::Geometry("Supply a finite positive flight path.".into())
            }
            InvalidTime | FlightGrid(_) => AnalysisError::Geometry(Diagnostic::explained(
                "Check the detector times and bin edges.",
                error,
            )),
            _ => AnalysisError::Input(Diagnostic::explained(
                "Check the pulse shape and resolution grid.",
                error,
            )),
        }
    }
}

fn stop_summary(last: &FitStop) -> String {
    if last.cancelled {
        return "Analysis cancelled. Run again to finish.".into();
    }
    if last.omission_limit_reached {
        return format!(
            "The omitted pulse fraction {:.6e} exceeds the limit. Shorten the high-energy window or increase pre_origin_limit. For flat flux, unit bin mass and transmission in [0, 1], this fraction bounds the absolute transmission error.",
            last.max_pre_origin_fraction.unwrap_or_default()
        );
    }
    if last.no_progress {
        return "The fit stopped improving. Adjust the starting values or bounds.".into();
    }
    match last.iterations {
        0 => {
            "The fit did not converge. Adjust the starting values or increase the iteration limit."
                .into()
        }
        1 => "The fit stopped after one iteration. Increase the iteration limit.".into(),
        n => format!(
            "The fit stopped after {n} iterations. Increase the iteration limit or adjust the starting values."
        ),
    }
}

impl AnalysisError {
    pub fn missing_isotope(z: u32, a: u32) -> Self {
        Self::Input(format!("Load resonance data for Z={z}, A={a}.").into())
    }

    pub(crate) fn both_starts(mut self, second: String) -> Self {
        let text = format!("First start — {} Second start — {second}", self.detail());
        match &mut self {
            Self::Convergence { message, .. } => *message = text,
            Self::Input(d) | Self::Geometry(d) | Self::Model { message: d, .. } => {
                d.message = text;
                d.detail = None;
            }
            _ => {}
        }
        self
    }

    pub fn summary(&self) -> String {
        match self {
            Self::Io(io) => io
                .source
                .as_ref()
                .map_or_else(|| io.message.clone(), |e| e.summary().into()),
            _ => self.to_string(),
        }
    }

    pub fn detail(&self) -> String {
        match self {
            Self::Convergence { message, .. } => message.clone(),
            Self::Input(message) | Self::Geometry(message) | Self::Model { message, .. } => message
                .detail
                .clone()
                .unwrap_or_else(|| message.message.clone()),
            _ => self.to_string(),
        }
    }

    pub fn remedy(&self) -> Option<Remedy> {
        match self {
            Self::Input(message) | Self::Geometry(message) | Self::Model { message, .. } => {
                message.remedy
            }
            Self::Convergence { .. } => Some(Remedy::AdjustParameters),
            _ => None,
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
    (total > 0).then(|| {
        format!(
            "Failed pixels total {total}, most often due to {cause}. Check the failed pixels and adjust the fit range."
        )
    })
}

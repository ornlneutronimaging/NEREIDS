use super::Action;
use nereids_analysis::{AnalysisError, Diagnostic, Remedy};
use nereids_io::error::IoError;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Operation {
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
    pub(crate) fn failure(self) -> &'static str {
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

impl Operation {
    pub(super) fn io_summary(self, error: &nereids_io::error::IoError) -> &'static str {
        use nereids_io::error::DataSource;
        error.summary_for(match self {
            Self::Beam => DataSource::OpenBeam,
            Self::Axis => DataSource::Spectrum,
            Self::Uncertainty => DataSource::Uncertainty,
            Self::Pulse => DataSource::Pulse,
            Self::Events => DataSource::Events,
            Self::Nexus => DataSource::Nexus,
            Self::Open => DataSource::Project,
            _ => return error.summary(),
        })
    }
}

pub(crate) fn missing_spectrum() -> AnalysisError {
    AnalysisError::Input("Load normalized data for this spectrum.".into())
}
pub(crate) fn missing_axis() -> AnalysisError {
    AnalysisError::Input("Supply the measured spectrum axis.".into())
}
pub(crate) fn missing_pixel() -> AnalysisError {
    AnalysisError::Input("Select a pixel to fit.".into())
}

pub(crate) fn missing_reference_pixel() -> AnalysisError {
    AnalysisError::Input("Select a reference pixel for calibration.".into())
}
pub(crate) fn missing_sample() -> AnalysisError {
    AnalysisError::Input(
        Diagnostic::from("Sample data are missing. Load the sample frames.")
            .with_remedy(Remedy::ReviewInputs),
    )
}
pub(crate) fn unmatched_beam(sample: &[usize], beam: &[usize]) -> AnalysisError {
    use crate::fit_display::dimensions;
    AnalysisError::Input(Diagnostic::explained(
        "Sample and open beam dimensions differ. Supply matching stacks.",
        format!(
            "Sample dimensions {} differ from open-beam dimensions {}.",
            dimensions(sample),
            dimensions(beam)
        ),
    ))
}
pub(crate) fn invalid_bin_count(bins: usize, frames: usize) -> AnalysisError {
    let message = format!(
        "The energy grid has {bins} points for {frames} frames. Check the spectrum units and bin edges."
    );
    AnalysisError::Input(message.into())
}
pub(crate) fn missing_pulse() -> AnalysisError {
    AnalysisError::Input(
        Diagnostic::from("The pulse data are missing. Load a tabulated pulse file.")
            .with_remedy(Remedy::SupplyPulse),
    )
}

pub(crate) fn missing_uncertainties() -> AnalysisError {
    AnalysisError::Input("Supply the original uncertainties or fit the map again.".into())
}
pub(crate) fn rebin_counts() -> AnalysisError {
    AnalysisError::Input(
        Diagnostic::from("Sample and open-beam counts are required. Load both stacks.")
            .with_remedy(Remedy::ReviewInputs),
    )
}
pub(crate) fn rebin_shape() -> AnalysisError {
    AnalysisError::Input(
        Diagnostic::from("Check that sample, open beam and bin edges have matching dimensions.")
            .with_remedy(Remedy::ReviewInputs),
    )
}
pub(crate) fn missing_matrix() -> AnalysisError {
    AnalysisError::Input(
        "The matrix has no usable isotope data. Load nuclear data for a matrix isotope.".into(),
    )
}
pub(crate) fn missing_trace() -> AnalysisError {
    AnalysisError::Input("No trace isotope has data. Load nuclear data for a trace isotope.".into())
}
pub(crate) fn trace_failure(detail: String) -> AnalysisError {
    AnalysisError::Input(Diagnostic::explained(
        "Some trace concentrations could not be evaluated. Check the isotope data and energy range.",
        detail,
    ))
}
pub(crate) fn incomplete_group(library: &str) -> AnalysisError {
    let message = format!(
        "{library} lacks some naturally occurring isotopes. Choose another library or individual isotopes."
    );
    AnalysisError::Input(message.into())
}
pub(crate) fn unselected_isotope(label: &str) -> AnalysisError {
    AnalysisError::Input(
        format!("The file contains data for {label}. Add that isotope or choose a matching file.")
            .into(),
    )
}

pub(crate) fn unavailable_isotope(symbol: &str) -> AnalysisError {
    let message = format!(
        "The selected library has no data for {symbol}. Choose another library or remove the isotope."
    );
    AnalysisError::Input(message.into())
}

pub(crate) const PROJECT_WARNING: &str = "The project needs attention. Review its inputs.";

pub(crate) fn fetch_failed(symbols: &str) -> AnalysisError {
    AnalysisError::Input(
        format!(
            "Nuclear data could not be retrieved for {symbols}. Retry or choose another library."
        )
        .into(),
    )
}

pub(crate) fn missing_beam() -> AnalysisError {
    AnalysisError::Input(
        Diagnostic::from(
            "An open beam is required to normalize and fit counts. Load an open beam.",
        )
        .with_remedy(Remedy::ReviewInputs),
    )
}

pub(crate) fn missing_edges() -> AnalysisError {
    AnalysisError::Input(
        Diagnostic::from("Rebinning requires bin edges. Supply the edges instead of the centers.")
            .with_remedy(Remedy::SupplySpectrum),
    )
}

pub(crate) fn missing_widths() -> AnalysisError {
    AnalysisError::Input(
        "The Gaussian pulse widths are incomplete. Enter both timing and path widths.".into(),
    )
}

pub(crate) enum FileError {
    Source(IoError),
    Destination(std::io::Error),
    MissingReport { map: bool },
    ChangedTile(String),
    LocalEvaluation(String),
    InstallEvaluation(String),
    WrongInputKind,
    MissingSample,
    MissingSpectrum,
    ChangedDimensions,
    ExportData(String),
}

impl From<IoError> for FileError {
    fn from(error: IoError) -> Self {
        Self::Source(error)
    }
}

impl FileError {
    pub(super) fn report(self, op: Operation) -> (&'static str, String, Option<Action>) {
        let summary = match &self {
            Self::Source(e) => op.io_summary(e),
            Self::ChangedTile(_) => {
                "The map changed before the image was saved. Select the tile again and save it."
            }
            Self::MissingReport { map: true } => {
                "This fit has no report. Inspect the map or fit again."
            }
            Self::MissingReport { map: false } => {
                "This project has no fit report. Run the fit again."
            }
            Self::LocalEvaluation(_) => {
                "The nuclear data file could not be read. Choose a readable evaluation for the isotope."
            }
            Self::InstallEvaluation(_) => {
                "The nuclear data could not be saved. Check the isotope and cache permissions."
            }
            Self::WrongInputKind => {
                "The file format does not match the input kind. Choose a matching file or change the input kind."
            }
            Self::MissingSample => "The sample file is missing. Choose a sample before reloading.",
            Self::MissingSpectrum => {
                "The spectrum file is missing. Choose a spectrum before reloading."
            }
            Self::ChangedDimensions => {
                "The reloaded sample has different dimensions. Choose a sample with the original dimensions."
            }
            Self::ExportData(_) => {
                "The map has missing or duplicate labels or estimates. Check the groups and fit again."
            }
            Self::Destination(e) => match e.kind() {
                std::io::ErrorKind::PermissionDenied | std::io::ErrorKind::ReadOnlyFilesystem => {
                    "You cannot write to this folder. Choose a writable folder."
                }
                std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory => {
                    "The destination folder is missing. Choose an existing folder."
                }
                std::io::ErrorKind::AlreadyExists => {
                    "A file with this name already exists. Choose another name or folder."
                }
                _ => "The output could not be created. Check free space and write access.",
            },
        };
        let action = match &self {
            Self::MissingReport { map: true } => Some(Action::InspectMap),
            Self::MissingReport { map: false } => Some(Action::Refit),
            Self::ChangedTile(_) => None,
            Self::ExportData(_) => Some(Action::Refit),
            Self::MissingSpectrum => Some(Action::Spectrum),
            Self::WrongInputKind | Self::MissingSample | Self::ChangedDimensions => {
                Some(Action::Sample)
            }
            Self::InstallEvaluation(_) | Self::LocalEvaluation(_) => Some(Action::LocalData),
            Self::Source(_) | Self::Destination(_) => op.file_action(),
        };
        let detail = match self {
            Self::Source(e) => e.to_string(),
            Self::Destination(e) => format!("Cannot create output: {e}"),
            Self::ChangedDimensions => "Reload cancelled. Sample dimensions changed.".into(),
            Self::InstallEvaluation(s)
            | Self::LocalEvaluation(s)
            | Self::ChangedTile(s)
            | Self::ExportData(s) => s,
            _ => summary.into(),
        };
        (summary, detail, action)
    }
}

impl Operation {
    pub(super) fn file_action(self) -> Option<Action> {
        Some(match self {
            Self::Tiff | Self::Nexus | Self::Events => Action::Sample,
            Self::Axis | Self::Rebin => Action::Spectrum,
            Self::Beam => Action::Beam,
            Self::Uncertainty => Action::Uncertainties,
            Self::Save => Action::SaveAs,
            Self::Open => Action::Project,
            Self::Pulse => Action::Pulse,
            Self::Export => Action::Folder,
            Self::Fetch => Action::LocalData,
            Self::Normalize => Action::Inputs,
            _ => return None,
        })
    }
}

pub(crate) const WORKER_STOPPED: &str =
    "The worker stopped unexpectedly. Retry the operation or reopen the project.";

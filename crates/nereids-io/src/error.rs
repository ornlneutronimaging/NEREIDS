pub(crate) fn format_shape(shape: &[usize]) -> String {
    if shape.is_empty() {
        return "scalar".into();
    }
    shape
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join("×")
}

fn format_edge(value: &Option<f64>) -> String {
    value.map_or_else(|| "missing".into(), |v| v.to_string())
}

/// Errors that can occur during I/O operations.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum IoError {
    /// File not found or could not be opened.
    #[error("File not found: {0}: {1}")]
    FileNotFound(String, #[source] std::io::Error),

    /// Path is not a directory.
    #[error("Not a directory: {0}")]
    NotADirectory(String),

    /// TIFF decoding error.
    #[error("TIFF decode error: {0}")]
    TiffDecode(String),

    /// Frame dimensions do not match.
    #[error("Dimension mismatch at frame {frame}: expected ({ew}×{eh}), got ({gw}×{gh})",
        ew = expected.0, eh = expected.1, gw = got.0, gh = got.1)]
    DimensionMismatch {
        expected: (u32, u32),
        got: (u32, u32),
        frame: usize,
    },

    /// The declared pixel mask and the detector or detected mask disagree.
    #[error("{0} Reload the measurement with a mask matching the detector dimensions.")]
    PixelMask(String),

    /// Array shape error.
    #[error("Shape mismatch: {0}")]
    ShapeMismatch(String),

    /// No files matched the given pattern.
    #[error("No files matching pattern '{pattern}' in directory: {directory}")]
    NoMatchingFiles { directory: String, pattern: String },

    #[error(
        "TOF bin edges must match at index {index}: sample {s}, open beam {ob}",
        s = format_edge(.sample), ob = format_edge(.open_beam)
    )]
    EdgeMismatch {
        index: usize,
        sample: Option<f64>,
        open_beam: Option<f64>,
    },

    #[error("Missing NeXus time units. Supply the time unit (ns, us, ms or s).")]
    MissingTimeUnits,

    /// Invalid parameter.
    #[error("Invalid parameter: {0}")]
    InvalidParameter(String),

    /// TIFF encoding/writing error.
    #[error("TIFF encode error: {0}")]
    TiffEncode(String),

    /// Generic file write error (not TIFF-specific).
    #[error("Write error: {0}")]
    WriteError(String),

    #[error("{0}")]
    Schema(String),

    /// HDF5 format or access error.
    #[error("HDF5 error: {0}")]
    Hdf5Error(String),

    /// Chunked TIFF frames are missing or duplicated.
    #[error("Inconsistent DAQ chunks in directory {directory}: {details}")]
    ChunkMismatch { directory: String, details: String },

    /// A pixel value violates the raw-counts invariant (finite and >= 0).
    #[error(
        "Bad pixel value {value} at flat index {index} of frame {frame} in '{file}': \
         raw counts must be finite and >= 0. For corrupt readout pixels, mask them \
         per acquisition with detect_bad_pixels(); to clamp negative values to zero \
         use the clip pixel policy (PixelValuePolicy::ClipToZero); for pre-normalized \
         transmission data use the allow policy (PixelValuePolicy::Allow)."
    )]
    BadPixelValue {
        file: String,
        frame: usize,
        index: usize,
        value: f64,
    },
}

impl IoError {
    pub fn summary(&self) -> &str {
        match self {
            Self::FileNotFound(_, e) if e.kind() == std::io::ErrorKind::PermissionDenied => {
                "You cannot read this file. Check its permissions or choose another file."
            }
            Self::FileNotFound(..) => {
                "The file could not be found. Check the location or choose another file."
            }
            Self::NotADirectory(_) => "The selected path is a file. Choose a folder.",
            Self::NoMatchingFiles { .. } => {
                "The folder contains no matching frames. Choose a folder with TIFF images."
            }
            Self::DimensionMismatch { .. } => {
                "The TIFF frames have different sizes. Choose frames with matching dimensions."
            }
            Self::TiffDecode(_) | Self::ChunkMismatch { .. } => {
                "The image stack is incomplete or inconsistent. Choose matching TIFF frames."
            }
            Self::BadPixelValue { .. } => {
                "The images contain invalid counts. Check the data format or supply corrected counts."
            }
            Self::EdgeMismatch { .. } => {
                "The sample and open beam have different time axes. Check the bin edges and recorded file offsets."
            }
            Self::PixelMask(_) => {
                "The declared pixel mask does not fit. Reload data with matching mask dimensions."
            }
            Self::ShapeMismatch(_) => {
                "The data do not line up. Check the dimensions and bin edges."
            }
            Self::MissingTimeUnits => "The NeXus time axis needs units. Supply ns, us, ms or s.",
            Self::InvalidParameter(_) => {
                "An input value is invalid. Check the selected data and units."
            }
            Self::TiffEncode(_) | Self::WriteError(_) => {
                "The file could not be written. Check free space and write access."
            }
            Self::Schema(message) => message,
            Self::Hdf5Error(_) => {
                "The archive could not be read. Check the selected file and its contents."
            }
        }
    }
}

pub enum DataSource {
    OpenBeam,
    Spectrum,
    Uncertainty,
    Pulse,
    Events,
    Nexus,
    Project,
}

impl IoError {
    pub fn summary_for(&self, source: DataSource) -> &str {
        use IoError::*;
        match (source, self) {
            (DataSource::OpenBeam, ShapeMismatch(_)) => {
                "The open beam and sample have different dimensions. Choose an open beam with the same shape."
            }
            (DataSource::Spectrum, ShapeMismatch(_)) => {
                "The spectrum length does not match the frame count. Supply one center per frame or all bin edges."
            }
            (DataSource::Uncertainty, ShapeMismatch(_)) => {
                "The uncertainty stack has a different shape. Supply one uncertainty per observation."
            }
            (DataSource::Pulse, InvalidParameter(_)) => {
                "The pulse file has invalid data. Choose a valid tabulated pulse file."
            }
            (DataSource::Events, FileNotFound(_, e))
                if e.kind() == std::io::ErrorKind::NotFound =>
            {
                "The event file is missing. Choose the event file again before binning."
            }
            (DataSource::Nexus, Hdf5Error(_)) => {
                "The NeXus archive could not be read. Choose an intact NeXus file."
            }
            (DataSource::Project, Hdf5Error(_)) => {
                "The project archive could not be read. Choose an intact project file."
            }
            _ => self.summary(),
        }
    }
}

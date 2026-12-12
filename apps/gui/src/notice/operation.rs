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

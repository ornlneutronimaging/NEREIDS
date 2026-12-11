mod axis;
pub mod calibration;
mod dataset;
pub mod defaults;
#[cfg(any(feature = "hdf5", test))]
mod project;
#[cfg(any(feature = "hdf5", test))]
pub use project::load_project;
mod error;
pub use error::AnalysisError;
pub use nereids_core::records::*;

pub use axis::{Spacing, detector_time, energy_grid, energy_scale};
pub use dataset::{
    Dataset, Exposure, Measurement, SpectrumData, Uncertainty, member_density, normalized_spectrum,
    region_mask, scaled_open, spectrum,
};

pub use nereids_io::settings::{FitGroup, FitParameter as Param};
pub use nereids_io::settings::{FitPath, FitSettings};
mod counts;
mod report;
mod run;
mod transmission;
pub use report::*;
pub use run::{
    FlightPathReason, Isotopes, Progress, calibrate, fit, flight_path_reason, has_broadening, map,
    requires_flight_path,
};
pub use transmission::{DetectabilityReport, PredictionReport, detectability, predict};

#[cfg(test)]
mod tests;

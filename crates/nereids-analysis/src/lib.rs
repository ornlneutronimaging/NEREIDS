mod axis;
pub mod calibration;
mod dataset;
pub mod defaults;
pub use nereids_io::records::*;

pub use axis::{Axis, Spacing, detector_time, energy_grid};
pub use dataset::{
    Dataset, Exposure, Measurement, Rect, Selection, SpectrumData, Uncertainty, member_density,
    normalized_spectrum, region_mask, scaled_open, spectrum,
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

mod axis;
pub mod calibration;
mod dataset;
pub mod defaults;
#[cfg(any(feature = "hdf5", test))]
mod project;
#[cfg(any(feature = "hdf5", test))]
pub use project::load_project;
mod error;
pub use error::{AnalysisError, Diagnostic, IoFailure, Remedy, map_failure};
pub use nereids_core::records::*;

pub use axis::{Spacing, detector_time, energy_grid, energy_scale};
pub use dataset::{
    NormalizationResult, detected_mask, effective_pixel_mask, member_density, normalize,
    normalized_spectrum, prepare_transmission, region_mask, resolve_exposure, scaled_open,
    spectrum, transmission_uncertainty,
};

pub use nereids_io::settings::{FitGroup, FitParameter as Param};
pub use nereids_io::settings::{FitPath, FitSettings};
mod counts;
mod report;
mod run;
mod transmission;
mod weights;
pub use report::*;
pub use run::{
    FlightPathReason, Isotopes, Progress, calibrate, fit, flight_path_reason, has_broadening, map,
    map_with_region, predict_bins, predict_pixel, predict_pixel_with_exclusions,
    requires_flight_path,
};
pub use transmission::{detectability, predict};

use nereids_physics::resolution::Resolution;

pub enum InstrumentResponse {
    NoBroadening,
    Measured(Resolution),
}

impl InstrumentResponse {
    pub fn resolution(&self) -> Option<&Resolution> {
        match self {
            Self::NoBroadening => None,
            Self::Measured(r) => Some(r),
        }
    }

    fn for_prediction(&self) -> Self {
        match self.resolution().cloned() {
            None => Self::NoBroadening,
            Some(mut r) => {
                if r.coverage().is_some_and(|c| c.allows_nearest()) {
                    r.set_coverage(nereids_physics::resolution::KernelCoverage::nearest());
                }
                Self::Measured(r)
            }
        }
    }

    pub fn provenance(&self) -> PredictionProvenance {
        let instrument = match self {
            Self::NoBroadening => TransmissionInstrument::NoBroadening,
            Self::Measured(r) => TransmissionInstrument::Measured(calibration::save_resolution(r)),
        };
        PredictionProvenance {
            extensions: self
                .resolution()
                .and_then(Resolution::coverage)
                .map(|c| c.extensions())
                .unwrap_or_default(),
            instrument,
            flight_path_m: self.resolution().map(Resolution::flight_path_m),
        }
    }
}

#[cfg(test)]
mod tests;

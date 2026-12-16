mod correlations;
pub use correlations::{Correlation, CountCorrelations, count_correlations};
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

pub use axis::{
    Spacing, detector_time, display_energies, energy_grid, energy_scale, result_energies,
};
pub use counts::restore_observations;
pub use dataset::{
    NormalizationResult, detected_mask, effective_pixel_mask, member_density, normalize,
    normalized_spectrum, prepare_transmission, region_mask, resolve_exposure, scaled_open,
    spectrum, transmission_uncertainty,
};

pub use nereids_io::settings::{FitGroup, FitParameter as Param};
pub use nereids_io::settings::{FitPath, FitSettings};
pub mod comparison;
mod counts;
mod inventory;
pub mod presentation;
mod reference;
mod report;
pub mod residual;
mod run;
mod spread;
mod support;
mod transfer;
mod transmission;
mod weights;
pub use reference::calibrate;
pub use report::*;
pub use run::{
    FlightPathReason, Isotopes, Progress, fit, flight_path_reason, has_broadening, map,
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

    fn at_temperature(
        &self,
        temperature_k: f64,
        energies: &[f64],
        materials: &[(nereids_endf::resonance::ResonanceData, f64)],
        trace: Option<&nereids_endf::resonance::ResonanceData>,
    ) -> Result<PredictionProvenance, AnalysisError> {
        let low = energies.iter().copied().fold(f64::INFINITY, f64::min);
        let high = energies.iter().copied().fold(0., f64::max);
        let minimum = match self.resolution() {
            Some(r) => r.energy_bounds(low, high)?.0,
            None => low,
        };
        Ok(PredictionProvenance {
            temperature_k: Some(temperature_k),
            scattering_limit: ScatteringLimit::at(minimum),
            evaluations: materials
                .iter()
                .map(|m| &m.0)
                .chain(trace)
                .map(|d| d.identity())
                .collect(),
            ..self.provenance()
        })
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
            temperature_model: TEMPERATURE_MODEL.into(),
            scattering_limit: None,
            evaluations: Vec::new(),
            library_spread_assessed: false,
            temperature_k: None,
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

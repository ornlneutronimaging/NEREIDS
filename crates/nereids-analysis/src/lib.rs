mod axis;
mod background;
pub use background::{DetectorBackground, detector_background, detector_background_regions};
pub mod calibration;
mod correlations;
pub use correlations::count_correlations;
mod dataset;
pub mod defaults;
#[cfg(any(feature = "hdf5", test))]
pub fn load_project(
    path: &std::path::Path,
) -> Result<nereids_io::project::ProjectSnapshot, AnalysisError> {
    Ok(nereids_io::project::read_project(path, |path| {
        defaults::fit(Vec::new(), path)
    })?)
}
mod error;
pub use error::{AnalysisError, Diagnostic, IoFailure, Remedy, map_failure};
pub use nereids_core::records::*;

pub use axis::{
    Spacing, calibrated_energies, detector_time, display_energies, energy_grid, energy_scale,
    fit_geometries, fit_observations, fitted_energies, result_energies,
};
pub use dataset::{
    NormalizationResult, detected_mask, effective_pixel_mask, member_density, normalize,
    normalized_spectrum, prepare_transmission, region_mask, resolve_exposure, scaled_open,
    spectrum, transmission_uncertainty,
};

pub use nereids_io::settings::{FitGroup, FitParameter as Param};
pub use nereids_io::settings::{FitPath, FitSettings};
pub mod comparison;
mod counts;
mod report;
mod run;
pub mod thermometry;
mod transmission;
pub use report::*;
pub use run::{
    FlightPathReason, Isotopes, Progress, calibrate, fit, flight_path_reason, has_broadening, map,
    map_with_region, predict_bins, requires_flight_path,
};
pub use transmission::{detectability, predict};

use nereids_physics::resolution::Resolution;

pub fn predict_pixel(
    dataset: &Dataset,
    isotopes: &Isotopes,
    map: &MapReport,
    row: usize,
    column: usize,
    stop: &(dyn Fn() -> bool + Sync),
) -> Result<FitReport, AnalysisError> {
    let p = (row, column);
    let result = run::replay(Some(dataset), isotopes, map, p, None, None, stop);
    if stop() {
        Err(AnalysisError::Cancelled)
    } else {
        result
    }
}

pub fn predict_pixel_with_exclusions(
    dataset: Option<&Dataset>,
    isotopes: &Isotopes,
    map: &MapReport,
    row: usize,
    column: usize,
    excluded: Option<&[bool]>,
    missing: Option<&[bool]>,
) -> Result<FitReport, AnalysisError> {
    let p = (row, column);
    if map.status.get(p) == Some(&FITTED)
        && let Some(data) = dataset
    {
        let saved = &map.provenance;
        if data.axis != saved.axis
            || data.geometry != saved.geometry
            || (saved.flux_weighting != "pooled_open" && data.incident_flux != saved.incident_flux)
            || data.pixel_mask.as_ref().and_then(|m| m.get(p)) == Some(&true)
            || matches!(data.measurement, Measurement::Counts { exposure, .. } if Some(exposure) != saved.exposure)
        {
            return Err(report::wrong_observations());
        }
    }
    run::replay(dataset, isotopes, map, p, excluded, missing, &|| false)
}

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
            instrument,
            flight_path_m: self.resolution().map(Resolution::flight_path_m),
        }
    }
}

#[cfg(test)]
mod tests;

/// A normal progress callback plus an optional silent poll for long inner loops.
#[derive(Clone, Copy)]
pub struct RunControl<'a> {
    pub progress: &'a Progress<'a>,
    /// A silent worker poll that must keep returning true after the first true result.
    ///
    /// A stopped map returns its results with `complete` false if any selected pixels remain unvisited.
    pub stop: &'a (dyn Fn() -> bool + Sync),
}

impl RunControl<'_> {
    fn checked<T>(
        self,
        run: impl FnOnce(Self) -> Result<T, AnalysisError>,
    ) -> Result<T, AnalysisError> {
        let stop = self.stop;
        let result = run(self);
        if stop() {
            Err(AnalysisError::Cancelled)
        } else {
            result
        }
    }
}

impl<'a> From<&'a Progress<'a>> for RunControl<'a> {
    fn from(progress: &'a Progress<'a>) -> Self {
        Self {
            progress,
            stop: &|| false,
        }
    }
}

impl<'a, F: Fn(usize, usize, Option<f64>) -> bool> From<&'a F> for RunControl<'a> {
    fn from(progress: &'a F) -> Self {
        Self::from(progress as &Progress)
    }
}

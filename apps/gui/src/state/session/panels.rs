use super::*;
use nereids_io::project::settings::{FitParameter, SpectrumSettings, TemperatureBounds};

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct Options {
    temperature: Option<FitParameter>,
    normalization: [FitParameter; 3],
    range: Option<(f64, f64)>,
    reference_ev: Option<f64>,
    calibrate: [bool; 2],
}

impl Options {
    fn read(s: SpectrumSettings) -> Self {
        Self {
            temperature: s.temperature,
            normalization: s.normalization,
            range: s.energy_range_ev,
            reference_ev: s.reference_ev,
            calibrate: [s.calibrate_time_zero, s.calibrate_flight_path],
        }
    }
    fn set(&self, s: &mut SpectrumSettings) {
        s.temperature = self.temperature;
        s.normalization = self.normalization;
        s.energy_range_ev = self.range;
        s.reference_ev = self.reference_ev;
        [s.calibrate_time_zero, s.calibrate_flight_path] = self.calibrate;
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(super) struct Panels {
    options: [Options; 2],
    bounds: TemperatureBounds,
    iterations: usize,
}
impl Panels {
    pub(super) fn read(s: &AppState) -> Self {
        let transmission = crate::panel_settings::transmission(s);
        let counts = if s.panels_initialized && s.fit_input != FitInput::RawCounts {
            s.counts_settings.clone()
        } else {
            crate::panel_settings::counts(s)
        };
        Self {
            options: [
                Options::read(transmission.spectrum),
                Options::read(counts.spectrum),
            ],
            bounds: crate::panel_settings::temperature_bounds(s),
            iterations: counts.max_iterations,
        }
    }
    pub(super) fn apply(&self, s: &mut AppState) {
        crate::panel_settings::initialize(s);
        self.options[0].set(&mut s.transmission_settings.spectrum);
        self.options[1].set(&mut s.counts_settings.spectrum);
        s.counts_settings.max_iterations = self.iterations;
        s.temperature_bounds = self.bounds;
        crate::panel_settings::apply(s);
    }
}

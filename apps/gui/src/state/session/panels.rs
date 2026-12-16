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

impl SessionCache {
    pub(super) fn restore_measurement(&self, state: &mut AppState) -> Option<String> {
        use nereids_io::project::sources::Source;
        state.reference_source = self.reference_source.clone().map(|origin| {
            let source = match &self.reference_file {
                Some((source,)) => source.clone(),
                None => state
                    .sources
                    .sample
                    .clone()
                    .or_else(|| Source::baseline(&origin.1)),
            };
            if state.sources.sample.is_none() && self.reference_file.is_none() {
                state.sources.sample = source.clone();
            }
            Measurement { origin, source }
        });
        state.sources.warning(true).map(|v| {
            v.replace(
                "Saved inputs and results retained.",
                "Saved settings retained.",
            )
        })
    }
}

impl SessionCache {
    pub(crate) fn upgrade_choices(&mut self) {
        self.counts_charge_ratio_override = self
            .counts_charge_ratio_override
            .or_else(|| self.legacy_charge_ratio.filter(|&c| c != 1.));
        if self.background.is_none() && self.transmission_background {
            let mut b = [nereids_analysis::defaults::background(0., false); 5];
            b[..3].fill(nereids_analysis::defaults::background(0., true));
            self.background = Some(b);
        }
    }
}

use crate::state::AppState;
pub(crate) fn controls(ui: &mut egui::Ui, state: &mut AppState) {
    let geometry_changed = state.calibration.is_none()
        && ui
            .checkbox(&mut state.fit_energy_scale, crate::quantity::FIT_ENERGY)
            .changed();
    let mut changed = geometry_changed;
    let settings = &mut state.transmission_settings;
    ui.horizontal_wrapped(|ui| {
        use nereids_analysis::{Param, defaults};
        let amplitude = &mut settings.spectrum.normalization[0];
        let mut vary = matches!(amplitude, Param::Free { .. });
        if ui.checkbox(&mut vary, "Normalization amplitude").changed() {
            *amplitude = defaults::normalization(vary, false)[0];
            changed = true;
        }
        changed |= background_controls(ui, &mut settings.background);
    });
    if changed {
        state.settings_changed();
    }
}

pub(crate) fn background_controls(
    ui: &mut egui::Ui,
    terms: &mut [nereids_analysis::Param; 5],
) -> bool {
    use nereids_analysis::{Param, defaults};
    let mut changed = false;
    for (term, label) in terms.iter_mut().zip([
        "Background term 1",
        "Background term 2",
        "Background term 3",
        "Background term 4",
        "Background term 5",
    ]) {
        let mut vary = matches!(term, Param::Free { .. });
        if ui.checkbox(&mut vary, label).changed() {
            *term = defaults::background(term.start(), vary);
            changed = true;
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::{EndfStatus, IsotopeEntry};
    use nereids_core::types::Isotope;
    use nereids_endf::resonance::ResonanceData;
    use nereids_io::settings::{FitParameter, TransmissionInstrument};

    #[test]
    fn fit_options_from_settings() {
        let data = ResonanceData {
            evaluation: Default::default(),
            isotope: Isotope::new(26, 56).unwrap(),
            za: 26056,
            awr: 55.,
            ranges: vec![],
            smooth: Default::default(),
        };
        let mut state = AppState {
            temperature_k: Some(310.),
            fit_temperature: true,
            fit_energy_scale: true,
            fit_energy_range: Some((4., 16.)),
            baseline_enabled: true,
            isotope_entries: vec![IsotopeEntry {
                z: 26,
                a: 56,
                symbol: "Fe-56".into(),
                enabled: true,
                initial_density: 0.015,
                endf_status: EndfStatus::Loaded,
                resonance_data: Some((data).into()),
            }],
            ..Default::default()
        };
        state.transmission_settings.instrument = Some(TransmissionInstrument::Gaussian([
            FitParameter::Fixed(1.5),
            FitParameter::Fixed(0.03),
            FitParameter::Fixed(0.),
        ]));
        crate::panel_settings::initialize(&mut state);
        for panel in [
            crate::state::FitInput::RawCounts,
            crate::state::FitInput::NormalizedTransmission,
        ] {
            state.set_fit_input(panel);
            let snapshot = crate::project::snapshot_from_state(&state);
            assert_eq!(
                (
                    snapshot.transmission.time_zero_us,
                    snapshot.transmission.flight_path_m
                ),
                (None, None)
            );
            assert_eq!(snapshot.fit_energy_scale, Some(true));
            let dir = tempfile::tempdir().unwrap();
            let file = dir.path().join("unset-path.h5");
            nereids_io::project::save_project(&file, &snapshot).unwrap();
            let saved = nereids_analysis::load_project(&file).unwrap();
            assert_eq!(saved.transmission.flight_path_m, None);
            assert_eq!(saved.fit_energy_scale, Some(true));
        }
        state.geometry.flight_path_m = Some(20.);
        state.geometry.time_zero_us = Some(2.);
        let config =
            crate::panel_settings::settings(&state, nereids_analysis::FitPath::Transmission)
                .unwrap();
        assert_eq!(config.spectrum.groups[0].name, "Fe-56");
        assert_eq!(config.spectrum.groups[0].density.start(), 0.015);
        assert_eq!(config.spectrum.temperature.unwrap().start(), 310.);
        assert_eq!(config.spectrum.energy_range_ev, Some((4., 16.)));
        assert_eq!(
            config.spectrum.normalization[2],
            FitParameter::Free {
                bound_source: nereids_analysis::BoundSource::Policy,
                start: 0.,
                lower: Some(-0.05),
                upper: Some(0.05)
            }
        );
        assert_eq!(
            config.time_zero_us.zip(config.flight_path_m),
            Some((
                FitParameter::Free {
                    bound_source: nereids_analysis::BoundSource::Policy,
                    start: 2.,
                    lower: Some(-8.),
                    upper: Some(12.)
                },
                FitParameter::Free {
                    bound_source: nereids_analysis::BoundSource::Policy,
                    start: 20.,
                    lower: Some(19.),
                    upper: Some(21.)
                }
            ))
        );
        assert!(matches!(
            config.instrument,
            Some(TransmissionInstrument::Gaussian([
                FitParameter::Fixed(1.5),
                FitParameter::Fixed(0.03),
                FitParameter::Fixed(0.)
            ]))
        ));
    }
}

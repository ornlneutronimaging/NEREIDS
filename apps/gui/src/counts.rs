use crate::state::AppState;
pub(crate) type PixelFits = std::sync::Arc<nereids_analysis::MapReport>;
pub(crate) fn controls(ui: &mut egui::Ui, state: &mut AppState) {
    if ui
        .checkbox(
            &mut state.counts_fit_anorm,
            "Fit sample normalization constant",
        )
        .changed()
    {
        state.settings_changed();
    }
    if crate::transmission::background_controls(ui, &mut state.counts_settings.background) {
        state.settings_changed();
    }
    exposure_control(ui, state);
}

pub(crate) fn exposure_control(ui: &mut egui::Ui, state: &mut AppState) {
    ui.horizontal(|ui| {
        let mut ratio = state.counts_charge_ratio_override;
        if crate::widgets::design::field(ui, "Exposure ratio", "", "Sample / open beam", |ui| {
            crate::widgets::design::optional_number(
                ui,
                &mut ratio,
                0.01,
                crate::quantity::NUMBER,
                crate::quantity::CHARGE_RANGE,
            )
        })
        .changed()
        {
            state.set_counts_charge_ratio_override(ratio);
        }
        if crate::theme::control(
            ui,
            state.counts_charge_ratio_override.is_some(),
            egui::Button::new("Clear ratio"),
        )
        .clicked()
        {
            state.set_counts_charge_ratio_override(None);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::{EndfStatus, IsotopeEntry};
    use ndarray::Array3;
    use nereids_endf::resonance::ResonanceData;
    use nereids_io::project::settings::FitParameter::{Fixed, Free};
    use nereids_io::spectrum::{SpectrumUnit, SpectrumValueKind};
    use std::sync::Arc;

    #[test]
    fn counts_configuration_from_panel() {
        let mut state = AppState {
            axis: nereids_analysis::Axis {
                values: vec![100., 101., 105.],
                unit: SpectrumUnit::TofMicroseconds,
                kind: SpectrumValueKind::BinEdges,
            },
            sample_data: Some(Arc::new(Array3::ones((2, 1, 1)))),
            open_beam_data: Some(Arc::new(Array3::ones((2, 1, 1)))),
            isotope_entries: vec![IsotopeEntry {
                z: 26,
                a: 56,
                symbol: "Fe-56".into(),
                initial_density: 0.125,
                enabled: true,
                endf_status: EndfStatus::Loaded,
                resonance_data: Some(std::sync::Arc::new(ResonanceData {
                    evaluation: Default::default(),
                    isotope: nereids_core::types::Isotope::new(26, 56).unwrap(),
                    za: 26056,
                    awr: 55.,
                    ranges: vec![],
                    smooth: Default::default(),
                })),
            }],
            ..Default::default()
        };
        state.geometry.flight_path_m = Some(15.);
        state.counts_settings.spectrum.temperature = Some(Free {
            bound_source: nereids_analysis::BoundSource::User,
            start: 350.,
            lower: Some(200.),
            upper: Some(500.),
        });
        state
            .counts_settings
            .spectrum
            .groups
            .push(nereids_io::project::settings::FitGroup {
                subset: None,
                name: "Fe-56".into(),
                members: vec![(26, 56, 1.)],
                density: Fixed(0.125),
            });
        state.counts_settings.spectrum.excluded = vec![true, false];
        state.counts_settings.spectrum.reference_ev = Some(5.);
        state.counts_settings.background[0] = Free {
            bound_source: nereids_analysis::BoundSource::User,
            start: 0.01,
            lower: Some(0.),
            upper: Some(0.2),
        };
        state.counts_settings.background_scales = [Fixed(1.5), Fixed(2.)];
        state.counts_settings.uniform_flux = true;
        state.counts_settings.nodes_per_bin = 8;
        state.transmission_settings.spectrum.temperature = Some(Fixed(777.));
        crate::panel_settings::apply(&mut state);
        let config =
            crate::panel_settings::settings(&state, nereids_analysis::FitPath::Counts).unwrap();
        assert_eq!(
            config.spectrum.temperature,
            Some(Free {
                bound_source: nereids_analysis::BoundSource::User,
                start: 350.,
                lower: Some(200.),
                upper: Some(500.)
            })
        );
        assert_eq!(config.spectrum.groups[0].density, Fixed(0.125));
        assert_eq!(config.nodes_per_bin, 8);
        assert_eq!(config.spectrum.reference_ev, Some(5.));
        assert_eq!(config.spectrum.excluded, [true, false]);
        assert_eq!(config.background[0], state.counts_settings.background[0]);
        assert_eq!(config.background_scales, [Fixed(1.5), Fixed(2.)]);
        assert_eq!(config.uniform_flux, state.counts_settings.uniform_flux);
    }
}

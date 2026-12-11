use super::*;

/// Left parameter sidebar — editable beamline, solver, isotope, and ROI
/// controls with dirty tracking + re-run button.
pub(super) fn parameter_sidebar(ui: &mut egui::Ui, state: &mut AppState) {
    let colors = ThemeColors::from_ctx(ui.ctx());
    egui::Panel::left("studio_params")
        .resizable(true)
        .default_size(240.0)
        .min_size(200.0)
        .max_size(360.0)
        .frame(
            egui::Frame::NONE
                .fill(colors.bg)
                .inner_margin(egui::Margin::symmetric(10, 8))
                .stroke(egui::Stroke::new(1.0_f32, colors.border)),
        )
        .show_inside(ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                rerun_card(ui, state);
                ui.add_space(6.0);

                beamline_card(ui, state);
                ui.add_space(6.0);

                solver_card(ui, state);
                ui.add_space(6.0);

                isotopes_card(ui, state);
                ui.add_space(6.0);

                result_widgets::pixel_inspector(ui, state);
                ui.add_space(6.0);

                if let Some(ref result) = state.spatial_result {
                    result_widgets::summary_card(
                        ui,
                        result,
                        state.uncertainty_is_estimated && state.counts_spatial.is_none(),
                        state.counts_spatial.as_ref(),
                    );
                }
            });
        });
}

/// Re-run pipeline card with dirty indicator.
fn rerun_card(ui: &mut egui::Ui, state: &mut AppState) {
    use crate::state::GuidedStep;

    design::card_with_header(ui, "Pipeline", None, |ui| {
        if state.is_fitting {
            if let Some(ref fp) = state.fitting_progress {
                let done = fp.done();
                let total = fp.total();
                let frac = fp.fraction();
                design::progress_mini(ui, frac, &format!("{done}/{total} px"));
            } else {
                ui.spinner();
                ui.label("Running...");
            }
        } else if let Some(step) = state.dirty_from {
            ui.horizontal(|ui| {
                design::badge(
                    ui,
                    &format!("Dirty: {}", step.label()),
                    design::BadgeVariant::Orange,
                );
            });
            if ui
                .button(format!("\u{25b6} Re-run from {}", step.label()))
                .clicked()
            {
                match crate::rerun::run_from_dirty(state) {
                    Ok(_) => {}
                    Err(e) => {
                        state.status_message = e;
                    }
                }
            }
        } else {
            ui.label(
                egui::RichText::new("Up to date")
                    .small()
                    .color(ThemeColors::from_ctx(ui.ctx()).fg3),
            );
        }
    });

    if !state.is_fitting
        && state.spatial_result.is_some()
        && ui
            .add_enabled(
                state.dirty_from.is_none(),
                egui::Button::new("\u{1f504} Re-run Spatial Map"),
            )
            .on_hover_text("Force re-run the spatial map with current parameters")
            .clicked()
    {
        state.mark_dirty(GuidedStep::Analyze);
        match crate::rerun::run_from_dirty(state) {
            Ok(_) => {}
            Err(e) => {
                state.status_message = e;
            }
        }
    }
}

/// Editable beamline parameters card.
fn beamline_card(ui: &mut egui::Ui, state: &mut AppState) {
    use crate::state::GuidedStep;

    design::card_with_header(ui, "Beamline", None, |ui| {
        ui.horizontal(|ui| {
            ui.label("Flight path:");
            let prev = state.beamline.flight_path_m;
            ui.add(
                egui::DragValue::new(&mut state.beamline.flight_path_m)
                    .speed(0.01)
                    .range(0.1..=100.0)
                    .suffix(" m"),
            );
            if state.beamline.flight_path_m != prev {
                state.mark_dirty(GuidedStep::Normalize);
            }
        });
        ui.horizontal(|ui| {
            ui.label("Delay:");
            let prev = state.beamline.delay_us;
            ui.add(
                egui::DragValue::new(&mut state.beamline.delay_us)
                    .speed(0.1)
                    .range(-1000.0..=1000.0)
                    .suffix(" \u{03bc}s"),
            );
            if state.beamline.delay_us != prev {
                state.mark_dirty(GuidedStep::Normalize);
            }
        });
    });
}

/// Editable solver parameters card.
fn solver_card(ui: &mut egui::Ui, state: &mut AppState) {
    use crate::state::GuidedStep;

    design::card_with_header(ui, "Fit settings", None, |ui| {
        crate::guided::analyze::fit_input_picker(ui, state);
        if state.fit_input == crate::state::FitInput::RawCounts {
            ui.horizontal(|ui| {
                ui.label("Max iter:");
                let prev = state.counts_max_iterations;
                ui.add(egui::DragValue::new(&mut state.counts_max_iterations).range(1..=10000));
                if state.counts_max_iterations != prev {
                    state.mark_dirty(GuidedStep::Analyze);
                }
            });
        }
        ui.horizontal(|ui| {
            ui.label("Temp:");
            let prev = state.temperature_k;
            ui.add(
                egui::DragValue::new(&mut state.temperature_k)
                    .speed(1.0)
                    .range(1.0..=2000.0)
                    .suffix(" K"),
            );
            if state.temperature_k != prev {
                state.mark_dirty(GuidedStep::Analyze);
            }
        });

        let prev_fit_temp = state.fit_temperature;
        ui.checkbox(&mut state.fit_temperature, "Fit temperature");
        if state.fit_temperature != prev_fit_temp {
            state.mark_dirty(GuidedStep::Analyze);
        }
    });
}

/// Isotope list card (enable/disable + densities).
fn isotopes_card(ui: &mut egui::Ui, state: &mut AppState) {
    use crate::state::GuidedStep;

    design::card_with_header(ui, "Isotopes", None, |ui| {
        if state.isotope_entries.is_empty() && state.isotope_groups.is_empty() {
            ui.label(
                egui::RichText::new("No isotopes — configure in Guided mode.")
                    .small()
                    .color(ThemeColors::from_ctx(ui.ctx()).fg3),
            );
            return;
        }

        let locked = state.is_fetching_endf || state.is_fitting;

        for i in 0..state.isotope_entries.len() {
            ui.horizontal(|ui| {
                let prev_enabled = state.isotope_entries[i].enabled;
                ui.add_enabled(
                    !locked,
                    egui::Checkbox::without_text(&mut state.isotope_entries[i].enabled),
                );
                if state.isotope_entries[i].enabled != prev_enabled {
                    state.mark_dirty(GuidedStep::Analyze);
                }

                let dot_color = design::isotope_dot_color(&state.isotope_entries[i].symbol);
                let (rect, _) = ui.allocate_exact_size(egui::vec2(8.0, 8.0), egui::Sense::hover());
                ui.painter().circle_filled(rect.center(), 3.0, dot_color);
                ui.label(egui::RichText::new(&state.isotope_entries[i].symbol).small());

                let prev_density = state.isotope_entries[i].initial_density;
                ui.add_enabled(
                    !locked,
                    egui::DragValue::new(&mut state.isotope_entries[i].initial_density)
                        .speed(1e-5)
                        .range(0.0..=1.0),
                );
                if state.isotope_entries[i].initial_density != prev_density {
                    state.mark_dirty(GuidedStep::Analyze);
                }

                let (badge_text, badge_variant) = match state.isotope_entries[i].endf_status {
                    crate::state::EndfStatus::Pending => ("?", design::BadgeVariant::Orange),
                    crate::state::EndfStatus::Fetching => ("..", design::BadgeVariant::Orange),
                    crate::state::EndfStatus::Loaded => ("\u{2713}", design::BadgeVariant::Green),
                    crate::state::EndfStatus::Failed => ("!", design::BadgeVariant::Red),
                };
                design::badge(ui, badge_text, badge_variant);
            });
        }

        for i in 0..state.isotope_groups.len() {
            ui.horizontal(|ui| {
                let prev_enabled = state.isotope_groups[i].enabled;
                ui.add_enabled(
                    !locked,
                    egui::Checkbox::without_text(&mut state.isotope_groups[i].enabled),
                );
                if state.isotope_groups[i].enabled != prev_enabled {
                    state.mark_dirty(GuidedStep::Analyze);
                    state.pixel_fit_result = None;
                    state.residuals_cache = None;
                }

                let dot_color = design::isotope_dot_color(&state.isotope_groups[i].name);
                let (rect, _) = ui.allocate_exact_size(egui::vec2(8.0, 8.0), egui::Sense::hover());
                ui.painter().circle_filled(rect.center(), 3.0, dot_color);
                ui.label(egui::RichText::new(&state.isotope_groups[i].name).small());

                let prev_density = state.isotope_groups[i].initial_density;
                ui.add_enabled(
                    !locked,
                    egui::DragValue::new(&mut state.isotope_groups[i].initial_density)
                        .speed(1e-5)
                        .range(0.0..=1.0),
                );
                if state.isotope_groups[i].initial_density != prev_density {
                    state.mark_dirty(GuidedStep::Analyze);
                    state.pixel_fit_result = None;
                    state.residuals_cache = None;
                }

                let status = state.isotope_groups[i].overall_status();
                let (badge_text, badge_variant) = match status {
                    crate::state::EndfStatus::Pending => ("?", design::BadgeVariant::Orange),
                    crate::state::EndfStatus::Fetching => ("..", design::BadgeVariant::Orange),
                    crate::state::EndfStatus::Loaded => ("\u{2713}", design::BadgeVariant::Green),
                    crate::state::EndfStatus::Failed => ("!", design::BadgeVariant::Red),
                };
                design::badge(ui, badge_text, badge_variant);
            });
        }
    });
}

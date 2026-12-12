use crate::state::{AppState, ThemePreference};
use crate::theme::ThemeColors;
use crate::widgets::design;

/// Render the top toolbar.
pub(crate) fn toolbar(ui: &mut egui::Ui, state: &mut AppState) {
    let ctx = ui.ctx().clone();
    let colors = ThemeColors::from_ctx(&ctx);
    egui::Panel::top("toolbar")
        .exact_size(48.0)
        .frame(
            egui::Frame::NONE
                .fill(colors.bg2)
                .inner_margin(egui::Margin::symmetric(12, 6))
                .stroke(egui::Stroke::new(1.0_f32, colors.border)),
        )
        .show_inside(ui, |ui| {
            ui.horizontal_centered(|ui| {
                ui.spacing_mut().item_spacing.x = 10.0;

                let logo = egui::Image::from_bytes(
                    "bytes://nereids-logo.svg",
                    include_bytes!("../../../../nereids-logo.svg"),
                )
                .fit_to_exact_size(egui::vec2(22.0, 22.0));
                ui.add(logo);

                if ui
                    .add(egui::Button::new("Home").frame(false))
                    .on_hover_text("NEREIDS Home")
                    .clicked()
                {
                    state.guided_step = crate::state::GuidedStep::Landing;
                }

                crate::guided::step_bar(ui, state);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    help_menu(&ctx, ui, state);
                    ui.checkbox(&mut state.expert, "Expert");
                    if crate::guided::can_save(state)
                        && ui
                            .add_enabled(!state.is_saving, egui::Button::new("Save"))
                            .clicked()
                    {
                        crate::project::save_project_dialog(state);
                    }
                    if state.is_fitting && ui.button("Cancel map").clicked() {
                        state.cancel_spatial_map();
                        state.status_message = crate::state::MAP_CANCELLED.into();
                    }
                    if state.is_fitting {
                        if let Some(ref fp) = state.fitting_progress {
                            let frac = fp.fraction();
                            let done = fp.done();
                            let total = fp.total();
                            design::progress_mini(
                                ui,
                                frac,
                                &format!("{:.0}% \u{2014} {done}/{total}", frac * 100.0),
                            );
                        } else {
                            design::progress_mini(ui, 0.0, "Fitting...");
                        }
                    } else if state.is_fetching_endf {
                        design::progress_mini(ui, 0.0, "Fetching ENDF...");
                    } else if state.is_saving {
                        design::progress_mini(ui, 0.0, "Saving...");
                    }
                });
            });
        });
}

/// Show log location and copy-path actions.
fn help_menu(ctx: &egui::Context, ui: &mut egui::Ui, state: &mut AppState) {
    ui.menu_button("Help", |ui| {
        ui.strong("Keyboard shortcuts");
        ui.label("Cmd / Ctrl + Enter    Run fit");
        ui.label("Esc    Cancel map");
        ui.label("Alt + ← / →    Previous / next step");
        ui.label("Cmd / Ctrl + S    Save project");
        ui.label("Cmd / Ctrl + O    Open project");
        ui.separator();
        ui.label("Minimum window size  1024 × 700");
        ui.horizontal(|ui| {
            for mode in [
                ThemePreference::Auto,
                ThemePreference::Light,
                ThemePreference::Dark,
            ] {
                ui.selectable_value(&mut state.theme_preference, mode, format!("{mode:?}"));
            }
        });
        if ui.button("Processing history").clicked() {
            state.show_history_window = true;
            ui.close();
        }
        if ui.button("Open log folder").clicked() {
            let file = crate::logging::log_file_path();
            let dir = crate::logging::log_dir();
            std::thread::spawn(move || reveal_log_in_file_manager(&file, &dir));
            ui.close();
        }
        if ui.button("Copy log path").clicked() {
            let path = crate::logging::log_file_path().display().to_string();
            ctx.copy_text(path);
            ui.close();
        }
    });
}

/// Reveal the log file or its parent directory on a worker thread.
fn reveal_log_in_file_manager(file: &std::path::Path, dir: &std::path::Path) {
    if file.exists() {
        match opener::reveal(file) {
            Ok(()) => return,
            Err(err) => {
                tracing::warn!(error = %err, "opener::reveal failed; falling back to open(dir)");
            }
        }
    } else {
        tracing::info!("today's log file not created yet; opening log directory");
    }
    if let Err(open_err) = opener::open(dir) {
        tracing::error!(error = %open_err, "opener::open failed");
    }
}

//! Top toolbar: logo, mode toggle, studio tools, progress, home, theme.

use crate::state::{AppState, GuidedStep, ThemePreference, UiMode};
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

                ui.label(egui::RichText::new("NEREIDS").strong().size(14.0));

                ui.add_space(20.0);

                ui.selectable_value(&mut state.ui_mode, UiMode::Guided, "Guided");
                ui.selectable_value(&mut state.ui_mode, UiMode::Studio, "Studio");

                help_menu(&ctx, ui);

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let icon = match state.theme_preference {
                        ThemePreference::Light => "\u{2600}",
                        ThemePreference::Dark => "\u{263D}",
                        ThemePreference::Auto => "A",
                    };
                    if design::btn_icon(ui, icon, false).clicked() {
                        state.theme_preference = match state.theme_preference {
                            ThemePreference::Light => ThemePreference::Dark,
                            ThemePreference::Dark => ThemePreference::Auto,
                            ThemePreference::Auto => ThemePreference::Light,
                        };
                    }

                    if design::btn_primary(ui, "\u{2302} Home").clicked() {
                        state.guided_step = GuidedStep::Landing;
                        state.ui_mode = UiMode::Guided;
                    }

                    let has_results =
                        state.spatial_result.is_some() || state.pixel_fit_result.is_some();
                    if has_results {
                        if state.is_saving {
                            ui.add_enabled(false, egui::Button::new("\u{1F4BE} Saving..."));
                        } else if design::btn_primary(ui, "\u{1F4BE} Save").clicked() {
                            crate::project::save_project_dialog(state);
                        }
                    }

                    if design::btn_primary(ui, "\u{1F4C2} Open").clicked() {
                        crate::project::load_project_dialog(state);
                    }

                    if state.is_fitting && ui.button("Cancel map").clicked() {
                        if let Some(progress) = &state.fitting_progress {
                            progress
                                .cancel
                                .store(true, std::sync::atomic::Ordering::Relaxed);
                        }
                        state.status_message = "Stopping spatial mapping…".into();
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
fn help_menu(ctx: &egui::Context, ui: &mut egui::Ui) {
    ui.menu_button("Help", |ui| {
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

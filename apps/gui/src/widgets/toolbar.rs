use crate::state::{AppState, ThemePreference};
use crate::theme::ThemeColors;

/// Render the top toolbar.
pub(crate) fn toolbar(ui: &mut egui::Ui, state: &mut AppState) -> Option<egui::Id> {
    let mut help = None;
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
                    include_bytes!(concat!(
                        env!("CARGO_MANIFEST_DIR"),
                        "/",
                        env!("NEREIDS_LOGO")
                    )),
                )
                .fit_to_exact_size(egui::vec2(22.0, 22.0));
                ui.add(logo);

                #[cfg(test)]
                let start = ui.next_widget_position().x;
                if ui
                    .add(egui::Button::new("Home").frame(false))
                    .on_hover_text("NEREIDS Home")
                    .clicked()
                {
                    state.guided_step = crate::state::GuidedStep::Landing;
                }

                crate::guided::step_bar(ui, state);
                #[cfg(test)]
                {
                    let end = ui.next_widget_position().x;
                    ui.data_mut(|d| d.insert_temp(egui::Id::new("navigation"), start..end));
                }
                super::design::trailing(ui, |ui| {
                    if crate::guided::can_save(state) {
                        let busy = state.job.is_some();
                        if crate::theme::control(ui, !busy, egui::Button::new("Save").frame(!busy))
                            .clicked()
                        {
                            crate::project::save_project_dialog(state);
                        }
                        if busy {
                            ui.label("Wait for job");
                        }
                    }
                    if !state.expert {
                        let n = advanced_count(state);
                        if n > 0 {
                            ui.label(format!(
                                "{n} advanced {} changed",
                                if n == 1 { "setting" } else { "settings" }
                            ));
                        }
                    }
                    ui.checkbox(&mut state.expert, "Expert");
                    help = help_menu(&ctx, ui, state);
                });
            });
        });
    help
}

/// Show shortcuts, display settings, documentation and log location actions.
fn help_menu(ctx: &egui::Context, ui: &mut egui::Ui, state: &mut AppState) -> Option<egui::Id> {
    let menu = ui.menu_button("Help", |ui| {
        let layer = ui.layer_id();
        ctx.memory_mut(|m| m.set_modal_layer(layer));
        ui.set_max_height(ctx.content_rect().height() - 70.);
        egui::ScrollArea::vertical()
            .max_height(ctx.content_rect().height() - 70.)
            .show(ui, |ui| {
                if let Some(id) = ctx.memory(|m| m.focused())
                    && let Some(r) = ctx.read_response(id)
                    && r.layer_id == layer
                    && r.rect.height() < ui.clip_rect().height() * 0.5
                    && !ui.clip_rect().contains_rect(r.rect)
                {
                    ui.scroll_to_rect_animation(r.rect, None, egui::style::ScrollAnimation::none());
                }
                ui.strong("Keyboard shortcuts");
                ui.label("Cmd / Ctrl + Enter    Run fit");
                ui.label("Esc    Cancel job");
                ui.label("Cmd / Ctrl + Z    Undo");
                ui.label("Cmd / Ctrl + Shift + Z    Redo");
                ui.label("Ctrl + Y    Redo");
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
                use crate::theme::TextSize;
                ui.label("Text size");
                ui.horizontal_wrapped(|ui| {
                    for size in [
                        TextSize::Small,
                        TextSize::Default,
                        TextSize::Large,
                        TextSize::Larger,
                    ] {
                        ui.selectable_value(&mut state.display.size, size, format!("{size:?}"));
                    }
                });
                ui.checkbox(&mut state.display.contrast, "Increase contrast");
                ui.checkbox(&mut state.display.reduced_motion, "Reduce motion");
                #[cfg(not(target_os = "linux"))]
                ui.hyperlink_to("Documentation", DOCS);
                #[cfg(not(target_os = "linux"))]
                let desktop = true;
                #[cfg(target_os = "linux")]
                let desktop = crate::file_dialog::desktop::available();
                #[cfg(target_os = "linux")]
                if desktop {
                    if ui.link("Documentation").clicked() {
                        crate::file_dialog::desktop::open_documentation();
                    }
                } else if ui.button("Copy documentation link").clicked() {
                    ctx.copy_text(DOCS.into());
                }
                if ui.button("About NEREIDS").clicked() {
                    state.about = true;
                    ui.close();
                }
                if ui.button("Processing history").clicked() {
                    state.show_history_window = true;
                    ui.close();
                }
                if desktop && ui.button("Open log folder").clicked() {
                    #[cfg(target_os = "linux")]
                    crate::file_dialog::desktop::reveal_log();
                    #[cfg(not(target_os = "linux"))]
                    {
                        let file = crate::logging::log_file_path();
                        let dir = crate::logging::log_dir();
                        std::thread::spawn(move || reveal_log_in_file_manager(&file, &dir));
                    }
                    ui.close();
                }
                if ui.button("Copy log path").clicked() {
                    let path = crate::logging::log_file_path().display().to_string();
                    ctx.copy_text(path);
                    ui.close();
                }
            });
        if let Some(id) = ctx.memory(|m| m.focused())
            && let Some(r) = ctx.read_response(id)
            && r.layer_id == layer
            && r.rect.contains_rect(ui.min_rect())
        {
            ctx.accesskit_node_builder(id, |n| n.set_label("Help contents"));
        }
    });
    menu.inner.map(|_| menu.response.id)
}

pub(crate) const DOCS: &str = "https://ornlneutronimaging.github.io/NEREIDS/";

/// Reveal the log file or its parent directory on a worker thread.
pub(crate) fn reveal_log_in_file_manager(file: &std::path::Path, dir: &std::path::Path) {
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

fn advanced_count(state: &AppState) -> usize {
    use crate::state::{FitInput, GuidedStep, SpectrumAxis, SpectrumDataSource};
    use nereids_analysis::{Param, defaults};
    let count = |flags: &[bool]| flags.iter().filter(|b| **b).count();
    match state.guided_step {
        GuidedStep::Load => usize::from(state.rebin_applied),
        GuidedStep::Normalize => count(&[
            state.normalize_spectrum_source != SpectrumDataSource::FullImage,
            state.normalize_spectrum_axis != SpectrumAxis::EnergyEv,
            state.show_resonance_dips,
        ]),
        GuidedStep::Analyze => {
            let common = count(&[
                state.baseline_enabled,
                state.normalization_reference_ev.is_some(),
                state.analyze_spectrum_axis != SpectrumAxis::EnergyEv,
                state.analyze_tof_slice_index != 0,
            ]);
            let counts = state.fit_input == FitInput::RawCounts;
            let s = if counts {
                &state.counts_settings
            } else {
                &state.transmission_settings
            };
            let default = defaults::fit(vec![], s.path);
            common
                + if counts {
                    count(&[
                        !state.counts_fit_anorm,
                        state.counts_max_iterations != default.max_iterations,
                        state.counts_charge_ratio_override.is_some(),
                    ])
                } else {
                    count(&[
                        state.fit_energy_scale,
                        !matches!(s.spectrum.normalization[0], Param::Free { .. }),
                        s.max_iterations != default.max_iterations,
                    ]) + s
                        .background
                        .iter()
                        .zip(default.background)
                        .filter(|(a, b)| **a != *b)
                        .count()
                }
        }
        GuidedStep::Results => count(&[
            state.analyze_spectrum_axis != SpectrumAxis::EnergyEv,
            state
                .tile_display
                .iter()
                .any(|t| t.colormap != crate::state::Colormap::Viridis),
        ]),
        GuidedStep::ForwardModel => usize::from(state.fm_resolution_enabled == Some(true)),
        GuidedStep::Detectability => count(&[
            state.detect_resolution_enabled == Some(true),
            state.detect_snr_threshold != defaults::TRACE_THRESHOLD,
            state.detect_i0 != defaults::INCIDENT_COUNTS,
            state.detect_energy_min != defaults::TOOL_ENERGY_RANGE.0,
            state.detect_energy_max != defaults::TOOL_ENERGY_RANGE.1,
            state.detect_n_energy_points != defaults::TOOL_GRID_POINTS,
            state.detect_temperature_k != defaults::TEMPERATURE_K,
        ]),
        _ => 0,
    }
}

pub(crate) fn about(ctx: &egui::Context, state: &mut AppState) {
    if !state.about {
        return;
    }
    let citation = env!("NEREIDS_CITATION");
    let response = egui::Modal::new(egui::Id::new("about")).show(ctx, |ui| {
        ui.set_max_width(440.);
        ui.heading(concat!("NEREIDS ", env!("CARGO_PKG_VERSION")));
        if citation.is_empty() {
            ui.label(env!("CARGO_PKG_DESCRIPTION"));
            ui.label("Citation unavailable in this build.");
        } else {
            ui.label("Project citation");
            ui.label(citation);
        }
        ui.label(concat!(env!("CARGO_PKG_LICENSE"), " License"));
        ui.horizontal(|ui| {
            if !citation.is_empty() && ui.button("Copy citation").clicked() {
                ctx.copy_text(citation.into());
            }
            if ui.button("Close").clicked() {
                state.about = false;
            }
        });
    });
    if response.should_close() {
        state.about = false;
    }
}

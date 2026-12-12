//! Forward Model tool — independent isotope sandbox with live spectrum preview.

use super::tool_groups;
use crate::state::{AppState, EndfStatus, FetchTarget, PeriodicTableTarget, SpectrumAxis};
use crate::widgets::design;
use egui_plot::{Line, PlotPoints};

use nereids_io::spectrum::{SpectrumUnit, SpectrumValueKind};

/// Draw the Forward Model tool content.
pub(crate) fn forward_model_step(ui: &mut egui::Ui, state: &mut AppState) {
    ui.horizontal(|ui| {
        design::content_header(ui, "Forward Model", "Simulated transmission");
    });
    ui.horizontal(|ui| {
        ui.add_enabled_ui(
            !state.is_fetching_fm_endf && !state.is_fetching_endf,
            |ui| {
                if ui.button("Copy from Set up").clicked() {
                    copy_config_to_fm(state);
                }
            },
        );
        ui.add_enabled_ui(!state.is_fetching_endf, |ui| {
            if ui.button("Apply to Set up").clicked() {
                crate::edits::request(
                    state,
                    !state.isotope_entries.is_empty() || !state.isotope_groups.is_empty(),
                    "Replace the isotope list and pulse settings in Set up?".into(),
                    push_fm_to_config,
                );
            }
        });
        ui.separator();
        ui.label("Axis:");
        ui.selectable_value(
            &mut state.fm_spectrum_axis,
            SpectrumAxis::EnergyEv,
            "Energy (eV)",
        );
        ui.selectable_value(
            &mut state.fm_spectrum_axis,
            SpectrumAxis::TofMicroseconds,
            "TOF (\u{03bc}s)",
        );
    });

    ui.add_space(8.0);

    fm_spectrum_panel(ui, state);
    ui.add_space(12.0);

    if state.expert {
        fm_resolution_card(ui, state);
    }
    ui.add_space(12.0);

    fm_isotopes_card(ui, state);
}

/// Resolution card using the shared design widget.
pub(crate) fn fm_resolution_card(ui: &mut egui::Ui, state: &mut AppState) {
    let res = design::resolution_card(
        ui,
        &mut state.fm_resolution_enabled,
        &mut state.fm_resolution_mode,
        state.geometry.flight_path_m.unwrap_or_default(),
        &mut state.file_dialogs,
        crate::file_dialog::ResolutionTarget::ForwardModel,
    );
    if res.changed {
        state.fm_stale = true;
    }
}

/// Isotopes card: library, temperature, isotope list with density sliders.
pub(crate) fn fm_isotopes_card(ui: &mut egui::Ui, state: &mut AppState) {
    let isotope_locked = state.is_fetching_fm_endf;

    let lib_label = design::library_name(state.endf_library);
    let header = format!(
        "Isotopes  \u{2014}  {lib_label}  T={:.0}K",
        state.fm_temperature_k
    );
    design::card_with_header(ui, &header, None, |ui| {
        ui.add_enabled_ui(!isotope_locked, |ui| {
            ui.horizontal(|ui| {
                if design::field(ui, "Temperature", "K", "", |ui| {
                    ui.add(
                        egui::DragValue::new(&mut state.fm_temperature_k)
                            .range(1.0..=5000.0)
                            .speed(1.0),
                    )
                })
                .changed()
                {
                    state.fm_stale = true;
                }
            });
        });
        ui.add_space(4.0);

        let mut to_remove = None;
        let mut changed = false;
        for (idx, entry) in state.fm_isotope_entries.iter_mut().enumerate() {
            ui.horizontal(|ui| {
                ui.add_enabled_ui(!isotope_locked, |ui| {
                    if ui.checkbox(&mut entry.enabled, &entry.symbol).changed() {
                        changed = true;
                    }
                });

                let dot_color = design::isotope_dot_color(&entry.symbol);
                let (dot_rect, _) =
                    ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
                ui.painter()
                    .circle_filled(dot_rect.center(), 4.0, dot_color);

                ui.add_enabled_ui(!isotope_locked, |ui| {
                    if design::field(ui, "Density", "atoms/barn", "", |ui| {
                        ui.add(design::density_input(&mut entry.initial_density))
                    })
                    .changed()
                    {
                        changed = true;
                    }

                    if ui
                        .add(
                            egui::Slider::new(&mut entry.initial_density, 1e-6..=0.05)
                                .logarithmic(true)
                                .show_value(false)
                                .clamping(egui::SliderClamping::Edits),
                        )
                        .changed()
                    {
                        changed = true;
                    }
                });

                match entry.endf_status {
                    EndfStatus::Loaded => {
                        design::badge(ui, "OK", design::BadgeVariant::Green);
                    }
                    EndfStatus::Fetching => {
                        ui.label("Loading");
                    }
                    EndfStatus::Failed => {
                        design::badge(ui, "ERR", design::BadgeVariant::Red);
                    }
                    EndfStatus::Pending => {
                        design::badge(ui, "...", design::BadgeVariant::Orange);
                    }
                }

                ui.add_enabled_ui(!isotope_locked, |ui| {
                    if ui.small_button("\u{00d7}").clicked() {
                        to_remove = Some(idx);
                    }
                });
            });
        }
        if let Some(idx) = to_remove {
            state.fm_isotope_entries.remove(idx);
            changed = true;
        }
        ui.add_enabled_ui(!isotope_locked, |ui| {
            changed |= tool_groups::controls(ui, &mut state.fm_groups)
        });
        if changed {
            state.fm_stale = true;
        }

        ui.add_space(4.0);

        ui.add_enabled_ui(!isotope_locked, |ui| {
            if ui.button("Add Isotope...").clicked() {
                state.periodic_table_open = true;
                state.periodic_table_target = PeriodicTableTarget::ForwardModel;
                state.periodic_table_selected_z = None;
                state.periodic_table_density = nereids_analysis::defaults::INITIAL_DENSITY;
            }
        });

        let has_pending = state
            .fm_isotope_entries
            .iter()
            .any(|e| e.enabled && e.endf_status == EndfStatus::Pending);
        if (has_pending || tool_groups::pending(&state.fm_groups)) && !state.is_fetching_fm_endf {
            fm_fetch_endf_data(state);
        }

        let has_failed = state
            .fm_isotope_entries
            .iter()
            .any(|e| e.enabled && e.endf_status == EndfStatus::Failed);
        if has_failed && !state.is_fetching_fm_endf && ui.button("Retry failed").clicked() {
            state.paused = None;
            for e in &mut state.fm_isotope_entries {
                if e.endf_status == EndfStatus::Failed {
                    e.endf_status = EndfStatus::Pending;
                }
            }
        }
    });
}

/// Hero spectrum plot with energy/TOF axis and per-isotope contribution lines.
pub(crate) fn fm_spectrum_panel(ui: &mut egui::Ui, state: &mut AppState) {
    if state
        .fm_groups
        .iter()
        .any(|g| g.enabled && g.overall_status() != EndfStatus::Loaded)
    {
        state.fm_stale = true;
        ui.label("All members of an enabled group need ENDF data.");
        return;
    }
    let enabled: Vec<_> = state
        .fm_isotope_entries
        .iter()
        .filter(|e| e.enabled)
        .filter_map(|e| {
            Some((
                e.symbol.as_str(),
                e.resonance_data.as_deref()?,
                e.initial_density,
            ))
        })
        .chain(tool_groups::materials(&state.fm_groups))
        .collect();

    if enabled.is_empty() {
        design::card(ui, |ui| {
            ui.label(
                egui::RichText::new("Add isotopes and fetch ENDF data to see the forward model.")
                    .italics()
                    .color(crate::theme::semantic::ORANGE),
            );
        });
        return;
    }

    if (state.fm_spectrum.is_none() || state.fm_stale)
        && !tool_groups::pending(&state.fm_groups)
        && !state
            .fm_isotope_entries
            .iter()
            .any(|e| e.enabled && e.endf_status == EndfStatus::Pending)
    {
        let retry = state.paused == Some(nereids_analysis::Operation::Forward);
        if state.job.is_none() && (!retry || ui.button("Run again").clicked()) {
            crate::jobs::start(
                state,
                nereids_analysis::Operation::Forward,
                predict_spectrum,
            );
        }
        if state.fm_spectrum.is_none() {
            return;
        }
    }
    let Some(plot_energies) = state.fm_energies.as_ref() else {
        return;
    };
    if state.fm_spectrum_axis == SpectrumAxis::TofMicroseconds
        && let Some(reason) =
            nereids_analysis::FlightPathReason::MeasuredTime.missing(state.geometry)
    {
        ui.label(format!(
            "{reason} Check time origin and flight path in Set up."
        ));
        return;
    }
    let Some((x_values, x_label)) = design::build_spectrum_x_axis(&design::SpectrumXAxisParams {
        axis: state.fm_spectrum_axis,
        energies: Some(plot_energies),
        spectrum_values: Some(plot_energies),
        spectrum_unit: SpectrumUnit::EnergyEv,
        spectrum_kind: SpectrumValueKind::BinCenters,
        flight_path_m: state.geometry.flight_path_m.unwrap_or_default(),
        delay_us: state.geometry.time_zero_us.unwrap_or(f64::NAN),
        n_tof: plot_energies.len(),
    }) else {
        ui.label("Check the energy axis and detector geometry.");
        return;
    };

    let plot_height = ui.available_height().clamp(300.0, 350.0);
    let combined_color = crate::theme::ThemeColors::from_ctx(ui.ctx()).accent;
    ui.horizontal_wrapped(|ui| {
        design::key(ui, combined_color, "Combined");
        for (symbol, _) in &state.fm_per_isotope_spectra {
            design::key(ui, design::isotope_dot_color(symbol), symbol);
        }
    });
    design::plot(ui, "fm_spectrum_plot")
        .height(plot_height)
        .x_axis_label(x_label)
        .y_axis_label("Transmission")
        .show(ui, |plot_ui| {
            if let Some(ref combined) = state.fm_spectrum {
                let n_plot = x_values.len().min(combined.len());
                let points: PlotPoints = (0..n_plot)
                    .filter(|&i| x_values[i].is_finite())
                    .map(|i| [x_values[i], combined[i]])
                    .collect();
                plot_ui.line(
                    Line::new("Combined", points)
                        .color(combined_color)
                        .width(2.0_f32),
                );
            }

            for (symbol, spectrum) in state.fm_per_isotope_spectra.iter() {
                let n_plot = x_values.len().min(spectrum.len());
                let points: PlotPoints = (0..n_plot)
                    .filter(|&i| x_values[i].is_finite())
                    .map(|i| [x_values[i], spectrum[i]])
                    .collect();
                let color = design::isotope_dot_color(symbol);
                plot_ui.line(
                    Line::new(symbol.as_str(), points)
                        .color(color)
                        .style(egui_plot::LineStyle::dashed_loose()),
                );
            }
        });
}

/// Copy main Configure isotopes + settings into the FM sandbox.
pub(crate) fn copy_config_to_fm(state: &mut AppState) {
    state.fm_isotope_entries = state
        .isotope_entries
        .iter()
        .map(|e| e.clone_with_normalized_status())
        .collect();
    state.fm_groups = tool_groups::copy(&state.isotope_groups);

    state.fm_temperature_k = state.temperature_k;
    state.fm_resolution_enabled = state.resolution_enabled;
    state.fm_resolution_mode = state.resolution_mode.clone();
    state.fm_stale = true;
}

/// Push FM sandbox isotopes + settings back to main Configure.
pub(crate) fn push_fm_to_config(state: &mut AppState) {
    crate::edits::checkpoint(state);
    state.unsaved = true;
    state.isotope_entries = state
        .fm_isotope_entries
        .iter()
        .map(|e| e.clone_with_normalized_status())
        .collect();
    state.isotope_groups = tool_groups::copy(&state.fm_groups);

    state.temperature_k = state.fm_temperature_k;
    state.resolution_enabled = state.fm_resolution_enabled;
    state.resolution_mode = state.fm_resolution_mode.clone();
    state.settings_changed();
    if state.tool_origin == crate::state::GuidedStep::Results {
        state.tool_origin = crate::state::GuidedStep::Configure;
    }
    state.mark_dirty(crate::state::GuidedStep::Analyze);
}

pub(crate) fn fm_fetch_endf_data(state: &mut AppState) {
    if state.job.is_some() {
        return;
    }
    if state.paused == Some(nereids_analysis::Operation::Fetch) {
        return;
    }
    use nereids_core::types::Isotope;
    use nereids_io::endf as retrieval;

    let mut missing = Vec::new();
    let mut work: Vec<design::EndfWorkItem> = Vec::new();
    let mut failed_indices: Vec<usize> = Vec::new();
    for (i, entry) in state.fm_isotope_entries.iter().enumerate() {
        if entry.enabled && entry.endf_status == EndfStatus::Pending {
            let isotope = match Isotope::new(entry.z, entry.a) {
                Ok(iso) => iso,
                Err(_) => {
                    missing.push(entry.symbol.clone());
                    failed_indices.push(i);
                    continue;
                }
            };
            if retrieval::mat_number(&isotope, state.endf_library).is_none() {
                missing.push(entry.symbol.clone());
                failed_indices.push(i);
                continue;
            }
            work.push(design::EndfWorkItem {
                z: entry.z,
                a: entry.a,
                target: FetchTarget::ForwardModel,
                isotope,
                symbol: entry.symbol.clone(),
                library: state.endf_library,
            });
        }
    }
    for i in failed_indices {
        state.fm_isotope_entries[i].endf_status = EndfStatus::Failed;
    }

    tool_groups::enqueue(
        &mut missing,
        &mut state.fm_groups,
        state.endf_library,
        FetchTarget::ForwardModel,
        &mut work,
    );
    crate::jobs::fetch(state, work, missing);
}

pub(crate) fn predict_spectrum(state: &mut AppState) {
    let enabled: Vec<_> = state
        .fm_isotope_entries
        .iter()
        .filter(|e| e.enabled)
        .filter_map(|e| {
            Some((
                e.symbol.as_str(),
                e.resonance_data.as_deref()?,
                e.initial_density,
            ))
        })
        .chain(tool_groups::materials(&state.fm_groups))
        .collect();

    let energies: Vec<f64> = if let Some(ref e) = state.energies {
        e.clone()
    } else {
        let n = nereids_analysis::defaults::TOOL_GRID_POINTS;
        let (e_min, e_max) = nereids_analysis::defaults::TOOL_ENERGY_RANGE;
        nereids_analysis::energy_grid(e_min, e_max, n, nereids_analysis::Spacing::Log).unwrap()
    };

    let instrument = match design::build_resolution_function(
        state.fm_resolution_enabled,
        &state.fm_resolution_mode,
        state.geometry.flight_path_m.unwrap_or_default(),
    ) {
        Ok(instrument) => instrument,
        Err(message) => {
            let e = match state.fm_resolution_mode {
                crate::state::ResolutionMode::Gaussian {
                    delta_t_us: None, ..
                }
                | crate::state::ResolutionMode::Gaussian {
                    delta_l_m: None, ..
                } if state.geometry.flight_path_m.is_some_and(|p| p > 0.) => {
                    nereids_analysis::AnalysisError::missing_widths()
                }
                _ => nereids_analysis::AnalysisError::Input(message),
            };
            state
                .notices
                .analysis(nereids_analysis::Operation::Forward, e);
            return;
        }
    };
    let isotopes: Vec<_> = enabled
        .iter()
        .map(|(_, rd, density)| ((*rd).clone(), *density))
        .collect();

    let predict = |materials: &[(nereids_endf::resonance::ResonanceData, f64)]| {
        nereids_analysis::predict(
            &energies,
            materials,
            state.fm_temperature_k,
            instrument.as_ref(),
        )
        .map(|r| r.predicted)
    };
    match predict(&isotopes) {
        Ok(combined) => state.fm_spectrum = Some(combined),
        Err(e) => {
            state
                .notices
                .analysis(nereids_analysis::Operation::Forward, e);
            return;
        }
    }
    state.fm_per_isotope_spectra.clear();
    for (i, ((symbol, _, _), material)) in enabled.iter().zip(&isotopes).enumerate() {
        if state.progress.update(i + 1, enabled.len() + 1) {
            return;
        }
        match predict(std::slice::from_ref(material)) {
            Ok(t) => state.fm_per_isotope_spectra.push(((*symbol).into(), t)),
            Err(e) => {
                return state
                    .notices
                    .analysis(nereids_analysis::Operation::Forward, e);
            }
        }
    }

    state.fm_energies = Some(energies);
    state.notices.info("Forward model complete".into());
}

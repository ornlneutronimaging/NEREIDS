//! Forward Model tool — independent isotope sandbox with live spectrum preview.

use super::tool_groups;
use crate::quantity as q;
use crate::state::{AppState, EndfStatus, FetchTarget, PeriodicTableTarget, SpectrumAxis};
use crate::widgets::design;
use egui_plot::{Line, PlotPoints};

use nereids_io::spectrum::{SpectrumUnit, SpectrumValueKind};

/// Draw the Forward Model tool content.
pub(crate) fn forward_model_step(ui: &mut egui::Ui, state: &mut AppState) {
    ui.horizontal(|ui| {
        design::content_header(ui, "Forward Model", q::SIMULATED);
    });
    ui.horizontal(|ui| {
        crate::theme::enabled_ui(
            ui,
            !state.is_fetching_fm_endf && !state.is_fetching_endf,
            |ui| {
                if ui.button("Copy from Set up").clicked() {
                    copy_config_to_fm(state);
                }
            },
        );
        crate::theme::enabled_ui(ui, !state.is_fetching_endf, |ui| {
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
            q::ENERGY_AXIS,
        );
        ui.selectable_value(
            &mut state.fm_spectrum_axis,
            SpectrumAxis::TofMicroseconds,
            q::TIME_AXIS,
        );
    });

    ui.add_space(8.0);

    fm_spectrum_panel(ui, state);
    ui.add_space(12.0);

    fm_resolution_card(ui, state);
    ui.add_space(12.0);

    fm_isotopes_card(ui, state);
}

/// Resolution card using the shared design widget.
pub(crate) fn fm_resolution_card(ui: &mut egui::Ui, state: &mut AppState) {
    let res = design::resolution_card(
        ui,
        state.fm_resolution_enabled,
        &mut state.fm_resolution_mode,
        state.geometry.flight_path_m.unwrap_or_default(),
        &mut state.file_dialogs,
        crate::file_dialog::ResolutionTarget::ForwardModel,
        state.expert,
    );
    if res.changed || res.permission_changed {
        state.fm_resolution_enabled = Some(res.enabled);
        state.fm_stale = true;
    }
}

/// Select the library and edit isotope densities and temperature.
pub(crate) fn fm_isotopes_card(ui: &mut egui::Ui, state: &mut AppState) {
    let isotope_locked = state.is_fetching_fm_endf;

    let lib_label = design::library_name(state.endf_library);
    let header = format!("Isotopes · {lib_label}");
    design::card_with_header(ui, &header, None, |ui| {
        crate::theme::enabled_ui(ui, !isotope_locked, |ui| {
            ui.horizontal(|ui| {
                if design::field(ui, q::TEMPERATURE.name, q::TEMPERATURE.unit, "", |ui| {
                    ui.add(
                        q::temperature_input(&mut state.fm_temperature_k)
                            .clamp_existing_to_range(false),
                    )
                })
                .changed()
                {
                    state.fm_temperature_entered = true;
                    state.fm_stale = true;
                }
            });
        });
        ui.add_space(4.0);

        let mut to_remove = None;
        let mut changed = false;
        for (idx, entry) in state.fm_isotope_entries.iter_mut().enumerate() {
            ui.horizontal(|ui| {
                crate::theme::enabled_ui(ui, !isotope_locked, |ui| {
                    if ui.checkbox(&mut entry.enabled, &entry.symbol).changed() {
                        changed = true;
                    }
                });

                let dot_color = crate::theme::ThemeColors::from_ctx(ui.ctx())
                    .series(crate::theme::ordinal(ui.ctx(), entry.z, entry.a));
                let (dot_rect, _) =
                    ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
                ui.painter()
                    .circle_filled(dot_rect.center(), 4.0, dot_color);

                crate::theme::enabled_ui(ui, !isotope_locked, |ui| {
                    if design::field(ui, q::DENSITY.name, q::DENSITY.unit, "", |ui| {
                        ui.add(design::density_input(&mut entry.initial_density))
                    })
                    .changed()
                    {
                        changed = true;
                    }
                });

                design::fetch_badge(ui, entry.endf_status);

                crate::theme::enabled_ui(ui, !isotope_locked, |ui| {
                    if ui.small_button("Remove").clicked() {
                        to_remove = Some(idx);
                    }
                });
            });
        }
        if let Some(idx) = to_remove {
            state.fm_isotope_entries.remove(idx);
            changed = true;
        }
        crate::theme::enabled_ui(ui, !isotope_locked, |ui| {
            changed |= tool_groups::controls(ui, &mut state.fm_groups)
        });
        if changed {
            state.fm_stale = true;
        }

        ui.add_space(4.0);

        crate::theme::enabled_ui(ui, !isotope_locked, |ui| {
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
                    .color(crate::theme::ThemeColors::from_ctx(ui.ctx()).warning),
            );
        });
        return;
    }

    if state.fm_resolution_enabled.is_none() {
        ui.label("Choose an instrument response to run.");
        return;
    }
    if (state.fm_spectrum.is_none() || state.fm_stale)
        && !tool_groups::pending(&state.fm_groups)
        && !state
            .fm_isotope_entries
            .iter()
            .any(|e| e.enabled && e.endf_status == EndfStatus::Pending)
    {
        let retry = state.paused == Some(crate::notice::Operation::Forward);
        if state.job.is_none() && (!retry || ui.button("Run again").clicked()) {
            crate::jobs::start(state, crate::notice::Operation::Forward, predict_spectrum);
        }
        if state.fm_spectrum.is_none() {
            return;
        }
    }
    if let Some(limit) = state
        .fm_provenance
        .as_ref()
        .and_then(|p| p.scattering_limit.as_ref())
    {
        crate::guided::warning_label(ui, &limit.warning);
    }
    let Some(plot_energies) = state.fm_energies.as_ref() else {
        return;
    };
    if let Some(p) = &state.fm_provenance {
        for span in &p.extensions {
            ui.label(span.to_string());
        }
    }
    if state.fm_spectrum_axis == SpectrumAxis::TofMicroseconds
        && let Some(reason) =
            nereids_analysis::FlightPathReason::MeasuredTime.missing(state.geometry)
    {
        ui.label(reason);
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
        ui.label(q::AXIS_ERROR);
        return;
    };

    let plot_height = ui.available_height().clamp(300.0, 350.0);
    let palette = crate::theme::ThemeColors::from_ctx(ui.ctx());
    let ctx = ui.ctx().clone();

    let combined_color = palette.fit;
    ui.horizontal_wrapped(|ui| {
        design::key(ui, combined_color, q::Series::Combined);
        for (symbol, _) in &state.fm_per_isotope_spectra {
            let (color, role) = symbol.style(&ctx);
            design::key(ui, color, role);
        }
    });
    design::spectrum(ui, "Forward model spectrum", |ui, graph| {
        graph
            .height(plot_height)
            .x_axis_label(x_label)
            .y_axis_label(q::TRANSMISSION)
            .show(ui, |plot_ui| {
                if let Some(ref combined) = state.fm_spectrum {
                    let n_plot = x_values.len().min(combined.len());
                    let points: PlotPoints = (0..n_plot)
                        .filter(|&i| x_values[i].is_finite())
                        .map(|i| [x_values[i], combined[i]])
                        .collect();
                    plot_ui.line(
                        Line::new(q::Series::Combined.name(), points)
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
                    let (color, role) = symbol.style(&ctx);

                    plot_ui.line(
                        Line::new(role.name(), points)
                            .color(color)
                            .style(role.style()),
                    );
                }
            })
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

    if let Some(t) = state.temperature_k {
        state.fm_temperature_k = t;
        state.fm_temperature_entered = true;
    }
    state.fm_resolution_enabled = (!state.response_missing() && state.calibration.is_none())
        .then_some(state.resolution_enabled);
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

    if state.fm_temperature_entered {
        state.temperature_k = Some(state.fm_temperature_k);
    }
    if let Some(enabled) = state.fm_resolution_enabled
        && (state.response_missing()
            || (!enabled && state.calibration.is_some())
            || state.resolution_enabled != enabled
            || state.resolution_mode != state.fm_resolution_mode)
    {
        if state.resolution_enabled != enabled
            || !state.resolution_mode.same_pulse(&state.fm_resolution_mode)
        {
            state.clear_calibration("the pulse");
        }
        state.resolution_enabled = enabled;
        state.resolution_mode = state.fm_resolution_mode.clone();
        let response = if enabled {
            state.resolution_mode.instrument()
        } else {
            Some(nereids_analysis::TransmissionInstrument::NoBroadening)
        };
        state.transmission_settings.instrument = response.clone();
        state.counts_settings.instrument = response;
    }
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
    if state.paused == Some(crate::notice::Operation::Fetch) {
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
        Ok(Some(r)) => nereids_analysis::InstrumentResponse::Measured(r),
        Ok(None) => nereids_analysis::InstrumentResponse::NoBroadening,
        Err(e) => {
            state.notices.analysis(crate::notice::Operation::Forward, e);
            return;
        }
    };
    let isotopes: Vec<_> = enabled
        .iter()
        .map(|(_, rd, density)| ((*rd).clone(), *density))
        .collect();

    let predict = |materials: &[(nereids_endf::resonance::ResonanceData, f64)]| {
        nereids_analysis::predict(&energies, materials, state.fm_temperature_k, &instrument)
    };
    match predict(&isotopes) {
        Ok(combined) => {
            state.fm_provenance = Some(combined.provenance);
            state.fm_spectrum = Some(combined.predicted);
        }
        Err(e) => {
            state.notices.analysis(crate::notice::Operation::Forward, e);
            return;
        }
    }
    state.fm_per_isotope_spectra.clear();
    for (i, ((symbol, _, _), material)) in enabled.iter().zip(&isotopes).enumerate() {
        if state.progress.update(i + 1, enabled.len() + 1) {
            return;
        }
        match predict(std::slice::from_ref(material)) {
            Ok(t) => state.fm_per_isotope_spectra.push((
                crate::theme::Curve::new(symbol, material.0.isotope.z(), material.0.isotope.a()),
                t.predicted,
            )),
            Err(e) => {
                return state.notices.analysis(crate::notice::Operation::Forward, e);
            }
        }
    }

    state.fm_energies = Some(energies);
    state.notices.info("Forward model complete".into());
}

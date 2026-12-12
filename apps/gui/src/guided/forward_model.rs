//! Forward Model tool — independent isotope sandbox with live spectrum preview.

use super::tool_groups;
use crate::state::{
    AppState, EndfStatus, FetchTarget, GuidedStep, PeriodicTableTarget, SpectrumAxis,
};
use crate::widgets::design;
use egui_plot::{Line, Plot, PlotPoints};
use nereids_io::endf::EndfLibrary;
use nereids_io::spectrum::{SpectrumUnit, SpectrumValueKind};
use std::sync::Arc;
use std::sync::mpsc;

/// Draw the Forward Model tool content.
pub(crate) fn forward_model_step(ui: &mut egui::Ui, state: &mut AppState) {
    ui.horizontal(|ui| {
        design::content_header(ui, "Forward Model", "Simulated transmission");
    });
    ui.horizontal(|ui| {
        design::teleport_pill(ui, "← Configure", GuidedStep::Configure, state);
        design::teleport_pill(ui, "Analyze →", GuidedStep::Analyze, state);
        ui.separator();
        ui.add_enabled_ui(
            !state.is_fetching_fm_endf && !state.is_fetching_endf,
            |ui| {
                if ui.button("Copy from Config").clicked() {
                    copy_config_to_fm(state);
                }
            },
        );
        ui.add_enabled_ui(!state.is_fetching_endf, |ui| {
            if ui.button("Push to Config").clicked() {
                push_fm_to_config(state);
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

    fm_resolution_card(ui, state);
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
        state.fm_spectrum = None;
        state.fm_per_isotope_spectra.clear();
    }
}

/// Isotopes card: library, temperature, isotope list with density sliders.
pub(crate) fn fm_isotopes_card(ui: &mut egui::Ui, state: &mut AppState) {
    let isotope_locked = state.is_fetching_fm_endf;

    let lib_label = design::library_name(state.fm_endf_library);
    let header = format!(
        "Isotopes  \u{2014}  {lib_label}  T={:.0}K",
        state.fm_temperature_k
    );
    design::card_with_header(ui, &header, None, |ui| {
        let prev_lib = state.fm_endf_library;
        ui.add_enabled_ui(!isotope_locked, |ui| {
            ui.horizontal(|ui| {
                ui.label("Library:");
                egui::ComboBox::from_id_salt("fm_endf_lib")
                    .selected_text(design::library_name(state.fm_endf_library))
                    .show_ui(ui, |ui| {
                        for (val, label) in [
                            (EndfLibrary::EndfB8_0, "ENDF/B-VIII.0"),
                            (EndfLibrary::EndfB8_1, "ENDF/B-VIII.1"),
                            (EndfLibrary::Jeff3_3, "JEFF-3.3"),
                            (EndfLibrary::Jendl5, "JENDL-5"),
                            (EndfLibrary::Tendl2023, "TENDL-2023"),
                            (EndfLibrary::Cendl3_2, "CENDL-3.2"),
                        ] {
                            ui.selectable_value(&mut state.fm_endf_library, val, label);
                        }
                    });
                ui.label("Temp (K):");
                if ui
                    .add(
                        egui::DragValue::new(&mut state.fm_temperature_k)
                            .range(1.0..=5000.0)
                            .speed(1.0),
                    )
                    .changed()
                {
                    state.fm_spectrum = None;
                    state.fm_per_isotope_spectra.clear();
                }
            });
        });
        if state.fm_endf_library != prev_lib {
            tool_groups::clear(&mut state.fm_groups);
            for e in &mut state.fm_isotope_entries {
                e.resonance_data = None;
                e.endf_status = EndfStatus::Pending;
            }
            state.fm_spectrum = None;
            state.fm_per_isotope_spectra.clear();
        }

        ui.add_space(4.0);

        let mut to_remove = None;
        let mut changed = false;
        for (idx, entry) in state.fm_isotope_entries.iter_mut().enumerate() {
            ui.horizontal(|ui| {
                ui.add_enabled_ui(!isotope_locked, |ui| {
                    if ui.checkbox(&mut entry.enabled, "").changed() {
                        changed = true;
                    }
                });

                let dot_color = design::isotope_dot_color(&entry.symbol);
                let (dot_rect, _) =
                    ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
                ui.painter()
                    .circle_filled(dot_rect.center(), 4.0, dot_color);

                ui.label(&entry.symbol);

                ui.add_enabled_ui(!isotope_locked, |ui| {
                    if ui
                        .add(
                            egui::DragValue::new(&mut entry.initial_density)
                                .speed(0.0001)
                                .range(0.0..=f64::INFINITY)
                                .max_decimals(6),
                        )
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
                        ui.spinner();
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
            state.fm_spectrum = None;
            state.fm_per_isotope_spectra.clear();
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
        if state.is_fetching_fm_endf {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label("Fetching ENDF data…");
            });
        }
        let has_failed = state
            .fm_isotope_entries
            .iter()
            .any(|e| e.enabled && e.endf_status == EndfStatus::Failed);
        if has_failed && !state.is_fetching_fm_endf && ui.button("Retry failed").clicked() {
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
        state.fm_spectrum = None;
        state.fm_per_isotope_spectra.clear();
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
                e.resonance_data.as_ref()?,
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

    let energies: Vec<f64> = if let Some(ref e) = state.energies {
        e.clone()
    } else {
        let n = nereids_analysis::defaults::TOOL_GRID_POINTS;
        let (e_min, e_max) = nereids_analysis::defaults::TOOL_ENERGY_RANGE;
        nereids_analysis::energy_grid(e_min, e_max, n, nereids_analysis::Spacing::Log).unwrap()
    };

    let current_grid = state.energies.as_deref();
    let cached_grid = state.fm_energies.as_deref();
    if current_grid != cached_grid {
        state.fm_spectrum = None;
        state.fm_per_isotope_spectra.clear();
        state.fm_energies = None;
    }

    if state.fm_spectrum.is_none() {
        let instrument = match design::build_resolution_function(
            state.fm_resolution_enabled,
            &state.fm_resolution_mode,
            state.geometry.flight_path_m.unwrap_or_default(),
        ) {
            Ok(instrument) => instrument,
            Err(message) => {
                ui.label(&message);
                state.status_message = message;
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
            .map_err(|e| e.to_string())
        };
        match predict(&isotopes) {
            Ok(combined) => state.fm_spectrum = Some(combined),
            Err(e) => {
                state.status_message = e;
                state.fm_spectrum = Some(Vec::new());
            }
        }
        state.fm_per_isotope_spectra.clear();
        for ((symbol, _, _), material) in enabled.iter().zip(&isotopes) {
            match predict(std::slice::from_ref(material)) {
                Ok(t) => state.fm_per_isotope_spectra.push(((*symbol).into(), t)),
                Err(e) => state.status_message = e,
            }
        }

        state.fm_energies = state.energies.clone();
    }

    let plot_energies = state.fm_energies.as_ref().unwrap_or(&energies);

    if state.fm_spectrum_axis == SpectrumAxis::TofMicroseconds
        && let Some(reason) =
            nereids_analysis::FlightPathReason::MeasuredTime.missing(state.geometry)
    {
        ui.label(format!(
            "{reason} Check Delay (μs) and Flight path in Configure."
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
    Plot::new("fm_spectrum_plot")
        .height(plot_height)
        .x_axis_label(x_label)
        .y_axis_label("Transmission")
        .legend(egui_plot::Legend::default())
        .show(ui, |plot_ui| {
            if let Some(ref combined) = state.fm_spectrum {
                let n_plot = x_values.len().min(combined.len());
                let points: PlotPoints = (0..n_plot)
                    .filter(|&i| x_values[i].is_finite())
                    .map(|i| [x_values[i], combined[i]])
                    .collect();
                plot_ui.line(Line::new("Combined T(E)", points).width(2.0_f32));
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
    state.fm_endf_library = state.endf_library;
    state.fm_temperature_k = state.temperature_k;
    state.fm_resolution_enabled = state.resolution_enabled;
    state.fm_resolution_mode = state.resolution_mode.clone();
    state.fm_spectrum = None;
    state.fm_per_isotope_spectra.clear();
}

/// Push FM sandbox isotopes + settings back to main Configure.
pub(crate) fn push_fm_to_config(state: &mut AppState) {
    state.isotope_entries = state
        .fm_isotope_entries
        .iter()
        .map(|e| e.clone_with_normalized_status())
        .collect();
    state.isotope_groups = tool_groups::copy(&state.fm_groups);
    state.endf_library = state.fm_endf_library;
    state.temperature_k = state.fm_temperature_k;
    state.resolution_enabled = state.fm_resolution_enabled;
    state.resolution_mode = state.fm_resolution_mode.clone();
    state.spatial_result = None;
    state.pixel_fit_result = None;
    state.mark_dirty(GuidedStep::Analyze);
}

pub(crate) fn fm_fetch_endf_data(state: &mut AppState) {
    use nereids_core::types::Isotope;
    use nereids_io::endf as retrieval;

    let mut work: Vec<design::EndfWorkItem> = Vec::new();
    let mut failed_indices: Vec<usize> = Vec::new();
    for (i, entry) in state.fm_isotope_entries.iter().enumerate() {
        if entry.enabled && entry.endf_status == EndfStatus::Pending {
            let isotope = match Isotope::new(entry.z, entry.a) {
                Ok(iso) => iso,
                Err(e) => {
                    state.status_message = format!("Invalid isotope {}: {}", entry.symbol, e);
                    failed_indices.push(i);
                    continue;
                }
            };
            if retrieval::mat_number(&isotope, state.fm_endf_library).is_none() {
                state.status_message = format!(
                    "No MAT number for {} — isotope not in database",
                    entry.symbol
                );
                failed_indices.push(i);
                continue;
            }
            work.push(design::EndfWorkItem {
                z: entry.z,
                a: entry.a,
                target: FetchTarget::ForwardModel,
                isotope,
                symbol: entry.symbol.clone(),
                library: state.fm_endf_library,
            });
        }
    }
    for i in failed_indices {
        state.fm_isotope_entries[i].endf_status = EndfStatus::Failed;
    }

    tool_groups::enqueue(
        &mut state.fm_groups,
        state.fm_endf_library,
        FetchTarget::ForwardModel,
        &mut work,
    );
    if work.is_empty() {
        return;
    }

    for item in &work {
        for entry in state.fm_isotope_entries.iter_mut() {
            if entry.z == item.z && entry.a == item.a {
                entry.endf_status = EndfStatus::Fetching;
            }
        }
    }

    let (tx, rx) = mpsc::channel();
    state.pending_fm_endf = Some(rx);
    state.is_fetching_fm_endf = true;
    state.status_message = "Fetching ENDF data (FM)...".into();
    let cancel = Arc::clone(&state.cancel_token);

    tracing::info!(isotopes = work.len(), "spawning ENDF fetch (forward model)");
    std::thread::spawn(move || design::endf_fetch_worker(work, cancel, tx));
}

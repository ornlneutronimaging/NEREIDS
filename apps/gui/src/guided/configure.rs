use crate::state::{AppState, EndfStatus, FetchTarget, GuidedStep, PeriodicTableTarget};
use crate::widgets::design::{self, ChipAction};
use nereids_io::endf::EndfLibrary;
use std::sync::Arc;
use std::sync::mpsc;

pub(crate) fn flight_path_field(ui: &mut egui::Ui, entered: &mut Option<f64>) {
    let mut path = entered.unwrap_or_default();
    let label = ui.label("Flight path (m)");
    ui.add(
        egui::DragValue::new(&mut path)
            .speed(0.1)
            .range(0.0..=f64::MAX)
            .custom_formatter(|value, decimals| {
                if value > 0. {
                    egui::emath::format_with_decimals_in_range(value, decimals)
                } else {
                    String::new()
                }
            })
            .custom_parser(|s| {
                if s.trim().is_empty() {
                    Some(0.)
                } else {
                    s.parse::<f64>().ok().filter(|v| v.is_finite() && *v > 0.)
                }
            }),
    )
    .labelled_by(label.id);
    *entered = (path > 0.).then_some(path);
}

pub(crate) fn time_zero_field(ui: &mut egui::Ui, label: &str, value: &mut Option<f64>) {
    let id = ui.label(label).id;
    let empty = value.is_none();
    let mut current = value.unwrap_or_default();
    let widget = egui::DragValue::from_get_set(|new| {
        if let Some(v) = new {
            current = v;
            *value = v.is_finite().then_some(v);
        }
        current
    })
    .speed(0.1)
    .custom_formatter(move |v, decimals| {
        if empty {
            String::new()
        } else {
            egui::emath::format_with_decimals_in_range(v, decimals)
        }
    });
    let response = ui.add(widget).labelled_by(id);
    let entered_zero = empty
        && ui.input(|i| {
            i.accesskit_action_requests(response.id, egui::accesskit::Action::SetValue)
                .any(|r| matches!(r.data, Some(egui::accesskit::ActionData::NumericValue(0.))))
        });
    if entered_zero || (response.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter))) {
        *value = Some(current);
    }
}

/// Draw the Configure step content.
pub(crate) fn configure_step(ui: &mut egui::Ui, state: &mut AppState) {
    design::content_header(
        ui,
        "Set up",
        "Check the geometry and choose the materials to fit.",
    );
    let previous_beamline = state.geometry;
    design::card_with_header(ui, "Geometry", None, |ui| {
        ui.horizontal(|ui| {
            flight_path_field(ui, &mut state.geometry.flight_path_m);
            time_zero_field(ui, "Time origin (µs)", &mut state.geometry.time_zero_us);
        });
        if let Some(reason) = state.fit_path_requirement() {
            ui.label(reason);
        }
        if previous_beamline != state.geometry {
            state.calibration = None;
            state.calibration_report = None;
            super::normalize::beamline_changed(state);
        }
    });
    let res = design::resolution_card(
        ui,
        &mut state.resolution_enabled,
        &mut state.resolution_mode,
        state.geometry.flight_path_m.unwrap_or_default(),
        &mut state.file_dialogs,
        crate::file_dialog::ResolutionTarget::Configure,
        state.expert,
    );
    if res.changed {
        state.calibration = None;
        state.calibration_report = None;
        state.transmission_settings.instrument = None;
        state.counts_settings.instrument = None;
        state.clear_analyze_downstream();
    }
    let prev_lib = state.endf_library;
    design::card(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Isotopes").size(14.0).strong());
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.add_enabled_ui(
                    !state.is_fetching_endf
                        && !state.is_fetching_fm_endf
                        && !state.is_fetching_detect_endf,
                    |ui| {
                        ui.label("Nuclear data library");
                        egui::ComboBox::from_id_salt("endf_lib")
                            .selected_text(design::library_name(state.endf_library))
                            .show_ui(ui, |ui| {
                                ui.selectable_value(
                                    &mut state.endf_library,
                                    EndfLibrary::EndfB8_0,
                                    "ENDF/B-VIII.0",
                                );
                                ui.selectable_value(
                                    &mut state.endf_library,
                                    EndfLibrary::EndfB8_1,
                                    "ENDF/B-VIII.1",
                                );
                                ui.selectable_value(
                                    &mut state.endf_library,
                                    EndfLibrary::Jeff3_3,
                                    "JEFF-3.3",
                                );
                                ui.selectable_value(
                                    &mut state.endf_library,
                                    EndfLibrary::Jendl5,
                                    "JENDL-5",
                                );
                                ui.selectable_value(
                                    &mut state.endf_library,
                                    EndfLibrary::Tendl2023,
                                    "TENDL-2023",
                                );
                                ui.selectable_value(
                                    &mut state.endf_library,
                                    EndfLibrary::Cendl3_2,
                                    "CENDL-3.2",
                                );
                            });
                    },
                );
            });
        });
        if state.endf_library != prev_lib {
            for entry in state
                .isotope_entries
                .iter_mut()
                .chain(&mut state.fm_isotope_entries)
                .chain(&mut state.detect_matrix_entries)
            {
                entry.resonance_data = None;
                entry.endf_status = EndfStatus::Pending;
            }
            for entry in &mut state.detect_trace_entries {
                entry.resonance_data = None;
                entry.endf_status = EndfStatus::Pending;
            }
            for groups in [
                &mut state.isotope_groups,
                &mut state.fm_groups,
                &mut state.detect_groups,
            ] {
                super::tool_groups::clear(groups);
            }
            state.fm_spectrum = None;
            state.fm_per_isotope_spectra.clear();
            state.detect_results.clear();
            state.clear_analyze_downstream();
        }
        ui.add_space(8.0);

        let chip_result = isotope_chips_flow(ui, state);
        if chip_result.changed {
            state.clear_analyze_downstream();
        }

        ui.add_space(6.0);

        let any_fetch_active =
            state.is_fetching_endf || state.is_fetching_fm_endf || state.is_fetching_detect_endf;
        ui.add_enabled_ui(!state.is_fetching_endf, |ui| {
            ui.horizontal(|ui| {
                if ui.button("Add Isotope...").clicked() {
                    state.periodic_table_open = true;
                    state.periodic_table_target = PeriodicTableTarget::Configure;
                    state.periodic_table_selected_z = None;
                    state.periodic_table_density = nereids_analysis::defaults::INITIAL_DENSITY;
                }
                if ui.button("Add Element...").clicked() {
                    state.periodic_table_open = true;
                    state.periodic_table_target = PeriodicTableTarget::ConfigureGroup;
                    state.periodic_table_selected_z = None;
                    state.periodic_table_density = nereids_analysis::defaults::INITIAL_DENSITY;
                }
                ui.add_enabled_ui(!any_fetch_active, |ui| {
                    if state.expert && ui.button("Load local ENDF file\u{2026}").clicked() {
                        install_local_endf_dialog(state);
                    }
                });
            });
        });

        let has_pending = state
            .isotope_entries
            .iter()
            .any(|e| e.enabled && e.endf_status == EndfStatus::Pending)
            || state.isotope_groups.iter().any(|g| {
                g.enabled
                    && g.members
                        .iter()
                        .any(|m| m.endf_status == EndfStatus::Pending)
            });
        if has_pending && !state.is_fetching_endf {
            fetch_endf_data(state);
        }
        if state.is_fetching_endf {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label("Fetching ENDF data…");
            });
        }
        let has_failed = state
            .isotope_entries
            .iter()
            .any(|e| e.enabled && e.endf_status == EndfStatus::Failed)
            || state.isotope_groups.iter().any(|g| {
                g.enabled
                    && g.members
                        .iter()
                        .any(|m| m.endf_status == EndfStatus::Failed)
            });
        if has_failed && !state.is_fetching_endf {
            ui.add_space(4.0);
            if ui.button("Retry failed").clicked() {
                for e in &mut state.isotope_entries {
                    if e.endf_status == EndfStatus::Failed {
                        e.endf_status = EndfStatus::Pending;
                    }
                }
                for g in &mut state.isotope_groups {
                    for m in &mut g.members {
                        if m.endf_status == EndfStatus::Failed {
                            m.endf_status = EndfStatus::Pending;
                        }
                    }
                }
            }
            ui.add_space(4.0);
            render_failed_cache_hint(ui, state);
        }
    });

    ui.collapsing("Calibrate from a reference sample", |ui| {
        super::analyze::reference(ui, state);
    });
    ui.add_space(12.);
    super::continue_to(ui, state, GuidedStep::Normalize);
}

struct ChipFlowResult {
    changed: bool,
}

fn isotope_chips_flow(ui: &mut egui::Ui, state: &mut AppState) -> ChipFlowResult {
    let mut to_remove = None;
    let mut group_to_remove = None;
    let mut changed = false;
    let locked = state.is_fetching_endf;

    let avail_w = ui.available_width();
    let chip_width = 170.0;
    let n_cols = ((avail_w / chip_width).floor() as usize).max(1);

    if locked {
        ui.disable();
    }

    let n_individual = state.isotope_entries.len();
    egui::Grid::new("isotope_chip_grid")
        .num_columns(n_cols)
        .spacing([6.0, 6.0])
        .show(ui, |ui| {
            for (idx, entry) in state.isotope_entries.iter_mut().enumerate() {
                if idx > 0 && idx.is_multiple_of(n_cols) {
                    ui.end_row();
                }
                let action = design::isotope_chip(
                    ui,
                    &entry.symbol,
                    entry.initial_density,
                    entry.endf_status,
                    entry.enabled,
                    egui::Id::new(("iso_chip", idx)),
                );
                match action {
                    ChipAction::Remove => {
                        to_remove = Some(idx);
                    }
                    ChipAction::ToggleEnabled => {
                        entry.enabled = !entry.enabled;
                        changed = true;
                    }
                    ChipAction::None => {}
                }
            }

            for (gidx, group) in state.isotope_groups.iter_mut().enumerate() {
                let flat_idx = n_individual + gidx;
                if flat_idx > 0 && flat_idx.is_multiple_of(n_cols) {
                    ui.end_row();
                }
                let action = design::group_chip(
                    ui,
                    &group.name,
                    group.members.len(),
                    group.initial_density,
                    group.overall_status(),
                    group.enabled,
                    egui::Id::new(("grp_chip", gidx)),
                );
                match action {
                    ChipAction::Remove => {
                        group_to_remove = Some(gidx);
                    }
                    ChipAction::ToggleEnabled => {
                        group.enabled = !group.enabled;
                        changed = true;
                    }
                    ChipAction::None => {}
                }
            }
        });

    if let Some(idx) = to_remove {
        state.isotope_entries.remove(idx);
        changed = true;
    }
    if let Some(idx) = group_to_remove {
        state.isotope_groups.remove(idx);
        changed = true;
    }

    ChipFlowResult { changed }
}

fn fetch_endf_data(state: &mut AppState) {
    use nereids_core::types::Isotope;
    use nereids_io::endf as retrieval;

    let mut work: Vec<design::EndfWorkItem> = Vec::new();
    let mut failed_indices: Vec<usize> = Vec::new();
    for (i, entry) in state.isotope_entries.iter().enumerate() {
        if entry.enabled && entry.endf_status == EndfStatus::Pending {
            let isotope = match Isotope::new(entry.z, entry.a) {
                Ok(iso) => iso,
                Err(e) => {
                    state.status_message = format!("Invalid isotope {}: {}", entry.symbol, e);
                    failed_indices.push(i);
                    continue;
                }
            };
            if retrieval::mat_number(&isotope, state.endf_library).is_none() {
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
                target: FetchTarget::Configure,
                isotope,
                symbol: entry.symbol.clone(),
                library: state.endf_library,
            });
        }
    }
    for i in failed_indices {
        state.isotope_entries[i].endf_status = EndfStatus::Failed;
    }

    let mut failed_group_members: Vec<(usize, usize)> = Vec::new();
    for (gi, group) in state.isotope_groups.iter().enumerate() {
        if !group.enabled {
            continue;
        }
        for (mi, member) in group.members.iter().enumerate() {
            if member.endf_status != EndfStatus::Pending {
                continue;
            }
            let isotope = match Isotope::new(member.z, member.a) {
                Ok(iso) => iso,
                Err(e) => {
                    state.status_message = format!("Invalid isotope {}: {}", member.symbol, e);
                    failed_group_members.push((gi, mi));
                    continue;
                }
            };
            if retrieval::mat_number(&isotope, state.endf_library).is_none() {
                state.status_message = format!(
                    "No MAT number for {} \u{2014} isotope not in database",
                    member.symbol
                );
                failed_group_members.push((gi, mi));
                continue;
            }
            work.push(design::EndfWorkItem {
                z: member.z,
                a: member.a,
                target: FetchTarget::Configure,
                isotope,
                symbol: member.symbol.clone(),
                library: state.endf_library,
            });
        }
    }
    for (gi, mi) in failed_group_members {
        state.isotope_groups[gi].members[mi].endf_status = EndfStatus::Failed;
    }

    if work.is_empty() {
        return;
    }

    for item in &work {
        for entry in state.isotope_entries.iter_mut() {
            if entry.z == item.z && entry.a == item.a {
                entry.endf_status = EndfStatus::Fetching;
            }
        }
        for group in state.isotope_groups.iter_mut() {
            for member in &mut group.members {
                if (member.z, member.a) == (item.z, item.a) {
                    member.endf_status = EndfStatus::Fetching;
                }
            }
        }
    }

    let (tx, rx) = mpsc::channel();
    state.pending_endf = Some(rx);
    state.is_fetching_endf = true;
    state.status_message = "Fetching ENDF data...".into();
    let cancel = Arc::clone(&state.cancel_token);

    tracing::info!(isotopes = work.len(), "spawning ENDF fetch (configure)");
    std::thread::spawn(move || design::endf_fetch_worker(work, cancel, tx));
}

/// Return distinct enabled isotopes whose fetch failed, including group members.
fn failed_isotope_keys(state: &AppState) -> Vec<(u32, u32)> {
    let mut failed: Vec<(u32, u32)> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for e in &state.isotope_entries {
        if e.enabled && e.endf_status == EndfStatus::Failed && seen.insert((e.z, e.a)) {
            failed.push((e.z, e.a));
        }
    }
    for g in &state.isotope_groups {
        if !g.enabled {
            continue;
        }
        for m in &g.members {
            if m.endf_status == EndfStatus::Failed && seen.insert((m.z, m.a)) {
                failed.push((m.z, m.a));
            }
        }
    }
    failed
}

/// Check individual and grouped selections for the isotope.
fn isotope_in_selection(state: &AppState, z: u32, a: u32) -> bool {
    state.isotope_entries.iter().any(|e| e.z == z && e.a == a)
        || state
            .isotope_groups
            .iter()
            .any(|g| g.members.iter().any(|m| (m.z, m.a) == (z, a)))
}

/// Discard resonance data for matching isotopes and mark them for fetching.
fn mark_isotope_pending(state: &mut AppState, z: u32, a: u32) {
    for e in &mut state.isotope_entries {
        if e.z == z && e.a == a {
            e.resonance_data = None;
            e.endf_status = EndfStatus::Pending;
        }
    }
    for g in &mut state.isotope_groups {
        for m in &mut g.members {
            if (m.z, m.a) == (z, a) {
                m.resonance_data = None;
                m.endf_status = EndfStatus::Pending;
            }
        }
    }
}

/// Show the cache destination for each failed isotope.
fn render_failed_cache_hint(ui: &mut egui::Ui, state: &AppState) {
    use nereids_core::types::Isotope;
    use nereids_io::endf::default_cache_file_path;

    const MAX_LINES: usize = 3;
    let library = state.endf_library;
    let failed = failed_isotope_keys(state);
    if failed.is_empty() {
        return;
    }

    ui.label(
        egui::RichText::new(
            "Offline fallback: copy the ENDF file to the path below, then click Retry — or use \u{201C}Load local ENDF file\u{2026}\u{201D} above:",
        )
        .small()
        .weak(),
    );
    for &(z, a) in failed.iter().take(MAX_LINES) {
        let Ok(iso) = Isotope::new(z, a) else {
            continue;
        };
        let path = default_cache_file_path(&iso, library);
        ui.label(
            egui::RichText::new(format!("    {}", path.display()))
                .small()
                .weak()
                .monospace(),
        );
    }
    if failed.len() > MAX_LINES {
        ui.label(
            egui::RichText::new(format!(
                "    \u{2026} and {} more",
                failed.len() - MAX_LINES
            ))
            .small()
            .weak(),
        );
    }
}

/// Open a local ENDF picker for the currently selected library.
fn install_local_endf_dialog(state: &mut AppState) {
    state.file_dialogs.pick_file(
        crate::file_dialog::DialogIntent::InstallLocalEndf {
            library: state.endf_library,
        },
        crate::file_dialog::DialogOptions {
            filters: vec![("ENDF", &["endf", "dat", "txt", "zip"])],
            ..Default::default()
        },
    );
}

/// Install a local evaluation for a selected isotope.
pub(crate) fn install_local_endf(
    state: &mut AppState,
    path: &std::path::Path,
    library: EndfLibrary,
) {
    use nereids_io::endf::EndfRetriever;

    let (data, endf_text) = match EndfRetriever::read_local(path) {
        Ok(v) => v,
        Err(e) => {
            state.status_message = format!("Could not read local ENDF: {e}");
            return;
        }
    };
    let isotope = data.isotope;
    let (z, a) = (isotope.z(), isotope.a());
    let label = format!("{}-{a}", isotope.element_symbol().unwrap_or("?"));

    if !isotope_in_selection(state, z, a) {
        state.status_message = format!(
            "ENDF file is for {label}, but no matching isotope in your selection. Add it first.",
        );
        return;
    }

    let retriever = EndfRetriever::new();
    if let Err(e) = retriever.install_endf_text(&isotope, library, &endf_text) {
        state.status_message = format!("Could not install local ENDF for {label}: {e}");
        return;
    }

    mark_isotope_pending(state, z, a);
    state.status_message = format!("Loaded local ENDF for {label}");
}

#[cfg(test)]
mod tests;

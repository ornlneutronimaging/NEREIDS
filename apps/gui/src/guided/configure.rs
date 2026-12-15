use crate::quantity as q;
use crate::state::{AppState, EndfStatus, FetchTarget, GuidedStep, PeriodicTableTarget};
use crate::widgets::design::{self, ChipAction};
use nereids_io::endf::EndfLibrary;

pub(super) fn geometry_field(
    ui: &mut egui::Ui,
    label: &str,
    unit: &str,
    value: &mut Option<f64>,
    recorded: &mut Option<f64>,
    calibrated: bool,
    source: &str,
) {
    let hint = if value.is_none() {
        ""
    } else if calibrated {
        "calibrated"
    } else if value == recorded {
        source
    } else {
        "entered"
    };
    let length = unit == q::PATH.unit;
    let previous = *value;
    design::field(ui, label, unit, hint, |ui| {
        design::optional_number(
            ui,
            value,
            0.1,
            q::for_unit(unit),
            if length {
                q::PATH.range()
            } else {
                q::ORIGIN.range()
            },
        )
    });
    if *value != previous {
        *recorded = None;
    }
}

/// Draw the Configure step content.
pub(crate) fn configure_step(ui: &mut egui::Ui, state: &mut AppState) {
    super::continue_to(ui, state, GuidedStep::Normalize);
    let previous_beamline = state.geometry;
    design::card_with_header(ui, "Geometry", None, |ui| {
        geometry_field(
            ui,
            q::PATH.name,
            q::PATH.unit,
            &mut state.geometry.flight_path_m,
            &mut state.file_geometry.flight_path_m,
            state.calibration.is_some(),
            "from file",
        );
        geometry_field(
            ui,
            q::ORIGIN.name,
            q::ORIGIN.unit,
            &mut state.geometry.time_zero_us,
            &mut state.file_geometry.time_zero_us,
            state.calibration.is_some(),
            if state.offset_subtracted == Some(true) {
                "file offset subtracted"
            } else {
                "saved value"
            },
        );
        if previous_beamline.time_zero_us != state.geometry.time_zero_us {
            state.offset_subtracted = Some(false);
        }
        if previous_beamline != state.geometry {
            state.before_calibration = None;
            state.calibration = None;
            state.calibration_report = None;
            super::normalize::beamline_changed(state);
        }
    });
    let prev_lib = state.endf_library;
    design::card(ui, |ui| {
        ui.strong("Isotopes");
        crate::theme::enabled_ui(
            ui,
            !state.is_fetching_endf && !state.is_fetching_fm_endf && !state.is_fetching_detect_endf,
            |ui| {
                design::field(ui, "Nuclear data library", "", "", |ui| {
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
                        })
                        .response
                });
            },
        );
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
            state.fm_stale = true;
            state.detect_stale = true;
            state.settings_changed();
        }
        ui.add_space(8.0);

        let compact = !state.expert
            && (!state.isotope_entries.is_empty() || !state.isotope_groups.is_empty());
        let chip_result = if compact {
            let names = state
                .isotope_entries
                .iter()
                .map(|e| (&e.symbol, e.initial_density, e.enabled, e.endf_status))
                .chain(
                    state
                        .isotope_groups
                        .iter()
                        .map(|g| (&g.name, g.initial_density, g.enabled, g.overall_status())),
                )
                .map(|(label, density, enabled, status)| {
                    let state = design::fetch_label(status, enabled);
                    format!("{label}  {}  {state}", q::DENSITY.value(density))
                })
                .collect::<Vec<_>>()
                .join(", ");
            let menu = ui.menu_button(format!("Edit isotopes   {names} ▾"), |ui| {
                isotope_chips_flow(ui, state)
            });
            ui.ctx().accesskit_node_builder(menu.response.id, |node| {
                node.set_label("Edit isotopes");
                node.set_value(names);
            });
            menu.inner.unwrap_or(ChipFlowResult { changed: false })
        } else {
            isotope_chips_flow(ui, state)
        };
        if chip_result.changed {
            state.settings_changed();
        }

        ui.add_space(6.0);

        let any_fetch_active =
            state.is_fetching_endf || state.is_fetching_fm_endf || state.is_fetching_detect_endf;
        crate::theme::enabled_ui(ui, !state.is_fetching_endf, |ui| {
            let add = |ui: &mut egui::Ui| {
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
                crate::theme::enabled_ui(ui, !any_fetch_active, |ui| {
                    if state.expert && ui.button("Load local ENDF file\u{2026}").clicked() {
                        install_local_endf_dialog(state);
                    }
                });
            };
            if compact {
                ui.menu_button("Add isotope or element ▾", add);
            } else {
                ui.horizontal(add);
            }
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
        if has_pending
            && state.paused == Some(crate::notice::Operation::Fetch)
            && ui.button("Retry nuclear data").clicked()
        {
            state.paused = None;
        }
        if has_pending && !state.is_fetching_endf {
            fetch_endf_data(state);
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
                state.paused = None;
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

    let res = design::resolution_card(
        ui,
        (!state.response_missing()).then_some(state.resolution_enabled),
        &mut state.resolution_mode,
        state.geometry.flight_path_m.unwrap_or_default(),
        &mut state.file_dialogs,
        crate::file_dialog::ResolutionTarget::Configure,
        state.expert,
    );
    if res.changed {
        state.before_calibration = None;
        state.calibration = None;
        state.calibration_report = None;
        state.resolution_enabled = res.enabled;
        let instrument = if res.enabled {
            state.resolution_mode.instrument()
        } else {
            Some(nereids_analysis::TransmissionInstrument::NoBroadening)
        };
        state.transmission_settings.instrument = instrument.clone();
        state.counts_settings.instrument = instrument;
        state.settings_changed();
    }
    ui.collapsing("Calibrate from a reference sample", |ui| {
        super::analyze::reference(ui, state);
    });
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
        crate::theme::disable(ui);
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
    for (i, entry) in state.isotope_entries.iter().enumerate() {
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
                Err(_) => {
                    missing.push(member.symbol.clone());
                    failed_group_members.push((gi, mi));
                    continue;
                }
            };
            if retrieval::mat_number(&isotope, state.endf_library).is_none() {
                missing.push(member.symbol.clone());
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

    crate::jobs::fetch(state, work, missing);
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
        let location = dirs::home_dir()
            .and_then(|home| {
                path.strip_prefix(home)
                    .ok()
                    .map(|rest| std::path::Path::new("~").join(rest))
            })
            .unwrap_or(path);
        ui.label(
            egui::RichText::new(format!("    {}", location.display()))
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
pub(crate) fn install_local_endf_dialog(state: &mut AppState) {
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

    let mut warnings = Vec::new();
    let (data, endf_text) =
        match EndfRetriever::read_local_with_warnings(path, |w| warnings.push(w)) {
            Ok(v) => v,
            Err(e) => {
                state.notices.io(
                    crate::notice::Operation::Fetch,
                    crate::notice::operation::FileError::LocalEvaluation(e.to_string()),
                );
                return;
            }
        };
    let isotope = data.isotope;
    let (z, a) = (isotope.z(), isotope.a());
    let label = format!("{}-{a}", isotope.element_symbol().unwrap_or("?"));

    if !isotope_in_selection(state, z, a) {
        state.notices.analysis(
            crate::notice::Operation::Fetch,
            crate::notice::operation::unselected_isotope(&label),
        );
        return;
    }

    if state.progress.publish().is_err() {
        return;
    }
    let retriever = EndfRetriever::new();
    if let Err(e) = retriever.install_endf_text(&isotope, library, &endf_text) {
        state.notices.io(
            crate::notice::Operation::Fetch,
            crate::notice::operation::FileError::InstallEvaluation(format!("{label}: {e}")),
        );
        return;
    }

    mark_isotope_pending(state, z, a);
    let header = &data.evaluation;
    let number = |v: Option<u32>| v.map_or_else(|| "unspecified".to_string(), |n| n.to_string());
    state.notices.info(format!(
        "Stored {label} in the {} cache. Imported file header gives NLIB {}, NVER {}, LREL {}.",
        library.name(),
        number(header.nlib),
        number(header.nver),
        number(header.lrel)
    ));
    state.notices.endf_warnings(&warnings);
}

#[cfg(test)]
mod tests;

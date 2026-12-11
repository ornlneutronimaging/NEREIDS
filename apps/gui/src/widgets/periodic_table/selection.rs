use super::*;
use crate::widgets::design;

/// Clean up modal state on close.
pub(super) fn close_modal(state: &mut AppState) {
    state.periodic_table_open = false;
    state.periodic_table_selected_z = None;
    state.periodic_table_selected_isotopes.clear();
    state.periodic_table_library = None;
}

/// Add the selected isotopes to the active panel and close the picker.
pub(super) fn add_selected_isotopes(state: &mut AppState) {
    let density = state.periodic_table_density;
    let lib = state
        .periodic_table_library
        .unwrap_or_else(|| target_library(state));
    let selected: Vec<(u32, u32)> = state
        .periodic_table_selected_isotopes
        .iter()
        .copied()
        .filter(|&(z, a)| retrieval::has_endf_evaluation_for(z, a, lib))
        .collect();
    let skipped_unavailable = state.periodic_table_selected_isotopes.len() - selected.len();

    if let Some(lib) = state.periodic_table_library {
        let target_lib = match state.periodic_table_target {
            PeriodicTableTarget::Configure | PeriodicTableTarget::ConfigureGroup => {
                &mut state.endf_library
            }
            PeriodicTableTarget::ForwardModel => &mut state.fm_endf_library,
            PeriodicTableTarget::DetectMatrix | PeriodicTableTarget::DetectTrace => {
                &mut state.detect_endf_library
            }
        };
        if *target_lib != lib {
            *target_lib = lib;
            match state.periodic_table_target {
                PeriodicTableTarget::Configure | PeriodicTableTarget::ConfigureGroup => {
                    for e in &mut state.isotope_entries {
                        e.resonance_data = None;
                        e.endf_status = EndfStatus::Pending;
                    }
                    for g in &mut state.isotope_groups {
                        for m in &mut g.members {
                            m.resonance_data = None;
                            m.endf_status = EndfStatus::Pending;
                        }
                    }
                }
                PeriodicTableTarget::ForwardModel => {
                    for e in &mut state.fm_isotope_entries {
                        e.resonance_data = None;
                        e.endf_status = EndfStatus::Pending;
                    }
                    state.fm_spectrum = None;
                    state.fm_per_isotope_spectra.clear();
                }
                PeriodicTableTarget::DetectMatrix | PeriodicTableTarget::DetectTrace => {
                    for e in &mut state.detect_matrix_entries {
                        e.resonance_data = None;
                        e.endf_status = EndfStatus::Pending;
                    }
                    for e in &mut state.detect_trace_entries {
                        e.resonance_data = None;
                        e.endf_status = EndfStatus::Pending;
                    }
                    state.detect_results.clear();
                }
            }
        }
    }

    let mut added = 0usize;
    let mut skipped_dup = 0usize;
    let mut skipped_group = 0usize;
    for (z, a) in &selected {
        let sym = endf_mat::element_symbol(*z).unwrap_or("??");
        let symbol = format!("{}-{}", sym, a);
        match state.periodic_table_target {
            PeriodicTableTarget::Configure => {
                if state.isotope_entries.iter().any(|e| e.z == *z && e.a == *a) {
                    skipped_dup += 1;
                    continue;
                }
                if state.isotope_groups.iter().any(|g| g.z == *z) {
                    skipped_group += 1;
                    continue;
                }
                state.isotope_entries.push(IsotopeEntry {
                    z: *z,
                    a: *a,
                    symbol,
                    initial_density: density,
                    resonance_data: None,
                    enabled: true,
                    endf_status: EndfStatus::Pending,
                });
                state.spatial_result = None;
                state.pixel_fit_result = None;
            }
            PeriodicTableTarget::ConfigureGroup => continue,
            PeriodicTableTarget::ForwardModel => {
                if state
                    .fm_isotope_entries
                    .iter()
                    .any(|e| e.z == *z && e.a == *a)
                {
                    skipped_dup += 1;
                    continue;
                }
                state.fm_isotope_entries.push(IsotopeEntry {
                    z: *z,
                    a: *a,
                    symbol,
                    initial_density: density,
                    resonance_data: None,
                    enabled: true,
                    endf_status: EndfStatus::Pending,
                });
                state.fm_spectrum = None;
                state.fm_per_isotope_spectra.clear();
            }
            PeriodicTableTarget::DetectMatrix => {
                if state
                    .detect_matrix_entries
                    .iter()
                    .any(|e| e.z == *z && e.a == *a)
                {
                    skipped_dup += 1;
                    continue;
                }
                state.detect_matrix_entries.push(IsotopeEntry {
                    z: *z,
                    a: *a,
                    symbol,
                    initial_density: density,
                    resonance_data: None,
                    enabled: true,
                    endf_status: EndfStatus::Pending,
                });
                state.detect_results.clear();
            }
            PeriodicTableTarget::DetectTrace => {
                if state
                    .detect_trace_entries
                    .iter()
                    .any(|e| e.z == *z && e.a == *a)
                {
                    skipped_dup += 1;
                    continue;
                }
                state.detect_trace_entries.push(DetectTraceEntry {
                    z: *z,
                    a: *a,
                    symbol,
                    concentration_ppm: density,
                    resonance_data: None,
                    endf_status: EndfStatus::Pending,
                });
                state.detect_results.clear();
            }
        }
        added += 1;
    }

    let is_fetching = match state.periodic_table_target {
        PeriodicTableTarget::Configure | PeriodicTableTarget::ConfigureGroup => {
            state.is_fetching_endf
        }
        PeriodicTableTarget::ForwardModel => state.is_fetching_fm_endf,
        PeriodicTableTarget::DetectMatrix | PeriodicTableTarget::DetectTrace => {
            state.is_fetching_detect_endf
        }
    };
    let mut msg = String::new();
    if added > 0 && is_fetching {
        msg = format!("Added {added} isotope(s) \u{2014} will fetch after current batch completes");
    } else if added > 0 {
        msg = format!("Added {added} isotope(s)");
    }
    let mut skip_parts: Vec<String> = Vec::new();
    if skipped_dup > 0 {
        skip_parts.push(format!("{skipped_dup} duplicate(s) skipped"));
    }
    if skipped_group > 0 {
        skip_parts.push(format!("{skipped_group} skipped (element group exists)"));
    }
    if skipped_unavailable > 0 {
        let lib_label = design::library_name(lib);
        skip_parts.push(format!(
            "{skipped_unavailable} skipped (not in {lib_label})"
        ));
    }
    if !skip_parts.is_empty() {
        let skip_msg = skip_parts.join(", ");
        if msg.is_empty() {
            msg = skip_msg;
        } else {
            msg = format!("{msg} ({skip_msg})");
        }
    }
    if !msg.is_empty() {
        state.status_message = msg;
    }

    close_modal(state);
}

/// Get the current ENDF library for the target context (default for library selector).
pub(super) fn target_library(state: &AppState) -> EndfLibrary {
    match state.periodic_table_target {
        PeriodicTableTarget::Configure | PeriodicTableTarget::ConfigureGroup => state.endf_library,
        PeriodicTableTarget::ForwardModel => state.fm_endf_library,
        PeriodicTableTarget::DetectMatrix | PeriodicTableTarget::DetectTrace => {
            state.detect_endf_library
        }
    }
}

/// Group natural isotopes under one density parameter.
pub(super) fn add_element_group(state: &mut AppState, z: u32) {
    let lib = state
        .periodic_table_library
        .unwrap_or_else(|| target_library(state));
    let Ok(group) = nereids_core::types::IsotopeGroup::natural(z) else {
        return;
    };
    let natural = group.members();
    let known_a: std::collections::HashSet<u32> =
        retrieval::known_isotopes_for(z, lib).into_iter().collect();
    if !natural.iter().all(|(iso, _)| known_a.contains(&iso.a())) {
        let lib_label = design::library_name(lib);
        state.status_message = format!(
            "Cannot build natural group — {lib_label} is missing one or more natural isotopes"
        );
        return;
    }
    if state.isotope_groups.iter().any(|g| g.z == z) {
        state.status_message = "Element group already added".into();
        close_modal(state);
        return;
    }
    let overlapping: Vec<String> = natural
        .iter()
        .filter(|(iso, _)| {
            state
                .isotope_entries
                .iter()
                .any(|e| e.z == z && e.a == iso.a())
        })
        .map(|(iso, _)| {
            let sym = endf_mat::element_symbol(z).unwrap_or("??");
            format!("{sym}-{}", iso.a())
        })
        .collect();
    if !overlapping.is_empty() {
        state
            .isotope_entries
            .retain(|e| !(e.z == z && natural.iter().any(|(iso, _)| iso.a() == e.a)));
        state.status_message = format!(
            "Removed individual {} (now in group)",
            overlapping.join(", ")
        );
    }

    if let Some(lib) = state.periodic_table_library
        && state.endf_library != lib
    {
        state.endf_library = lib;
        for e in &mut state.isotope_entries {
            e.resonance_data = None;
            e.endf_status = EndfStatus::Pending;
        }
        for g in &mut state.isotope_groups {
            for m in &mut g.members {
                m.resonance_data = None;
                m.endf_status = EndfStatus::Pending;
            }
        }
    }

    let sym = endf_mat::element_symbol(z).unwrap_or("??");
    let members: Vec<GroupMemberState> = natural
        .iter()
        .map(|(iso, ratio)| GroupMemberState {
            z: iso.z(),
            a: iso.a(),
            symbol: format!("{sym}-{}", iso.a()),
            ratio: *ratio,
            resonance_data: None,
            endf_status: EndfStatus::Pending,
        })
        .collect();
    let n = members.len();

    state.isotope_groups.push(IsotopeGroupEntry {
        z,
        name: format!("{sym} (nat)"),
        members,
        initial_density: state.periodic_table_density,
        enabled: true,
    });
    state.spatial_result = None;
    state.pixel_fit_result = None;
    state.status_message = format!("Added {sym} group ({n} isotopes)");
    close_modal(state);
}

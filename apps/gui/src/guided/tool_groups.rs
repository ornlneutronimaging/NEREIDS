use crate::state::{AppState, EndfFetchResult, EndfStatus, FetchTarget, IsotopeGroupEntry};
use crate::widgets::design::EndfWorkItem;
use nereids_core::types::Isotope;
use nereids_io::endf::{self, EndfLibrary};

pub(super) fn copy(groups: &[IsotopeGroupEntry]) -> Vec<IsotopeGroupEntry> {
    let mut result = groups.to_vec();
    for member in result.iter_mut().flat_map(|g| &mut g.members) {
        member.endf_status = if member.resonance_data.is_some() {
            EndfStatus::Loaded
        } else {
            EndfStatus::Pending
        };
    }
    result
}

pub(super) fn controls(ui: &mut egui::Ui, groups: &mut [IsotopeGroupEntry]) -> bool {
    let mut changed = false;
    for group in groups {
        ui.horizontal(|ui| {
            changed |= ui.checkbox(&mut group.enabled, &group.name).changed();
            changed |= ui
                .add(
                    egui::DragValue::new(&mut group.initial_density)
                        .range(0.0..=f64::INFINITY)
                        .speed(0.0001),
                )
                .changed();
            if group.overall_status() == EndfStatus::Failed && ui.button("Retry").clicked() {
                for m in &mut group.members {
                    if m.endf_status == EndfStatus::Failed {
                        m.endf_status = EndfStatus::Pending;
                    }
                }
            }
        });
    }
    changed
}

pub(super) fn clear(groups: &mut [IsotopeGroupEntry]) {
    for member in groups.iter_mut().flat_map(|g| &mut g.members) {
        member.resonance_data = None;
        member.endf_status = EndfStatus::Pending;
    }
}

pub(super) fn pending(groups: &[IsotopeGroupEntry]) -> bool {
    groups
        .iter()
        .filter(|g| g.enabled)
        .flat_map(|g| &g.members)
        .any(|m| m.endf_status == EndfStatus::Pending)
}

pub(super) fn enqueue(
    groups: &mut [IsotopeGroupEntry],
    library: EndfLibrary,
    target: FetchTarget,
    work: &mut Vec<EndfWorkItem>,
) {
    for member in groups
        .iter_mut()
        .filter(|g| g.enabled)
        .flat_map(|g| &mut g.members)
        .filter(|m| m.endf_status == EndfStatus::Pending)
    {
        let Ok(isotope) = Isotope::new(member.z, member.a) else {
            member.endf_status = EndfStatus::Failed;
            continue;
        };
        if endf::mat_number(&isotope, library).is_none() {
            member.endf_status = EndfStatus::Failed;
            continue;
        }
        member.endf_status = EndfStatus::Fetching;
        if !work
            .iter()
            .any(|e| (e.target, e.z, e.a) == (target, member.z, member.a))
        {
            work.push(EndfWorkItem {
                z: member.z,
                a: member.a,
                isotope,
                library,
                target,
                symbol: member.symbol.clone(),
            });
        }
    }
}

pub(crate) fn receive(groups: &mut [IsotopeGroupEntry], fetch: &EndfFetchResult) {
    for member in groups
        .iter_mut()
        .flat_map(|g| &mut g.members)
        .filter(|m| (m.z, m.a) == (fetch.z, fetch.a))
    {
        member.resonance_data = fetch.result.as_ref().ok().cloned();
        member.endf_status = if fetch.result.is_ok() {
            EndfStatus::Loaded
        } else {
            EndfStatus::Failed
        };
    }
}

pub(super) fn materials(
    groups: &[IsotopeGroupEntry],
) -> impl Iterator<Item = (&str, &nereids_endf::resonance::ResonanceData, f64)> {
    groups
        .iter()
        .filter(|g| g.enabled && g.overall_status() == EndfStatus::Loaded)
        .flat_map(|g| {
            g.members.iter().filter_map(move |m| {
                Some((
                    m.symbol.as_str(),
                    m.resonance_data.as_ref()?,
                    nereids_analysis::member_density(g.initial_density, m.ratio),
                ))
            })
        })
}

pub(crate) fn copy_config_to_detect_matrix(state: &mut AppState) {
    let library_changed = state.endf_library != state.detect_endf_library;

    state.detect_matrix_entries = state
        .isotope_entries
        .iter()
        .map(|e| e.clone_with_normalized_status())
        .collect();
    state.detect_groups = copy(&state.isotope_groups);
    state.detect_endf_library = state.endf_library;
    state.detect_results.clear();

    if library_changed {
        for t in &mut state.detect_trace_entries {
            t.resonance_data = None;
            t.endf_status = EndfStatus::Pending;
        }
    }
}

pub(super) fn detect_ready(state: &AppState) -> bool {
    (state.detect_matrix_entries.iter().any(|e| e.enabled)
        || state.detect_groups.iter().any(|g| g.enabled))
        && state
            .detect_groups
            .iter()
            .filter(|g| g.enabled)
            .all(|g| g.overall_status() == EndfStatus::Loaded)
        && state
            .detect_matrix_entries
            .iter()
            .all(|m| !m.enabled || m.endf_status == EndfStatus::Loaded)
        && state
            .detect_trace_entries
            .iter()
            .any(|t| t.endf_status == EndfStatus::Loaded)
}

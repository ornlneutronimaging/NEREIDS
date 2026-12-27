use crate::quantity as q;
use crate::state::{AppState, EndfFetchResult, EndfStatus, FetchTarget, IsotopeGroupEntry};
use crate::widgets::design::{self, EndfWorkItem};
use nereids_core::types::Isotope;
use nereids_io::endf;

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
            changed |= design::field(ui, q::DENSITY.name, q::DENSITY.unit, "", |ui| {
                ui.add(design::density_input(&mut group.initial_density))
            })
            .changed();
            design::fetch_badge(ui, group.overall_status());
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

pub(super) fn fetch(state: &mut AppState, target: FetchTarget) {
    if crate::jobs::blocked(state, crate::notice::Operation::Fetch).is_some()
        || state.paused.contains(&crate::notice::Operation::Fetch)
    {
        return;
    }
    let library = state.endf_library;
    let mut missing = Vec::new();
    let mut work = Vec::<EndfWorkItem>::new();
    let mut enqueue = |target, z, a, symbol: &str, status: &mut EndfStatus, deduplicate: bool| {
        if *status != EndfStatus::Pending {
            return;
        }
        let Some(isotope) = Isotope::new(z, a)
            .ok()
            .filter(|iso| endf::mat_number(iso, library).is_some())
        else {
            *status = EndfStatus::Failed;
            missing.push(symbol.to_owned());
            return;
        };
        if !deduplicate || !work.iter().any(|e| (e.target, e.z, e.a) == (target, z, a)) {
            work.push(EndfWorkItem {
                z,
                a,
                isotope,
                library,
                target,
                symbol: symbol.to_owned(),
            });
        }
    };
    let (entries, groups) = match target {
        FetchTarget::Configure => (&mut state.isotope_entries, &mut state.isotope_groups),
        FetchTarget::ForwardModel => (&mut state.fm_isotope_entries, &mut state.fm_groups),
        FetchTarget::DetectMatrix | FetchTarget::DetectTrace => {
            (&mut state.detect_matrix_entries, &mut state.detect_groups)
        }
    };
    for e in entries
        .iter_mut()
        .filter(|e| target == FetchTarget::DetectMatrix || e.enabled)
    {
        enqueue(target, e.z, e.a, &e.symbol, &mut e.endf_status, false);
    }
    if target == FetchTarget::DetectMatrix {
        for e in &mut state.detect_trace_entries {
            enqueue(
                FetchTarget::DetectTrace,
                e.z,
                e.a,
                &e.symbol,
                &mut e.endf_status,
                false,
            );
        }
    }
    for m in groups
        .iter_mut()
        .filter(|g| g.enabled)
        .flat_map(|g| &mut g.members)
    {
        enqueue(
            target,
            m.z,
            m.a,
            &m.symbol,
            &mut m.endf_status,
            target != FetchTarget::Configure,
        );
    }
    crate::jobs::fetch(state, work, missing);
}

pub(crate) fn receive(groups: &mut [IsotopeGroupEntry], fetch: &EndfFetchResult) {
    for member in groups
        .iter_mut()
        .flat_map(|g| &mut g.members)
        .filter(|m| (m.z, m.a) == (fetch.z, fetch.a))
    {
        member.resonance_data = fetch.result.as_ref().ok().cloned().map(std::sync::Arc::new);
        member.endf_status = if fetch.result.is_ok() {
            EndfStatus::Loaded
        } else {
            EndfStatus::Failed
        };
    }
}

pub(crate) fn materials(
    groups: &[IsotopeGroupEntry],
) -> impl Iterator<Item = (&str, &nereids_endf::resonance::ResonanceData, f64)> {
    groups
        .iter()
        .filter(|g| g.enabled && g.overall_status() == EndfStatus::Loaded)
        .flat_map(|g| {
            let density = g.initial_density * g.subset.as_ref().map_or(1., |s| s.density_scale());
            g.members.iter().filter_map(move |m| {
                Some((
                    m.symbol.as_str(),
                    m.resonance_data.as_deref()?,
                    nereids_analysis::member_density(density, m.ratio),
                ))
            })
        })
}

pub(crate) fn copy_config_to_detect_matrix(state: &mut AppState) {
    state.detect_matrix_entries = state
        .isotope_entries
        .iter()
        .map(|e| e.clone_with_normalized_status())
        .collect();
    state.detect_groups = copy(&state.isotope_groups);
    state.detect_stale = true;
}

pub(crate) fn detect_ready(state: &AppState) -> bool {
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

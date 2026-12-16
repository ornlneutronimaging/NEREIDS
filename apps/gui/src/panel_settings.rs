use crate::state::{AppState, FitInput, ResolutionMode};
use FitParameter::Free;
use nereids_io::project::settings::{FitGroup, FitParameter, FitSettings, SpectrumSettings};

fn panel(state: &AppState) -> usize {
    usize::from(state.fit_input == FitInput::RawCounts)
}

pub(crate) fn temperature_bounds(
    state: &AppState,
) -> nereids_io::project::settings::TemperatureBounds {
    let mut bounds = state.temperature_bounds;
    if !state.fit_temperature || state.temperature_k.is_some() {
        bounds[panel(state)] = None;
    }
    bounds
}

pub(crate) fn groups(state: &AppState, old: &SpectrumSettings) -> Vec<FitGroup> {
    let density = |name: &str, start| {
        let prior = old
            .groups
            .iter()
            .find(|g| g.name == name)
            .map(|g| g.density)
            .unwrap_or_else(|| nereids_analysis::defaults::density(start));
        nereids_analysis::defaults::edit_parameter(
            prior,
            start,
            matches!(prior, Free { .. }),
            nereids_analysis::defaults::density(start),
        )
    };
    let mut groups: Vec<_> = state
        .isotope_entries
        .iter()
        .filter(|e| e.enabled)
        .map(|e| FitGroup {
            subset: None,
            name: e.symbol.clone(),
            members: vec![(e.z, e.a, 1.)],
            density: density(&e.symbol, e.initial_density),
        })
        .chain(
            state
                .isotope_groups
                .iter()
                .filter(|g| g.enabled)
                .map(|g| FitGroup {
                    subset: g.subset.clone(),
                    name: g.name.clone(),
                    members: g.members.iter().map(|m| (m.z, m.a, m.ratio)).collect(),
                    density: density(&g.name, g.initial_density),
                }),
        )
        .collect();
    groups.sort_by_key(|g| {
        old.groups
            .iter()
            .position(|old| old.name == g.name)
            .unwrap_or(usize::MAX)
    });
    groups
}

fn spectrum(state: &AppState, old: &SpectrumSettings, anorm: bool) -> SpectrumSettings {
    let mut settings = old.clone();
    settings.groups = groups(state, old);
    settings.temperature = state.temperature_k.map(|t| {
        let free = match state.temperature_bounds[panel(state)] {
            Some((lower, upper)) => Free {
                bound_source: nereids_analysis::BoundSource::Unknown,
                start: t,
                lower,
                upper,
            },
            None => nereids_analysis::defaults::temperature(t, true),
        };
        nereids_analysis::defaults::edit_parameter(
            old.temperature.unwrap_or(free),
            t,
            state.fit_temperature,
            free,
        )
    });
    settings.energy_range_ev = state.fit_energy_range;
    settings.reference_ev = state.normalization_reference_ev;
    settings.normalization = nereids_analysis::defaults::edited_normalization(
        old.normalization,
        anorm,
        state.baseline_enabled,
    );
    settings
}

fn pulse_settings(state: &AppState, panel: &mut FitSettings) {
    panel.automatic_moderator_grid = state.resolution_mode.automatic_grid();
    panel.extend_response_nearest = extend_response(state);
}

fn extend_response(state: &AppState) -> bool {
    match &state.resolution_mode {
        ResolutionMode::Tabulated { data: Some(t), .. } => t.coverage.allows_nearest(),
        ResolutionMode::Moderator { nearest, .. } => *nearest,
        _ => false,
    }
}

pub(crate) fn transmission(state: &AppState) -> FitSettings {
    let mut panel = if state.panels_initialized && state.fit_input == FitInput::RawCounts {
        state.transmission_settings.clone()
    } else {
        active_transmission(state)
    };
    pulse_settings(state, &mut panel);
    sync_geometry(&mut panel, state.fit_energy_scale, state.geometry);
    panel
}

pub(crate) fn sync_geometry(
    panel: &mut FitSettings,
    fit: bool,
    geometry: nereids_analysis::Geometry,
) {
    nereids_analysis::defaults::sync_geometry(
        panel,
        fit,
        geometry.time_zero_us.unwrap_or(f64::NAN),
        geometry.flight_path_m.unwrap_or_default(),
    );
}

fn active_transmission(state: &AppState) -> FitSettings {
    let mut panel = state.transmission_settings.clone();
    let amplitude = matches!(panel.spectrum.normalization[0], Free { .. });
    panel.spectrum = spectrum(state, &panel.spectrum, amplitude);
    panel
}

pub(crate) fn counts(state: &AppState) -> FitSettings {
    let mut panel = state.counts_settings.clone();
    panel.spectrum = spectrum(state, &panel.spectrum, state.counts_fit_anorm);
    pulse_settings(state, &mut panel);
    panel.max_iterations = state.counts_max_iterations;
    panel
}

pub(crate) fn initialize(state: &mut AppState) {
    if !state.panels_initialized {
        state.transmission_settings = transmission(state);
        state.counts_settings = counts(state);
        state.panels_initialized = true;
    }
}

pub(crate) fn capture(state: &mut AppState) {
    let bounds = temperature_bounds(state);
    match state.fit_input {
        FitInput::RawCounts => state.counts_settings = counts(state),
        FitInput::NormalizedTransmission => state.transmission_settings = transmission(state),
    }
    state.temperature_bounds = bounds;
}

pub(crate) fn apply(state: &mut AppState) {
    let s = match state.fit_input {
        FitInput::RawCounts => &state.counts_settings.spectrum,
        FitInput::NormalizedTransmission => &state.transmission_settings.spectrum,
    };
    state.temperature_k = s.temperature.map(FitParameter::start);
    state.fit_temperature = matches!(s.temperature, Some(Free { .. }))
        || state.temperature_bounds[panel(state)].is_some();
    state.fit_energy_range = s.energy_range_ev;
    state.normalization_reference_ev = s.reference_ev;
    state.baseline_enabled = s.normalization[1..]
        .iter()
        .any(|p| matches!(p, Free { .. }));
    match state.fit_input {
        FitInput::RawCounts => {
            state.counts_fit_anorm = matches!(s.normalization[0], Free { .. });
            state.counts_max_iterations = state.counts_settings.max_iterations;
        }
        FitInput::NormalizedTransmission => {
            if state.transmission_settings.time_zero_us.is_some()
                || state.transmission_settings.flight_path_m.is_some()
            {
                state.fit_energy_scale =
                    matches!(state.transmission_settings.time_zero_us, Some(Free { .. }))
                        || matches!(state.transmission_settings.flight_path_m, Some(Free { .. }));
            }
        }
    }
    let groups = s.groups.clone();
    for e in &mut state.isotope_entries {
        e.enabled = false;
    }
    for g in &mut state.isotope_groups {
        g.enabled = false;
    }
    for group in groups {
        let Some(&(z, a, _)) = group.members.first() else {
            continue;
        };
        if group.subset.is_none()
            && group.members.len() == 1
            && let Some(e) = state
                .isotope_entries
                .iter_mut()
                .find(|e| e.symbol == group.name && (e.z, e.a) == (z, a))
        {
            e.enabled = true;
            e.initial_density = group.density.start();
            continue;
        }
        let members = group
            .members
            .into_iter()
            .map(|(z, a, ratio)| {
                let data = member(state, z, a).ok().cloned();
                let symbol = nereids_core::types::Isotope::new(z, a)
                    .ok()
                    .and_then(|i| i.element_symbol())
                    .map_or_else(|| format!("Z{z}-{a}"), |el| format!("{el}-{a}"));
                crate::state::GroupMemberState {
                    z,
                    a,
                    ratio,
                    symbol,
                    endf_status: if data.is_some() {
                        crate::state::EndfStatus::Loaded
                    } else {
                        crate::state::EndfStatus::Pending
                    },
                    resonance_data: data,
                }
            })
            .collect();
        let entry = crate::state::IsotopeGroupEntry {
            subset: group.subset,
            z,
            name: group.name,
            members,
            initial_density: group.density.start(),
            enabled: true,
        };
        if let Some(g) = state
            .isotope_groups
            .iter_mut()
            .find(|g| g.name == entry.name)
        {
            for m in &g.members {
                if m.resonance_data.is_some()
                    && !entry.members.iter().any(|n| (n.z, n.a) == (m.z, m.a))
                    && !state
                        .isotope_entries
                        .iter()
                        .any(|e| (e.z, e.a) == (m.z, m.a))
                {
                    state.isotope_entries.push(crate::state::IsotopeEntry {
                        z: m.z,
                        a: m.a,
                        symbol: m.symbol.clone(),
                        initial_density: 0.,
                        enabled: false,
                        resonance_data: m.resonance_data.clone(),
                        endf_status: crate::state::EndfStatus::Loaded,
                    });
                }
            }
            *g = entry;
        } else {
            state.isotope_groups.push(entry);
        }
    }
}

pub(crate) fn member(
    state: &AppState,
    z: u32,
    a: u32,
) -> Result<&std::sync::Arc<nereids_endf::resonance::ResonanceData>, nereids_analysis::AnalysisError>
{
    state
        .isotope_entries
        .iter()
        .filter(|e| e.z == z && e.a == a)
        .find_map(|e| e.resonance_data.as_ref())
        .or_else(|| {
            state
                .isotope_groups
                .iter()
                .flat_map(|g| &g.members)
                .filter(|m| (m.z, m.a) == (z, a))
                .find_map(|m| m.resonance_data.as_ref())
        })
        .ok_or_else(|| nereids_analysis::AnalysisError::missing_isotope(z, a))
}

pub(crate) fn settings(
    state: &AppState,
    path: nereids_analysis::FitPath,
) -> Result<nereids_analysis::FitSettings, nereids_analysis::AnalysisError> {
    let mut settings = match path {
        nereids_analysis::FitPath::Transmission => transmission(state),
        nereids_analysis::FitPath::Counts
            if state.panels_initialized && state.fit_input != FitInput::RawCounts =>
        {
            state.counts_settings.clone()
        }
        nereids_analysis::FitPath::Counts => counts(state),
    };
    if state.resolution_enabled && settings.instrument.is_none() && state.calibration.is_none() {
        settings.instrument = state.resolution_mode.instrument();
    }
    pulse_settings(state, &mut settings);
    nereids_analysis::calibration::select_instrument(
        &mut settings,
        state.calibration.as_ref(),
        || {
            crate::widgets::design::build_resolution_function(
                Some(state.resolution_enabled),
                &state.resolution_mode,
                state.geometry.flight_path_m.unwrap_or_default(),
            )
        },
    )?;
    Ok(settings)
}

pub(crate) fn isotopes(
    state: &AppState,
    s: &nereids_analysis::FitSettings,
) -> Result<nereids_analysis::Isotopes, nereids_analysis::AnalysisError> {
    s.spectrum
        .groups
        .iter()
        .flat_map(|g| g.members.iter())
        .map(|&(z, a, _)| Ok(((z, a), member(state, z, a)?.clone())))
        .collect()
}

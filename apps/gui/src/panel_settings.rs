use crate::state::{AppState, FitInput};
use FitParameter::Free;
use nereids_io::project::settings::{FitGroup, FitParameter, FitSettings, SpectrumSettings};

fn spectrum(state: &AppState, old: &SpectrumSettings, anorm: bool) -> SpectrumSettings {
    let mut settings = old.clone();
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
    settings.groups = state
        .isotope_entries
        .iter()
        .filter(|e| e.enabled)
        .map(|e| FitGroup {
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
                    name: g.name.clone(),
                    members: g.members.iter().map(|m| (m.z, m.a, m.ratio)).collect(),
                    density: density(&g.name, g.initial_density),
                }),
        )
        .collect();
    settings.groups.sort_by_key(|g| {
        old.groups
            .iter()
            .position(|old| old.name == g.name)
            .unwrap_or(usize::MAX)
    });
    settings.temperature = nereids_analysis::defaults::edit_parameter(
        old.temperature,
        state.temperature_k,
        state.fit_temperature,
        nereids_analysis::defaults::temperature(state.temperature_k, true),
    );
    settings.energy_range_ev = state.fit_energy_range;
    settings.reference_ev = state.normalization_reference_ev;
    let baseline =
        matches!(old.normalization[1], Free { .. }) || matches!(old.normalization[2], Free { .. });
    let free_amplitude = matches!(old.normalization[0], Free { .. });
    if state.baseline_enabled != baseline || (!baseline && anorm != free_amplitude) {
        settings.normalization = nereids_analysis::defaults::normalization(
            anorm || state.baseline_enabled,
            state.baseline_enabled,
        );
    }
    settings
}

pub(crate) fn transmission(state: &AppState) -> FitSettings {
    let mut panel = if state.panels_initialized && state.fit_input == FitInput::RawCounts {
        state.transmission_settings.clone()
    } else {
        active_transmission(state)
    };
    sync_geometry(&mut panel, state.fit_energy_scale, state.beamline);
    panel
}

pub(crate) fn sync_geometry(
    panel: &mut FitSettings,
    fit: bool,
    beamline: nereids_io::tof::BeamlineParams,
) {
    nereids_analysis::defaults::sync_geometry(
        panel,
        fit,
        beamline.delay_us,
        beamline.flight_path_m,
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
    match state.fit_input {
        FitInput::RawCounts => state.counts_settings = counts(state),
        FitInput::NormalizedTransmission => state.transmission_settings = transmission(state),
    }
}

pub(crate) fn apply(state: &mut AppState) {
    let s = match state.fit_input {
        FitInput::RawCounts => &state.counts_settings.spectrum,
        FitInput::NormalizedTransmission => &state.transmission_settings.spectrum,
    };
    state.temperature_k = s.temperature.start();
    state.fit_temperature = matches!(s.temperature, Free { .. });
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
        if group.members.len() == 1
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
) -> Result<&nereids_endf::resonance::ResonanceData, String> {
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
        .ok_or_else(|| format!("Load resonance data for Z={z}, A={a}"))
}

pub(crate) fn geometry(state: &AppState) -> nereids_analysis::Geometry {
    nereids_analysis::Geometry {
        time_zero_us: Some(state.beamline.delay_us),
        flight_path_m: state.require_flight_path().ok(),
    }
}

pub(crate) fn settings(
    state: &AppState,
    path: nereids_analysis::FitPath,
) -> Result<nereids_analysis::FitSettings, String> {
    let mut settings = match path {
        nereids_analysis::FitPath::Transmission => transmission(state),
        nereids_analysis::FitPath::Counts
            if state.panels_initialized && state.fit_input != FitInput::RawCounts =>
        {
            state.counts_settings.clone()
        }
        nereids_analysis::FitPath::Counts => counts(state),
    };
    if state.calibration.is_none()
        && settings.instrument.is_none()
        && let Some(r) = crate::widgets::design::build_resolution_function(
            state.resolution_enabled,
            &state.resolution_mode,
            state.beamline.flight_path_m,
        )?
    {
        settings.instrument = Some(nereids_io::settings::TransmissionInstrument::Measured(
            nereids_analysis::calibration::save_resolution(&r),
        ));
    }
    Ok(settings)
}

pub(crate) fn isotopes(
    state: &AppState,
    s: &nereids_analysis::FitSettings,
) -> Result<nereids_analysis::Isotopes, String> {
    s.spectrum
        .groups
        .iter()
        .flat_map(|g| g.members.iter())
        .map(|&(z, a, _)| Ok(((z, a), std::sync::Arc::new(member(state, z, a)?.clone()))))
        .collect()
}

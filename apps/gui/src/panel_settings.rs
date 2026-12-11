use crate::state::{AppState, FitInput};
use FitParameter::{Fixed, Free};
use nereids_io::project::settings::{
    CountsSettings, FitGroup, FitParameter, SpectrumSettings, TransmissionSettings,
};

fn parameter(
    old: FitParameter,
    start: f64,
    free: bool,
    lower: Option<f64>,
    upper: Option<f64>,
) -> FitParameter {
    match (old, free) {
        (Free { lower, upper, .. }, true) => Free {
            start,
            lower,
            upper,
        },
        (_, true) => Free {
            start,
            lower,
            upper,
        },
        (_, false) => Fixed(start),
    }
}

fn spectrum(state: &AppState, old: &SpectrumSettings, anorm: bool) -> SpectrumSettings {
    let mut settings = old.clone();
    let density = |name: &str, start| {
        let prior = old
            .groups
            .iter()
            .find(|g| g.name == name)
            .map(|g| g.density)
            .unwrap_or(Free {
                start,
                lower: Some(0.),
                upper: None,
            });
        parameter(prior, start, matches!(prior, Free { .. }), Some(0.), None)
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
    settings.temperature = parameter(
        old.temperature,
        state.temperature_k,
        state.fit_temperature,
        Some(1.),
        None,
    );
    settings.energy_range_ev = state.fit_energy_range;
    settings.reference_ev = state.normalization_reference_ev;
    let baseline =
        matches!(old.normalization[1], Free { .. }) || matches!(old.normalization[2], Free { .. });
    let free_amplitude = matches!(old.normalization[0], Free { .. });
    if state.baseline_enabled != baseline || (!baseline && anorm != free_amplitude) {
        settings.normalization = if state.baseline_enabled {
            [
                Free {
                    start: 1.,
                    lower: Some(0.9),
                    upper: Some(1.1),
                },
                Free {
                    start: 0.,
                    lower: Some(-0.05),
                    upper: Some(0.05),
                },
                Free {
                    start: 0.,
                    lower: Some(-0.05),
                    upper: Some(0.05),
                },
            ]
        } else if anorm {
            [
                Free {
                    start: 1.,
                    lower: Some(0.),
                    upper: None,
                },
                Fixed(0.),
                Fixed(0.),
            ]
        } else {
            [Fixed(1.), Fixed(0.), Fixed(0.)]
        };
    }
    settings
}

pub(crate) fn transmission(state: &AppState) -> TransmissionSettings {
    let mut panel = if state.panels_initialized && state.fit_input == FitInput::RawCounts {
        state.transmission_settings.clone()
    } else {
        active_transmission(state)
    };
    sync_geometry(&mut panel, state.fit_energy_scale, state.beamline);
    panel
}

pub(crate) fn sync_geometry(
    panel: &mut TransmissionSettings,
    fit: bool,
    beamline: nereids_io::tof::BeamlineParams,
) {
    let t = beamline.delay_us;
    let l = beamline.flight_path_m;
    let free = |p| matches!(p, Some(Free { .. }));
    let both = !free(panel.time_zero_us) && !free(panel.flight_path_m);
    let setting = |old, start, lower, upper| {
        if !l.is_finite() || l <= 0. {
            None
        } else if fit && (both || free(old)) {
            Some(Free {
                start,
                lower: Some(lower),
                upper: Some(upper),
            })
        } else if matches!(old, Some(Fixed(_))) {
            Some(Fixed(start))
        } else {
            None
        }
    };
    panel.time_zero_us = setting(panel.time_zero_us, t, t - 10., t + 10.);
    panel.flight_path_m = setting(panel.flight_path_m, l, l * 0.95, l * 1.05);
}

fn active_transmission(state: &AppState) -> TransmissionSettings {
    let mut panel = state.transmission_settings.clone();
    let had_background = panel.background[..3]
        .iter()
        .any(|p| matches!(p, Free { .. }));
    let amplitude = if had_background == state.transmission_background {
        matches!(panel.spectrum.normalization[0], Free { .. })
    } else {
        state.transmission_background
    };
    panel.spectrum = spectrum(state, &panel.spectrum, amplitude);
    if state.transmission_background
        != panel.background[..3]
            .iter()
            .any(|p| matches!(p, Free { .. }))
    {
        panel.background[..3].fill(if state.transmission_background {
            Free {
                start: 0.,
                lower: None,
                upper: None,
            }
        } else {
            Fixed(0.)
        });
    }
    panel
}

pub(crate) fn counts(state: &AppState) -> CountsSettings {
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
            state.transmission_background = state.transmission_settings.background[..3]
                .iter()
                .any(|p| matches!(p, Free { .. }));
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

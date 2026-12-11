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
                    members: g.members.iter().map(|m| (g.z, m.a, m.ratio)).collect(),
                    density: density(&g.name, g.initial_density),
                }),
        )
        .collect();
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
    let adjusted = matches!(panel.time_zero_us, Some(Free { .. }))
        || matches!(panel.flight_path_m, Some(Free { .. }));
    if adjusted != state.fit_energy_scale {
        let t = state.beamline.delay_us;
        let l = state.beamline.flight_path_m;
        (panel.time_zero_us, panel.flight_path_m) = if state.fit_energy_scale {
            (
                Some(Free {
                    start: t,
                    lower: Some(t - 10.),
                    upper: Some(t + 10.),
                }),
                Some(Free {
                    start: l,
                    lower: Some(l * 0.95),
                    upper: Some(l * 1.05),
                }),
            )
        } else {
            (None, None)
        };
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
            state.fit_energy_scale =
                matches!(state.transmission_settings.time_zero_us, Some(Free { .. }))
                    || matches!(state.transmission_settings.flight_path_m, Some(Free { .. }));
        }
    }
    for e in &mut state.isotope_entries {
        let group = s.groups.iter().find(|g| g.name == e.symbol);
        e.enabled = group.is_some();
        if let Some(g) = group {
            e.initial_density = g.density.start();
        }
    }
    for e in &mut state.isotope_groups {
        let group = s.groups.iter().find(|g| g.name == e.name);
        e.enabled = group.is_some();
        if let Some(g) = group {
            e.initial_density = g.density.start();
            for m in &mut e.members {
                if let Some((_, _, f)) = g.members.iter().find(|(z, a, _)| *z == e.z && *a == m.a) {
                    m.ratio = *f;
                }
            }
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
                .filter(|g| g.z == z)
                .flat_map(|g| &g.members)
                .filter(|m| m.a == a)
                .find_map(|m| m.resonance_data.as_ref())
        })
        .ok_or_else(|| format!("Load resonance data for Z={z}, A={a}"))
}

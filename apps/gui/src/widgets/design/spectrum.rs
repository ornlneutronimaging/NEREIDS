use super::*;

/// Parameters for [`build_spectrum_x_axis`].
pub(crate) struct SpectrumXAxisParams<'a> {
    pub(crate) axis: SpectrumAxis,
    pub(crate) energies: Option<&'a [f64]>,
    pub(crate) spectrum_values: Option<&'a [f64]>,
    pub(crate) spectrum_unit: SpectrumUnit,
    pub(crate) spectrum_kind: SpectrumValueKind,
    pub(crate) flight_path_m: f64,
    pub(crate) delay_us: f64,
    pub(crate) n_tof: usize,
}

/// Build x-axis values and label for a spectrum plot.
///
/// Handles all combinations of `SpectrumAxis × SpectrumUnit × SpectrumValueKind`,
/// including energy-to-TOF conversion with NaN guards for non-positive energies.
/// Returns `None` if the required data is missing (e.g., no energy grid for EnergyEv axis).
pub(crate) fn build_spectrum_x_axis(
    p: &SpectrumXAxisParams<'_>,
) -> Option<(Vec<f64>, &'static str)> {
    match p.axis {
        SpectrumAxis::EnergyEv => Some((p.energies?.to_vec(), "Energy (eV)")),
        SpectrumAxis::TofMicroseconds => {
            let v = match p.spectrum_values {
                Some(v) => v,
                None => {
                    return Some(((0..p.n_tof).map(|i| i as f64).collect(), "Frame index"));
                }
            };
            let can_convert = p.flight_path_m.is_finite() && p.flight_path_m > 0.0;
            match (p.spectrum_unit, p.spectrum_kind) {
                (SpectrumUnit::TofMicroseconds, SpectrumValueKind::BinEdges) => {
                    let centers: Vec<f64> = v
                        .windows(2)
                        .take(p.n_tof)
                        .map(|w| 0.5 * (w[0] + w[1]))
                        .collect();
                    Some((centers, "TOF (\u{03bc}s)"))
                }
                (SpectrumUnit::TofMicroseconds, SpectrumValueKind::BinCenters) => {
                    Some((v.iter().take(p.n_tof).copied().collect(), "TOF (\u{03bc}s)"))
                }
                (SpectrumUnit::EnergyEv, SpectrumValueKind::BinEdges) => {
                    if can_convert {
                        let tof_vals: Vec<f64> = v
                            .windows(2)
                            .take(p.n_tof)
                            .map(|w| {
                                let center = 0.5 * (w[0] + w[1]);
                                if center > 0.0 {
                                    nereids_core::units::EnergyScale::nominal(p.flight_path_m)
                                        .tof_us(center)
                                        + p.delay_us
                                } else {
                                    f64::NAN
                                }
                            })
                            .collect();
                        Some((tof_vals, "TOF (\u{03bc}s)"))
                    } else {
                        let centers: Vec<f64> = v
                            .windows(2)
                            .take(p.n_tof)
                            .map(|w| 0.5 * (w[0] + w[1]))
                            .collect();
                        Some((centers, "Energy (eV)"))
                    }
                }
                (SpectrumUnit::EnergyEv, SpectrumValueKind::BinCenters) => {
                    if can_convert {
                        let tof_vals: Vec<f64> = v
                            .iter()
                            .take(p.n_tof)
                            .map(|&e| {
                                if e > 0.0 {
                                    nereids_core::units::EnergyScale::nominal(p.flight_path_m)
                                        .tof_us(e)
                                        + p.delay_us
                                } else {
                                    f64::NAN
                                }
                            })
                            .collect();
                        Some((tof_vals, "TOF (\u{03bc}s)"))
                    } else {
                        Some((v.iter().take(p.n_tof).copied().collect(), "Energy (eV)"))
                    }
                }
            }
        }
    }
}

/// Draw resonance energy dip markers on a spectrum plot (energy axis only).
///
/// Iterates all provided resonance data sets and draws a `VLine`
/// for each resonance within the data x-range. The caller is responsible
/// for collecting resonance data from both individual entries and group members.
pub(crate) fn draw_resonance_dips(
    plot_ui: &mut egui_plot::PlotUi,
    all_resonance_data: &[nereids_endf::resonance::ResonanceData],
    x_values: &[f64],
) {
    let (x_min, x_max) = x_values
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
            (lo.min(v), hi.max(v))
        });
    for res_data in all_resonance_data {
        for range in &res_data.ranges {
            for lg in &range.l_groups {
                for res in &lg.resonances {
                    if res.energy >= x_min && res.energy <= x_max {
                        plot_ui.vline(
                            VLine::new("", res.energy)
                                .color(RESONANCE_DIP_COLOR)
                                .width(0.5_f32),
                        );
                    }
                }
            }
        }
    }
}

/// Convert resonance energy in eV to the active spectrum axis units.
pub(crate) fn resonance_energy_to_axis(
    energy_ev: f64,
    axis: SpectrumAxis,
    spectrum_unit: SpectrumUnit,
    flight_path_m: f64,
    delay_us: f64,
) -> Option<f64> {
    match axis {
        SpectrumAxis::EnergyEv => Some(energy_ev),
        SpectrumAxis::TofMicroseconds => {
            let can_convert = energy_ev > 0.0 && flight_path_m.is_finite() && flight_path_m > 0.0;
            if can_convert {
                Some(
                    nereids_core::units::EnergyScale {
                        t0_us: delay_us,
                        flight_path_m,
                    }
                    .tof_us(energy_ev),
                )
            } else if matches!(spectrum_unit, SpectrumUnit::EnergyEv) {
                Some(energy_ev)
            } else {
                None
            }
        }
    }
}

pub(crate) fn build_fit_line(
    state: &AppState,
    result: &crate::fit_display::SpectrumDisplay,
    x_values: &[f64],
    n_plot: usize,
) -> Option<Line<'static>> {
    let energies = state.energies.as_ref()?;
    let fitted = crate::transmission::fitted_spectrum(state, result, energies)?;
    let fit_points = x_values
        .iter()
        .zip(fitted)
        .take(n_plot)
        .filter(|(x, _)| x.is_finite())
        .map(|(&x, y)| [x, y])
        .collect::<PlotPoints>();
    Some(
        Line::new("Fit", fit_points)
            .width(1.25_f32)
            .color(egui::Color32::from_rgba_unmultiplied(0, 122, 255, 170)),
    )
}

/// Collect individual and grouped resonance data with their density indices.
pub(crate) fn collect_all_resonance_data_with_mapping(
    state: &AppState,
) -> (
    Vec<nereids_endf::resonance::ResonanceData>,
    Vec<usize>,
    Vec<f64>,
) {
    let mut all_rd = Vec::new();
    let mut indices = Vec::new();
    let mut ratios = Vec::new();
    let mut density_idx = 0usize;

    for e in &state.isotope_entries {
        if e.enabled && e.resonance_data.is_some() {
            all_rd.push(e.resonance_data.clone().unwrap());
            indices.push(density_idx);
            ratios.push(1.0);
            density_idx += 1;
        }
    }
    for g in &state.isotope_groups {
        if g.enabled && g.overall_status() == EndfStatus::Loaded {
            for m in &g.members {
                if let Some(rd) = &m.resonance_data {
                    all_rd.push(rd.clone());
                    indices.push(density_idx);
                    ratios.push(m.ratio);
                }
            }
            density_idx += 1;
        }
    }
    (all_rd, indices, ratios)
}

/// Build an `Option<Resolution>` from the current resolution settings.
///
/// Returns `Ok(None)` if resolution is disabled, `Ok(Some(..))` on success,
/// or `Err(msg)` if parameters are invalid or a file isn't loaded.
pub(crate) fn build_resolution_function(
    enabled: bool,
    mode: &ResolutionMode,
    flight_path_m: f64,
) -> Result<Option<Resolution>, String> {
    if !enabled {
        return Ok(None);
    }
    if !flight_path_m.is_finite() || flight_path_m <= 0. {
        return Err(crate::state::BROADENING_PATH_REQUIRED.into());
    }
    match mode {
        ResolutionMode::Gaussian {
            delta_t_us,
            delta_l_m,
        } => {
            let params = GaussianParams::new(flight_path_m, *delta_t_us, *delta_l_m, 0.0)
                .map_err(|e| format!("Invalid resolution parameters: {e}"))?;
            Ok(Some(Resolution::Gaussian(params)))
        }
        ResolutionMode::Tabulated {
            data: Some(tab), ..
        } => Resolution::Tabulated(Arc::clone(tab))
            .with_flight_path(flight_path_m)
            .map(Some)
            .map_err(|e| e.to_string()),
        ResolutionMode::Tabulated { data: None, .. } => Err("Resolution file not loaded".into()),
    }
}

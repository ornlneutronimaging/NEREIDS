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
            let axis = nereids_analysis::Axis {
                values: v.to_vec(),
                unit: p.spectrum_unit,
                kind: p.spectrum_kind,
            };
            let geometry = nereids_analysis::Geometry {
                time_zero_us: Some(p.delay_us),
                flight_path_m: (p.flight_path_m > 0.).then_some(p.flight_path_m),
            };
            let scale = nereids_analysis::energy_scale(geometry, false).ok()?;
            let (mut values, label) =
                if p.spectrum_unit == SpectrumUnit::EnergyEv && geometry.flight_path_m.is_none() {
                    (axis.energies(scale).ok()?, "Energy (eV)")
                } else {
                    (axis.detector_times(scale).ok()?, "TOF (μs)")
                };
            values.truncate(p.n_tof);
            Some((values, label))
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
    all_resonance_data: &[&nereids_endf::resonance::ResonanceData],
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
                nereids_analysis::detector_time(
                    energy_ev,
                    nereids_analysis::Geometry {
                        time_zero_us: Some(delay_us),
                        flight_path_m: Some(flight_path_m),
                    },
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
    result: &crate::fit_display::SpectrumDisplay,
    x_values: &[f64],
    n_plot: usize,
) -> Option<Line<'static>> {
    let fitted = &result.report.as_ref()?.predicted;
    let fit_points = x_values
        .iter()
        .zip(fitted)
        .take(n_plot)
        .filter_map(|(&x, &y)| nereids_analysis::plot_point(x, y))
        .collect::<PlotPoints>();
    Some(
        Line::new("Fit", fit_points)
            .width(1.25_f32)
            .color(egui::Color32::from_rgba_unmultiplied(0, 122, 255, 170)),
    )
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
            delta_t_us: Some(t),
            delta_l_m: Some(l),
        } => nereids_analysis::calibration::gaussian(flight_path_m, *t, *l)
            .map(Some)
            .map_err(|e| e.to_string()),
        ResolutionMode::Gaussian { .. } => {
            Err("Enter both timing and path widths in Set up.".into())
        }
        ResolutionMode::Tabulated {
            data: Some(tab), ..
        } => nereids_analysis::calibration::tabulated(Arc::clone(tab), flight_path_m)
            .map(Some)
            .map_err(|e| e.to_string()),
        ResolutionMode::Tabulated { data: None, .. } => Err("Resolution file not loaded".into()),
    }
}

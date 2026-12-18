use super::*;
use crate::quantity as q;
pub(super) fn isotope_track_label(symbol: &str, a: u32) -> String {
    let bare_symbol = symbol.split_once('-').map_or(symbol, |(s, _)| s);
    format!("{}{}", superscript_u32(a), bare_symbol)
}

fn superscript_u32(value: u32) -> String {
    value
        .to_string()
        .chars()
        .map(|c| match c {
            '0' => '⁰',
            '1' => '¹',
            '2' => '²',
            '3' => '³',
            '4' => '⁴',
            '5' => '⁵',
            '6' => '⁶',
            '7' => '⁷',
            '8' => '⁸',
            '9' => '⁹',
            _ => c,
        })
        .collect()
}

#[derive(Clone, Copy)]
enum SpectrumSelection {
    Pixel { y: usize, x: usize },
    Roi { index: usize, roi: RoiSelection },
}

fn active_spectrum_selection(state: &AppState) -> Option<SpectrumSelection> {
    if !state.inspecting_map()
        && let Some(index) = state.selected_roi
        && let Some(&roi) = state.rois.get(index)
        && roi.y_end > roi.y_start
        && roi.x_end > roi.x_start
    {
        return Some(SpectrumSelection::Roi { index, roi });
    }

    state
        .display_pixel()
        .map(|(y, x)| SpectrumSelection::Pixel { y, x })
}

#[cfg(test)]
pub(super) fn region_transmission(
    state: &AppState,
    norm: &crate::state::NormalizedData,
) -> Result<Vec<f64>, String> {
    Ok(super::run::region_data(state, norm)?.plot_values())
}

pub(super) fn overlay_problem(fit: &SpectrumDisplay) -> Option<&'static str> {
    fit.report.is_none().then_some(
        "The saved report lacks the measurement axis and exposure. The fit overlay is unavailable.",
    )
}

pub(super) fn plot_counts(state: &AppState) -> bool {
    use nereids_io::project::settings::SavedMetric::*;
    if state.guided_step == crate::state::GuidedStep::Results {
        let saved = if state.inspecting_map() {
            state.spatial_result.as_ref().map(|r| {
                (
                    r.metric,
                    r.report.as_ref().map(|m| m.provenance.settings.path),
                )
            })
        } else {
            state.pixel_fit_result.as_ref().map(|r| {
                (
                    r.metric,
                    r.report.as_ref().map(|m| m.provenance.settings.path),
                )
            })
        };
        match saved {
            Some((_, Some(path))) => return path == nereids_analysis::FitPath::Counts,
            Some((ChiSquare | Unweighted | Unscaled, None)) => return false,
            Some((Deviance, None)) => return true,
            _ => {}
        }
    }
    display_as_counts(state)
}

fn fitted_segments(x: &[f64], y: impl Iterator<Item = Option<f64>>) -> Vec<Vec<[f64; 2]>> {
    let mut segments = Vec::new();
    let mut current = Vec::new();
    for (&x, v) in x.iter().zip(y) {
        if let Some(point) = v.and_then(|y| nereids_analysis::plot_point(x, y)) {
            current.push(point);
        } else if !current.is_empty() {
            segments.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        segments.push(current);
    }
    segments
}

#[cfg(test)]
pub(super) fn check_gaps() {
    let segments = fitted_segments(
        &[0., 1., 2., 3., 4., f64::NAN, 6.],
        [
            Some(1.),
            Some(0.),
            None,
            Some(2.),
            Some(3.),
            Some(4.),
            Some(5.),
        ]
        .into_iter(),
    );
    assert_eq!(
        segments,
        vec![
            vec![[0., 1.], [1., 0.]],
            vec![[3., 2.], [4., 3.]],
            vec![[6., 5.]]
        ]
    );
}

pub(super) fn spectrum_panel(ui: &mut egui::Ui, state: &mut AppState) {
    let selection = active_spectrum_selection(state);

    let compact = !state.expert
        && matches!(selection, Some(SpectrumSelection::Pixel { .. }))
        && ui.available_width() >= 680.;
    if !compact {
        ui.horizontal(|ui| {
            ui.label("Selection:");
            match selection {
                Some(SpectrumSelection::Roi { .. }) if state.rois.len() > 1 => {
                    ui.label(format!("Union of {} regions", state.rois.len()));
                }
                Some(SpectrumSelection::Roi { index, roi }) => {
                    ui.label(format!(
                        "ROI {}  y:{}-{} x:{}-{}",
                        index + 1,
                        roi.y_start,
                        roi.y_end.saturating_sub(1),
                        roi.x_start,
                        roi.x_end.saturating_sub(1)
                    ));
                }
                Some(SpectrumSelection::Pixel { y, x }) => {
                    ui.label(format!("Pixel ({y}, {x})"));
                }
                None => {
                    ui.label("(none)");
                }
            }
            if state.expert
                && state.guided_step == crate::state::GuidedStep::Analyze
                && let Some(ref norm) = state.normalized
            {
                let shape = norm.transmission.shape();
                let height = shape[1];
                let width = shape[2];

                let mut y_val = state.selected_pixel.map_or(0, |(y, _)| y);
                let mut x_val = state.selected_pixel.map_or(0, |(_, x)| x);
                let pixel_mode = !matches!(selection, Some(SpectrumSelection::Roi { .. }));

                let y_changed = design::field(ui, "Row", "", "", |ui| {
                    crate::theme::control(
                        ui,
                        pixel_mode,
                        q::NUMBER
                            .input(&mut y_val)
                            .range(0..=height.saturating_sub(1)),
                    )
                })
                .changed();
                let x_changed = design::field(ui, "Column", "", "", |ui| {
                    crate::theme::control(
                        ui,
                        pixel_mode,
                        q::NUMBER
                            .input(&mut x_val)
                            .range(0..=width.saturating_sub(1)),
                    )
                })
                .changed();
                if y_changed || x_changed {
                    state.selected_pixel = Some((y_val, x_val));
                    state.selected_roi = None;
                    state.settings_changed();
                }
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if state.guided_step == crate::state::GuidedStep::Analyze
                    && (state.has_results() || state.last_fit_feedback.is_some())
                {
                    fit_info_button(ui, state);
                }
            });
        });
    }

    if state.expert {
        ui.horizontal(|ui| {
            ui.label("Axis:");
            ui.selectable_value(
                &mut state.analyze_spectrum_axis,
                SpectrumAxis::EnergyEv,
                q::ENERGY_AXIS,
            );
            ui.selectable_value(
                &mut state.analyze_spectrum_axis,
                SpectrumAxis::TofMicroseconds,
                q::TIME_AXIS,
            );
            ui.separator();
            ui.checkbox(&mut state.show_resonance_dips, q::MARKERS);
        });
    }
    let norm = match state.normalized {
        Some(ref n) => n,
        None => {
            ui.label("No normalized data available.");
            return;
        }
    };

    let n_tof = norm.transmission.shape()[0];

    let selection = match active_spectrum_selection(state) {
        Some(selection) => selection,
        None => {
            ui.label("Select a pixel or ROI to view its spectrum.");
            return;
        }
    };

    let shape = norm.transmission.shape();
    if let SpectrumSelection::Pixel { y, x } = selection
        && (y >= shape[1] || x >= shape[2])
    {
        ui.label("Selected pixel is out of bounds. Click the image to select a new pixel.");
        return;
    }

    let show_counts = plot_counts(state);

    let matches_selection = |report: &nereids_analysis::FitReport| {
        use nereids_analysis::Selection;
        match (selection, &report.selection) {
            (SpectrumSelection::Pixel { y, x }, Selection::Pixel(row, col)) => {
                (y, x) == (*row, *col)
            }
            (SpectrumSelection::Roi { .. }, Selection::Region(rects)) => {
                matches!(super::run::selected_region(state), Selection::Region(current) if current == *rects)
            }
            _ => false,
        }
    };
    let fit_result_for_overlay = match selection {
        SpectrumSelection::Pixel { y, x } => selected_pixel_fit_result_for_overlay(state, y, x),
        SpectrumSelection::Roi { .. } => state.pixel_fit_result.clone(),
    }
    .filter(|fit| {
        fit.report.as_ref().is_none_or(|report| {
            matches_selection(report)
                && (report.provenance.settings.path == nereids_analysis::FitPath::Counts)
                    == show_counts
        })
    });
    if let Some(reason) = fit_result_for_overlay.as_ref().and_then(overlay_problem) {
        ui.label(reason);
        return;
    }
    let report = fit_result_for_overlay
        .as_ref()
        .and_then(|r| r.report.as_deref());
    let map = state
        .spatial_result
        .as_ref()
        .filter(|_| state.inspecting_map())
        .and_then(|r| r.report.as_deref());
    let saved = report
        .map(|r| r.provenance.as_ref())
        .or_else(|| map.map(|r| r.provenance.as_ref()));
    let mut geometry = saved.map_or(state.geometry, |p| p.geometry);
    if let Some(c) = saved.and_then(|p| p.calibration.as_ref()) {
        geometry.flight_path_m = Some(c.flight_path_m);
        geometry.time_zero_us = Some(c.time_zero_us);
    }
    let axis = saved.map_or(&state.axis, |p| &p.axis);
    let saved_energies = saved.and_then(|p| nereids_analysis::result_energies(p).ok());
    let Some((x_values, x_label)) = design::build_spectrum_x_axis(&design::SpectrumXAxisParams {
        axis: state.analyze_spectrum_axis,
        energies: if saved.is_some() {
            saved_energies.as_deref()
        } else {
            state.energies.as_deref()
        },
        spectrum_values: match saved {
            Some(p) => Some(p.axis.values.as_slice()),
            None => state.spectrum_values().map(|v| v.as_slice()),
        },
        spectrum_unit: axis.unit,
        spectrum_kind: axis.kind,
        flight_path_m: geometry.flight_path_m.unwrap_or_default(),
        delay_us: geometry.time_zero_us.unwrap_or(f64::NAN),
        n_tof,
    }) else {
        if saved.is_some() {
            ui.label("The saved axis or flight geometry is unavailable.");
        } else if let Some(reason) = state.fit_path_requirement() {
            ui.label(reason);
        } else {
            ui.label("Load and normalize data to see spectrum.");
        }
        return;
    };

    let n_plot = n_tof.min(x_values.len());
    if n_plot == 0 {
        return;
    }

    let arms = report.and_then(|r| r.counts.as_ref());
    let mut ratios = false;
    if state.expert && show_counts && arms.is_some() {
        ratios = ui.data(|d| d.get_temp(egui::Id::new("ratio view")).unwrap_or_default());
        if ui
            .checkbox(&mut ratios, "Show transmission ratios from count fit")
            .changed()
        {
            ui.data_mut(|d| d.insert_temp(egui::Id::new("ratio view"), ratios));
        }
    }
    let view: Option<nereids_analysis::CountRatios> = if ratios {
        let Some(view) = report.and_then(nereids_analysis::count_ratios) else {
            ui.label("Recorded counts or exposure unavailable.");
            return;
        };
        Some(view)
    } else {
        None
    };
    let show_counts = show_counts && !ratios;
    let data = if let Some(r) = report {
        super::run::result_spectrum(state, r)
    } else if let (Some(m), SpectrumSelection::Pixel { y, x }) = (map, selection) {
        super::run::dataset(state, Some(norm), Some((&m.provenance, m.unweighted)))
            .and_then(|d| nereids_analysis::spectrum(&d, &nereids_analysis::Selection::Pixel(y, x)))
            .map_err(|e| e.to_string())
    } else {
        match selection {
            SpectrumSelection::Pixel { y, x } => {
                super::run::display_spectrum(state, norm, nereids_analysis::Selection::Pixel(y, x))
            }
            SpectrumSelection::Roi { .. } => super::run::region_data(state, norm),
        }
    };
    let data = match data {
        Ok(d) => d,
        Err(e) => {
            ui.label(e);
            return;
        }
    };
    let (measured, counts_scale) = if show_counts && let Some([sample, open]) = &data.counts {
        (
            sample.clone(),
            nereids_analysis::scaled_open(
                open,
                saved
                    .and_then(|p| p.exposure)
                    .map_or_else(|| state.counts_charge_ratio(), |e| e.for_replay().ratio()),
            ),
        )
    } else if show_counts {
        ui.label(q::RELOAD_COUNTS);
        return;
    } else {
        (data.plot_values(), vec![])
    };
    let palette = crate::theme::ThemeColors::from_ctx(ui.ctx());
    let measured_points: PlotPoints = x_values
        .iter()
        .zip(measured)
        .filter_map(|(&x, y)| nereids_analysis::plot_point(x, y))
        .collect();
    let measured_points = Points::new(q::Series::Measured.name(), measured_points)
        .radius(1.4_f32)
        .color(palette.measured);

    let ob_line = if show_counts && counts_scale.len() >= n_plot {
        let pts: PlotPoints = (0..n_plot)
            .filter(|&i| x_values[i].is_finite())
            .map(|i| [x_values[i], counts_scale[i]])
            .collect();
        Some(
            Line::new(q::Series::Beam.name(), pts)
                .color(palette.beam)
                .style(q::Series::Beam.style()),
        )
    } else {
        None
    };

    let segments = report.map_or_else(Vec::new, |r| {
        let values = if show_counts {
            r.counts.as_ref().map(|fit| fit.expected_sample.as_slice())
        } else {
            Some(r.predicted.as_slice())
        };
        let fitted = r.residuals.values.iter().enumerate().map(|(i, residual)| {
            residual.as_ref()?;
            if let Some(view) = &view {
                view.predicted.get(i).copied().flatten()
            } else {
                values?.get(i).copied()
            }
        });
        fitted_segments(&x_values[..n_plot], fitted)
    });

    let tof_marker_x = x_values
        .get(state.analyze_tof_slice_index.min(n_plot.saturating_sub(1)))
        .copied();

    let strip_height = crate::theme::size(ui, 18.);
    const MAX_VISIBLE_STRIPS: usize = 6;
    let mut strip_rows: Vec<TickRow<'_>> = Vec::new();
    if state.show_resonance_dips {
        for entry in &state.isotope_entries {
            if entry.enabled
                && let Some(data) = entry.resonance_data.as_ref()
            {
                strip_rows.push(TickRow {
                    z: entry.z,
                    a: entry.a,
                    label: isotope_track_label(&entry.symbol, entry.a),
                    color: palette.series(crate::theme::ordinal(ui.ctx(), entry.z, entry.a)),
                    data,
                });
            }
        }

        for group in &state.isotope_groups {
            if group.enabled && group.overall_status() == EndfStatus::Loaded {
                for member in &group.members {
                    if let Some(data) = member.resonance_data.as_ref() {
                        strip_rows.push(TickRow {
                            z: member.z,
                            a: member.a,
                            label: isotope_track_label(&member.symbol, member.a),
                            color: palette.series(crate::theme::ordinal(
                                ui.ctx(),
                                member.z,
                                member.a,
                            )),
                            data,
                        });
                    }
                }
            }
        }
    }

    let total_strip_count = strip_rows.len();
    let visible_indices: Vec<usize> = strip_rows
        .iter()
        .enumerate()
        .filter(|(_, r)| !state.hidden_isotope_tracks.contains(&(r.z, r.a)))
        .map(|(i, _)| i)
        .take(MAX_VISIBLE_STRIPS)
        .collect();
    let n_strips = visible_indices.len();
    let overflow_count = total_strip_count - n_strips;
    let footer_height = if total_strip_count > 0
        && (overflow_count > 0 || !state.hidden_isotope_tracks.is_empty())
    {
        strip_height + 4.0
    } else {
        0.0
    };
    let strips_total_height = if n_strips > 0 || footer_height > 0.0 {
        (n_strips as f32) * strip_height + 4.0 + footer_height
    } else {
        0.0
    };

    ui.horizontal_wrapped(|ui| {
        if compact && let SpectrumSelection::Pixel { y, x } = selection {
            ui.strong(format!("Pixel ({y}, {x})"));
            ui.separator();
        }
        design::key(ui, palette.measured, q::Series::Measured);
        if !segments.is_empty() {
            design::key(ui, palette.fit, q::Series::Fit);
        }
        if ob_line.is_some() {
            design::key(ui, palette.beam, q::Series::Beam);
        }
        if tof_marker_x.is_some() {
            design::key(ui, palette.time_bin, q::Series::Bin);
        }
    });
    let plot_height = (ui.available_height() - strips_total_height).max(132.);

    let y_label = if show_counts {
        q::COUNTS
    } else {
        q::TRANSMISSION
    };
    let plot_response = design::spectrum(ui, "Measured spectrum", |ui, graph| {
        graph
            .height(plot_height)
            .x_axis_label(x_label)
            .y_axis_label(y_label)
            .link_axis("analyze_xaxis", [true, false])
            .show(ui, |plot_ui| {
                plot_ui.points(measured_points);
                if let Some(ob) = ob_line {
                    plot_ui.line(ob);
                }
                for points in segments {
                    let name = q::Series::Fit.name();
                    if points.len() == 1 {
                        plot_ui
                            .points(Points::new(name, points).color(palette.fit).radius(1.8_f32));
                    } else {
                        let width: f32 = if show_counts || ratios { 1.8 } else { 1.25 };
                        plot_ui.line(Line::new(name, points).color(palette.fit).width(width));
                    }
                }

                if let Some(xv) = tof_marker_x {
                    plot_ui.vline(
                        VLine::new(q::Series::Bin.name(), xv)
                            .color(palette.time_bin)
                            .style(q::Series::Bin.style()),
                    );
                }

                if state.analyze_spectrum_axis == SpectrumAxis::EnergyEv
                    && let Some((min_ev, max_ev)) = state.fit_energy_range
                {
                    let style = q::Series::Minimum.style();
                    let colour = palette.fg2;
                    plot_ui.vline(
                        VLine::new(q::Series::Minimum.name(), min_ev)
                            .color(colour)
                            .style(style),
                    );
                    plot_ui.vline(
                        VLine::new(q::Series::Maximum.name(), max_ev)
                            .color(colour)
                            .style(style),
                    );
                }
            })
    });
    #[cfg(test)]
    crate::walkthrough::surface::record_plot(ui.ctx(), *plot_response.transform.frame());

    let mut dragged_ruler = None;
    let mut open_picker = false;
    if n_strips > 0 {
        ui.add_space(2.0);
        for (slot, &source_index) in visible_indices.iter().enumerate() {
            let row = &strip_rows[source_index];
            if let Some(ruler) =
                draw_aligned_tick_row(ui, slot, row, &plot_response.transform, state)
            {
                dragged_ruler = Some(ruler);
            }
        }
    }
    if total_strip_count > 0 && (overflow_count > 0 || !state.hidden_isotope_tracks.is_empty()) {
        let hidden_count = state.hidden_isotope_tracks.len();
        let label = if overflow_count > 0 && hidden_count > 0 {
            format!("+{overflow_count} more  ({hidden_count} hidden)  [pick…]")
        } else if overflow_count > 0 {
            format!("+{overflow_count} more  [pick…]")
        } else {
            format!("{hidden_count} hidden  [pick…]")
        };
        ui.horizontal(|ui| {
            ui.add_space(8.0);
            if ui
                .add(egui::Button::new(egui::RichText::new(label).small()).frame(false))
                .clicked()
            {
                open_picker = true;
            }
        });
    }
    if let Some(ruler) = dragged_ruler {
        draw_dragged_resonance_ruler(ui, &plot_response.transform, &ruler, state);
    }
    if open_picker {
        state.show_isotope_track_picker = !state.show_isotope_track_picker;
    }
}

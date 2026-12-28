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

use nereids_analysis::{Geometry, Selection as Target};

fn active_spectrum_selection(state: &AppState) -> Option<Target> {
    if !state.inspecting_map() {
        if state.guided_step == crate::state::GuidedStep::Results {
            let fit = state.pixel_fit_result.as_ref()?.report.as_ref()?;
            return Some(fit.selection.clone());
        }
        if let Some(roi) = state.selected_roi.and_then(|i| state.rois.get(i))
            && roi.y_end > roi.y_start
            && roi.x_end > roi.x_start
        {
            return Some(super::run::selected_region(state));
        }
    }
    state.display_pixel().map(|(y, x)| Target::Pixel(y, x))
}

pub(crate) fn selection_name(selection: &Target) -> String {
    match selection {
        Target::Pixel(y, x) => format!("Pixel ({y}, {x})"),
        Target::Region(rects) => match rects.as_slice() {
            [r] => format!(
                "Region y:{}-{} x:{}-{}",
                r.y_start,
                r.y_end.saturating_sub(1),
                r.x_start,
                r.x_end.saturating_sub(1)
            ),
            _ => format!("Union of {} regions", rects.len()),
        },
        Target::Map(_) => q::MAP.into(),
    }
}

pub(super) fn spectrum_panel(ui: &mut egui::Ui, state: &mut AppState) {
    let selection = active_spectrum_selection(state);

    let results = state.guided_step == crate::state::GuidedStep::Results;
    let single = results && !state.inspecting_map();
    let compact = !state.expert
        && matches!(selection, Some(Target::Pixel(..)))
        && ui.available_width() >= 680.;
    if !compact && !single {
        ui.horizontal(|ui| {
            ui.label("Selection:");
            ui.label(
                selection
                    .as_ref()
                    .map(selection_name)
                    .unwrap_or_else(|| "(none)".into()),
            );
            if state.expert
                && state.guided_step == crate::state::GuidedStep::Analyze
                && let Some(ref norm) = state.normalized
            {
                let shape = norm.transmission.shape();
                let height = shape[1];
                let width = shape[2];

                let mut y_val = state.selected_pixel.map_or(0, |(y, _)| y);
                let mut x_val = state.selected_pixel.map_or(0, |(_, x)| x);
                let pixel_mode = !matches!(selection, Some(Target::Region(_)));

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
            if crate::guided::normalize::exposure_hint(state).is_none() {
                ui.label("No normalized data available.");
            }
            return;
        }
    };

    let n_tof = norm.transmission.shape()[0];

    let selection = match active_spectrum_selection(state) {
        Some(selection) => selection,
        None => {
            ui.label(if single {
                "Stored selection unavailable."
            } else {
                "Select a pixel or ROI to view its spectrum."
            });
            return;
        }
    };

    let shape = norm.transmission.shape();
    if let Target::Pixel(y, x) = selection
        && (y >= shape[1] || x >= shape[2])
    {
        ui.label("Selected pixel is out of bounds. Click the image to select a new pixel.");
        return;
    }

    let fit = match selection {
        Target::Pixel(y, x) => selected_pixel_fit_result_for_overlay(state, y, x),
        _ => state.pixel_fit_result.clone(),
    }
    .and_then(|fit| fit.report)
    .filter(|r| selection == r.selection)
    .filter(|r| super::run::measured_axis(state).is_ok_and(|axis| axis == r.provenance.axis));
    let counts = |r: &nereids_analysis::FitReport| {
        r.provenance.settings.path == nereids_analysis::FitPath::Counts
    };
    let show_counts = fit
        .as_deref()
        .filter(|_| results)
        .map_or_else(|| display_as_counts(state), counts);
    let mut report = fit.as_deref().filter(|r| counts(r) == show_counts);
    // A map has a window and a detector scale even before its pixel report arrives.
    let mut source = report.map(|r| r.provenance.as_ref()).or_else(|| {
        let map = state.spatial_result.as_ref()?.report.as_ref()?;
        let p = map.provenance.as_ref();
        (state.inspecting_map() && super::run::measured_axis(state).ok()? == p.axis).then_some(p)
    });
    let mut energies = state.energies.as_deref();
    let saved;
    if let Some(p) = source {
        saved = nereids_analysis::result_energies(p).ok();
        match saved.as_deref() {
            Some(grid) if results && grid.len() == n_tof => energies = Some(grid),
            Some(grid)
                if energies.is_some_and(|e| {
                    e.len() == grid.len()
                        && e.iter().zip(grid).all(|(a, b)| a.to_bits() == b.to_bits())
                }) => {}
            _ => {
                report = None;
                source = None;
            }
        }
    }
    let window = source
        .filter(|_| results)
        .map_or(state.fit_energy_range, |p| {
            p.settings.spectrum.energy_range_ev
        });
    let geometry = source.map_or_else(|| state.fit_geometry(), |p| p.geometry);
    let Some((mut x_values, x_label)) =
        design::build_spectrum_x_axis(&design::SpectrumXAxisParams {
            axis: state.analyze_spectrum_axis,
            energies,
            spectrum_values: state.spectrum_values().map(|v| v.as_slice()),
            spectrum_unit: state.axis.unit,
            spectrum_kind: state.axis.kind,
            flight_path_m: geometry.flight_path_m.unwrap_or_default(),
            delay_us: geometry.time_zero_us.unwrap_or(f64::NAN),
            n_tof,
        })
    else {
        let reason = match state.analyze_spectrum_axis {
            SpectrumAxis::TofMicroseconds => "Check the flight path and time origin in Set up.",
            SpectrumAxis::EnergyEv => "Load and normalize data to see spectrum.",
        };
        ui.label(state.fit_path_requirement().unwrap_or(reason));
        return;
    };

    let n_plot = n_tof.min(x_values.len());
    if n_plot == 0 {
        return;
    }
    let observed = report.and_then(|r| r.counts.as_ref());
    if single && report.is_none() {
        ui.label("Current data only. The stored fit uses a different grid.");
    }
    use crate::guided::normalize::preview_spectrum;
    let live = || preview_spectrum(state, selection.clone());
    let (measured, counts_scale) = if results && let (Some(f), Some(r)) = (observed, report) {
        let mut sample: Vec<_> = f.sample.iter().map(|&v| v as f64).collect();
        let mut beam = f.scaled_open.clone();
        // Masked bins in a report hold placeholders, including both arms of a pair.
        let current = live();
        if let Err(e) = &current
            && e == crate::guided::normalize::CALCULATING
        {
            ui.label(e);
        }
        let current = current.ok();
        let raw = current
            .as_ref()
            .and_then(|d| d.counts.as_ref())
            .filter(|[a, b]| {
                r.residuals.values.iter().enumerate().all(|(i, v)| {
                    v.is_none()
                        || (a.get(i) == sample.get(i)
                            && b.get(i).copied() == f.open.get(i).map(|&n| n as f64))
                })
            });
        let ratio = r.provenance.exposure.map(|e| e.ratio());
        for (i, (a, b)) in sample.iter_mut().zip(&mut beam).enumerate() {
            if r.residuals.values.get(i).is_none_or(Option::is_none) {
                *a = raw.and_then(|v| v[0].get(i)).copied().unwrap_or(f64::NAN);
                *b = raw
                    .and_then(|v| v[1].get(i))
                    .zip(ratio)
                    .map_or(f64::NAN, |(x, k)| x * k);
            }
        }
        (sample, beam)
    } else if results && let Some(r) = report {
        // Raw residual = measured transmission minus prediction.
        let values: Vec<_> = r
            .predicted
            .iter()
            .zip(&r.residuals.values)
            .map(|(p, v)| v.map_or(f64::NAN, |d| p + d))
            .collect();
        if !values.iter().any(|x| x.is_finite()) {
            ui.label("Stored transmission observations unavailable.");
            return;
        }
        (values, vec![])
    } else {
        let data = match live() {
            Ok(d) => d,
            Err(e) => {
                ui.label(e);
                return;
            }
        };
        if show_counts {
            let Some([sample, open]) = &data.counts else {
                ui.label(q::RELOAD_COUNTS);
                return;
            };
            (
                sample.clone(),
                nereids_analysis::scaled_open(open, state.counts_charge_ratio()),
            )
        } else {
            if data.counts.is_none()
                && matches!(selection, Target::Region(_))
                && report.is_some_and(|r| r.provenance.exposure.is_some())
            {
                report = None;
            }
            if let Some(warning) = &data.region_warning {
                crate::guided::warning_label(ui, warning);
            }
            (data.plot_values(), vec![])
        }
    };
    // Select the same detector bins as the fit, then plot them at their fitted energies.
    let (start, fitted_geometry) = if let Some(r) = report {
        nereids_analysis::fit_geometries(r)
    } else {
        let scale = source.map_or(state.geometry, |p| {
            p.calibration.as_ref().map_or(p.geometry, |c| Geometry {
                time_zero_us: Some(c.time_zero_us),
                flight_path_m: Some(c.flight_path_m),
            })
        });
        (scale, scale)
    };
    let time_axis = (x_label == q::TIME_AXIS).then_some(fitted_geometry);
    let project = |e| {
        if start == fitted_geometry {
            return Some(e);
        }
        let time = nereids_analysis::detector_time(e, start)?;
        let x = nereids_analysis::energy_scale(fitted_geometry, true)
            .ok()?
            .energy_ev(time);
        x.is_finite().then_some(x)
    };
    let markers = window
        .filter(|_| x_label == q::ENERGY_AXIS)
        .map_or([None; 2], |(lo, hi)| [lo, hi].map(project));
    if x_label == q::ENERGY_AXIS
        && let Some(r) = report
    {
        let Ok(grid) = nereids_analysis::fitted_energies(r) else {
            ui.label(q::AXIS_UNAVAILABLE);
            return;
        };
        x_values = grid;
    }
    let palette = crate::theme::ThemeColors::from_ctx(ui.ctx());
    #[cfg(test)]
    ui.data_mut(|d| {
        d.insert_temp(
            egui::Id::new("samples"),
            (measured.clone(), counts_scale.clone()),
        )
    });
    let measured_points: PlotPoints = x_values
        .iter()
        .zip(&measured)
        .filter_map(|(&x, &y)| nereids_analysis::plot_point(x, y))
        .collect();
    let measured_points = Points::new(q::Series::Measured.name(), measured_points)
        .radius(1.4_f32)
        .color(palette.measured);

    let beam = design::build_fit_lines(
        palette.beam,
        &x_values[..n_plot],
        &counts_scale,
        1.0,
        q::Series::Beam,
    );

    let fitted = if show_counts {
        observed.map(|c| &c.expected_sample)
    } else {
        report.map(|r| &r.predicted)
    };
    if !results
        && state.pixel_fit_result.is_none()
        && let Some(r) = report
    {
        super::results::replay_warnings(ui, r);
    }
    let limits = window.and_then(|(lo, hi)| {
        let mut bounds = egui_plot::PlotBounds::NOTHING;
        for (i, (&x, &e)) in x_values.iter().zip(energies?).take(n_plot).enumerate() {
            if x.is_finite() && (lo..=hi).contains(&e) {
                bounds.extend_with_x(x);
                for y in [
                    measured.get(i),
                    counts_scale.get(i),
                    fitted.and_then(|f| f.get(i)),
                ]
                .into_iter()
                .flatten()
                {
                    if y.is_finite() {
                        bounds.extend_with_y(*y);
                    }
                }
            }
        }
        if !bounds.is_finite() {
            return None;
        }
        for x in markers.into_iter().flatten() {
            bounds.extend_with_x(x);
        }
        bounds.expand_x(if bounds.is_valid_x() {
            bounds.width() * 0.04
        } else {
            bounds.min()[0].abs().max(1.) * 0.01
        });
        bounds.expand_y(if bounds.is_valid_y() {
            bounds.height() * 0.08
        } else {
            bounds.min()[1].abs().max(1.) * 0.05
        });
        Some(bounds)
    });
    let fit_lines = design::build_fit_lines(
        palette.fit,
        &x_values[..n_plot],
        fitted.map_or(&[], Vec::as_slice),
        if show_counts { 1.8 } else { 1.25 },
        q::Series::Fit,
    );

    #[cfg(test)]
    ui.data_mut(|d| {
        d.insert_temp(egui::Id::new("spectrum markers"), (markers, time_axis));
        d.insert_temp(
            egui::Id::new("spectrum grid"),
            (x_values[0], n_plot, !fit_lines.is_empty()),
        )
    });
    let tof_marker_x = x_values
        .get(state.analyze_tof_slice_index.min(n_plot.saturating_sub(1)))
        .copied();

    let strip_height = crate::theme::size(ui, 18.);
    const MAX_VISIBLE_STRIPS: usize = 6;
    let mut strip_rows: Vec<TickRow<'_>> = Vec::new();
    if state.show_resonance_dips && (x_label == q::ENERGY_AXIS || time_axis.is_some()) {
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

    let range = (x_label, window, [geometry, start]);
    #[derive(Clone)]
    struct View {
        range: (&'static str, Option<(f64, f64)>, [Geometry; 2]),
        data: std::sync::Weak<crate::state::NormalizedData>,
        limits: Option<egui_plot::PlotBounds>,
        full: bool,
    }
    let view_id = egui::Id::new(("spectrum range", results));
    let data = std::sync::Arc::downgrade(norm);
    let previous = ui
        .data(|d| d.get_temp::<View>(view_id))
        .filter(|v| v.data.ptr_eq(&data));
    let mut full = previous.as_ref().is_some_and(|v| v.full);
    ui.horizontal_wrapped(|ui| {
        if limits.is_some()
            && ui
                .small_button(if full { "Fit window" } else { "Full range" })
                .clicked()
        {
            full = !full;
        }
        if compact
            && !single
            && let Target::Pixel(y, x) = selection
        {
            ui.strong(format!("Pixel ({y}, {x})"));
            ui.separator();
        }
        design::key(ui, palette.measured, q::Series::Measured);
        if !fit_lines.is_empty() {
            design::key(ui, palette.fit, q::Series::Fit);
        }
        if !beam.is_empty() {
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
        let mut graph = graph.id(view_id);
        if full || limits.is_none() {
            let mut finite = x_values[..n_plot].iter().copied().filter(|x| x.is_finite());
            if let Some(first) = finite.next() {
                graph = graph
                    .include_x(first)
                    .include_x(finite.next_back().unwrap_or(first));
            }
        }
        graph
            .height(plot_height)
            .x_axis_label(x_label)
            .y_axis_label(y_label)
            .show(ui, |plot_ui| {
                let old = previous.as_ref().filter(|v| v.full == full);
                let last = old.and_then(|v| v.limits);
                let reset = old.is_none_or(|v| v.range != range)
                    || last.is_some() != limits.is_some()
                    || last.is_some_and(|b| {
                        b.range_x() == plot_ui.plot_bounds().range_x()
                            && limits.is_some_and(|next| next.range_x() != b.range_x())
                    });
                if let Some(bounds) = limits.filter(|_| !full) {
                    if reset {
                        plot_ui.set_plot_bounds(bounds);
                    } else if last != limits {
                        plot_ui.set_plot_bounds_y(bounds.range_y());
                    }
                } else if reset || last != limits {
                    plot_ui.set_auto_bounds([reset || plot_ui.auto_bounds().x, true]);
                }
                plot_ui.points(measured_points);
                for ob in beam {
                    plot_ui.add(ob);
                }
                for fit in fit_lines {
                    plot_ui.add(fit);
                }

                if let Some(xv) = tof_marker_x {
                    plot_ui.add(design::Pattern(
                        VLine::new(q::Series::Bin.name(), xv).color(palette.time_bin),
                        q::Series::Bin.style(),
                    ));
                }

                for (series, x) in [q::Series::Minimum, q::Series::Maximum]
                    .into_iter()
                    .zip(markers)
                {
                    if let Some(x) = x {
                        plot_ui.add(design::Pattern(
                            VLine::new(series.name(), x).color(palette.fg2),
                            series.style(),
                        ));
                    }
                }
            })
    });
    full |= limits.is_some() && plot_response.response.double_clicked();
    let view = View {
        data,
        limits,
        full,
        range,
    };
    ui.data_mut(|d| d.insert_temp(view_id, view));
    #[cfg(test)]
    ui.data_mut(|d| {
        d.insert_temp(
            egui::Id::new("spectrum bounds"),
            *plot_response.transform.bounds(),
        )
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
                draw_aligned_tick_row(ui, slot, row, &plot_response.transform, time_axis)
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
        draw_dragged_resonance_ruler(ui, &plot_response.transform, &ruler, time_axis);
    }
    if open_picker {
        state.show_isotope_track_picker = !state.show_isotope_track_picker;
    }
}

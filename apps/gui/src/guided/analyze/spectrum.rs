use super::*;
pub(super) fn isotope_track_label(symbol: &str, a: u32) -> String {
    let bare_symbol = symbol.split_once('-').map_or(symbol, |(s, _)| s);
    format!("{}{}", superscript_u32(a), bare_symbol)
}

pub(super) fn compact_isotope_label_from_name(name: &str) -> String {
    if let Some((symbol, mass)) = name.split_once('-')
        && let Ok(a) = mass.parse::<u32>()
    {
        return format!("{}{}", superscript_u32(a), symbol);
    }
    name.to_string()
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
    if let Some(index) = state.selected_roi
        && let Some(&roi) = state.rois.get(index)
        && roi.y_end > roi.y_start
        && roi.x_end > roi.x_start
    {
        return Some(SpectrumSelection::Roi { index, roi });
    }

    state
        .selected_pixel
        .map(|(y, x)| SpectrumSelection::Pixel { y, x })
}

fn roi_mean_at(data: &ndarray::Array3<f64>, i: usize, roi: RoiSelection) -> f64 {
    let shape = data.shape();
    let y0 = roi.y_start.min(shape[1]);
    let y1 = roi.y_end.min(shape[1]);
    let x0 = roi.x_start.min(shape[2]);
    let x1 = roi.x_end.min(shape[2]);
    if y0 >= y1 || x0 >= x1 {
        return f64::NAN;
    }

    let mut sum = 0.0;
    let mut n = 0usize;
    for yy in y0..y1 {
        for xx in x0..x1 {
            let v = data[[i, yy, xx]];
            if v.is_finite() {
                sum += v;
                n += 1;
            }
        }
    }
    if n == 0 { f64::NAN } else { sum / n as f64 }
}

pub(super) fn region_transmission(
    state: &AppState,
    norm: &nereids_io::reduce::NormalizedData,
) -> Result<Vec<f64>, String> {
    let (_, h, w) = norm.transmission.dim();
    let mask = super::run::region_mask(state, h, w);
    let pixels = mask
        .indexed_iter()
        .filter_map(|(p, &masked)| (!masked).then_some(p))
        .collect::<Vec<_>>();
    let (mut values, _, missing) = super::run::region(state, norm, &pixels)?;
    for (value, excluded) in values.iter_mut().zip(missing) {
        if excluded {
            *value = f64::NAN;
        }
    }
    Ok(values)
}

pub(super) fn spectrum_panel(ui: &mut egui::Ui, state: &mut AppState) {
    let selection = active_spectrum_selection(state);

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
        if let Some(ref norm) = state.normalized {
            let shape = norm.transmission.shape();
            let height = shape[1];
            let width = shape[2];

            let mut y_val = state.selected_pixel.map_or(0, |(y, _)| y);
            let mut x_val = state.selected_pixel.map_or(0, |(_, x)| x);
            let pixel_mode = !matches!(selection, Some(SpectrumSelection::Roi { .. }));

            let y_changed = ui
                .add_enabled(
                    pixel_mode,
                    egui::DragValue::new(&mut y_val)
                        .prefix("y: ")
                        .range(0..=height.saturating_sub(1)),
                )
                .changed();
            let x_changed = ui
                .add_enabled(
                    pixel_mode,
                    egui::DragValue::new(&mut x_val)
                        .prefix("x: ")
                        .range(0..=width.saturating_sub(1)),
                )
                .changed();

            if y_changed || x_changed {
                state.selected_pixel = Some((y_val, x_val));
                state.selected_roi = None;
                state.clear_spectrum_fit();
            }
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            fit_info_button(ui, state);
        });
    });

    ui.horizontal(|ui| {
        ui.label("Axis:");
        ui.selectable_value(
            &mut state.analyze_spectrum_axis,
            SpectrumAxis::EnergyEv,
            "Energy (eV)",
        );
        ui.selectable_value(
            &mut state.analyze_spectrum_axis,
            SpectrumAxis::TofMicroseconds,
            "TOF (\u{03bc}s)",
        );
        ui.separator();
        ui.checkbox(&mut state.show_resonance_dips, "Resonance tracks");
    });

    let norm = match state.normalized {
        Some(ref n) => n,
        None => {
            ui.label("No normalized data available.");
            return;
        }
    };

    let n_tof = norm.transmission.shape()[0];

    let Some((x_values, x_label)) = design::build_spectrum_x_axis(&design::SpectrumXAxisParams {
        axis: state.analyze_spectrum_axis,
        energies: state.energies.as_deref(),
        spectrum_values: state.spectrum_values.as_ref().map(|v| v.as_slice()),
        spectrum_unit: state.spectrum_unit,
        spectrum_kind: state.spectrum_kind,
        flight_path_m: state.beamline.flight_path_m,
        delay_us: state.beamline.delay_us,
        n_tof,
    }) else {
        ui.label("Load and normalize data to see spectrum.");
        return;
    };

    let selection = match selection {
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

    let n_plot = n_tof.min(x_values.len());
    if n_plot == 0 {
        return;
    }

    let show_counts = display_as_counts(state);

    let observed = state
        .counts_pixel
        .as_ref()
        .and(state.counts_observed.as_ref());
    let counts_scale: Vec<f64> = if show_counts {
        let ob = state.open_beam_data.as_ref().unwrap();
        let c = state.counts_charge_ratio();
        (0..n_plot)
            .map(|i| match selection {
                _ if let Some(data) = observed => c * data.open[i] as f64,
                SpectrumSelection::Pixel { y, x } => c * ob[[i, y, x]],
                SpectrumSelection::Roi { roi, .. } => c * roi_mean_at(ob, i, roi),
            })
            .collect()
    } else {
        Vec::new()
    };

    let measured_points: PlotPoints = if show_counts {
        let sample = state.sample_data.as_ref().unwrap();
        (0..n_plot)
            .filter(|&i| x_values[i].is_finite())
            .map(|i| {
                let y_value = match selection {
                    _ if let Some(data) = observed => data.sample[i] as f64,
                    SpectrumSelection::Pixel { y, x } => sample[[i, y, x]],
                    SpectrumSelection::Roi { roi, .. } => roi_mean_at(sample, i, roi),
                };
                [x_values[i], y_value]
            })
            .collect()
    } else {
        let region = match selection {
            SpectrumSelection::Roi { .. } => match region_transmission(state, norm) {
                Ok(values) => Some(values),
                Err(error) => {
                    ui.label(error);
                    return;
                }
            },
            _ => None,
        };
        (0..n_plot)
            .filter(|&i| x_values[i].is_finite())
            .map(|i| {
                let y_value = match selection {
                    SpectrumSelection::Pixel { y, x } => norm.transmission[[i, y, x]],
                    SpectrumSelection::Roi { .. } => region.as_ref().unwrap()[i],
                };
                [x_values[i], y_value]
            })
            .collect()
    };
    let measured_points = Points::new("Measured", measured_points)
        .radius(1.4_f32)
        .color(crate::theme::semantic::RED);

    let ob_line = if show_counts {
        let pts: PlotPoints = (0..n_plot)
            .filter(|&i| x_values[i].is_finite())
            .map(|i| [x_values[i], counts_scale[i]])
            .collect();
        Some(Line::new("c \u{00B7} OB", pts))
    } else {
        None
    };

    let fit_result_for_overlay = match selection {
        SpectrumSelection::Pixel { y, x } => selected_pixel_fit_result_for_overlay(state, y, x),
        SpectrumSelection::Roi { .. } => state.pixel_fit_result.clone(),
    };
    let fit_line = if show_counts {
        let fitted = state.counts_pixel.as_ref().or_else(|| match selection {
            SpectrumSelection::Pixel { y, x } => state
                .counts_spatial
                .as_ref()?
                .get((y, x))?
                .as_ref()?
                .as_ref()
                .ok(),
            SpectrumSelection::Roi { .. } => None,
        });
        fitted.map(|fit| {
            Line::new(
                "Fitted sample",
                x_values
                    .iter()
                    .zip(&fit.expected_sample)
                    .map(|(&x, &s)| [x, s])
                    .collect::<PlotPoints>(),
            )
        })
    } else {
        fit_result_for_overlay
            .as_ref()
            .and_then(|result| design::build_fit_line(state, result, &x_values, n_plot))
    };

    let tof_marker_x = x_values
        .get(state.analyze_tof_slice_index.min(n_plot.saturating_sub(1)))
        .copied();

    const STRIP_HEIGHT: f32 = 18.0;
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
                    color: design::isotope_dot_color(&entry.symbol),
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
                            color: design::isotope_dot_color(&member.symbol),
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
        STRIP_HEIGHT + 4.0
    } else {
        0.0
    };
    let strips_total_height = if n_strips > 0 || footer_height > 0.0 {
        (n_strips as f32) * STRIP_HEIGHT + 4.0 + footer_height
    } else {
        0.0
    };

    let plot_height = (ui.available_height() - 20.0 - strips_total_height).max(0.0);

    let y_label = if show_counts {
        "Counts"
    } else {
        "Transmission"
    };
    let plot_response = Plot::new("spectrum_plot")
        .height(plot_height)
        .x_axis_label(x_label)
        .y_axis_label(y_label)
        .legend(egui_plot::Legend::default().position(Corner::RightBottom))
        .link_axis("analyze_xaxis", [true, false])
        .show(ui, |plot_ui| {
            plot_ui.points(measured_points);
            if let Some(ob) = ob_line {
                plot_ui.line(ob);
            }
            if let Some(fit) = fit_line {
                plot_ui.line(fit);
            }

            if let Some(xv) = tof_marker_x {
                plot_ui.vline(
                    VLine::new("TOF position", xv)
                        .color(egui::Color32::from_rgb(255, 165, 0))
                        .style(egui_plot::LineStyle::dashed_dense()),
                );
            }

            if state.analyze_spectrum_axis == SpectrumAxis::EnergyEv
                && let Some((min_ev, max_ev)) = state.fit_energy_range
            {
                let style = egui_plot::LineStyle::dashed_dense();
                let colour = egui::Color32::from_rgb(160, 160, 160);
                plot_ui.vline(VLine::new("Fit min", min_ev).color(colour).style(style));
                plot_ui.vline(VLine::new("Fit max", max_ev).color(colour).style(style));
            }
        });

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

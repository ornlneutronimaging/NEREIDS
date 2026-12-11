use super::*;
fn image_tool_strip(ui: &mut egui::Ui, state: &mut AppState, center: ImageToolStripCenter) {
    ui.horizontal(|ui| {
        let has_sel = state.selected_roi.is_some_and(|i| i < state.rois.len());
        if ui
            .add_enabled(has_sel, egui::Button::new("⌫"))
            .on_hover_text("Delete selected ROI")
            .clicked()
            && let Some(idx) = state.selected_roi
            && idx < state.rois.len()
        {
            state.log_provenance(
                crate::state::ProvenanceEventKind::ConfigChanged,
                format!("ROI #{} deleted", idx + 1),
            );
            state.rois.remove(idx);
            state.selected_roi = match state.selected_roi {
                Some(s) if s == idx => None,
                Some(s) if s > idx => Some(s - 1),
                other => other,
            };
            state.clear_analyze_downstream();
        }

        if ui
            .add_enabled(!state.rois.is_empty(), egui::Button::new("⊘"))
            .on_hover_text("Clear all ROIs")
            .clicked()
        {
            let n = state.rois.len();
            state.log_provenance(
                crate::state::ProvenanceEventKind::ConfigChanged,
                format!("Cleared all {n} ROIs"),
            );
            state.rois.clear();
            state.selected_roi = None;
            state.clear_analyze_downstream();
        }

        ui.separator();

        match center {
            ImageToolStripCenter::None => {}
            ImageToolStripCenter::Tof { n_bins } => {
                let slider_width = (ui.available_width() - 118.0).clamp(180.0, 360.0);
                let slider = egui::Slider::new(
                    &mut state.analyze_tof_slice_index,
                    0..=n_bins.saturating_sub(1),
                )
                .show_value(true);
                ui.add_sized([slider_width, 18.0], slider)
                    .on_hover_text("TOF slice shown in the image");
            }
            ImageToolStripCenter::Isotope { labels } => {
                let n_isotopes = labels.len();
                if n_isotopes > 1 {
                    let idx = state.map_display_isotope.min(n_isotopes - 1);
                    let current = labels.get(idx).map(String::as_str).unwrap_or("?");
                    egui::ComboBox::from_id_salt("isotope_map_select")
                        .selected_text(current)
                        .width(88.0)
                        .show_ui(ui, |ui| {
                            for (i, name) in labels.iter().enumerate() {
                                ui.selectable_value(&mut state.map_display_isotope, i, name);
                            }
                        })
                        .response
                        .on_hover_text("Density map isotope");
                }
            }
        }

        ui.separator();
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            run_action_buttons(ui, state);
        });
    });
}

/// Display the spatial result or preview image with pixel and region selection.
pub(super) fn image_panel(ui: &mut egui::Ui, state: &mut AppState) {
    if let Some(ref result) = state.spatial_result {
        let n_isotopes = result.density_maps.len();
        if n_isotopes == 0 {
            ui.label("No density maps available.");
            return;
        }

        let idx = state.map_display_isotope.min(n_isotopes - 1);
        let isotope_labels = result
            .isotope_labels
            .iter()
            .map(|s| compact_isotope_label_from_name(s))
            .collect();

        let (clicked, image_rect) = show_colormapped_image_with_roi(
            ui,
            &result.density_maps[idx],
            &result.isotope_labels[idx],
            crate::state::Colormap::Viridis,
            &state.rois,
            if state.selected_roi.is_some() {
                None
            } else {
                state.selected_pixel
            },
        );
        image_color_bar(
            ui,
            &result.density_maps[idx],
            crate::state::Colormap::Viridis,
            image_rect.width(),
        );
        image_tool_strip(
            ui,
            state,
            ImageToolStripCenter::Isotope {
                labels: isotope_labels,
            },
        );
        if let Some((y, x)) = clicked {
            state.selected_pixel = Some((y, x));
            state.selected_roi = None;
            state.pixel_fit_result = None;
            state.residuals_cache = None;
            state.last_fit_feedback = None;
        }
    } else if let Some(ref norm) = state.normalized {
        let n_tof = norm.transmission.shape()[0];
        if n_tof == 0 {
            ui.label("(no data)");
        } else {
            if state.analyze_tof_slice_index >= n_tof {
                state.analyze_tof_slice_index = n_tof - 1;
            }

            let show_counts = display_as_counts(state);
            let (label, slice) = if show_counts {
                let s = state
                    .sample_data
                    .as_ref()
                    .unwrap()
                    .index_axis(Axis(0), state.analyze_tof_slice_index)
                    .to_owned();
                ("Sample counts (TOF slice):", s)
            } else {
                let s = norm
                    .transmission
                    .index_axis(Axis(0), state.analyze_tof_slice_index)
                    .to_owned();
                ("Transmission (TOF slice):", s)
            };
            ui.label(label);

            let sel_roi = state.selected_roi;
            let sel_px = if sel_roi.is_some() {
                None
            } else {
                state.selected_pixel
            };
            let (editor_result, image_rect) = show_image_with_roi_editor(
                ui,
                &slice,
                label,
                crate::state::Colormap::Viridis,
                &state.rois,
                sel_roi,
                sel_px,
            );
            apply_roi_editor_result(state, editor_result);
            image_color_bar(
                ui,
                &slice,
                crate::state::Colormap::Viridis,
                image_rect.width(),
            );
            image_tool_strip(ui, state, ImageToolStripCenter::Tof { n_bins: n_tof });
        }
    } else if let Some(ref preview) = state.preview_image {
        ui.label("Preview (summed counts):");
        let sel_roi = state.selected_roi;
        let sel_px = if sel_roi.is_some() {
            None
        } else {
            state.selected_pixel
        };
        let (editor_result, image_rect) = show_image_with_roi_editor(
            ui,
            preview,
            "Preview (summed counts):",
            crate::state::Colormap::Viridis,
            &state.rois,
            sel_roi,
            sel_px,
        );
        image_color_bar(
            ui,
            preview,
            crate::state::Colormap::Viridis,
            image_rect.width(),
        );
        image_tool_strip(ui, state, ImageToolStripCenter::None);
        apply_roi_editor_result(state, editor_result);
    } else {
        ui.label("Load and normalize data to see preview.");
    }

    ui.add_space(8.0);
    ui.separator();
    let fit_controls_height = (ui.available_height() - 4.0).max(120.0);
    egui::ScrollArea::vertical()
        .id_salt("analyze_image_fit_controls")
        .max_height(fit_controls_height)
        .show(ui, |ui| fit_controls(ui, state, fit_controls_height));
}

fn image_color_bar(
    ui: &mut egui::Ui,
    data: &ndarray::Array2<f64>,
    colormap: crate::state::Colormap,
    target_width: f32,
) {
    let width = target_width.min(ui.available_width()).max(96.0).round();
    if !width.is_finite() {
        return;
    }
    let (vmin, vmax) = data_range(data);
    let (response, painter) = ui.allocate_painter(egui::vec2(width, 10.0), egui::Sense::hover());
    let steps = 96;
    for i in 0..steps {
        let t0 = i as f32 / steps as f32;
        let t1 = (i + 1) as f32 / steps as f32;
        let (r, g, b) = apply_colormap(colormap, t0 as f64);
        let x0 = response.rect.left() + t0 * response.rect.width();
        let x1 = response.rect.left() + t1 * response.rect.width();
        painter.rect_filled(
            egui::Rect::from_min_max(
                egui::pos2(x0, response.rect.top()),
                egui::pos2(x1, response.rect.bottom()),
            ),
            0.0,
            egui::Color32::from_rgb(r, g, b),
        );
    }
    painter.rect_stroke(
        response.rect,
        0.0,
        egui::Stroke::new(1.0_f32, ui.visuals().widgets.noninteractive.bg_stroke.color),
        egui::StrokeKind::Inside,
    );
    ui.horizontal(|ui| {
        ui.label(egui::RichText::new(format_value(vmin)).small().weak());
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(egui::RichText::new(format_value(vmax)).small().weak());
        });
    });
}

fn format_value(value: f64) -> String {
    if !value.is_finite() {
        "NaN".to_string()
    } else if value.abs() >= 1.0e4 || (value != 0.0 && value.abs() < 1.0e-3) {
        format!("{value:.3e}")
    } else {
        format!("{value:.4}")
    }
}

/// Apply the result of the ROI editor interaction to the state.
fn apply_roi_editor_result(state: &mut AppState, result: RoiEditorResult) {
    match result {
        RoiEditorResult::DrawnNew(roi) => {
            state.rois.push(roi);
            state.selected_roi = Some(state.rois.len() - 1);
            state.clear_analyze_downstream();
            state.log_provenance(
                crate::state::ProvenanceEventKind::ConfigChanged,
                format!(
                    "ROI #{} drawn: y=[{}, {}] x=[{}, {}]",
                    state.rois.len(),
                    roi.y_start,
                    roi.y_end,
                    roi.x_start,
                    roi.x_end,
                ),
            );
        }
        RoiEditorResult::Moved { index, new_roi } => {
            if index < state.rois.len() {
                state.rois[index] = new_roi;
                state.clear_analyze_downstream();
                state.selected_roi = Some(index);
                state.log_provenance(
                    crate::state::ProvenanceEventKind::ConfigChanged,
                    format!(
                        "ROI #{} moved: y=[{}, {}] x=[{}, {}]",
                        index + 1,
                        new_roi.y_start,
                        new_roi.y_end,
                        new_roi.x_start,
                        new_roi.x_end,
                    ),
                );
            }
        }
        RoiEditorResult::Moving { index, new_roi } => {
            if index < state.rois.len() {
                state.rois[index] = new_roi;
                state.selected_roi = Some(index);
                state.pixel_fit_result = None;
                state.residuals_cache = None;
                state.last_fit_feedback = None;
                state.show_analyze_fit_info = false;
            }
        }
        RoiEditorResult::Selected(idx) => {
            state.selected_roi = Some(idx);
            state.pixel_fit_result = None;
            state.residuals_cache = None;
            state.last_fit_feedback = None;
            state.show_analyze_fit_info = false;
        }
        RoiEditorResult::Deselected => {
            state.selected_roi = None;
        }
        RoiEditorResult::ClickedPixel(y, x) => {
            state.selected_pixel = Some((y, x));
            state.selected_roi = None;
            state.pixel_fit_result = None;
            state.residuals_cache = None;
            state.last_fit_feedback = None;
        }
        RoiEditorResult::None => {}
    }
}

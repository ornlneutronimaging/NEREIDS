use super::*;
use crate::quantity as q;
pub(super) fn selection_hint(ui: &mut egui::Ui, state: &AppState) {
    use crate::notice::Action;
    let refit = matches!(
        state
            .notices
            .visible(state.guided_step)
            .and_then(|n| n.action),
        Some(Action::Fit(_) | Action::Refit)
    );
    if fit_blocked(state, state.target) != Some(DRAW_REGION)
        && !(refit && crate::edits::refit_blocked(state) == Some(DRAW_REGION))
    {
        ui.label("Click a pixel or Shift-drag on the image to select a region.");
    }
}

pub(super) fn image_tool_strip(
    ui: &mut egui::Ui,
    state: &mut AppState,
    center: ImageToolStripCenter,
) {
    ui.horizontal_wrapped(|ui| {
        if !state.rois.is_empty() {
            ui.label(crate::widgets::image_view::region_state(state.selected_roi));
            let has_sel = state.selected_roi.is_some_and(|i| i < state.rois.len());
            if crate::theme::control(ui, has_sel, egui::Button::new("Delete region"))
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
                state.settings_changed();
            }

            if crate::theme::control(
                ui,
                !state.rois.is_empty(),
                egui::Button::new("Clear regions"),
            )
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
                state.settings_changed();
            }

            ui.separator();
        }
        if !state.expert {
            return;
        }
        match center {
            ImageToolStripCenter::None => {}
            ImageToolStripCenter::Tof { n_bins } => {
                let bins = 0..=n_bins.saturating_sub(1);
                design::field(ui, "Time bin", "", "", |ui| {
                    ui.spacing_mut().slider_width = (ui.available_width() - 74.).clamp(55., 360.);
                    let slider =
                        egui::Slider::new(&mut state.analyze_tof_slice_index, bins.clone())
                            .show_value(false);
                    let r = ui.add(slider);
                    let index = ui.add(
                        q::NUMBER
                            .input(&mut state.analyze_tof_slice_index)
                            .range(bins),
                    );
                    ui.ctx()
                        .accesskit_node_builder(index.id, |n| n.set_label(q::BIN_INDEX));
                    r
                })
                .on_hover_text(format!("Selected {} slice", q::FLIGHT_TIME));
            }
        }
    });
}

/// Display the spatial result or preview image with pixel and region selection.
pub(super) fn image_panel(ui: &mut egui::Ui, state: &mut AppState) -> Option<ImageToolStripCenter> {
    if let Some(ref norm) = state.normalized {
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
                (q::SAMPLE_BIN, s)
            } else {
                let s = norm
                    .transmission
                    .index_axis(Axis(0), state.analyze_tof_slice_index)
                    .to_owned();
                (q::TRANSMISSION_BIN, s)
            };
            if ui.available_width() < 250. && crate::theme::settings(ui.ctx()).size.scale() > 1. {
                ui.label(if show_counts {
                    q::COUNTS
                } else {
                    q::TRANSMISSION
                })
                .on_hover_text(label);
            } else {
                ui.label(label);
            }
            let reserve = if state.expert || !state.rois.is_empty() {
                80.
            } else {
                44.
            };
            let height = (ui.available_height() - reserve).max(120.);

            let sel_roi = state.selected_roi;
            let sel_px = if sel_roi.is_some() {
                None
            } else {
                state.selected_pixel
            };
            let (editor_result, image_rect) = ui
                .allocate_ui(egui::vec2(ui.available_width(), height), |ui| {
                    show_image_with_roi_editor(
                        ui,
                        &slice,
                        label,
                        crate::state::Colormap::Viridis,
                        &state.rois,
                        sel_roi,
                        sel_px,
                    )
                })
                .inner;
            apply_roi_editor_result(state, editor_result);
            image_color_bar(
                ui,
                &slice,
                crate::state::Colormap::Viridis,
                image_rect.width(),
            );
            return Some(ImageToolStripCenter::Tof { n_bins: n_tof });
        }
    } else if let Some(ref preview) = state.preview_image {
        ui.label(q::SUMMED);
        let sel_roi = state.selected_roi;
        let sel_px = if sel_roi.is_some() {
            None
        } else {
            state.selected_pixel
        };
        let (editor_result, image_rect) = show_image_with_roi_editor(
            ui,
            preview,
            q::SUMMED,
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
        apply_roi_editor_result(state, editor_result);
        return Some(ImageToolStripCenter::None);
    } else {
        ui.label("Load and normalize data to see preview.");
    }
    None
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
            crate::theme::map_color((r, g, b)),
        );
    }
    painter.rect_stroke(
        response.rect,
        0.0,
        egui::Stroke::new(1.0_f32, ui.visuals().widgets.noninteractive.bg_stroke.color),
        egui::StrokeKind::Inside,
    );
    ui.allocate_ui_with_layout(
        egui::vec2(width, 16.),
        egui::Layout::left_to_right(egui::Align::Center),
        |ui| {
            ui.label(egui::RichText::new(q::NUMBER.value(vmin)).small().weak());
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(egui::RichText::new(q::NUMBER.value(vmax)).small().weak());
            });
        },
    );
}

/// Apply the result of the ROI editor interaction to the state.
fn apply_roi_editor_result(state: &mut AppState, result: RoiEditorResult) {
    match result {
        RoiEditorResult::DrawnNew(roi) => {
            if state.target != Selection::Map {
                state.target = Selection::Region;
            }
            state.rois.push(roi);
            state.selected_roi = Some(state.rois.len() - 1);
            state.settings_changed();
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
                state.settings_changed();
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
                state.settings_changed();
            }
        }
        RoiEditorResult::Selected(idx) => {
            state.selected_roi = Some(idx);
            state.settings_changed();
        }
        RoiEditorResult::Deselected => {
            state.selected_roi = None;
            state.settings_changed();
        }
        RoiEditorResult::ClickedPixel(y, x) => {
            state.selected_pixel = Some((y, x));
            state.selected_roi = None;
            state.settings_changed();
        }
        RoiEditorResult::None => {}
    }
}

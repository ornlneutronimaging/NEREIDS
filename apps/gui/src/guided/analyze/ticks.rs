use super::*;
use crate::quantity as q;
pub(super) fn draw_aligned_tick_row(
    ui: &mut egui::Ui,
    row_index: usize,
    row: &TickRow<'_>,
    transform: &PlotTransform,
    state: &AppState,
) -> Option<DraggedResonanceRuler> {
    let strip_height = crate::theme::size(ui, 18.);

    let available_width = ui.available_width();
    let (response, painter) = ui.allocate_painter(
        egui::vec2(available_width, strip_height),
        egui::Sense::drag(),
    );
    response.widget_info(|| {
        egui::WidgetInfo::labeled(
            egui::WidgetType::Other,
            response.enabled(),
            format!("{} · {}", row.label, q::MARKERS),
        )
    });
    let plot_frame = *transform.frame();
    let track_left = plot_frame.left().max(response.rect.left());
    let track_right = plot_frame.right().min(response.rect.right());
    if track_right <= track_left {
        return None;
    }

    let track_rect = egui::Rect::from_min_max(
        egui::pos2(track_left, response.rect.top() + 2.0),
        egui::pos2(track_right, response.rect.bottom() - 2.0),
    );
    painter.rect_stroke(
        track_rect,
        2.0,
        egui::Stroke::new(1.0_f32, ui.visuals().widgets.noninteractive.bg_stroke.color),
        egui::StrokeKind::Inside,
    );

    let bounds = transform.bounds();
    let x_lo = bounds.min()[0];
    let x_hi = bounds.max()[0];
    if !x_lo.is_finite() || !x_hi.is_finite() || x_lo >= x_hi {
        return None;
    }

    let mut candidates = Vec::new();
    for range in row.data.ranges.iter().filter(|r| r.resolved) {
        for lg in &range.l_groups {
            for res in &lg.resonances {
                let Some(x) = design::resonance_energy_to_axis(
                    res.energy,
                    state.analyze_spectrum_axis,
                    state.axis.unit,
                    state.geometry.flight_path_m.unwrap_or_default(),
                    state.geometry.time_zero_us.unwrap_or(f64::NAN),
                ) else {
                    continue;
                };
                if x < x_lo || x > x_hi {
                    continue;
                }
                let x_pos = transform
                    .position_from_point_x(x)
                    .clamp(track_rect.left(), track_rect.right());
                candidates.push(TickCandidate {
                    axis_x: x,
                    energy_ev: res.energy,
                    x_pos,
                });
                painter.line_segment(
                    [
                        egui::pos2(x_pos, track_rect.top()),
                        egui::pos2(x_pos, track_rect.bottom()),
                    ],
                    egui::Stroke::new(1.0_f32, row.color),
                );
            }
        }
    }

    let label_right = (track_left - 6.0).max(response.rect.left());
    if label_right > response.rect.left() + 18.0 {
        let label_rect = egui::Rect::from_min_max(
            egui::pos2(response.rect.left(), response.rect.top()),
            egui::pos2(label_right, response.rect.bottom()),
        );
        painter.circle_filled(
            egui::pos2(label_rect.left() + 7.0, label_rect.center().y),
            3.0,
            row.color,
        );
        painter.text(
            egui::pos2(label_rect.left() + 14.0, label_rect.center().y),
            egui::Align2::LEFT_CENTER,
            &row.label,
            egui::FontId::proportional(crate::theme::size(ui, 12.0)),
            ui.visuals().text_color(),
        );
    }
    let response = response.on_hover_text(format!(
        "{} · {} #{}\nDrag a tick upward to compare it against the spectrum",
        row.label,
        q::MARKERS,
        row_index + 1
    ));
    dragged_resonance_from_response(ui, response, &candidates, row)
}

fn dragged_resonance_from_response(
    ui: &mut egui::Ui,
    response: egui::Response,
    candidates: &[TickCandidate],
    row: &TickRow<'_>,
) -> Option<DraggedResonanceRuler> {
    let drag_key = egui::Id::new("analyze_dragged_resonance_ruler");

    if response.drag_started()
        && let Some(pointer) = response.interact_pointer_pos()
        && let Some(candidate) = candidates
            .iter()
            .min_by(|a, b| {
                (a.x_pos - pointer.x)
                    .abs()
                    .total_cmp(&(b.x_pos - pointer.x).abs())
            })
            .filter(|candidate| (candidate.x_pos - pointer.x).abs() <= 12.0)
    {
        ui.data_mut(|data| {
            data.insert_temp(
                drag_key,
                DraggedResonanceRuler {
                    label: row.label.clone(),
                    color: row.color,
                    axis_x: candidate.axis_x,
                    energy_ev: candidate.energy_ev,
                },
            );
        });
    }

    if response.drag_stopped() {
        ui.data_mut(|data| data.remove::<DraggedResonanceRuler>(drag_key));
        return None;
    }

    if response.dragged() {
        return ui.data(|data| data.get_temp::<DraggedResonanceRuler>(drag_key));
    }

    None
}

pub(super) fn draw_dragged_resonance_ruler(
    ui: &egui::Ui,
    transform: &PlotTransform,
    ruler: &DraggedResonanceRuler,
    state: &AppState,
) {
    let frame = *transform.frame();
    let x = transform
        .position_from_point_x(ruler.axis_x)
        .clamp(frame.left(), frame.right());
    let pointer_y = ui
        .input(|i| i.pointer.hover_pos())
        .map_or(frame.top() + 14.0, |pos| {
            pos.y.clamp(frame.top() + 14.0, frame.bottom() - 14.0)
        });
    let label = match state.analyze_spectrum_axis {
        SpectrumAxis::EnergyEv => {
            format!("{}  {}", ruler.label, q::ENERGY.with_unit(ruler.energy_ev))
        }
        SpectrumAxis::TofMicroseconds => {
            format!(
                "{}  {} ({})",
                ruler.label,
                q::ORIGIN.with_unit(ruler.axis_x),
                q::ENERGY.with_unit(ruler.energy_ev)
            )
        }
    };

    let painter = ui.ctx().layer_painter(egui::LayerId::new(
        egui::Order::Foreground,
        egui::Id::new("analyze_dragged_resonance_ruler_layer"),
    ));
    painter.line_segment(
        [egui::pos2(x, frame.top()), egui::pos2(x, frame.bottom())],
        egui::Stroke::new(2.0_f32, ruler.color),
    );
    painter.text(
        egui::pos2(x + 6.0, pointer_y),
        egui::Align2::LEFT_CENTER,
        label,
        egui::FontId::proportional(crate::theme::size(ui, 12.0)),
        ui.visuals().text_color(),
    );
}

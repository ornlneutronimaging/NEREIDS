//! Shared image viewer widget: colormapped 2D array display with click-to-select.
//!
//! Also provides an interactive ROI editor variant (`show_image_with_roi_editor`)
//! that supports drag-to-draw rectangle ROI on the image.

use crate::state::{Colormap, RoiSelection};

/// Minimum colormap span before the image is treated as uniform.
const COLORMAP_RANGE_EPSILON: f64 = 1e-30;

/// Cached GPU texture to avoid per-frame pixel generation and re-upload.
///
/// Stored in egui per-Id temp data, keyed by texture name.
/// Temporary preview slices may reuse an address with different values.
#[derive(Clone)]
struct CachedTexture {
    key: u64,
    report: std::sync::Weak<nereids_analysis::MapReport>,
    handle: egui::TextureHandle,
}

/// Combine cache-key parts into a single u64 via FNV-1a-like mixing.
fn cache_key(parts: &[usize]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &p in parts {
        h ^= p as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Result of an ROI editor interaction this frame.
pub(crate) enum RoiEditorResult {
    /// No interaction this frame.
    None,
    /// User finished drawing a new ROI rectangle.
    DrawnNew(RoiSelection),
    /// User finished moving an existing ROI to a new position.
    Moved { index: usize, new_roi: RoiSelection },
    /// User is moving an existing ROI; update dependent views without logging.
    Moving { index: usize, new_roi: RoiSelection },
    /// User clicked on an existing ROI to select it.
    Selected(usize),
    /// User clicked on empty space, deselecting the current ROI.
    Deselected,
    /// User clicked on empty space with no ROI selected — pixel selection.
    ClickedPixel(usize, usize),
}

/// Transient drag state, stored in egui per-widget temp memory.
#[derive(Clone, Copy)]
enum RoiDragMode {
    /// Drawing a new ROI from an origin pixel.
    DrawNew { origin_y: usize, origin_x: usize },
    /// Moving an existing ROI (index, grab pixel, original ROI).
    MoveExisting {
        index: usize,
        grab_y: usize,
        grab_x: usize,
        orig: RoiSelection,
    },
}

pub(crate) fn show_preview(ui: &mut egui::Ui, data: &ndarray::Array2<f64>, label: &str) {
    if data.is_empty() {
        ui.label("(empty image)");
        return;
    }
    let (response, _, _) = prepare_image_painter(
        ui,
        data,
        label,
        Colormap::Viridis,
        egui::Sense::hover(),
        None,
    );
    response.widget_info(|| {
        egui::WidgetInfo::labeled(egui::WidgetType::Image, response.enabled(), label)
    });
}

/// Display a colormapped image with ROI overlays and optional pixel marker.
///
/// Returns `(clicked_pixel, image_rect)`.
pub(crate) fn show_colormapped_image_with_roi(
    ui: &mut egui::Ui,
    data: &ndarray::Array2<f64>,
    tex_id: &str,
    colormap: Colormap,
    map: &crate::fit_display::MapDisplay,
    selected_pixel: Option<(usize, usize)>,
    rois: &[RoiSelection],
) -> (Option<(usize, usize)>, egui::Rect) {
    let (height, width) = (data.shape()[0], data.shape()[1]);
    if width == 0 || height == 0 {
        ui.label("(empty image)");
        return (None, egui::Rect::NOTHING);
    }

    let (response, painter, image_rect) =
        prepare_image_painter(ui, data, tex_id, colormap, egui::Sense::click(), Some(map));

    response.widget_info(|| {
        egui::WidgetInfo::labeled(egui::WidgetType::Button, response.enabled(), tex_id)
    });
    if let Some((y, x)) = selected_pixel {
        let word = pixel_word(status_color(map, y, x));
        ui.ctx().accesskit_node_builder(response.id, |node| {
            node.set_value(format!("Pixel ({y}, {x}) · {word}"))
        });
    }
    if response.hovered()
        && let Some(pos) = ui.input(|i| i.pointer.hover_pos())
    {
        let (y, x) = screen_to_pixel(pos, image_rect, (height, width));
        response.clone().on_hover_text(format!(
            "Pixel ({y}, {x}) · {}",
            pixel_word(status_color(map, y, x))
        ));
    }
    for roi in rois {
        draw_roi_overlay(&painter, image_rect, (height, width), roi);
    }
    if let Some((py, px)) = selected_pixel {
        draw_pixel_marker(&painter, image_rect, (height, width), py, px);
    }

    if response.clicked() {
        let pos = response
            .interact_pointer_pos()
            .unwrap_or(image_rect.center());
        let (py, px) = screen_to_pixel(pos, image_rect, (height, width));
        return (Some((py, px)), image_rect);
    }

    (None, image_rect)
}

/// Display the image with interactive rectangular region selection and editing.
pub(crate) fn show_image_with_roi_editor(
    ui: &mut egui::Ui,
    data: &ndarray::Array2<f64>,
    tex_id: &str,
    colormap: Colormap,
    rois: &[RoiSelection],
    selected_roi: Option<usize>,
    selected_pixel: Option<(usize, usize)>,
) -> (RoiEditorResult, egui::Rect) {
    let (height, width) = (data.shape()[0], data.shape()[1]);
    if width == 0 || height == 0 {
        ui.label("(empty image)");
        return (RoiEditorResult::None, egui::Rect::NOTHING);
    }

    let (response, painter, image_rect) = prepare_image_painter(
        ui,
        data,
        tex_id,
        colormap,
        egui::Sense::click_and_drag(),
        None,
    );

    response.widget_info(|| {
        egui::WidgetInfo::labeled(egui::WidgetType::Button, response.enabled(), tex_id)
    });
    let dims = (height, width);
    if !rois.is_empty() {
        ui.ctx().accesskit_node_builder(response.id, |node| {
            node.set_value(region_state(selected_roi))
        });
    }
    let drag_id = response.id;
    let last_pixel_id = drag_id.with("last_drag_pixel");
    let mut result = RoiEditorResult::None;
    let mut is_dragging = false;

    let shift_held = ui.input(|i| i.modifiers.shift);

    if shift_held
        && response.drag_started()
        && let Some(pos) = response.interact_pointer_pos()
    {
        let (py, px) = screen_to_pixel(pos, image_rect, dims);
        if let Some(sel_idx) = selected_roi {
            if sel_idx < rois.len() && point_in_roi(py, px, &rois[sel_idx]) {
                ui.data_mut(|d| {
                    d.insert_temp(
                        drag_id,
                        RoiDragMode::MoveExisting {
                            index: sel_idx,
                            grab_y: py,
                            grab_x: px,
                            orig: rois[sel_idx],
                        },
                    )
                });
            } else {
                ui.data_mut(|d| {
                    d.insert_temp(
                        drag_id,
                        RoiDragMode::DrawNew {
                            origin_y: py,
                            origin_x: px,
                        },
                    )
                });
            }
        } else {
            ui.data_mut(|d| {
                d.insert_temp(
                    drag_id,
                    RoiDragMode::DrawNew {
                        origin_y: py,
                        origin_x: px,
                    },
                )
            });
        }
    }

    if response.dragged()
        && let Some(mode) = ui.data(|d| d.get_temp::<RoiDragMode>(drag_id))
    {
        is_dragging = true;
        if let Some(pos) = response.interact_pointer_pos() {
            let (cy, cx) = screen_to_pixel(pos, image_rect, dims);
            ui.data_mut(|d| d.insert_temp(last_pixel_id, (cy, cx)));
            match mode {
                RoiDragMode::DrawNew { origin_y, origin_x } => {
                    let draft = make_roi(origin_y, origin_x, cy, cx, dims);
                    draw_roi_draft_overlay(&painter, image_rect, dims, &draft);
                }
                RoiDragMode::MoveExisting {
                    orig,
                    grab_y,
                    grab_x,
                    index,
                } => {
                    let moved = move_roi(&orig, grab_y, grab_x, cy, cx, dims);
                    draw_roi_draft_overlay(&painter, image_rect, dims, &moved);
                    if moved.y_end > moved.y_start && moved.x_end > moved.x_start {
                        result = RoiEditorResult::Moving {
                            index,
                            new_roi: moved,
                        };
                    }
                }
            }
        }
    }

    if response.drag_stopped()
        && let Some(mode) = ui.data(|d| d.get_temp::<RoiDragMode>(drag_id))
    {
        let end_pixel = response
            .interact_pointer_pos()
            .map(|pos| screen_to_pixel(pos, image_rect, dims))
            .or_else(|| ui.data(|d| d.get_temp::<(usize, usize)>(last_pixel_id)));
        if let Some((cy, cx)) = end_pixel {
            match mode {
                RoiDragMode::DrawNew { origin_y, origin_x } => {
                    if cy == origin_y && cx == origin_x {
                        if let Some(hit_idx) = hit_test_rois(cy, cx, rois) {
                            result = RoiEditorResult::Selected(hit_idx);
                        } else {
                            result = RoiEditorResult::Deselected;
                        }
                    } else {
                        let roi = make_roi(origin_y, origin_x, cy, cx, dims);
                        if roi.y_end > roi.y_start && roi.x_end > roi.x_start {
                            result = RoiEditorResult::DrawnNew(roi);
                        }
                    }
                }
                RoiDragMode::MoveExisting {
                    index,
                    orig,
                    grab_y,
                    grab_x,
                } => {
                    let moved = move_roi(&orig, grab_y, grab_x, cy, cx, dims);
                    if moved.y_end > moved.y_start && moved.x_end > moved.x_start {
                        result = RoiEditorResult::Moved {
                            index,
                            new_roi: moved,
                        };
                    }
                }
            }
        }
        ui.data_mut(|d| {
            d.remove::<RoiDragMode>(drag_id);
            d.remove::<(usize, usize)>(last_pixel_id);
        });
    }

    if response.clicked() {
        let pos = response
            .interact_pointer_pos()
            .unwrap_or(image_rect.center());
        let (py, px) = screen_to_pixel(pos, image_rect, dims);
        result = if shift_held {
            hit_test_rois(py, px, rois)
                .map_or(RoiEditorResult::Deselected, RoiEditorResult::Selected)
        } else {
            RoiEditorResult::ClickedPixel(py, px)
        };
    }

    if !is_dragging {
        for (i, roi) in rois.iter().enumerate() {
            if Some(i) == selected_roi {
                draw_roi_selected_overlay(&painter, image_rect, dims, roi);
            } else {
                draw_roi_overlay(&painter, image_rect, dims, roi);
            }
        }
    } else {
        let dragged_idx = ui
            .data(|d| d.get_temp::<RoiDragMode>(drag_id))
            .and_then(|m| match m {
                RoiDragMode::MoveExisting { index, .. } => Some(index),
                _ => Option::None,
            });
        for (i, roi) in rois.iter().enumerate() {
            if Some(i) == dragged_idx {
                continue;
            }
            if Some(i) == selected_roi {
                draw_roi_selected_overlay(&painter, image_rect, dims, roi);
            } else {
                draw_roi_overlay(&painter, image_rect, dims, roi);
            }
        }
    }

    if let Some((py, px)) = selected_pixel {
        draw_pixel_marker(&painter, image_rect, dims, py, px);
    }

    if response.hovered()
        && let Some(pos) = ui.input(|i| i.pointer.hover_pos())
    {
        if shift_held {
            let (py, px) = screen_to_pixel(pos, image_rect, dims);
            if let Some(sel_idx) = selected_roi {
                if sel_idx < rois.len() && point_in_roi(py, px, &rois[sel_idx]) {
                    ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
                } else {
                    ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
                }
            } else {
                ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
            }
        } else {
            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
        }
    }

    (result, image_rect)
}

/// Prepare the colormapped texture and allocate an interactive painter.
///
/// Shared between `show_colormapped_image_with_roi` (click) and
/// `show_image_with_roi_editor` (click + drag).
fn prepare_image_painter(
    ui: &mut egui::Ui,
    data: &ndarray::Array2<f64>,
    tex_id: &str,
    colormap: Colormap,
    sense: egui::Sense,
    map: Option<&crate::fit_display::MapDisplay>,
) -> (egui::Response, egui::Painter, egui::Rect) {
    let (height, width) = (data.shape()[0], data.shape()[1]);

    let cid = egui::Id::new(tex_id).with("tex_cache");
    let report = map
        .and_then(|m| m.report.as_ref())
        .map(std::sync::Arc::downgrade)
        .unwrap_or_default();
    let mut key = cache_key(&[height, width, colormap as usize]);
    if report.strong_count() > 0 {
        key ^= data.as_ptr() as u64;
    } else {
        use std::hash::{Hash, Hasher};
        let mut hash = std::collections::hash_map::DefaultHasher::new();
        for value in data {
            value.to_bits().hash(&mut hash);
        }
        if let Some(m) = map {
            m.converged_map.hash(&mut hash);
        }
        key ^= hash.finish();
    }
    let cached: Option<CachedTexture> = ui.data(|d| d.get_temp(cid));
    let cache_hit = cached
        .as_ref()
        .is_some_and(|c| c.key == key && c.report.ptr_eq(&report));
    let texture = if cache_hit {
        let c = cached.unwrap();
        let handle = c.handle.clone();
        ui.data_mut(|d| d.insert_temp(cid, c));
        handle
    } else {
        let pixels = render_to_rgba(data, colormap, map, tex_id == "fit-status");
        let image = egui::ColorImage::from_rgba_unmultiplied([width, height], &pixels);
        let handle = ui
            .ctx()
            .load_texture(tex_id, image, egui::TextureOptions::NEAREST);
        ui.data_mut(|d| {
            d.insert_temp(
                cid,
                CachedTexture {
                    key,
                    report,
                    handle: handle.clone(),
                },
            )
        });
        handle
    };

    let available_width = ui.available_width();
    let available_height = ui.available_height();
    let scale_w = available_width / width.max(1) as f32;
    let scale = if available_height > 2000.0 {
        scale_w
    } else {
        let scale_h = available_height / height.max(1) as f32;
        scale_w.min(scale_h)
    };
    let display_size = egui::Vec2::new(width as f32 * scale, height as f32 * scale);

    let (response, painter) = ui.allocate_painter(display_size, sense);
    let image_rect =
        egui::Rect::from_center_size(response.rect.center(), display_size).intersect(response.rect);
    painter.image(
        texture.id(),
        image_rect,
        egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
        crate::theme::LIGHT_INK,
    );

    (response, painter, image_rect)
}

/// Convert a screen position to pixel coordinates, clamped to image bounds.
fn screen_to_pixel(
    pos: egui::Pos2,
    image_rect: egui::Rect,
    (height, width): (usize, usize),
) -> (usize, usize) {
    if image_rect.width() <= 0.0 || image_rect.height() <= 0.0 {
        return (0, 0);
    }
    let rel_x = ((pos.x - image_rect.left()) / image_rect.width()).clamp(0.0, 1.0);
    let rel_y = ((pos.y - image_rect.top()) / image_rect.height()).clamp(0.0, 1.0);
    let px_x = (rel_x * width as f32) as usize;
    let px_y = (rel_y * height as f32) as usize;
    (
        px_y.min(height.saturating_sub(1)),
        px_x.min(width.saturating_sub(1)),
    )
}

/// Test whether a pixel coordinate falls inside an ROI rectangle.
fn point_in_roi(py: usize, px: usize, roi: &RoiSelection) -> bool {
    py >= roi.y_start && py < roi.y_end && px >= roi.x_start && px < roi.x_end
}

/// Return the first region containing the supplied pixel.
fn hit_test_rois(py: usize, px: usize, rois: &[RoiSelection]) -> Option<usize> {
    rois.iter().position(|roi| point_in_roi(py, px, roi))
}

/// Compute a moved version of an ROI, shifting it by the delta between
/// the grab point and the current cursor position, clamped to image bounds.
fn move_roi(
    orig: &RoiSelection,
    grab_y: usize,
    grab_x: usize,
    cur_y: usize,
    cur_x: usize,
    (height, width): (usize, usize),
) -> RoiSelection {
    let roi_h = orig.y_end.saturating_sub(orig.y_start);
    let roi_w = orig.x_end.saturating_sub(orig.x_start);

    let dy = cur_y as isize - grab_y as isize;
    let dx = cur_x as isize - grab_x as isize;

    let new_y_start = (orig.y_start as isize + dy)
        .max(0)
        .min((height.saturating_sub(roi_h)) as isize) as usize;
    let new_x_start = (orig.x_start as isize + dx)
        .max(0)
        .min((width.saturating_sub(roi_w)) as isize) as usize;

    RoiSelection {
        y_start: new_y_start,
        y_end: new_y_start + roi_h,
        x_start: new_x_start,
        x_end: new_x_start + roi_w,
    }
}

/// Build a `RoiSelection` from two corner points, auto-swapping so start <= end.
fn make_roi(
    y0: usize,
    x0: usize,
    y1: usize,
    x1: usize,
    (height, width): (usize, usize),
) -> RoiSelection {
    RoiSelection {
        y_start: y0.min(y1),
        y_end: (y0.max(y1) + 1).min(height),
        x_start: x0.min(x1),
        x_end: (x0.max(x1) + 1).min(width),
    }
}

/// Draw a white semi-transparent rectangle for the in-progress ROI draft.
fn draw_roi_draft_overlay(
    painter: &egui::Painter,
    image_rect: egui::Rect,
    image_dims: (usize, usize),
    roi: &RoiSelection,
) {
    let (height, width) = image_dims;
    if width == 0 || height == 0 {
        return;
    }
    if roi.x_start >= roi.x_end || roi.y_start >= roi.y_end {
        return;
    }

    let x0 = image_rect.left() + (roi.x_start as f32 / width as f32) * image_rect.width();
    let x1 = image_rect.left() + (roi.x_end as f32 / width as f32) * image_rect.width();
    let y0 = image_rect.top() + (roi.y_start as f32 / height as f32) * image_rect.height();
    let y1 = image_rect.top() + (roi.y_end as f32 / height as f32) * image_rect.height();

    let roi_rect = egui::Rect::from_min_max(egui::pos2(x0, y0), egui::pos2(x1, y1));

    painter.rect_filled(roi_rect, 0.0, crate::theme::OVERLAY[1].gamma_multiply(0.14));
    painter.rect_stroke(
        roi_rect,
        0.,
        egui::Stroke::new(2.0_f32, crate::theme::OVERLAY[0]),
        egui::StrokeKind::Inside,
    );
    painter.rect_stroke(
        roi_rect,
        0.0,
        egui::Stroke::new(1.5_f32, crate::theme::OVERLAY[1]),
        egui::StrokeKind::Outside,
    );
}

/// Compute the (min, max) of finite values in a 2D array.
///
/// Returns `(0.0, 0.0)` when no finite values exist (empty or all-NaN).
pub(crate) fn data_range(data: &ndarray::Array2<f64>) -> (f64, f64) {
    let mut vmin = f64::INFINITY;
    let mut vmax = f64::NEG_INFINITY;
    for &v in data.iter() {
        if v.is_finite() {
            vmin = vmin.min(v);
            vmax = vmax.max(v);
        }
    }
    if vmin > vmax {
        (0.0, 0.0)
    } else {
        (vmin, vmax)
    }
}

/// Render a 2D f64 array to RGBA bytes using the specified colormap.
///
/// Returns a Vec of length `width * height * 4` in RGBA order.
pub(crate) fn render_to_rgba(
    data: &ndarray::Array2<f64>,
    colormap: Colormap,
    map: Option<&crate::fit_display::MapDisplay>,
    status_only: bool,
) -> Vec<u8> {
    let (height, width) = (data.shape()[0], data.shape()[1]);
    if width == 0 || height == 0 {
        return Vec::new();
    }
    let (vmin, vmax) = data_range(data);
    let range = if (vmax - vmin).abs() < COLORMAP_RANGE_EPSILON {
        1.0
    } else {
        vmax - vmin
    };

    let mut pixels = Vec::with_capacity(width * height * 4);
    for y in 0..height {
        for x in 0..width {
            let v = data[[y, x]];
            let t = if v.is_finite() {
                ((v - vmin) / range).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let (r, g, b) = map.and_then(|m| status_color(m, y, x)).unwrap_or_else(|| {
                if status_only {
                    FITTED
                } else {
                    apply_colormap(colormap, t)
                }
            });
            pixels.push(r);
            pixels.push(g);
            pixels.push(b);
            pixels.push(255);
        }
    }
    pixels
}

/// Draw a semi-transparent ROI rectangle overlay on a displayed image.
fn draw_roi_overlay(
    painter: &egui::Painter,
    image_rect: egui::Rect,
    image_dims: (usize, usize),
    roi: &RoiSelection,
) {
    let (height, width) = image_dims;
    if width == 0 || height == 0 {
        return;
    }
    if roi.x_start >= roi.x_end || roi.y_start >= roi.y_end {
        return;
    }

    let x0 = image_rect.left() + (roi.x_start as f32 / width as f32) * image_rect.width();
    let x1 = image_rect.left() + (roi.x_end as f32 / width as f32) * image_rect.width();
    let y0 = image_rect.top() + (roi.y_start as f32 / height as f32) * image_rect.height();
    let y1 = image_rect.top() + (roi.y_end as f32 / height as f32) * image_rect.height();

    let roi_rect = egui::Rect::from_min_max(egui::pos2(x0, y0), egui::pos2(x1, y1));

    painter.rect_filled(roi_rect, 0.0, crate::theme::OVERLAY[1].gamma_multiply(0.14));
    painter.rect_stroke(
        roi_rect,
        0.,
        egui::Stroke::new(2.0_f32, crate::theme::OVERLAY[0]),
        egui::StrokeKind::Inside,
    );
    painter.rect_stroke(
        roi_rect,
        0.0,
        egui::Stroke::new(1.5_f32, crate::theme::OVERLAY[1]),
        egui::StrokeKind::Outside,
    );
}

/// Distinguish the selected region with an outlined dot and a double border.
fn draw_roi_selected_overlay(
    painter: &egui::Painter,
    image_rect: egui::Rect,
    image_dims: (usize, usize),
    roi: &RoiSelection,
) {
    let (height, width) = image_dims;
    if width == 0 || height == 0 {
        return;
    }
    if roi.x_start >= roi.x_end || roi.y_start >= roi.y_end {
        return;
    }

    let x0 = image_rect.left() + (roi.x_start as f32 / width as f32) * image_rect.width();
    let x1 = image_rect.left() + (roi.x_end as f32 / width as f32) * image_rect.width();
    let y0 = image_rect.top() + (roi.y_start as f32 / height as f32) * image_rect.height();
    let y1 = image_rect.top() + (roi.y_end as f32 / height as f32) * image_rect.height();

    let roi_rect = egui::Rect::from_min_max(egui::pos2(x0, y0), egui::pos2(x1, y1));

    painter.circle_filled(roi_rect.left_top(), 6., crate::theme::OVERLAY[0]);
    painter.circle_filled(roi_rect.left_top(), 4., crate::theme::OVERLAY[1]);
    painter.rect_filled(roi_rect, 0.0, crate::theme::OVERLAY[1].gamma_multiply(0.14));
    painter.rect_stroke(
        roi_rect,
        0.,
        egui::Stroke::new(2.0_f32, crate::theme::OVERLAY[0]),
        egui::StrokeKind::Inside,
    );
    painter.rect_stroke(
        roi_rect,
        0.0,
        egui::Stroke::new(2.0_f32, crate::theme::OVERLAY[1]),
        egui::StrokeKind::Outside,
    );
}

/// Draw a crosshair marker at the specified pixel location.
fn draw_pixel_marker(
    painter: &egui::Painter,
    rect: egui::Rect,
    (height, width): (usize, usize),
    py: usize,
    px: usize,
) {
    if py >= height || px >= width || width == 0 || height == 0 {
        return;
    }
    let frac_x = (px as f32 + 0.5) / width as f32;
    let frac_y = (py as f32 + 0.5) / height as f32;
    let center = egui::pos2(
        rect.left() + frac_x * rect.width(),
        rect.top() + frac_y * rect.height(),
    );
    let r = 4.0;
    for stroke in [
        egui::Stroke::new(4.0_f32, crate::theme::OVERLAY[0]),
        egui::Stroke::new(1.5_f32, crate::theme::OVERLAY[1]),
    ] {
        painter.circle_stroke(center, r, stroke);
        painter.line_segment(
            [
                egui::pos2(center.x - r * 2.0, center.y),
                egui::pos2(center.x + r * 2.0, center.y),
            ],
            stroke,
        );
        painter.line_segment(
            [
                egui::pos2(center.x, center.y - r * 2.0),
                egui::pos2(center.x, center.y + r * 2.0),
            ],
            stroke,
        );
    }
}

pub(crate) use crate::theme::colormap::{FAILED, FITTED, MASKED, UNFITTED, apply_colormap};
pub(crate) fn status_color(
    map: &crate::fit_display::MapDisplay,
    y: usize,
    x: usize,
) -> Option<(u8, u8, u8)> {
    use nereids_analysis::pixel_status as code;
    match map
        .report
        .as_deref()
        .and_then(|r| r.status.get((y, x)))
        .copied()
    {
        Some(nereids_analysis::FITTED) => None,
        Some(code::MASKED) => Some(MASKED),
        Some(nereids_analysis::UNVISITED | code::CANCELLED) => Some(UNFITTED),
        Some(_) => Some(FAILED),
        None => {
            if map.converged_map.get((y, x)) == Some(&true) {
                None
            } else {
                Some(UNFITTED)
            }
        }
    }
}

pub(crate) fn region_state(selected: Option<usize>) -> String {
    selected.map_or_else(
        || "No region selected".into(),
        |i| format!("Region {} selected", i + 1),
    )
}
pub(crate) fn pixel_word(color: Option<(u8, u8, u8)>) -> &'static str {
    match color {
        None => "Fitted",
        Some(MASKED) => "Masked",
        Some(UNFITTED) => "Unfitted",
        Some(_) => "Failed",
    }
}

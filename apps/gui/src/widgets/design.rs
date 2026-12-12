use crate::state::{EndfFetchResult, EndfStatus, FetchTarget, ResolutionMode, SpectrumAxis};
use crate::theme::{ThemeColors, semantic};
use egui::{Color32, CornerRadius, Margin, Rect, Response, RichText, Sense, Shadow, Stroke, Ui};
use egui_plot::{Line, PlotPoints, VLine};
use nereids_core::types::Isotope;
use nereids_io::endf::EndfLibrary;
use nereids_io::spectrum::{SpectrumUnit, SpectrumValueKind};
use nereids_physics::resolution::{Resolution, TabulatedResolution};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};

/// Premultiplied color for resonance energy markers.
pub(crate) const RESONANCE_DIP_COLOR: Color32 = Color32::from_rgba_premultiplied(35, 15, 15, 50);

/// Page-level title (22px bold) + subtitle (13px fg2).
pub(crate) fn content_header(ui: &mut Ui, title: &str, subtitle: &str) {
    let tc = ThemeColors::from_ctx(ui.ctx());
    ui.label(RichText::new(title).size(22.0).strong());
    if !subtitle.is_empty() {
        ui.label(RichText::new(subtitle).size(13.0).color(tc.fg2));
    }
    ui.add_space(12.0);
}

/// Draw a padded card with bottom spacing.
pub(crate) fn card(ui: &mut Ui, add_contents: impl FnOnce(&mut Ui)) {
    let tc = ThemeColors::from_ctx(ui.ctx());
    let shadow_alpha = if ui.style().visuals.dark_mode { 76 } else { 20 };
    egui::Frame::NONE
        .fill(tc.bg2)
        .stroke(Stroke::new(1.0_f32, tc.border))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::same(16))
        .shadow(Shadow {
            offset: [0, 1],
            blur: 3,
            spread: 0,
            color: Color32::from_black_alpha(shadow_alpha),
        })
        .show(ui, add_contents);
    ui.add_space(14.0);
}

/// Draw a titled card with an optional badge.
pub(crate) fn card_with_header(
    ui: &mut Ui,
    title: &str,
    header_badge: Option<(&str, BadgeVariant)>,
    add_contents: impl FnOnce(&mut Ui),
) {
    card(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(RichText::new(title).size(14.0).strong());
            if let Some((text, variant)) = header_badge {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    badge(ui, text, variant);
                });
            }
        });
        ui.add_space(8.0);
        add_contents(ui);
    });
}

/// Badge color variant.
#[derive(Clone, Copy)]
pub(crate) enum BadgeVariant {
    Green,
    Orange,
    Red,
}

/// Colored pill badge: 4px radius, 10px bold font, semi-transparent background.
pub(crate) fn badge(ui: &mut Ui, text: &str, variant: BadgeVariant) {
    let fg = match variant {
        BadgeVariant::Green => semantic::GREEN,
        BadgeVariant::Orange => semantic::ORANGE,
        BadgeVariant::Red => semantic::RED,
    };
    let bg = Color32::from_rgba_unmultiplied(fg.r(), fg.g(), fg.b(), 38);
    egui::Frame::NONE
        .fill(bg)
        .corner_radius(CornerRadius::same(4))
        .inner_margin(Margin::symmetric(7, 2))
        .show(ui, |ui| {
            ui.label(RichText::new(text).size(10.0).color(fg).strong());
        });
}

/// Accent-filled action button: white bold text on accent background.
pub(crate) fn btn_primary(ui: &mut Ui, text: &str) -> Response {
    let tc = ThemeColors::from_ctx(ui.ctx());
    ui.add(
        egui::Button::new(
            RichText::new(text)
                .size(14.0)
                .strong()
                .color(Color32::WHITE),
        )
        .min_size(egui::vec2(128., 32.))
        .fill(tc.accent)
        .corner_radius(CornerRadius::same(6)),
    )
}

/// Compact progress bar (80×3px) + text label for toolbar display.
pub(crate) fn progress_mini(ui: &mut Ui, fraction: f32, text: &str) {
    let tc = ThemeColors::from_ctx(ui.ctx());
    let bar_width = 80.0_f32;
    let bar_height = 3.0_f32;

    ui.horizontal(|ui| {
        let (rect, _) =
            ui.allocate_exact_size(egui::Vec2::new(bar_width, bar_height), Sense::hover());
        let painter = ui.painter();

        painter.rect_filled(rect, CornerRadius::same(2), tc.bg3);

        let fill_width = bar_width * fraction.clamp(0.0, 1.0);
        if fill_width > 0.0 {
            let fill_rect = Rect::from_min_size(rect.min, egui::Vec2::new(fill_width, bar_height));
            painter.rect_filled(fill_rect, CornerRadius::same(2), tc.accent);
        }

        ui.label(RichText::new(text).size(10.0).color(tc.fg3));
    });
}

/// Horizontal row of summary stat boxes: bold value + small label.
///
/// Each box: bg3-filled, 6px radius, 12×8 padding.
pub(crate) fn stat_row(ui: &mut Ui, stats: &[(&str, &str)]) {
    let tc = ThemeColors::from_ctx(ui.ctx());
    ui.horizontal(|ui| {
        for (value, label) in stats {
            egui::Frame::NONE
                .fill(tc.bg3)
                .corner_radius(CornerRadius::same(6))
                .inner_margin(Margin::symmetric(12, 8))
                .show(ui, |ui| {
                    ui.vertical(|ui| {
                        ui.label(RichText::new(*value).size(16.0).strong());
                        ui.label(RichText::new(*label).size(10.0).color(tc.fg3));
                    });
                });
        }
    });
}

/// Action returned by an isotope chip interaction.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ChipAction {
    None,
    Remove,
    ToggleEnabled,
}

/// Compact isotope chip: colored dot + symbol + density + ENDF badge + remove button.
///
/// Pill shape with bg3 fill (enabled) or bg2 fill (disabled).
pub(crate) fn isotope_chip(
    ui: &mut Ui,
    symbol: &str,
    density: f64,
    endf_status: EndfStatus,
    enabled: bool,
    id: egui::Id,
) -> ChipAction {
    let tc = ThemeColors::from_ctx(ui.ctx());
    let mut action = ChipAction::None;

    let fill = if enabled { tc.bg3 } else { tc.bg2 };
    egui::Frame::NONE
        .fill(fill)
        .stroke(Stroke::new(1.0_f32, tc.border))
        .corner_radius(CornerRadius::same(12))
        .inner_margin(Margin::symmetric(8, 4))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;

                let dot_color = isotope_dot_color(symbol);
                let (dot_rect, _) = ui.allocate_exact_size(egui::Vec2::splat(8.0), Sense::hover());
                ui.painter()
                    .circle_filled(dot_rect.center(), 4.0, dot_color);

                let sym_resp = ui.add(
                    egui::Label::new(RichText::new(symbol).size(11.0).strong())
                        .sense(Sense::click()),
                );
                sym_resp.widget_info(|| {
                    egui::WidgetInfo::selected(
                        egui::WidgetType::Checkbox,
                        sym_resp.enabled(),
                        enabled,
                        symbol,
                    )
                });
                if sym_resp.clicked() {
                    action = ChipAction::ToggleEnabled;
                }

                ui.label(
                    RichText::new(format!("{:.4}", density))
                        .size(10.0)
                        .color(tc.fg2),
                );

                match endf_status {
                    EndfStatus::Pending => badge(ui, "ENDF", BadgeVariant::Orange),
                    EndfStatus::Fetching => {
                        ui.spinner();
                    }
                    EndfStatus::Loaded => badge(ui, "ENDF", BadgeVariant::Green),
                    EndfStatus::Failed => badge(ui, "FAIL", BadgeVariant::Red),
                }

                let x_resp = ui.add(
                    egui::Button::new(RichText::new("✕").size(9.0).color(tc.fg3)).frame(false),
                );
                if x_resp.clicked() {
                    action = ChipAction::Remove;
                }
            });
        });

    let _ = id;
    action
}

/// Compact group chip: colored dot + group name + member count badge + density + ENDF badge + X.
///
/// Same visual pattern as `isotope_chip` but with a member count label
/// ("3 iso") to distinguish groups from individual isotopes.
pub(crate) fn group_chip(
    ui: &mut Ui,
    name: &str,
    n_members: usize,
    density: f64,
    endf_status: EndfStatus,
    enabled: bool,
    id: egui::Id,
) -> ChipAction {
    let tc = ThemeColors::from_ctx(ui.ctx());
    let mut action = ChipAction::None;

    let fill = if enabled { tc.bg3 } else { tc.bg2 };
    egui::Frame::NONE
        .fill(fill)
        .stroke(Stroke::new(1.0_f32, tc.border))
        .corner_radius(CornerRadius::same(12))
        .inner_margin(Margin::symmetric(8, 4))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;

                let dot_color = isotope_dot_color(name);
                let (dot_rect, _) = ui.allocate_exact_size(egui::Vec2::splat(8.0), Sense::hover());
                ui.painter()
                    .circle_filled(dot_rect.center(), 4.0, dot_color);

                let sym_resp = ui.add(
                    egui::Label::new(RichText::new(name).size(11.0).strong()).sense(Sense::click()),
                );
                sym_resp.widget_info(|| {
                    egui::WidgetInfo::selected(
                        egui::WidgetType::Checkbox,
                        sym_resp.enabled(),
                        enabled,
                        name,
                    )
                });
                if sym_resp.clicked() {
                    action = ChipAction::ToggleEnabled;
                }

                ui.label(
                    RichText::new(format!("{n_members} iso"))
                        .size(9.0)
                        .color(tc.fg3),
                );

                ui.label(
                    RichText::new(format!("{density:.4}"))
                        .size(10.0)
                        .color(tc.fg2),
                );

                match endf_status {
                    EndfStatus::Pending => badge(ui, "ENDF", BadgeVariant::Orange),
                    EndfStatus::Fetching => {
                        ui.spinner();
                    }
                    EndfStatus::Loaded => badge(ui, "ENDF", BadgeVariant::Green),
                    EndfStatus::Failed => badge(ui, "FAIL", BadgeVariant::Red),
                }

                let x_resp = ui.add(
                    egui::Button::new(RichText::new("\u{2715}").size(9.0).color(tc.fg3))
                        .frame(false),
                );
                if x_resp.clicked() {
                    action = ChipAction::Remove;
                }
            });
        });

    let _ = id;
    action
}

/// Deterministic dot color for an isotope symbol (hash-based hue).
pub(crate) fn isotope_dot_color(symbol: &str) -> Color32 {
    let mut hash: u32 = 5381;
    for b in symbol.bytes() {
        hash = hash.wrapping_mul(33).wrapping_add(u32::from(b));
    }
    let hue = (hash % 360) as f32;
    hsl_to_rgb(hue, 0.70, 0.55)
}

/// Convert HSL to `Color32` (hue in degrees, s/l in 0..1).
fn hsl_to_rgb(h: f32, s: f32, l: f32) -> Color32 {
    let c = (1.0 - (2.0 * l - 1.0).abs()) * s;
    let x = c * (1.0 - ((h / 60.0) % 2.0 - 1.0).abs());
    let m = l - c / 2.0;
    let (r1, g1, b1) = match h as u32 {
        0..=59 => (c, x, 0.0),
        60..=119 => (x, c, 0.0),
        120..=179 => (0.0, c, x),
        180..=239 => (0.0, x, c),
        240..=299 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    Color32::from_rgb(
        ((r1 + m) * 255.0).clamp(0.0, 255.0) as u8,
        ((g1 + m) * 255.0).clamp(0.0, 255.0) as u8,
        ((b1 + m) * 255.0).clamp(0.0, 255.0) as u8,
    )
}

/// Result from the resolution card widget.
pub(crate) struct ResolutionCardResult {
    pub(crate) changed: bool,
}

/// Edit a parametric or tabulated resolution for the selected panel.
pub(crate) fn resolution_card(
    ui: &mut Ui,
    enabled: &mut bool,
    mode: &mut ResolutionMode,
    flight_path_m: f64,
    dialogs: &mut crate::file_dialog::FileDialogs,
    target: crate::file_dialog::ResolutionTarget,
    expert: bool,
) -> ResolutionCardResult {
    let mut changed = false;

    card_with_header(ui, "Pulse family", None, |ui| {
        let mut choice = if !*enabled {
            "None"
        } else if matches!(mode, ResolutionMode::Gaussian { .. }) {
            "Gaussian"
        } else {
            "From file"
        };
        let previous = choice;
        egui::ComboBox::from_label("Family")
            .selected_text(choice)
            .show_ui(ui, |ui| {
                for item in ["None", "Gaussian", "From file"] {
                    ui.selectable_value(&mut choice, item, item);
                }
            });
        if choice != previous {
            *enabled = choice != "None";
            if choice == "Gaussian" {
                *mode = ResolutionMode::default();
            }
            if choice == "From file" {
                *mode = ResolutionMode::Tabulated {
                    path: Default::default(),
                    data: None,
                    error: None,
                };
            }
            changed = true;
        }
        if !*enabled {
            return;
        }
        if !flight_path_m.is_finite() || flight_path_m <= 0. {
            ui.label(crate::state::BROADENING_PATH_REQUIRED);
            return;
        }
        if !expert && matches!(mode, ResolutionMode::Gaussian { .. }) {
            ui.label("Use Expert to edit the pulse widths.");
            return;
        }
        match mode {
            ResolutionMode::Gaussian {
                delta_t_us,
                delta_l_m,
            } => {
                ui.horizontal(|ui| {
                    ui.label(format!("Flight path: {flight_path_m:.2} m"));
                });
                let prev_dt = *delta_t_us;
                let prev_dl = *delta_l_m;
                ui.horizontal(|ui| {
                    let time_label = ui
                        .label("Timing width (µs)")
                        .on_hover_text("Gaussian width W = √2 σ");
                    ui.add(
                        egui::DragValue::new(delta_t_us)
                            .speed(0.1)
                            .range(0.0..=100.0),
                    )
                    .labelled_by(time_label.id);
                    let path_label = ui
                        .label("Path width (m)")
                        .on_hover_text("Gaussian width W = √2 σ");
                    ui.add(
                        egui::DragValue::new(delta_l_m)
                            .speed(0.001)
                            .range(0.0..=1.0),
                    )
                    .labelled_by(path_label.id);
                });
                if *delta_t_us != prev_dt || *delta_l_m != prev_dl {
                    changed = true;
                }
            }
            ResolutionMode::Tabulated { path, data, error } => {
                ui.horizontal(|ui| {
                    if ui.button("Load resolution file\u{2026}").clicked() {
                        dialogs.pick_file(
                            crate::file_dialog::DialogIntent::ResolutionFile(target),
                            crate::file_dialog::DialogOptions {
                                filters: vec![("Resolution", &["txt", "dat"])],
                                ..Default::default()
                            },
                        );
                    }
                    if let Some(name) = path.file_name() {
                        ui.label(
                            RichText::new(name.to_string_lossy().to_string())
                                .monospace()
                                .size(11.0),
                        );
                    }
                });
                if let Some(tab) = data {
                    let n = tab.ref_energies().len();
                    let e_min = tab.ref_energies().first().copied().unwrap_or(0.0);
                    let e_max = tab.ref_energies().last().copied().unwrap_or(0.0);
                    ui.label(
                        RichText::new(format!(
                            "{n} reference energies, {e_min:.4}\u{2013}{e_max:.1} eV"
                        ))
                        .size(11.0)
                        .color(crate::theme::semantic::GREEN),
                    );
                } else if let Some(err) = error {
                    ui.colored_label(crate::theme::semantic::RED, format!("Parse error: {err}"));
                } else if !path.as_os_str().is_empty() {
                    ui.colored_label(
                        crate::theme::semantic::RED,
                        "File not loaded \u{2014} select a valid resolution file",
                    );
                }
            }
        }
    });

    ResolutionCardResult { changed }
}

/// Replace the tabulated resolution with the selected file.
pub(crate) fn apply_resolution_file(
    mode: &mut ResolutionMode,
    file: std::path::PathBuf,
    flight_path_m: f64,
) -> bool {
    let (data, error) = match std::fs::read_to_string(&file)
        .map_err(|e| e.to_string())
        .and_then(|text| {
            TabulatedResolution::from_text(&text, flight_path_m).map_err(|e| e.to_string())
        }) {
        Ok(tab) => (Some(Arc::new(tab)), None),
        Err(e) => (None, Some(e)),
    };
    *mode = ResolutionMode::Tabulated {
        path: file,
        data,
        error,
    };
    true
}

/// Map an `EndfLibrary` variant to its display name.
pub(crate) fn library_name(lib: EndfLibrary) -> &'static str {
    match lib {
        EndfLibrary::EndfB8_0 => "ENDF/B-VIII.0",
        EndfLibrary::EndfB8_1 => "ENDF/B-VIII.1",
        EndfLibrary::Jeff3_3 => "JEFF-3.3",
        EndfLibrary::Jendl5 => "JENDL-5",
        EndfLibrary::Tendl2023 => "TENDL-2023",
        EndfLibrary::Cendl3_2 => "CENDL-3.2",
    }
}

/// Work item for the ENDF fetch worker.
///
/// `target` identifies which list the result should be routed to:
/// Configure, ForwardModel, DetectMatrix, or DetectTrace.
pub(crate) struct EndfWorkItem {
    pub(crate) z: u32,
    pub(crate) a: u32,
    pub(crate) target: FetchTarget,
    pub(crate) isotope: Isotope,
    pub(crate) symbol: String,
    pub(crate) library: EndfLibrary,
}

/// Fetch requested isotope data and send each result to the caller.
pub(crate) fn endf_fetch_worker(
    work: Vec<EndfWorkItem>,
    cancel: Arc<AtomicBool>,
    tx: mpsc::Sender<EndfFetchResult>,
) {
    for (idx, item) in work.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        let result = match nereids_io::endf::load_endf(&item.isotope, item.library) {
            Ok(data) => Ok(data),
            Err(e) => {
                let blocked = e.is_remote_access_blocked();
                let msg = format!("Fetch error for {}: {e}", item.symbol);
                if blocked {
                    let _ = tx.send(EndfFetchResult {
                        z: item.z,
                        a: item.a,
                        target: item.target,
                        symbol: item.symbol.clone(),
                        result: Err(msg.clone()),
                    });
                    for skipped in &work[idx + 1..] {
                        if cancel.load(Ordering::Relaxed) {
                            break;
                        }
                        let _ = tx.send(EndfFetchResult {
                            z: skipped.z,
                            a: skipped.a,
                            target: skipped.target,
                            symbol: skipped.symbol.clone(),
                            result: Err(format!(
                                "Skipped {} because the upstream ENDF server blocked this batch; retry later.",
                                skipped.symbol
                            )),
                        });
                    }
                    break;
                }
                Err(msg)
            }
        };
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        let _ = tx.send(EndfFetchResult {
            z: item.z,
            a: item.a,
            target: item.target,
            symbol: item.symbol.clone(),
            result,
        });
    }
}

mod spectrum;
pub(crate) use spectrum::*;

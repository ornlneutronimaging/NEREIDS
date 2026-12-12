use egui::{Color32, Stroke, TextStyle};
use serde::{Deserialize, Serialize};
pub(crate) mod colormap;

#[derive(Default, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Debug)]
pub(crate) enum TextSize {
    Small,
    #[default]
    Default,
    Large,
    Larger,
}
impl TextSize {
    pub(crate) fn scale(self) -> f32 {
        match self {
            Self::Small => 0.9,
            Self::Default => 1.,
            Self::Large => 1.2,
            Self::Larger => 1.5,
        }
    }
}

#[derive(Default, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub(crate) struct Display {
    pub(crate) size: TextSize,
    pub(crate) contrast: bool,
    pub(crate) reduced_motion: bool,
}

pub(crate) const OVERLAY: [Color32; 2] = [DARK_INK, LIGHT_INK];
pub(crate) const LIGHT_INK: Color32 = Color32::WHITE;
pub(crate) const DARK_INK: Color32 = Color32::BLACK;

pub(crate) fn map_color((r, g, b): (u8, u8, u8)) -> Color32 {
    Color32::from_rgb(r, g, b)
}

/// Resolved theme colors for the current mode.
#[derive(Clone, Copy)]
pub(crate) struct ThemeColors {
    pub(crate) bg: Color32,
    pub(crate) bg2: Color32,
    pub(crate) bg3: Color32,
    pub(crate) fg: Color32,
    pub(crate) fg2: Color32,
    pub(crate) border: Color32,
    pub(crate) accent: Color32,
    pub(crate) on_accent: Color32,
    pub(crate) success: Color32,
    pub(crate) warning: Color32,
    pub(crate) error: Color32,
    // Tol muted, with lightness adjusted for text contrast.
    series: [Color32; 6],
    pub(crate) fit: Color32,
    pub(crate) measured: Color32,
    pub(crate) beam: Color32,
    pub(crate) time_bin: Color32,
}
impl ThemeColors {
    fn palette(dark: bool, contrast: bool) -> Self {
        let rgb = Color32::from_rgb;
        let mut c = if dark {
            Self {
                bg: rgb(24, 26, 31),
                bg2: rgb(34, 37, 43),
                bg3: rgb(47, 52, 60),
                fg: rgb(245, 246, 249),
                fg2: rgb(193, 199, 211),
                border: rgb(139, 150, 166),
                accent: rgb(135, 195, 255),
                on_accent: rgb(12, 29, 44),
                success: rgb(109, 222, 178),
                warning: rgb(254, 199, 108),
                error: rgb(255, 154, 150),
                series: [
                    rgb(130, 112, 219),
                    rgb(221, 204, 119),
                    rgb(21, 147, 63),
                    rgb(136, 204, 238),
                    rgb(210, 75, 143),
                    rgb(201, 120, 188),
                ],
                fit: rgb(248, 248, 248),
                measured: rgb(248, 168, 136),
                beam: rgb(88, 232, 192),
                time_bin: rgb(192, 224, 240),
            }
        } else {
            Self {
                bg: rgb(245, 246, 249),
                bg2: LIGHT_INK,
                bg3: rgb(231, 236, 242),
                fg: rgb(26, 32, 42),
                fg2: rgb(72, 82, 99),
                border: rgb(109, 120, 134),
                accent: rgb(9, 82, 154),
                on_accent: LIGHT_INK,
                success: rgb(1, 99, 73),
                warning: rgb(131, 75, 5),
                error: rgb(161, 39, 51),
                series: [
                    rgb(51, 34, 136),
                    rgb(151, 132, 38),
                    rgb(17, 119, 51),
                    rgb(29, 143, 201),
                    rgb(136, 34, 85),
                    rgb(170, 68, 153),
                ],
                fit: rgb(24, 32, 40),
                measured: rgb(136, 24, 16),
                beam: rgb(0, 64, 48),
                time_bin: rgb(104, 72, 184),
            }
        };
        if contrast {
            c.fg = if dark { LIGHT_INK } else { DARK_INK };
            c.fg2 = c.fg;
            c.border = c.fg;
            c.bg = if dark { DARK_INK } else { LIGHT_INK };
            c.bg2 = c.bg;
        }
        c
    }
    pub(crate) fn from_ctx(ctx: &egui::Context) -> Self {
        Self::palette(ctx.global_style().visuals.dark_mode, settings(ctx).contrast)
    }
    pub(crate) fn series(self, index: usize) -> Color32 {
        self.series[index % self.series.len()]
    }
    pub(crate) fn shadow(self) -> Color32 {
        Color32::from_black_alpha(if self.bg.r() < 128 { 76 } else { 20 })
    }
}

#[derive(Clone)]
#[cfg_attr(test, derive(serde::Serialize))]
pub(crate) struct Curve {
    pub(crate) name: String,
    pub(crate) key: (u32, u32),
}

impl Curve {
    pub(crate) fn new(name: &str, z: u32, a: u32) -> Self {
        Self {
            name: name.to_owned(),
            key: (z, a),
        }
    }
    pub(crate) fn style(&self, ctx: &egui::Context) -> (Color32, crate::quantity::Series<'_>) {
        use crate::quantity::Series;
        let palette = ThemeColors::from_ctx(ctx);
        let index = ctx.data_mut(|d| {
            d.get_temp_mut_or_default::<Vec<(u32, u32)>>(egui::Id::new("isotope order"))
                .iter()
                .position(|key| *key == self.key)
        });
        match index {
            Some(i) => (palette.series(i), Series::Isotope(&self.name, i)),
            None => (palette.fg2, Series::Unknown(&self.name)),
        }
    }
}

pub(crate) fn ordinal(ctx: &egui::Context, z: u32, a: u32) -> usize {
    ctx.data_mut(|d| {
        let entries = d.get_temp_mut_or_default::<Vec<(u32, u32)>>(egui::Id::new("isotope order"));
        entries
            .iter()
            .position(|key| *key == (z, a))
            .unwrap_or_else(|| {
                entries.push((z, a));
                entries.len() - 1
            })
    })
}

pub(crate) fn register_isotopes(ctx: &egui::Context, state: &crate::state::AppState) {
    for (entries, groups) in [
        (&state.isotope_entries, &state.isotope_groups),
        (&state.fm_isotope_entries, &state.fm_groups),
        (&state.detect_matrix_entries, &state.detect_groups),
    ] {
        for e in entries {
            ordinal(ctx, e.z, e.a);
        }
        for e in groups.iter().flat_map(|g| &g.members) {
            ordinal(ctx, e.z, e.a);
        }
    }
    for e in &state.detect_trace_entries {
        ordinal(ctx, e.z, e.a);
    }
}

pub(crate) fn settings(ctx: &egui::Context) -> Display {
    ctx.data(|d| {
        d.get_temp(egui::Id::new("display settings"))
            .unwrap_or_default()
    })
}
pub(crate) fn size(ui: &egui::Ui, points: f32) -> f32 {
    points * settings(ui.ctx()).size.scale()
}
use crate::state::ThemePreference;

/// Resolve the theme preference to a concrete dark/light boolean.
///
/// For `Auto`, uses the system theme if available, otherwise falls back
/// to the current egui visuals.
pub(crate) fn resolve_dark_mode(ctx: &egui::Context, preference: ThemePreference) -> bool {
    match preference {
        ThemePreference::Dark => true,
        ThemePreference::Light => false,
        ThemePreference::Auto => match ctx.system_theme() {
            Some(theme) => theme == egui::Theme::Dark,
            None => ctx.global_style().visuals.dark_mode,
        },
    }
}

/// Apply the palette and scaled fonts for the display preferences.
pub(crate) fn apply_theme(ctx: &egui::Context, dark: bool, display: Display) {
    ctx.data_mut(|d| d.insert_temp(egui::Id::new("display settings"), display));
    let c = ThemeColors::palette(dark, display.contrast);
    let mut v = if dark {
        egui::Visuals::dark()
    } else {
        egui::Visuals::light()
    };
    v.override_text_color = Some(c.fg);
    v.weak_text_color = Some(c.fg2);
    v.disabled_alpha = 1.;
    v.panel_fill = c.bg;
    v.window_fill = c.bg2;
    v.faint_bg_color = c.bg2;
    v.extreme_bg_color = c.bg2;
    v.code_bg_color = c.bg3;
    v.warn_fg_color = c.warning;
    v.error_fg_color = c.error;
    v.hyperlink_color = c.accent;
    v.window_stroke = Stroke::new(1.0_f32, c.border);
    v.text_cursor.blink = false;
    v.text_cursor.stroke.color = c.accent;
    let radius = egui::CornerRadius::same(6);
    for w in [
        &mut v.widgets.noninteractive,
        &mut v.widgets.inactive,
        &mut v.widgets.hovered,
        &mut v.widgets.active,
        &mut v.widgets.open,
    ] {
        w.bg_fill = c.bg3;
        w.weak_bg_fill = c.bg3;
        w.fg_stroke.color = c.fg;
        w.bg_stroke = Stroke::new(1.0_f32, c.border);
        w.corner_radius = radius;
    }
    v.widgets.noninteractive.bg_fill = c.bg2;
    for w in [
        &mut v.widgets.hovered,
        &mut v.widgets.active,
        &mut v.widgets.open,
    ] {
        w.bg_stroke = Stroke::new(1.5_f32, c.accent);
    }
    v.selection.bg_fill = c.bg3;
    v.selection.stroke = Stroke::new(2.0_f32, c.accent);
    v.window_corner_radius = radius;
    v.menu_corner_radius = radius;
    let mut style = (*ctx.global_style()).clone();
    style.visuals = v;
    style.animation_time = 0.;
    style.spacing.scroll = egui::style::ScrollStyle::solid();
    style.spacing.scroll.foreground_color = true;
    let scale = display.size.scale();
    for (role, font) in &mut style.text_styles {
        font.size = scale
            * match role {
                TextStyle::Heading => 16.,
                TextStyle::Small => 11.,
                TextStyle::Monospace => 12.,
                _ => 13.,
            };
    }
    style.spacing.item_spacing = egui::vec2(8., 6.);
    style.spacing.button_padding = egui::vec2(10., 5.);
    style.spacing.interact_size.y = 22. * scale;
    ctx.set_global_style(style);
}

pub(crate) fn focus_ring(ctx: &egui::Context) {
    if let Some(id) = ctx.memory(|m| m.focused())
        && let Some(r) = ctx.read_response(id)
        && r.enabled()
        && r.interact_rect.is_positive()
    {
        let c = ThemeColors::from_ctx(ctx);
        let p = ctx.layer_painter(r.layer_id);
        let rect = r.interact_rect.expand(2.);
        p.rect_stroke(
            rect,
            5.,
            Stroke::new(4.0_f32, c.bg2),
            egui::StrokeKind::Middle,
        );
        p.rect_stroke(
            rect,
            5.,
            Stroke::new(2.0_f32, c.accent),
            egui::StrokeKind::Middle,
        );
    }
}

#[cfg(test)]
mod contrast;
#[cfg(test)]
pub(crate) use contrast::contrast;

pub(crate) fn swatch(ui: &mut egui::Ui, rgb: (u8, u8, u8)) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(12., 12.), egui::Sense::hover());
    ui.painter().rect_filled(rect, 2., map_color(rgb));
    ui.painter().rect_stroke(
        rect,
        2.,
        Stroke::new(1.0_f32, ThemeColors::from_ctx(ui.ctx()).border),
        egui::StrokeKind::Outside,
    );
}

pub(crate) fn disable(ui: &mut egui::Ui) {
    ui.disable();
    let c = ThemeColors::from_ctx(ui.ctx());
    let v = ui.visuals_mut();
    v.override_text_color = Some(c.fg2);
    v.button_frame = false;
    v.widgets.inactive.bg_stroke = Stroke::NONE;
    v.widgets.inactive.weak_bg_fill = Color32::TRANSPARENT;
    v.widgets.inactive.fg_stroke.color = c.fg2;
}

pub(crate) fn enabled_ui<R>(
    ui: &mut egui::Ui,
    enabled: bool,
    draw: impl FnOnce(&mut egui::Ui) -> R,
) -> egui::InnerResponse<R> {
    let response = ui.add_enabled_ui(enabled, |ui| {
        if !ui.is_enabled() {
            disable(ui);
        }
        draw(ui)
    });
    if !enabled && settings(ui.ctx()).contrast {
        let r = response.response.rect.expand(1.);
        let path = [
            r.left_top(),
            r.right_top(),
            r.right_bottom(),
            r.left_bottom(),
            r.left_top(),
        ];
        ui.painter().extend(egui::Shape::dashed_line(
            &path,
            Stroke::new(1.0_f32, ThemeColors::from_ctx(ui.ctx()).border),
            4.,
            3.,
        ));
    }
    response
}

pub(crate) fn control(
    ui: &mut egui::Ui,
    enabled: bool,
    widget: impl egui::Widget,
) -> egui::Response {
    if enabled {
        ui.add(widget)
    } else {
        enabled_ui(ui, false, |ui| ui.add(widget)).inner
    }
}

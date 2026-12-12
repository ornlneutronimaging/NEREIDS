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
    series: [Color32; 6],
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
                    rgb(123, 199, 255),
                    rgb(255, 198, 111),
                    rgb(104, 222, 185),
                    rgb(244, 166, 213),
                    rgb(219, 215, 130),
                    rgb(191, 179, 255),
                ],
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
                    rgb(0, 85, 148),
                    rgb(147, 69, 0),
                    rgb(0, 98, 75),
                    rgb(141, 53, 115),
                    rgb(102, 92, 0),
                    rgb(85, 66, 148),
                ],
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
    pub(crate) fn measured(self) -> Color32 {
        self.series(3)
    }
    pub(crate) fn beam(self) -> Color32 {
        self.series(2)
    }
    pub(crate) fn time_bin(self) -> Color32 {
        self.series(1)
    }
    pub(crate) fn shadow(self) -> Color32 {
        Color32::from_black_alpha(if self.bg.r() < 128 { 76 } else { 20 })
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
pub(crate) fn contrast() {
    fn luminance(c: Color32) -> f64 {
        let linear = |v: u8| {
            let s = f64::from(v) / 255.;
            if s <= 0.04045 {
                s / 12.92
            } else {
                ((s + 0.055) / 1.055).powf(2.4)
            }
        };
        0.2126 * linear(c.r()) + 0.7152 * linear(c.g()) + 0.0722 * linear(c.b())
    }
    fn ratio(a: Color32, b: Color32) -> f64 {
        let (a, b) = (luminance(a), luminance(b));
        (a.max(b) + 0.05) / (a.min(b) + 0.05)
    }
    for dark in [false, true] {
        for contrast in [false, true] {
            let c = ThemeColors::palette(dark, contrast);
            let surfaces = [c.bg, c.bg2, c.bg3];
            let check = |name: &str, ink: Color32, on: &[Color32], floor: f64| {
                let min = on
                    .iter()
                    .map(|b| ratio(ink, *b))
                    .fold(f64::INFINITY, f64::min);
                eprintln!("contrast dark={dark} increased={contrast} {name} {min:.3}");
                assert!(min >= floor, "{name} {min}");
            };
            for (name, ink) in [
                ("Primary", c.fg),
                ("Secondary", c.fg2),
                ("Accent", c.accent),
                ("Success", c.success),
                ("Warning", c.warning),
                ("Error", c.error),
            ] {
                check(name, ink, &surfaces, 4.5);
            }
            for ink in c.series {
                check("Series", ink, &surfaces, 4.5);
            }
            check("Border", c.border, &surfaces, 3.);
            check("Focus", c.accent, &surfaces, 3.);
            check("Action", c.on_accent, &[c.accent], 4.5);
            check("Overlay", LIGHT_INK, &[DARK_INK], 3.);
        }
    }
}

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

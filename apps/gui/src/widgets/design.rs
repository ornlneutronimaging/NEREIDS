use crate::quantity as q;
use crate::state::{EndfFetchResult, EndfStatus, FetchTarget, ResolutionMode, SpectrumAxis};
use crate::theme::ThemeColors;
use egui::{Color32, CornerRadius, Margin, Response, RichText, Shadow, Stroke, Ui};
use egui_plot::{Line, PlotPoints, VLine};
use nereids_core::types::Isotope;
use nereids_io::endf::EndfLibrary;
use nereids_io::spectrum::{SpectrumUnit, SpectrumValueKind};
use nereids_physics::resolution::{Resolution, TabulatedResolution};

use std::sync::{Arc, mpsc};

pub(crate) fn dialog_close(ui: &mut Ui) -> bool {
    let layer = ui.layer_id();
    ui.ctx().memory_mut(|m| m.set_modal_layer(layer));
    ui.button("Close").clicked()
        || ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape))
}

pub(crate) fn trailing<R>(ui: &mut Ui, draw: impl FnOnce(&mut Ui) -> R) -> R {
    let id = ui.next_auto_id().with("trailing width");
    let width = ui.data(|d| d.get_temp::<f32>(id));
    if let Some(width) = width {
        ui.add_space((ui.available_width() - width).max(0.));
    }
    let row = ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
        ui.set_max_width(f32::INFINITY);
        draw(ui)
    });
    if width != Some(row.response.rect.width()) {
        ui.data_mut(|d| d.insert_temp(id, row.response.rect.width()));
        ui.ctx().request_repaint();
    }
    row.inner
}

pub(crate) fn field(
    ui: &mut Ui,
    label: &str,
    unit: &str,
    hint: &str,
    control: impl FnOnce(&mut Ui) -> Response,
) -> Response {
    ui.horizontal(|ui| {
        let height = crate::theme::size(ui, 25.);
        ui.spacing_mut().interact_size.y = height;
        ui.set_min_height(height);
        let width = match label {
            "Fit target" | "Fit path" => 68.,
            "Z" | "A" => 16.,
            q::VIEW => 36.,
            "Row"
            | "Column"
            | "Palette"
            | "Time bin"
            | q::MAP
            | "Min"
            | "Max"
            | "Start"
            | "End"
            | "Bins"
            | "Height"
            | "Width" => 46.,
            l if l == q::TEMPERATURE.name => 86.,
            _ if unit == q::DENSITY.unit => 46.,
            _ => 130.,
        };
        let width = crate::theme::size(ui, width);
        let l = ui
            .allocate_ui_with_layout(
                egui::vec2(width, ui.spacing().interact_size.y),
                egui::Layout::left_to_right(egui::Align::Center),
                |ui| {
                    ui.set_min_width(width);
                    ui.add_sized(
                        [width, height],
                        egui::Label::new(label).halign(egui::Align::Min),
                    )
                },
            )
            .inner;
        let r = control(ui).labelled_by(l.id);
        if !unit.is_empty() {
            ui.label(unit);
        }
        if !hint.is_empty() {
            ui.weak(hint);
        }
        #[cfg(test)]
        crate::walkthrough::surface::record_field(ui.ctx(), l.rect, r.rect);
        r
    })
    .inner
}

pub(crate) fn optional_number(
    ui: &mut Ui,
    value: &mut Option<f64>,
    speed: f64,
    quantity: q::Quantity,
    range: std::ops::RangeInclusive<f64>,
) -> Response {
    let empty = value.is_none();
    let mut number = value.unwrap_or_default();
    let positive = *range.start() > 0.;
    let widget = egui::DragValue::from_get_set(|new| {
        if let Some(v) = new {
            number = v;
            *value = (v.is_finite() && (!positive || v > 0.)).then_some(v);
        }
        number
    })
    .speed(speed)
    .range((*range.start()).min(0.)..=*range.end())
    .custom_formatter(move |v, _| {
        if empty {
            "Enter value".into()
        } else {
            quantity.editable(v)
        }
    });
    let r = ui.add(widget);
    if empty
        && !positive
        && ui.input(|i| {
            i.accesskit_action_requests(r.id, egui::accesskit::Action::SetValue)
                .any(|r| matches!(r.data, Some(egui::accesskit::ActionData::NumericValue(0.))))
        })
    {
        *value = Some(0.);
    }
    r
}

pub(crate) fn density_input(value: &mut f64) -> egui::DragValue<'_> {
    q::DENSITY
        .input(value)
        .speed(0.00001)
        .range(q::DENSITY.range())
        .max_decimals(10)
}

pub(crate) fn plot<'a>(ui: &Ui, name: &'static str) -> egui_plot::Plot<'a> {
    let major = |input: egui_plot::GridInput| {
        let step = input.base_step_size * (65. / 64.);
        let base = 10f64.powf(step.log10().floor());
        let nice = [1., 2., 5., 10.]
            .into_iter()
            .map(|x| x * base)
            .find(|s| *s > step)
            .unwrap_or(step);
        [nice; 3]
    };
    let tick = |mark: egui_plot::GridMark, _: &std::ops::RangeInclusive<f64>| {
        let precision = (-mark.step_size.log10()).ceil() as usize;
        if precision > 8 {
            format!("{:.3e}", mark.value)
        } else {
            format!("{:.precision$}", mark.value)
        }
    };
    egui_plot::Plot::new(name)
        .x_axis_formatter(tick)
        .y_axis_formatter(tick)
        .x_grid_spacer(egui_plot::uniform_grid_spacer(major))
        .y_grid_spacer(egui_plot::uniform_grid_spacer(major))
        .grid_spacing(64.0..=65.)
        .grid_color(ui.visuals().text_color().gamma_multiply(0.16))
}

pub(crate) fn key(ui: &mut Ui, color: Color32, series: q::Series<'_>) {
    let width = if matches!(series, q::Series::Isotope(..) | q::Series::Unknown(_)) {
        42.
    } else {
        18.
    };
    let (rect, _) = ui.allocate_exact_size(egui::vec2(width, 12.), egui::Sense::hover());
    let path = [rect.left_center(), rect.right_center()];
    let stroke = Stroke::new(1.6_f32, color);
    match series.style() {
        egui_plot::LineStyle::Solid
            if matches!(series, q::Series::Measured | q::Series::Transmission) =>
        {
            ui.painter().circle_filled(rect.center(), 3., color);
        }
        egui_plot::LineStyle::Solid => {
            ui.painter().line_segment(path, stroke);
        }
        egui_plot::LineStyle::Dashed { length } => ui.painter().extend(egui::Shape::dashed_line(
            &path,
            stroke,
            length,
            length * 0.5,
        )),
        egui_plot::LineStyle::Dotted { spacing } => ui
            .painter()
            .extend(egui::Shape::dotted_line(&path, color, spacing, 1.5)),
    }
    ui.label(series.name());
}

/// Display a bold title and secondary subtitle at 22 and 13 points before scaling.
pub(crate) fn content_header(ui: &mut Ui, title: &str, subtitle: &str) {
    let tc = ThemeColors::from_ctx(ui.ctx());
    ui.label(
        RichText::new(title)
            .size(crate::theme::size(ui, 22.0))
            .strong(),
    );
    if !subtitle.is_empty() {
        ui.label(
            RichText::new(subtitle)
                .size(crate::theme::size(ui, 13.0))
                .color(tc.fg2),
        );
    }
    ui.add_space(12.0);
}

/// Draw a padded card with bottom spacing.
pub(crate) fn card(ui: &mut Ui, add_contents: impl FnOnce(&mut Ui)) {
    let tc = ThemeColors::from_ctx(ui.ctx());

    let compact = ui.ctx().content_rect().width() < 1100.
        && crate::theme::settings(ui.ctx()).size.scale() > 1.;
    let card = egui::Frame::NONE
        .fill(tc.bg2)
        .stroke(Stroke::new(1.0_f32, tc.border))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(16, if compact { 5 } else { 16 }))
        .shadow(Shadow {
            offset: [0, 1],
            blur: 3,
            spread: 0,
            color: tc.shadow(),
        })
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            add_contents(ui);
        });
    #[cfg(test)]
    crate::walkthrough::surface::record_card(ui.ctx(), card.response.rect);
    let _ = card;
    ui.add_space(if compact { 2. } else { 14. });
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
            ui.label(
                RichText::new(title)
                    .size(crate::theme::size(ui, 14.0))
                    .strong(),
            );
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

/// Display a status badge with a four-point radius and bold ten-point text before scaling.
pub(crate) fn badge(ui: &mut Ui, text: &str, variant: BadgeVariant) {
    let c = ThemeColors::from_ctx(ui.ctx());
    let fg = match variant {
        BadgeVariant::Green => c.success,
        BadgeVariant::Orange => c.warning,
        BadgeVariant::Red => c.error,
    };
    let bg = c.bg3;
    egui::Frame::NONE
        .fill(bg)
        .corner_radius(CornerRadius::same(4))
        .inner_margin(Margin::symmetric(7, 2))
        .show(ui, |ui| {
            ui.label(
                RichText::new(text)
                    .size(crate::theme::size(ui, 10.0))
                    .color(fg)
                    .strong(),
            );
        });
}

/// Display a bold primary action on the accent fill.
pub(crate) fn btn_primary(ui: &mut Ui, text: &str) -> Response {
    let tc = ThemeColors::from_ctx(ui.ctx());
    let enabled = ui.is_enabled();
    let button = egui::Button::new(
        RichText::new(text)
            .size(crate::theme::size(ui, 14.0))
            .strong()
            .color(if enabled { tc.on_accent } else { tc.fg2 }),
    )
    .min_size(egui::vec2(128., 32.))
    .corner_radius(CornerRadius::same(6));
    ui.add(if enabled {
        button.fill(tc.accent)
    } else {
        button.frame(false)
    })
}

/// Display a horizontal row of bold summary values with small labels.
///
/// Each box has a six-point radius and 12 × 8 points of padding.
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
                        ui.label(
                            RichText::new(*value)
                                .size(crate::theme::size(ui, 16.0))
                                .strong(),
                        );
                        ui.label(
                            RichText::new(*label)
                                .size(crate::theme::size(ui, 10.0))
                                .color(tc.fg2),
                        );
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

pub(crate) fn isotope_chip(
    ui: &mut Ui,
    symbol: &str,
    value: f64,
    status: EndfStatus,
    enabled: bool,
    id: egui::Id,
) -> ChipAction {
    group_chip(ui, symbol, 1, value, status, enabled, id)
}

pub(crate) fn group_chip(
    ui: &mut Ui,
    name: &str,
    n: usize,
    value: f64,
    status: EndfStatus,
    enabled: bool,
    id: egui::Id,
) -> ChipAction {
    let mut action = ChipAction::None;
    let label = fetch_label(status, enabled);
    ui.push_id(id, |ui| {
        let menu = ui
            .menu_button(
                format!("{name}   {}   {label} ▾", q::DENSITY.value(value)),
                |ui| {
                    if ui
                        .button(if enabled { "Disable" } else { "Enable" })
                        .clicked()
                    {
                        action = ChipAction::ToggleEnabled;
                        ui.close();
                    }
                    if ui.button("Remove").clicked() {
                        action = ChipAction::Remove;
                        ui.close();
                    }
                },
            )
            .response
            .on_hover_text(format!("{n} isotope(s) · {}", q::DENSITY.with_unit(value)));
        ui.ctx().accesskit_node_builder(menu.id, |node| {
            node.set_label(format!("{name} · {label}"));
            node.set_value(q::DENSITY.value(value));
        });
    });
    action
}

/// Result from the resolution card widget.
pub(crate) struct ResolutionCardResult {
    pub(crate) enabled: bool,
    pub(crate) changed: bool,
}

/// Edit a parametric or tabulated resolution for the selected panel.
pub(crate) fn resolution_card(
    ui: &mut Ui,
    mut enabled: Option<bool>,
    mode: &mut ResolutionMode,
    flight_path_m: f64,
    dialogs: &mut crate::file_dialog::FileDialogs,
    target: crate::file_dialog::ResolutionTarget,
    expert: bool,
) -> ResolutionCardResult {
    let mut changed = false;

    card_with_header(ui, "Pulse family", None, |ui| {
        use nereids_analysis::defaults::{PULSE_FAMILIES, PulseFamily as Family};
        let name = |f| match f {
            Family::None => "None",
            Family::Moderator => "Moderator",
            Family::Gaussian => "Gaussian",
            Family::Tabulated => "From file",
        };
        let mut choice = enabled.map(|on| {
            if !on {
                Family::None
            } else if matches!(mode, ResolutionMode::Moderator { .. }) {
                Family::Moderator
            } else if matches!(mode, ResolutionMode::Gaussian { .. }) {
                Family::Gaussian
            } else {
                Family::Tabulated
            }
        });
        let previous = choice;
        field(ui, "Family", "", "", |ui| {
            egui::ComboBox::from_id_salt("family")
                .selected_text(choice.map_or("Choose response", name))
                .show_ui(ui, |ui| {
                    for item in PULSE_FAMILIES {
                        if item == Family::Moderator
                            && !matches!(target, crate::file_dialog::ResolutionTarget::Configure)
                        {
                            continue;
                        }
                        ui.selectable_value(&mut choice, Some(item), name(item));
                    }
                })
                .response
        });
        if choice != previous
            && let Some(choice) = choice
        {
            enabled = Some(choice != Family::None);
            if choice == Family::Moderator {
                *mode = ResolutionMode::moderator();
            }
            if choice == Family::Gaussian {
                *mode = ResolutionMode::default();
            }
            if choice == Family::Tabulated {
                *mode = ResolutionMode::Tabulated {
                    path: Default::default(),
                    source: None,
                    data: None,
                    error: None,
                };
            }
            changed = true;
        }
        if enabled != Some(true) {
            return;
        }
        if !flight_path_m.is_finite() || flight_path_m <= 0. {
            ui.label(crate::state::BROADENING_PATH_REQUIRED);
        }
        match mode {
            ResolutionMode::Moderator {
                shape,
                grid,
                nearest,
            } => {
                changed |= ui
                    .checkbox(nearest, "Use nearest pulse outside the grid")
                    .changed();
                let before = (*shape, *grid);
                for (value, (label, unit, lower, upper)) in shape.iter_mut().zip([
                    ("Prompt slope", "µs⁻¹ eV⁻½", f64::MIN, f64::MAX),
                    ("Prompt intercept", "µs⁻¹", f64::MIN, f64::MAX),
                    ("Storage rate", "µs⁻¹", f64::MIN_POSITIVE, f64::MAX),
                    ("Storage fraction", "", 0., 1.),
                    ("Burst σ", "µs", 0., f64::MAX),
                    ("Channel FWHM", "µs", 0., f64::MAX),
                ]) {
                    field(ui, label, unit, "", |ui| {
                        optional_number(ui, value, 0.001, q::NUMBER, lower..=upper)
                    });
                }
                if shape.contains(&None) {
                    ui.label(crate::notice::operation::MISSING_MODERATOR);
                }
                if expert {
                    ui.label("Synthesis grid");
                    for (label, value) in [
                        ("Minimum energy", &mut grid.0),
                        ("Maximum energy", &mut grid.1),
                    ] {
                        field(ui, label, "eV", "", |ui| {
                            ui.add(
                                egui::DragValue::new(value)
                                    .speed(0.001)
                                    .range(f64::MIN_POSITIVE..=f64::MAX),
                            )
                        });
                    }
                    for (label, value) in [
                        ("Reference energies", &mut grid.2),
                        ("Delay samples", &mut grid.3),
                    ] {
                        field(ui, label, "", "", |ui| {
                            ui.add(egui::DragValue::new(value).range(2..=50000))
                        });
                    }
                }
                changed |= before != (*shape, *grid);
            }
            ResolutionMode::Gaussian {
                delta_t_us,
                delta_l_m,
            } => {
                for (label, unit, width, speed) in [
                    ("Timing width", q::ORIGIN.unit, delta_t_us, 0.1),
                    ("Path width", q::PATH.unit, delta_l_m, 0.001),
                ] {
                    let previous = *width;
                    field(ui, label, unit, "", |ui| {
                        optional_number(ui, width, speed, q::for_unit(unit), 0.0..=f64::MAX)
                    })
                    .on_hover_text("Gaussian width W = √2 σ");
                    changed |= *width != previous;
                }
            }
            ResolutionMode::Tabulated { path, data, .. } => {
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
                                .size(crate::theme::size(ui, 11.0)),
                        );
                    }
                });
                if let Some(tab) = data {
                    let mut extend = tab.coverage.allows_nearest();
                    if ui
                        .checkbox(&mut extend, "Use nearest kernel outside the table")
                        .changed()
                    {
                        Arc::make_mut(tab).coverage = if extend {
                            nereids_physics::resolution::KernelCoverage::nearest()
                        } else {
                            Default::default()
                        };
                        changed = true;
                    }
                    let n = tab.ref_energies().len();
                    let e_min = tab.ref_energies().first().copied().unwrap_or(0.0);
                    let e_max = tab.ref_energies().last().copied().unwrap_or(0.0);
                    ui.label(
                        RichText::new(format!(
                            "{n} reference energies, {}–{}",
                            q::ENERGY.value(e_min),
                            q::ENERGY.with_unit(e_max)
                        ))
                        .size(crate::theme::size(ui, 11.0))
                        .color(crate::theme::ThemeColors::from_ctx(ui.ctx()).success),
                    );
                } else if !path.as_os_str().is_empty() {
                    ui.colored_label(
                        crate::theme::ThemeColors::from_ctx(ui.ctx()).error,
                        "File not loaded \u{2014} select a valid resolution file",
                    );
                }
            }
        }
    });

    ResolutionCardResult {
        changed,
        enabled: enabled == Some(true),
    }
}

/// Replace the tabulated resolution with the selected file.
pub(crate) fn apply_resolution_file(
    mode: &mut ResolutionMode,
    file: std::path::PathBuf,
    flight_path_m: f64,
) -> bool {
    let mut source = None;
    let (data, error) = match std::fs::read_to_string(&file)
        .map_err(|e| e.to_string())
        .and_then(|text| {
            source = Some(nereids_io::project::sources::Source::from_bytes(
                &file,
                text.as_bytes(),
            ));
            TabulatedResolution::from_text(&text, flight_path_m).map_err(|e| e.to_string())
        }) {
        Ok(tab) => (Some(Arc::new(tab)), None),
        Err(e) => (None, Some(e)),
    };
    *mode = ResolutionMode::Tabulated {
        path: file,
        source,
        data,
        error,
    };
    true
}

/// Map an `EndfLibrary` variant to its display name.
pub(crate) fn library_name(lib: EndfLibrary) -> &'static str {
    lib.name()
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
    progress: crate::jobs::Progress,
    tx: mpsc::Sender<EndfFetchResult>,
) -> Vec<String> {
    let retriever = nereids_io::endf::EndfRetriever::new();
    let mut warnings = Vec::new();
    for (idx, item) in work.iter().enumerate() {
        progress.update(idx, work.len());
        if progress.stopped() {
            break;
        }
        let mut messages = Vec::new();
        let result = match retriever
            .load_with_warnings(&item.isotope, item.library, None, |w| messages.push(w))
        {
            Ok(data) => {
                warnings.extend(messages);
                Ok(data)
            }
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
                        if progress.stopped() {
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
        if progress.stopped() {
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
    warnings
}

mod spectrum;
pub(crate) use spectrum::*;
pub(crate) fn fetch_label(status: EndfStatus, enabled: bool) -> &'static str {
    if !enabled {
        return "Off";
    }
    match status {
        EndfStatus::Loaded => "Loaded",
        EndfStatus::Failed => "Failed",
        EndfStatus::Fetching => "Loading",
        EndfStatus::Pending => "Pending",
    }
}

pub(crate) fn spectrum<R>(
    ui: &mut Ui,
    name: &'static str,
    build: impl FnOnce(&mut Ui, egui_plot::Plot<'_>) -> R,
) -> R {
    ui.scope(|ui| {
        let first = ui.next_auto_id();
        let base = ui.unique_id().value();
        let graph = plot(ui, name);
        let horizontal = egui::Id::new(base.wrapping_add(2));
        let vertical = egui::Id::new(base.wrapping_add(3));
        let tab = ui.input(|i| i.key_pressed(egui::Key::Tab));
        let backwards = ui.input(|i| i.modifiers.shift);
        let axes = tab
            && [horizontal, vertical].iter().all(|id| {
                ui.ctx()
                    .read_response(*id)
                    .is_some_and(|r| r.enabled() && r.sense.senses_drag())
            });
        // The left axis precedes the plot in reading order but receives its drag target last.
        if axes {
            ui.memory_mut(|m| {
                if !backwards && m.has_focus(horizontal) {
                    m.request_focus(vertical);
                } else {
                    m.interested_in_focus(vertical, ui.layer_id());
                }
            });
        }
        let result = build(ui, graph);
        if axes && backwards {
            ui.memory_mut(|m| m.interested_in_focus(horizontal, ui.layer_id()));
        }
        // A plot with one axis per direction allocates three consecutive drag targets.
        if first == egui::Id::new(base.wrapping_add(1)) {
            for (offset, target) in [
                (1, name),
                (2, "Zoom horizontal axis"),
                (3, "Zoom vertical axis"),
            ] {
                let id = egui::Id::new(base.wrapping_add(offset));
                if let Some(r) = ui.ctx().read_response(id)
                    && r.sense.senses_drag()
                {
                    ui.ctx()
                        .accesskit_node_builder(id, |node| node.set_label(target));
                }
            }
        }
        result
    })
    .inner
}

pub(crate) fn fetch_badge(ui: &mut Ui, status: EndfStatus) {
    let variant = match status {
        EndfStatus::Loaded => BadgeVariant::Green,
        EndfStatus::Failed => BadgeVariant::Red,
        _ => BadgeVariant::Orange,
    };
    badge(ui, fetch_label(status, true), variant);
}

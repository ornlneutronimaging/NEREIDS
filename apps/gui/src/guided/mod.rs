pub(crate) mod analyze;
pub(crate) mod bin;
pub(crate) mod configure;
pub(crate) mod detectability;
pub(crate) mod forward_model;
pub(crate) mod landing;
pub(crate) mod load;
pub(crate) mod normalize;
pub(crate) mod rebin;
pub(crate) mod result_widgets;
pub(crate) mod results;
pub(crate) mod tool_groups;
use crate::state::{AppState, EndfStatus, GuidedStep};

use egui::RichText;

pub(crate) fn can_save(state: &AppState) -> bool {
    state.has_results() || state.normalized.is_some() || load::has_required_data(state)
}

pub(crate) fn blocked(state: &AppState, step: GuidedStep) -> Option<&'static str> {
    use GuidedStep::*;
    if step == Results {
        return (!state.has_results()).then_some("Run a fit in Analyze first.");
    }
    if matches!(step, Landing | Load | ForwardModel | Detectability) {
        return None;
    }
    if !load::has_required_data(state) && state.normalized.is_none() {
        return Some(
            if state.sample_data.is_none() && state.input_mode == crate::state::InputMode::Hdf5Event
            {
                "Choose an event file and bin the events on Load."
            } else if state.sample_data.is_some()
                && state.input_mode == crate::state::InputMode::TransmissionTiff
            {
                "Supply matching uncertainties or choose an unweighted fit on Load."
            } else if state.sample_data.is_some() && state.open_beam_data.is_none() {
                "Choose a matching open beam on Load."
            } else {
                "Finish selecting data on Load."
            },
        );
    }
    if step == Configure {
        return None;
    }
    if let Some(reason) = state.fit_path_requirement() {
        return Some(reason);
    }
    if state.response_missing() {
        return Some("Choose an instrument response in Set up.");
    }
    if state.resolution_enabled {
        match &state.resolution_mode {
            crate::state::ResolutionMode::Moderator { shape, .. } if shape.contains(&None) => {
                return Some(crate::notice::operation::MISSING_MODERATOR);
            }
            crate::state::ResolutionMode::Gaussian {
                delta_t_us,
                delta_l_m,
            } if delta_t_us.is_none()
                || delta_l_m.is_none()
                || (*delta_t_us, *delta_l_m) == (Some(0.), Some(0.)) =>
            {
                return Some(crate::quantity::MISSING_WIDTHS);
            }
            crate::state::ResolutionMode::Tabulated { data: None, .. } => {
                return Some("Load a pulse file in Set up.");
            }
            _ => {}
        }
    }
    let entries = state
        .isotope_entries
        .iter()
        .filter(|e| e.enabled)
        .map(|e| e.endf_status)
        .chain(
            state
                .isotope_groups
                .iter()
                .filter(|g| g.enabled)
                .map(|g| g.overall_status()),
        );
    if entries.clone().next().is_none() {
        return Some("Add an isotope or element in Set up.");
    }
    if entries.clone().any(|s| s == EndfStatus::Failed) {
        return Some("Remove or retry failed isotopes in Set up.");
    }
    if entries.into_iter().any(|s| s != EndfStatus::Loaded) {
        return Some("Wait for nuclear data in Set up.");
    }
    if step == Analyze
        && let Some(reason) = normalize::exposure_required(state)
    {
        return Some(reason);
    }
    if step == Analyze && (state.normalized.is_none() || state.energies.is_none()) {
        return normalize::exposure_hint(state).or(Some("Normalize the data first."));
    }
    None
}

pub(crate) fn step_bar(ui: &mut egui::Ui, state: &mut AppState) {
    let compact = ui.available_width() < 1000.;
    for (i, step) in GuidedStep::STEPS.into_iter().enumerate().skip(1) {
        let reason = blocked(state, step);
        let current = state.guided_step == step;
        let complete = GuidedStep::STEPS
            .get(i + 1)
            .is_some_and(|&next| blocked(state, next).is_none());
        let mark = step_mark(current, reason.is_some(), complete);
        let name = format!("{i}  {}", step.label());
        let label = if compact {
            format!("{mark}{i}")
        } else {
            format!("{mark} {name}")
        };
        let text = if current {
            RichText::new(label).strong().underline()
        } else {
            RichText::new(label)
        };
        let step_button =
            crate::theme::control(ui, reason.is_none(), egui::Button::new(text).frame(false))
                .on_hover_text(&name);
        let hint = reason.map(|why| format!("{name}  ·  {why}"));
        let step_button = crate::jobs::hint(step_button, hint.as_deref());
        ui.ctx().accesskit_node_builder(step_button.id, |n| {
            let status = match mark {
                "▶" => "Current",
                "–" => "Unavailable",
                "✓" => "Done",
                _ => "Available",
            };
            n.set_label(format!("{name} · {status}"));
            if let Some(reason) = reason {
                n.set_description(reason);
            }
        });
        if step_button.clicked() {
            state.guided_step = step;
        }
    }
}

fn advance(state: &mut AppState) {
    if let Some(&step) = GuidedStep::STEPS.get(state.guided_step as usize + 1) {
        if let Some(reason) = blocked(state, step) {
            state.notices.refuse(state.guided_step, None, reason.into());
        } else {
            state.guided_step = step;
        }
    }
}

fn title(ui: &mut egui::Ui, state: &mut AppState, action: &str, reason: Option<&str>) -> bool {
    let busy = state.job.is_some();
    let action = if busy { "Cancel" } else { action };
    let reason = if busy {
        state
            .job
            .as_ref()
            .filter(|j| !j.can_cancel())
            .map(|_| "Finishing the write.")
    } else {
        reason
    };
    let clicked = ui
        .allocate_ui_with_layout(
            egui::vec2(ui.available_width(), crate::theme::size(ui, 26.).max(32.)),
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                let title = if state.guided_step == GuidedStep::Landing {
                    "Neutron resonance imaging"
                } else {
                    state.guided_step.label()
                };
                let heading = ui.label(
                    RichText::new(title)
                        .size(crate::theme::size(ui, 23.))
                        .strong(),
                );
                let (left, click) = crate::widgets::design::trailing(ui, |ui| {
                    let left = ui.next_widget_position().x;
                    if state.guided_step != GuidedStep::Landing
                        && ui
                            .add(egui::Button::new("Previous step").frame(false))
                            .clicked()
                    {
                        state.nav_prev();
                    }
                    let response = crate::theme::enabled_ui(ui, reason.is_none(), |ui| {
                        crate::widgets::design::btn_primary(ui, action)
                    })
                    .inner;
                    let response = crate::jobs::hint(response, reason);
                    #[cfg(test)]
                    crate::walkthrough::surface::record_title(
                        ui.ctx(),
                        heading.rect,
                        response.rect,
                    );
                    (left, response.clicked())
                });
                let message = match (&state.job, reason) {
                    (Some(job), Some(why)) => Some(format!("{} · {why}", job.text())),
                    (Some(job), None) => Some(job.text()),
                    (None, why) => why.map(str::to_owned),
                };
                if let Some(text) = message {
                    let mut rect = heading.rect;
                    rect.min.x = rect.max.x + ui.spacing().item_spacing.x;
                    rect.max.x = left - ui.spacing().item_spacing.x;
                    if rect.is_positive() {
                        ui.put(rect, egui::Label::new(text).wrap());
                    }
                }
                click
            },
        )
        .inner;
    if busy && clicked {
        crate::jobs::cancel(state);
    }
    crate::edits::banner(state);
    if matches!(
        state.guided_step,
        GuidedStep::Normalize | GuidedStep::Results
    ) && let Some(hint) = normalize::exposure_hint(state)
    {
        ui.label(hint);
    } else {
        ui.skip_ahead_auto_ids(1);
    }
    // Reserve one ID even without a notice so typing keeps focus when one appears.
    if state
        .notices
        .active
        .iter()
        .any(|n| n.step == state.guided_step || n.action == Some(crate::notice::Action::Cleared))
    {
        ui.scope(|ui| crate::notice::present(ui, state));
    } else {
        ui.skip_ahead_auto_ids(1);
    }
    if state.job.as_ref().is_some_and(|j| {
        !matches!(
            j.op,
            crate::notice::Operation::Map
                | crate::notice::Operation::Pixel
                | crate::notice::Operation::Region
        ) || matches!(
            state.guided_step,
            GuidedStep::Load | GuidedStep::Landing | GuidedStep::Normalize
        )
    }) {
        ui.label("Wait for the job or cancel it to change these settings.");
        crate::theme::disable(ui);
    }
    clicked && !busy
}

fn continue_to(ui: &mut egui::Ui, state: &mut AppState, next: GuidedStep) {
    if title(
        ui,
        state,
        &format!("Continue to {}", next.label()),
        blocked(state, next),
    ) {
        advance(state);
    }
    ui.add_space(12.);
}

pub(crate) fn shortcuts(ctx: &egui::Context, state: &mut AppState) {
    use egui::{Key, Modifiers};
    if state.about
        || state.show_history_window
        || state.show_analyze_fit_info
        || state.show_isotope_track_picker
        || state.notices.details.is_some()
        || state.text_was_focused
        || ctx.text_edit_focused()
        || state.confirm.is_some()
        || state.notices.log.is_some()
        || state.file_dialogs.dialog_in_flight()
        || state.periodic_table_open
        || state.show_save_modal
        || egui::Popup::is_any_open(ctx)
    {
        return;
    }
    let key = |m, k| ctx.input_mut(|i| i.consume_key(m, k));
    if state.job.is_some() && key(Modifiers::NONE, Key::Escape) {
        crate::jobs::cancel(state);
    } else if key(Modifiers::COMMAND, Key::S) {
        if crate::jobs::busy(state) {
            return;
        }
        if !can_save(state) {
            state.notices.refuse(
                state.guided_step,
                None,
                "Finish Load before saving a project.".into(),
            );
        } else if state.is_saving {
            state.notices.refuse(
                state.guided_step,
                Some(crate::notice::Operation::Save),
                "Save already in progress.".into(),
            );
        } else {
            crate::project::save_project_quick(state);
        }
    } else if key(Modifiers::COMMAND, Key::O) {
        if crate::jobs::busy(state) {
            return;
        }
        crate::project::load_project_dialog(state);
    } else if key(Modifiers::COMMAND | Modifiers::SHIFT, Key::Z) || key(Modifiers::CTRL, Key::Y) {
        crate::edits::undo(state, true);
    } else if key(Modifiers::COMMAND, Key::Z) {
        crate::edits::undo(state, false);
    } else if key(Modifiers::ALT, Key::ArrowLeft) {
        state.nav_prev();
    } else if key(Modifiers::ALT, Key::ArrowRight) {
        advance(state);
    } else if state.guided_step == GuidedStep::Analyze && key(Modifiers::COMMAND, Key::Enter) {
        analyze::run_selected(state);
    }
}

pub(crate) fn guided_content(ui: &mut egui::Ui, state: &mut AppState) {
    use GuidedStep::*;
    if state.guided_step != Analyze {
        state.show_analyze_fit_info = false;
    }
    match state.guided_step {
        Landing | Load | Configure | Normalize => {
            let width = ui.available_width().min(if state.guided_step == Landing {
                680.
            } else {
                880.
            });
            ui.horizontal(|ui| {
                ui.add_space(
                    ((ui.available_width() - width) * 0.5 - ui.spacing().item_spacing.x).max(0.),
                );
                ui.vertical(|ui| {
                    ui.set_width(width);
                    match state.guided_step {
                        Landing => landing::landing_step(ui, state),
                        Load => load::load_step(ui, state),
                        Configure => configure::configure_step(ui, state),
                        _ => normalize::normalize_step(ui, state),
                    }
                });
            });
        }
        Analyze => analyze::analyze_step(ui, state),
        Results => results::results_step(ui, state),
        tool => {
            if ui
                .button(format!("Back to {}", state.previous().label()))
                .clicked()
            {
                state.nav_prev();
                return;
            }
            crate::edits::banner(state);
            if state.job.is_some() {
                title(ui, state, "Cancel", None);
            } else {
                crate::notice::present(ui, state);
            }
            if state.paused.contains(&crate::notice::Operation::Fetch)
                && crate::notice::Operation::Fetch.clicked(ui, state, "Retry nuclear data")
            {
                state.paused.remove(&crate::notice::Operation::Fetch);
            }
            if state.job.is_some() {
                crate::theme::disable(ui);
            }
            if tool == ForwardModel {
                forward_model::forward_model_step(ui, state);
            } else {
                detectability::detectability_step(ui, state);
            }
        }
    }
}

pub(crate) fn history_window(ctx: &egui::Context, state: &mut AppState) {
    if !state.show_history_window {
        return;
    }

    let mut open = state.show_history_window;
    egui::Window::new("Processing History")
        .default_width(420.0)
        .default_height(320.0)
        .resizable(true)
        .collapsible(false)
        .show(ctx, |ui| {
            open = !crate::widgets::design::dialog_close(ui);
            ui.label(
                RichText::new(format!("{} events", state.provenance_log.len()))
                    .small()
                    .weak(),
            );
            ui.separator();
            egui::ScrollArea::vertical()
                .auto_shrink([false; 2])
                .show(ui, |ui| {
                    for event in state.provenance_log.iter().rev() {
                        let ts = event.formatted_timestamp();
                        let kind = event.kind.label();
                        ui.horizontal_wrapped(|ui| {
                            ui.label(RichText::new(&ts).size(crate::theme::size(ui, 11.0)).weak());
                            ui.label(
                                RichText::new(kind)
                                    .size(crate::theme::size(ui, 11.0))
                                    .strong()
                                    .color(crate::theme::ThemeColors::from_ctx(ui.ctx()).accent),
                            );
                        });
                        ui.label(RichText::new(&event.message).size(crate::theme::size(ui, 12.0)));
                        ui.add_space(4.0);
                    }
                });
        });
    state.show_history_window = open;
}

pub(crate) fn step_mark(current: bool, blocked: bool, complete: bool) -> &'static str {
    if current {
        "▶"
    } else if blocked {
        "–"
    } else if complete {
        "✓"
    } else {
        ""
    }
}

fn warning_label(ui: &mut egui::Ui, message: &str) {
    let color = crate::theme::ThemeColors::from_ctx(ui.ctx()).warning;
    ui.colored_label(color, format!("⚠ {message}"));
}

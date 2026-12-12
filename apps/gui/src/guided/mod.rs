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
use crate::theme::semantic;
use egui::{Color32, RichText};

pub(crate) fn can_save(state: &AppState) -> bool {
    state.has_results() || state.normalized.is_some() || load::has_required_data(state)
}

fn blocked(state: &AppState, step: GuidedStep) -> Option<&'static str> {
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
    if step == Analyze && (state.normalized.is_none() || state.energies.is_none()) {
        return Some("Normalize the data first.");
    }
    None
}

pub(crate) fn step_bar(ui: &mut egui::Ui, state: &mut AppState) {
    let compact = ui.available_width() < 1000. || state.is_fitting;
    for (i, step) in GuidedStep::STEPS.into_iter().enumerate() {
        let reason = blocked(state, step);
        let current = state.guided_step == step;
        let complete = GuidedStep::STEPS
            .get(i + 1)
            .is_some_and(|&next| blocked(state, next).is_none());
        let mark = if current {
            "▶"
        } else if reason.is_some() {
            "–"
        } else if complete {
            "✓"
        } else {
            ""
        };
        let name = format!("{}  {}", i + 1, step.label());
        let label = if compact {
            format!("{mark}{}", i + 1)
        } else {
            format!("{mark} {name}")
        };
        let text = if current {
            RichText::new(label).strong().underline()
        } else {
            RichText::new(label)
        };
        if ui
            .add_enabled(reason.is_none(), egui::Button::new(text).frame(false))
            .on_hover_text(&name)
            .on_disabled_hover_text(format!("{name}  ·  {}", reason.unwrap_or_default()))
            .clicked()
        {
            state.guided_step = step;
        }
    }
}

fn advance(state: &mut AppState) {
    if let Some(&step) = GuidedStep::STEPS.get(state.guided_step as usize + 1) {
        if let Some(reason) = blocked(state, step) {
            state.status_message = reason.into();
        } else {
            state.guided_step = step;
        }
    }
}

fn continue_to(ui: &mut egui::Ui, state: &mut AppState, next: GuidedStep) {
    let reason = blocked(state, next);
    if let Some(message) = reason {
        ui.label(message);
    }
    ui.add_enabled_ui(reason.is_none(), |ui| {
        if crate::widgets::design::btn_primary(ui, &format!("Continue to {}", next.label()))
            .clicked()
        {
            advance(state);
        }
    });
}

pub(crate) fn shortcuts(ctx: &egui::Context, state: &mut AppState) {
    use egui::{Key, Modifiers};
    if state.file_dialogs.dialog_in_flight()
        || state.periodic_table_open
        || state.show_save_modal
        || egui::Popup::is_any_open(ctx)
    {
        return;
    }
    let key = |m, k| ctx.input_mut(|i| i.consume_key(m, k));
    if key(Modifiers::COMMAND, Key::S) {
        if !can_save(state) {
            state.status_message = "Finish Load before saving a project.".into();
        } else if state.is_saving {
            state.status_message = "Save already in progress.".into();
        } else {
            crate::project::save_project_quick(state);
        }
    } else if key(Modifiers::COMMAND, Key::O) {
        crate::project::load_project_dialog(state);
    } else if key(Modifiers::ALT, Key::ArrowLeft) {
        state.nav_prev();
    } else if key(Modifiers::ALT, Key::ArrowRight) {
        advance(state);
    } else if key(Modifiers::NONE, Key::Escape) && state.is_fitting {
        state.cancel_spatial_map();
        state.status_message = crate::state::MAP_CANCELLED.into();
    } else if state.guided_step == GuidedStep::Analyze && key(Modifiers::COMMAND, Key::Enter) {
        analyze::run_selected(state);
    }
}

pub(crate) fn guided_content(ui: &mut egui::Ui, state: &mut AppState) {
    use GuidedStep::*;
    match state.guided_step {
        Landing => landing::landing_step(ui, state),
        Load => load::load_step(ui, state),
        Configure => configure::configure_step(ui, state),
        Normalize => normalize::normalize_step(ui, state),
        Analyze => analyze::analyze_step(ui, state),
        Results => results::results_step(ui, state),
        tool => {
            if ui
                .button(format!("Back to {}", state.tool_origin.label()))
                .clicked()
            {
                state.nav_prev();
                return;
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
    if !state.show_history_window || state.provenance_log.is_empty() {
        return;
    }

    let mut open = state.show_history_window;
    egui::Window::new("Processing History")
        .open(&mut open)
        .default_width(420.0)
        .default_height(320.0)
        .resizable(true)
        .collapsible(false)
        .show(ctx, |ui| {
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
                            ui.label(RichText::new(&ts).size(11.0).weak());
                            ui.label(
                                RichText::new(kind)
                                    .size(11.0)
                                    .strong()
                                    .color(kind_color(event.kind)),
                            );
                        });
                        ui.label(RichText::new(&event.message).size(12.0));
                        ui.add_space(4.0);
                    }
                });
        });
    state.show_history_window = open;
}

/// Map provenance event kind to a display color.
fn kind_color(kind: crate::state::ProvenanceEventKind) -> Color32 {
    use crate::state::ProvenanceEventKind::*;
    match kind {
        DataLoaded => Color32::from_rgb(0x00, 0x7a, 0xff),
        ConfigChanged => semantic::YELLOW,
        Normalized => semantic::GREEN,
        AnalysisRun => Color32::from_rgb(0xaf, 0x52, 0xde),
        Exported => semantic::GREEN,
        ProjectSaved => Color32::from_rgb(0x00, 0x7a, 0xff),
        ProjectLoaded => Color32::from_rgb(0x00, 0x7a, 0xff),
    }
}

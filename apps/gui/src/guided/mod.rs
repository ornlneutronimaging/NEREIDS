//! Guided mode: wizard-style workflow with numbered steps.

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
pub(crate) mod sidebar;
pub(crate) mod wizard;

use crate::state::{AppState, GuidedStep};

/// Render the guided mode content area for the current step.
pub(crate) fn guided_content(ui: &mut egui::Ui, state: &mut AppState) {
    match state.guided_step {
        GuidedStep::Landing => landing::landing_step(ui, state),
        GuidedStep::Wizard => wizard::wizard_step(ui, state),
        GuidedStep::Configure => configure::configure_step(ui, state),
        GuidedStep::Load => load::load_step(ui, state),
        GuidedStep::Bin => bin::bin_step(ui, state),
        GuidedStep::Rebin => rebin::rebin_step(ui, state),
        GuidedStep::Normalize => normalize::normalize_step(ui, state),
        GuidedStep::Analyze => analyze::analyze_step(ui, state),
        GuidedStep::Results => results::results_step(ui, state),
        GuidedStep::ForwardModel => forward_model::forward_model_step(ui, state),
        GuidedStep::Detectability => detectability::detectability_step(ui, state),
    }
}
pub(crate) mod tool_groups;

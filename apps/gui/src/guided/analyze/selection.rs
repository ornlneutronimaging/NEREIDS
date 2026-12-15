use super::*;

pub(super) fn target_name(target: Selection) -> &'static str {
    match target {
        Selection::Pixel => "Pixel",
        Selection::Region => "Region",
        Selection::Map => q::MAP,
    }
}

pub(super) fn fit_blocked(state: &AppState) -> Option<&'static str> {
    crate::guided::blocked(state, crate::state::GuidedStep::Analyze).or_else(|| {
        state
            .temperature_k
            .is_none()
            .then_some("Enter the free-gas effective temperature in kelvin.")
    })
}

pub(crate) fn run_selected(state: &mut AppState) {
    if crate::jobs::busy(state) {
        return;
    }
    if let Some(message) = fit_blocked(state) {
        state
            .notices
            .refuse(state.guided_step, None, message.into());
    } else if state.target == Selection::Region && state.rois.is_empty() {
        state.notices.refuse(
            state.guided_step,
            None,
            "Shift-drag on the image to draw a region.".into(),
        );
    } else {
        run(state, state.target);
    }
}

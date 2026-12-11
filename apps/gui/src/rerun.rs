//! Rerun stages invalidated by Studio parameter changes.

use crate::state::{AppState, GuidedStep};

/// Execute the pipeline from the earliest dirty stage.
///
/// Returns `Ok(false)` if nothing is dirty (no re-run needed).
/// Returns `Ok(true)` if stages were dispatched.
pub(crate) fn run_from_dirty(state: &mut AppState) -> Result<bool, String> {
    match state.dirty_from {
        Some(step) => {
            run_pipeline(state, step)?;
            Ok(true)
        }
        None => Ok(false),
    }
}

/// Dispatch enabled stages beginning at the first invalidated step.
fn run_pipeline(state: &mut AppState, from_step: GuidedStep) -> Result<(), String> {
    let from_order = from_step as u8;

    let stages: Vec<GuidedStep> = state
        .pipeline
        .iter()
        .map(|e| e.step)
        .filter(|&s| (s as u8) >= from_order)
        .collect();

    let mut normalized_ran = false;

    for step in &stages {
        match step {
            GuidedStep::Rebin => {
                run_rebin(state)?;
            }
            GuidedStep::Normalize => {
                run_normalize(state)?;
                normalized_ran = true;
            }
            GuidedStep::Analyze => {
                // Beamline edits invalidate the energy grid even when the workflow omits normalization.
                if !normalized_ran && from_order <= (GuidedStep::Normalize as u8) {
                    run_normalize(state)?;
                }

                crate::guided::analyze::run(state, crate::guided::analyze::Selection::Map);
                return Ok(());
            }
            _ => {}
        }
    }

    state.clear_dirty();
    Ok(())
}

/// Rebin fresh counts once when the grouping factor exceeds one.
fn run_rebin(state: &mut AppState) -> Result<(), String> {
    if state.rebin_factor <= 1 || state.rebin_applied {
        return Ok(());
    }

    if state.sample_data.is_none() {
        state.status_message = "Rebin skipped: no data loaded".into();
        return Ok(());
    }

    crate::guided::rebin::apply_rebin(state)
}

/// Clear cached normalization and energy data before recomputing them.
fn run_normalize(state: &mut AppState) -> Result<(), String> {
    use crate::state::InputMode;

    state.normalized = None;
    state.energies = None;

    match state.input_mode {
        InputMode::TransmissionTiff | InputMode::Hdf5Histogram | InputMode::Hdf5Event => {
            if state.sample_data.is_some() {
                if state.open_beam_data.is_some() {
                    crate::guided::normalize::normalize_hdf5_with_ob(state);
                } else {
                    crate::guided::normalize::prepare_transmission(state);
                }
            }
            if state.normalized.is_none() {
                return Err("Failed to prepare transmission data".into());
            }
        }
        InputMode::TiffPair => {
            if state.sample_data.is_none() || state.open_beam_data.is_none() {
                return Err("Missing sample or open beam data for normalization".into());
            }
            crate::guided::normalize::normalize_data(state);
            if state.normalized.is_none() {
                return Err("Normalization failed — check status message".into());
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_workflow_skips_rerun() {
        assert!(!run_from_dirty(&mut AppState::default()).unwrap());
    }
}

//! Count and edge rebinning for the guided workflow.

use std::sync::Arc;

use crate::state::{AppState, InputMode};
use crate::theme::ThemeColors;
use crate::widgets::design;
use nereids_io::spectrum::SpectrumValueKind;

/// Render the Rebin step.
pub fn rebin_step(ui: &mut egui::Ui, state: &mut AppState) {
    design::content_header(
        ui,
        "Rebin Energy Axis",
        "Optionally coarsen the energy binning (this step can be skipped)",
    );

    let n_bins = current_bin_count(state);

    design::card_with_header(ui, "Rebinning", None, |ui| {
        let tc = ThemeColors::from_ctx(ui.ctx());

        // Current bin count
        if let Some(n) = n_bins {
            ui.label(format!("Current bins: {n}"));
        } else {
            ui.label(egui::RichText::new("No spectrum data available.").color(tc.fg3));
            return;
        }
        let n = n_bins.unwrap();

        ui.add_space(4.0);

        if state.rebin_applied {
            // Show applied state
            ui.horizontal(|ui| {
                design::badge(
                    ui,
                    &format!("Rebinned \u{00d7}{}", state.rebin_factor),
                    design::BadgeVariant::Green,
                );
                if ui.button("Undo").clicked() {
                    // Clear data to trigger auto-load from disk
                    state.sample_data = None;
                    state.open_beam_data = None;
                    state.open_beam_tof_axis = None;
                    state.spectrum_values = None;
                    state.rebin_applied = false;
                    state.rebin_factor = 1;
                    state.load_error = false;
                    state.invalidate_results();
                    state.log_provenance(
                        crate::state::ProvenanceEventKind::ConfigChanged,
                        "Rebin undone — reloading original data",
                    );
                    // Navigate back to Load so auto-load re-triggers
                    state.guided_step = crate::state::GuidedStep::Load;
                }
            });
        } else if let Err(message) = rebin_inputs(state) {
            ui.label(egui::RichText::new(message).color(tc.fg3));
        } else {
            // Factor selector
            ui.horizontal(|ui| {
                ui.label("Factor:");
                ui.add(
                    egui::DragValue::new(&mut state.rebin_factor)
                        .range(1..=n)
                        .speed(0.2),
                );
                for &f in &[2, 4, 8] {
                    if f <= n
                        && ui
                            .selectable_label(state.rebin_factor == f, format!("{f}x"))
                            .clicked()
                    {
                        state.rebin_factor = f;
                    }
                }
            });

            // Preview result
            if state.rebin_factor > 1 {
                let n_new = n.div_ceil(state.rebin_factor);
                ui.label(
                    egui::RichText::new(format!("{n} \u{2192} {n_new} bins"))
                        .size(12.0)
                        .color(tc.fg2),
                );
            }

            ui.add_space(4.0);

            // Apply button
            let can_apply = state.rebin_factor > 1 && state.sample_data.is_some();
            ui.add_enabled_ui(can_apply, |ui| {
                if ui.button("Apply Rebinning").clicked() {
                    if let Err(message) = apply_rebin(state) {
                        state.status_message = message;
                    }
                }
            });
        }
    });

    // Stat row
    if let Some(n) = n_bins {
        let label = format!("{n}");
        design::stat_row(ui, &[(&label, "energy bins")]);
    }

    // Nav buttons — always passable (optional step)
    match design::nav_buttons(ui, Some("\u{2190} Back"), "Continue \u{2192}", true, "") {
        design::NavAction::Back => state.nav_prev(),
        design::NavAction::Continue => state.nav_next(),
        design::NavAction::None => {}
    }
}

fn current_bin_count(state: &AppState) -> Option<usize> {
    let vals = state.spectrum_values.as_ref()?;
    Some(if state.spectrum_kind == SpectrumValueKind::BinEdges {
        vals.len().saturating_sub(1)
    } else {
        vals.len()
    })
}

fn rebin_inputs(state: &AppState) -> Result<(), String> {
    if state.input_mode == InputMode::TransmissionTiff
        || (state.input_mode == InputMode::TiffPair && state.open_beam_data.is_none())
    {
        return Err("Rebinning requires sample and open-beam counts.".into());
    }
    if state.spectrum_kind != SpectrumValueKind::BinEdges {
        return Err("Rebinning requires bin edges.".into());
    }
    let sample = state
        .sample_data
        .as_ref()
        .ok_or("Load sample counts to rebin.")?;
    let edges = state
        .spectrum_values
        .as_ref()
        .ok_or("Load bin edges to rebin.")?;
    if edges.len().checked_sub(1) != Some(sample.shape()[0])
        || state
            .open_beam_data
            .as_ref()
            .is_some_and(|ob| ob.shape() != sample.shape())
    {
        return Err(
            "Rebinning requires matching sample, open-beam and bin-edge dimensions.".into(),
        );
    }
    Ok(())
}

pub(crate) fn apply_rebin(state: &mut AppState) -> Result<(), String> {
    rebin_inputs(state)?;
    state.invalidate_fit_results();
    let factor = state.rebin_factor;
    let sample = nereids_io::reduce::rebin_counts(state.sample_data.as_ref().unwrap(), factor);
    let ob = state
        .open_beam_data
        .as_ref()
        .map(|counts| Arc::new(nereids_io::reduce::rebin_counts(counts, factor)));
    let edges = nereids_io::reduce::rebin_edges(state.spectrum_values.as_ref().unwrap(), factor);
    state.preview_image = Some(sample.sum_axis(ndarray::Axis(0)));
    state.sample_data = Some(Arc::new(sample));
    state.open_beam_data = ob;
    state.spectrum_values = Some(Arc::new(edges));
    if state.open_beam_tof_axis.is_some() {
        state.open_beam_tof_axis = state.spectrum_values.clone();
    }

    state.rebin_applied = true;
    state.energies = None;
    state.status_message = format!("Rebinned by factor {factor}");
    state.log_provenance(
        crate::state::ProvenanceEventKind::ConfigChanged,
        format!("Rebinned by factor {factor}"),
    );
    Ok(())
}

#[cfg(test)]
mod tests;

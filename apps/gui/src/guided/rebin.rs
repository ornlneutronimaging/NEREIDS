//! Count and edge rebinning for the guided workflow.

use std::sync::Arc;

use crate::state::{AppState, InputMode};
use crate::theme::ThemeColors;
use crate::widgets::design;
use nereids_io::spectrum::SpectrumValueKind;

/// Render the Rebin step.
pub(crate) fn rebin_step(ui: &mut egui::Ui, state: &mut AppState) {
    let n_bins = current_bin_count(state);

    design::card_with_header(ui, "Rebinning", None, |ui| {
        let tc = ThemeColors::from_ctx(ui.ctx());

        if let Some(n) = n_bins {
            ui.label(format!("Current bins: {n}"));
        } else {
            ui.label(egui::RichText::new("No spectrum data available.").color(tc.fg2));
            return;
        }
        let n = n_bins.unwrap();

        ui.add_space(4.0);

        if state.rebin_applied {
            ui.horizontal(|ui| {
                design::badge(
                    ui,
                    &format!("Rebinned \u{00d7}{}", state.rebin_factor),
                    design::BadgeVariant::Green,
                );
                if ui.button("Undo").clicked() {
                    crate::edits::replace(state, "reload the original bins".into(), |state| {
                        state.sample_data = None;
                        state.open_beam_data = None;
                        state.open_beam_tof_axis = None;
                        state.axis.values.clear();
                        state.rebin_applied = false;
                        state.rebin_factor = 1;
                        state.load_error = false;
                        state.invalidate_results();
                        state.log_provenance(
                            crate::state::ProvenanceEventKind::ConfigChanged,
                            "Rebin undone — reloading original data",
                        );
                        state.guided_step = crate::state::GuidedStep::Load;
                    });
                }
            });
        } else if let Err(message) = rebin_inputs(state) {
            if !state
                .notices
                .active
                .iter()
                .any(|n| n.operation == Some(nereids_analysis::Operation::Rebin))
            {
                ui.label(egui::RichText::new(message.to_string()).color(tc.fg2));
            }
        } else {
            ui.horizontal(|ui| {
                design::field(ui, "Factor", "", "", |ui| {
                    ui.add(
                        egui::DragValue::new(&mut state.rebin_factor)
                            .range(1..=n)
                            .speed(0.2),
                    )
                });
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

            if state.rebin_factor > 1 {
                let n_new = n.div_ceil(state.rebin_factor);
                ui.label(
                    egui::RichText::new(format!("{n} \u{2192} {n_new} bins"))
                        .size(crate::theme::size(ui, 12.0))
                        .color(tc.fg2),
                );
            }

            ui.add_space(4.0);

            let can_apply = state.rebin_factor > 1 && state.sample_data.is_some();
            ui.add_enabled_ui(can_apply, |ui| {
                if ui.button("Apply Rebinning").clicked() {
                    start(state);
                }
            });
        }
    });

    if let Some(n) = n_bins {
        let label = format!("{n}");
        design::stat_row(ui, &[(&label, crate::quantity::ENERGY_BINS)]);
    }
}

fn current_bin_count(state: &AppState) -> Option<usize> {
    let vals = state.spectrum_values()?;
    Some(if state.axis.kind == SpectrumValueKind::BinEdges {
        vals.len().saturating_sub(1)
    } else {
        vals.len()
    })
}

pub(crate) fn start(state: &mut AppState) {
    let op = nereids_analysis::Operation::Rebin;
    crate::jobs::start(state, op, move |s| {
        if let Err(error) = apply_rebin(s) {
            s.notices.analysis(op, error);
        }
    });
}

fn rebin_inputs(state: &AppState) -> Result<(), nereids_analysis::AnalysisError> {
    if state.input_mode == InputMode::TransmissionTiff
        || (state.input_mode == InputMode::TiffPair && state.open_beam_data.is_none())
    {
        return Err(nereids_analysis::AnalysisError::Input(
            crate::quantity::REBIN_REQUIRES.into(),
        ));
    }
    if state.axis.kind != SpectrumValueKind::BinEdges {
        return Err(nereids_analysis::AnalysisError::missing_edges());
    }
    let sample = state.sample_data.as_ref().ok_or_else(|| {
        nereids_analysis::AnalysisError::Input(crate::quantity::REBIN_SAMPLE.into())
    })?;
    let edges = state
        .spectrum_values()
        .ok_or_else(nereids_analysis::AnalysisError::missing_edges)?;
    if edges.len().checked_sub(1) != Some(sample.shape()[0])
        || state
            .open_beam_data
            .as_ref()
            .is_some_and(|ob| ob.shape() != sample.shape())
    {
        return Err(nereids_analysis::AnalysisError::Input(
            "Check that sample, open beam and bin edges have matching dimensions.".into(),
        ));
    }
    Ok(())
}

pub(crate) fn apply_rebin(state: &mut AppState) -> Result<(), nereids_analysis::AnalysisError> {
    rebin_inputs(state)?;
    state.invalidate_fit_results();
    let factor = state.rebin_factor;
    let sample = nereids_io::reduce::rebin_counts(state.sample_data.as_ref().unwrap(), factor);
    let ob = state
        .open_beam_data
        .as_ref()
        .map(|counts| Arc::new(nereids_io::reduce::rebin_counts(counts, factor)));
    let edges = nereids_io::reduce::rebin_edges(state.spectrum_values().unwrap(), factor);
    state.preview_image = Some(sample.sum_axis(ndarray::Axis(0)));
    state.sample_data = Some(Arc::new(sample));
    state.open_beam_data = ob;
    state.axis.values = edges;
    if state.open_beam_tof_axis.is_some() {
        state.open_beam_tof_axis = state.spectrum_values().cloned().map(Arc::new);
    }

    state.rebin_applied = true;
    state.energies = None;
    state.notices.info(format!("Rebinned by factor {factor}"));
    state.log_provenance(
        crate::state::ProvenanceEventKind::ConfigChanged,
        format!("Rebinned by factor {factor}"),
    );
    Ok(())
}

#[cfg(test)]
mod tests;

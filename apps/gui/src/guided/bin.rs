use crate::quantity as q;
use std::sync::Arc;

use crate::state::{AppState, ProvenanceEventKind};
use crate::theme::ThemeColors;
use crate::widgets::design;

/// Render the Bin step.
pub(crate) fn bin_step(ui: &mut egui::Ui, state: &mut AppState) {
    let has_events =
        state.hdf5_path.is_some() && state.nexus_metadata.as_ref().is_some_and(|m| m.has_events);

    if !has_events && state.sample_data.is_some() {
        ui.label("Binned event data loaded. Choose the event file to change binning.");
    } else if !has_events {
        design::card(ui, |ui| {
            let tc = ThemeColors::from_ctx(ui.ctx());
            ui.label(egui::RichText::new("Choose a file containing event data.").color(tc.fg2));
        });
    } else {
        design::card_with_header(ui, "Event binning", None, |ui| {
            ui.horizontal_wrapped(|ui| {
                design::field(ui, "Bins", "", "", |ui| {
                    ui.add(q::NUMBER.input(&mut state.event_n_bins).range(1..=10000))
                });
                design::field(ui, "Start", q::ORIGIN.unit, "", |ui| {
                    ui.add(q::NUMBER.input(&mut state.event_tof_min_us).speed(10.))
                });
                design::field(ui, "End", q::ORIGIN.unit, "", |ui| {
                    ui.add(q::NUMBER.input(&mut state.event_tof_max_us).speed(10.))
                });
                design::field(ui, "Height", "px", "", |ui| {
                    ui.add(q::NUMBER.input(&mut state.event_height).range(1..=4096))
                });
                design::field(ui, "Width", "px", "", |ui| {
                    ui.add(q::NUMBER.input(&mut state.event_width).range(1..=4096))
                });
            });
            ui.add_space(4.0);
            let valid_range = state.event_tof_min_us < state.event_tof_max_us;
            crate::theme::enabled_ui(ui, valid_range, |ui| {
                if ui.button("Bin events").clicked() {
                    crate::edits::replace(state, "bin the events".into(), |s| {
                        crate::jobs::start(s, crate::notice::Operation::Events, histogram_events)
                    });
                }
                if !valid_range {
                    ui.label(
                        egui::RichText::new(q::INVALID_TIME)
                            .small()
                            .color(crate::theme::ThemeColors::from_ctx(ui.ctx()).error),
                    );
                }
            });
        });
    }
}

/// Histogram raw events from HDF5 file using configured bin parameters.
pub(crate) fn histogram_events(state: &mut AppState) {
    let path = match state.hdf5_path {
        Some(ref p) => p.clone(),
        None => return,
    };

    let params = state.draft_binning();
    match nereids_io::nexus::load_nexus_events(&path, &params) {
        Ok(data) => {
            state.invalidate_results();
            state.open_beam_data = None;
            state.open_beam_tof_axis = None;
            let shape = data.counts.shape();
            state.preview_image = Some(data.counts.sum_axis(ndarray::Axis(0)));
            if let Some(nereids_io::nexus::EventRetentionStats {
                kept,
                total,
                dropped_tof_range,
                dropped_spatial,
                dropped_non_finite,
            }) = &data.event_stats
            {
                state.notices.info(format!(
                    "Histogrammed {} of {} events ({} bins, {}×{} px) — dropped: {} {axis} range, {} spatial, {} non-finite",
                    kept,
                    total,
                    shape[0],
                    shape[1],
                    shape[2],
                    dropped_tof_range,
                    dropped_spatial,
                    dropped_non_finite, axis=q::FLIGHT_TIME,
                ));
            } else {
                state.notices.info(format!(
                    "Events histogrammed: {} bins, {}×{} px",
                    shape[0], shape[1], shape[2]
                ));
            }

            state.axis.values = data.tof_edges_us.clone();
            state.axis.unit = nereids_io::spectrum::SpectrumUnit::TofMicroseconds;
            state.axis.kind = nereids_io::spectrum::SpectrumValueKind::BinEdges;

            if state.calibration.is_none() && state.project_file_path.is_none() {
                if let Some(fp) = data.flight_path_m
                    && fp.is_finite()
                    && fp > 0.0
                {
                    state.geometry.flight_path_m = Some(fp);
                }

                state.geometry.time_zero_us =
                    nereids_analysis::defaults::recorded_origin(data.applied_offset_us);
                state.file_geometry = state.geometry;
            }

            state.file_dead_pixels = data.dead_pixels.clone();
            state.dead_pixels = data.dead_pixels;
            state.detected_dead_pixels = None;
            state.detected_total = None;

            state.log_provenance(
                ProvenanceEventKind::DataLoaded,
                format!(
                    "Histogrammed HDF5 events: {} frames ({}x{})",
                    shape[0], shape[1], shape[2]
                ),
            );
            state.sample_data = Some(Arc::new(data.counts));
            state.sample_loaded();
            super::load::pair_open_beam(state, Some(&params));
            state.applied_event_params = Some(params);
        }
        Err(e) => {
            state.notices.io(crate::notice::Operation::Events, e);
        }
    }
}

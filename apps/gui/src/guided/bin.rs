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
                    design::optional_number(
                        ui,
                        &mut state.event_n_bins,
                        1.,
                        q::NUMBER,
                        q::NUMBER.range(),
                    )
                });
                design::field(ui, "Start", q::ORIGIN.unit, "", |ui| {
                    design::optional_number(
                        ui,
                        &mut state.event_tof_min_us,
                        10.,
                        q::ORIGIN,
                        q::ORIGIN.range(),
                    )
                });
                design::field(ui, "End", q::ORIGIN.unit, "", |ui| {
                    design::optional_number(
                        ui,
                        &mut state.event_tof_max_us,
                        10.,
                        q::ORIGIN,
                        q::ORIGIN.range(),
                    )
                });
                if state.expert {
                    design::field(ui, "Height", "px", "", |ui| {
                        ui.add(q::NUMBER.input(&mut state.event_height).range(1..=4096))
                    });
                    design::field(ui, "Width", "px", "", |ui| {
                        ui.add(q::NUMBER.input(&mut state.event_width).range(1..=4096))
                    });
                } else {
                    ui.label(format!(
                        "Detector: {} × {} px (edit in Expert)",
                        state.event_width, state.event_height
                    ));
                }
            });
            ui.add_space(4.0);
            let previous = state.geometry;
            super::configure::geometry_field(
                ui,
                q::PATH.name,
                q::PATH.unit,
                &mut state.geometry.flight_path_m,
                &mut state.file_geometry.flight_path_m,
                state.calibration.is_some(),
                "from file",
            );
            super::configure::geometry_field(
                ui,
                q::ORIGIN.name,
                q::ORIGIN.unit,
                &mut state.geometry.time_zero_us,
                &mut state.file_geometry.time_zero_us,
                state.calibration.is_some(),
                if state.offset_subtracted == Some(true) {
                    "file offset subtracted"
                } else {
                    "saved value"
                },
            );
            if previous.time_zero_us != state.geometry.time_zero_us {
                state.offset_subtracted = Some(false);
            }
            if previous != state.geometry {
                state.clear_calibration("the geometry");
                super::normalize::beamline_changed(state);
            }
            energy_range(ui, state);
            let complete = state.draft_binning().is_some();
            let valid_range = complete && positive_start(state);
            let bin = |s: &mut AppState| {
                crate::edits::replace(s, "bin the events".into(), |s| {
                    crate::jobs::start(s, crate::notice::Operation::Events, histogram_events)
                });
            };
            if complete
                && !valid_range
                && offset_us(state).is_some()
                && ui.button("Check the file offset again and bin").clicked()
            {
                bin(state);
            }
            crate::theme::enabled_ui(ui, valid_range, |ui| {
                if ui.button("Bin events").clicked() {
                    bin(state);
                }
                if !complete {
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

fn offset_us(state: &AppState) -> Option<f64> {
    state
        .nexus_metadata
        .as_ref()?
        .tof_offset_ns
        .map(|ns| ns / 1000.)
}

fn positive_start(state: &AppState) -> bool {
    state.event_tof_min_us.is_none_or(|start| {
        let corrected = start - offset_us(state).unwrap_or_default();
        start >= 0. && corrected > state.geometry.time_zero_us.unwrap_or_default()
    })
}

fn energy_range(ui: &mut egui::Ui, state: &AppState) {
    let (Some(start), Some(end)) = (state.event_tof_min_us, state.event_tof_max_us) else {
        return;
    };
    if start >= end {
        return;
    }
    if !positive_start(state) {
        ui.label("Choose a later start for positive flight times after the file offset and time origin (nominally 0 µs).");
        return;
    }
    let Some(flight_path_m) = state.geometry.flight_path_m else {
        ui.label("Enter the flight path to see the energy range.");
        return;
    };
    let file_offset = offset_us(state);
    let offset = file_offset.unwrap_or_default();
    let scale = nereids_core::units::EnergyScale {
        flight_path_m,
        t0_us: state.geometry.time_zero_us.unwrap_or_default(),
    };
    let (lo, hi) = (
        scale.energy_ev(end - offset),
        scale.energy_ev(start - offset),
    );
    if lo.is_finite() && hi.is_finite() {
        let correction = if file_offset.is_some() {
            " (file offset subtracted)"
        } else {
            ""
        };
        let origin = if state.geometry.time_zero_us.is_some()
            && !(file_offset.is_some()
                && state.geometry.time_zero_us == state.file_geometry.time_zero_us
                && state.geometry.time_zero_us == Some(0.))
        {
            ""
        } else {
            " (nominal time origin 0 µs)"
        };
        ui.label(format!(
            "Energy range {} to {} eV{correction}{origin}",
            q::ENERGY.value(lo),
            q::ENERGY.value(hi)
        ));
    } else {
        ui.label(
            "Energy requires a flight time longer than light takes to travel the flight path.",
        );
    }
}

/// Histogram raw events from HDF5 file using configured bin parameters.
pub(crate) fn histogram_events(state: &mut AppState) {
    let path = match state.hdf5_path {
        Some(ref p) => p.clone(),
        None => return,
    };

    match nereids_io::nexus::probe_nexus(&path) {
        Ok(meta) => {
            state.nexus_metadata = Some(meta);
            state.nexus_probe_error = None;
            state.hdf5_tree = nereids_io::nexus::list_hdf5_tree(&path, 3).ok();
        }
        Err(e) => {
            state.notices.io(crate::notice::Operation::Events, e);
            return;
        }
    }
    if !positive_start(state) {
        state.notices.io(
            crate::notice::Operation::Events,
            nereids_io::error::IoError::InvalidParameter(
                "Choose a later start for positive flight times after the file offset and time origin (nominally 0 µs).".into(),
            ),
        );
        return;
    }
    let Some(params) = state.draft_binning() else {
        state.notices.io(
            crate::notice::Operation::Events,
            nereids_io::error::IoError::InvalidParameter(q::INVALID_TIME.into()),
        );
        return;
    };
    let result = state.units.read(&path, false, true, |unit| {
        nereids_io::nexus::load_nexus_events_at_origin(
            &path,
            &params,
            unit,
            state.geometry.time_zero_us.unwrap_or_default(),
        )
    });
    match nereids_io::project::sources::Source::record(&mut state.sources.sample, &path, result) {
        Ok(data) => {
            if data
                .event_stats
                .as_ref()
                .is_some_and(|stats| stats.kept == 0)
            {
                state.load_error = true;
                state.notices.error(
                    crate::notice::Operation::Events,
                    "No sample events in the window.".into(),
                    "Check the units, time range and detector size.".into(),
                    None,
                );
                return;
            }
            state.units.clear_loaded();
            let axis = state.units.describe(false, &data);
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

            if state.calibration.is_none() {
                if state.geometry.flight_path_m.is_none()
                    || state.geometry.flight_path_m == state.file_geometry.flight_path_m
                {
                    state.geometry.flight_path_m =
                        data.flight_path_m.filter(|p| p.is_finite() && *p > 0.);
                    state.file_geometry.flight_path_m = state.geometry.flight_path_m;
                }
                if state.geometry.time_zero_us.is_none()
                    || state.geometry.time_zero_us == Some(0.)
                        && state.geometry.time_zero_us == state.file_geometry.time_zero_us
                {
                    state.geometry.time_zero_us =
                        nereids_analysis::defaults::recorded_origin(data.applied_offset_us);
                    state.offset_subtracted = Some(data.applied_offset_us.is_some());
                    state.file_geometry.time_zero_us = state.geometry.time_zero_us;
                }
            }

            state.file_dead_pixels = data.dead_pixels.clone();
            state.dead_pixels = data.dead_pixels;
            state.detected_dead_pixels = None;
            state.detected_total = None;

            state.log_provenance(
                ProvenanceEventKind::DataLoaded,
                format!(
                    "Histogrammed HDF5 events: {} frames ({}x{}). {axis}",
                    shape[0], shape[1], shape[2]
                ),
            );
            state.sample_data = Some(Arc::new(data.counts));
            state.sample_loaded();
            super::load::pair_open_beam(state, Some(&params));
            state.applied_window_entered = true;
            state.applied_event_params = Some(params);
        }
        Err(nereids_io::error::IoError::MissingTimeUnits) => {
            state.units.require(false, Some(params))
        }
        Err(e) => {
            state.notices.io(crate::notice::Operation::Events, e);
        }
    }
}

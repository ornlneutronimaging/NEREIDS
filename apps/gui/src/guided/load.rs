//! Step 1: Data loading — multi-format TIFF + spectrum file input.

use std::sync::Arc;

use crate::file_dialog::{DialogIntent, DialogOptions};
use crate::state::{AppState, InputMode, ProvenanceEventKind};
use crate::theme::ThemeColors;
use crate::widgets::design;
use ndarray::Axis;

const INPUT_MODE_LABELS: [&str; 4] = [
    "TIFF Pair + Spectrum",
    "Transmission TIFF",
    "HDF5 Histogram",
    "HDF5 Event",
];

const INPUT_MODES: [InputMode; 4] = [
    InputMode::TiffPair,
    InputMode::TransmissionTiff,
    InputMode::Hdf5Histogram,
    InputMode::Hdf5Event,
];

/// Draw the Load step content.
pub(crate) fn load_step(ui: &mut egui::Ui, state: &mut AppState) {
    design::content_header(ui, "Load Data", "Select input format and load files");

    let mut tab_idx = INPUT_MODES
        .iter()
        .position(|&m| m == state.input_mode)
        .unwrap_or(0);
    if design::underline_tabs(ui, &INPUT_MODE_LABELS, &mut tab_idx) {
        state.input_mode = INPUT_MODES[tab_idx];
        if matches!(
            state.input_mode,
            InputMode::Hdf5Histogram | InputMode::Hdf5Event
        ) {
            reset_nexus_flight_path(state);
        }
        state.invalidate_results();
        state.sample_data = None;
        state.open_beam_data = None;
        state.open_beam_tof_axis = None;
        state.hdf5_ob_path = None;
        state.load_error = false;
    }

    ui.add_space(8.0);

    match state.input_mode {
        InputMode::TiffPair => tiff_pair_tab(ui, state),
        InputMode::TransmissionTiff => transmission_tiff_tab(ui, state),
        InputMode::Hdf5Histogram => hdf5_histogram_tab(ui, state),
        InputMode::Hdf5Event => hdf5_event_tab(ui, state),
    }

    ui.add_space(12.0);
    let can_continue = has_required_data(state);
    let nav_hint = if state.load_error {
        "Loading failed \u{2014} fix files or retry"
    } else {
        "Select files to continue"
    };
    match design::nav_buttons(
        ui,
        Some("\u{2190} Back"),
        "Continue \u{2192}",
        can_continue,
        nav_hint,
    ) {
        design::NavAction::Back => state.nav_prev(),
        design::NavAction::Continue => state.nav_next(),
        design::NavAction::None => {}
    }
}

/// Check whether the minimum data for this input mode is loaded.
fn has_required_data(state: &AppState) -> bool {
    match state.input_mode {
        InputMode::TiffPair => {
            state.sample_data.is_some()
                && state.open_beam_data.is_some()
                && state.spectrum_values.is_some()
        }
        InputMode::TransmissionTiff => {
            state.sample_data.is_some() && state.spectrum_values.is_some()
        }
        InputMode::Hdf5Histogram => {
            state.sample_data.is_some()
                && state.spectrum_values.is_some()
                && state.open_beam_data.is_some()
        }
        InputMode::Hdf5Event => {
            state.hdf5_path.is_some()
                && state.open_beam_data.is_some()
                && state.nexus_metadata.as_ref().is_some_and(|m| m.has_events)
        }
    }
}

/// TIFF Pair tab: Sample + Open Beam drop zones + Spectrum.
fn tiff_pair_tab(ui: &mut egui::Ui, state: &mut AppState) {
    design::card(ui, |ui| {
        ui.label(
            egui::RichText::new("Load raw sample + open beam TIFF stacks with TOF spectrum.")
                .size(10.0)
                .color(ThemeColors::from_ctx(ui.ctx()).fg3),
        );
        ui.add_space(8.0);

        tiff_drop_zone(
            ui,
            &mut state.file_dialogs,
            DialogIntent::TiffSample,
            "Sample",
            &state.sample_path,
        );

        ui.add_space(6.0);
        tiff_drop_zone(
            ui,
            &mut state.file_dialogs,
            DialogIntent::TiffOpenBeam,
            "Open Beam",
            &state.open_beam_path,
        );

        ui.add_space(8.0);
        spectrum_section(ui, state);
    });

    let can_load = state.sample_path.is_some()
        && state.open_beam_path.is_some()
        && state.spectrum_path.is_some()
        && (state.sample_data.is_none() || state.open_beam_data.is_none())
        && !state.load_error;
    if can_load {
        load_all_data(state);
    }

    load_status_ui(ui, state);
    show_loaded_info(ui, state);
}

/// Transmission TIFF tab: pre-normalized TIFF + Spectrum.
fn transmission_tiff_tab(ui: &mut egui::Ui, state: &mut AppState) {
    design::card(ui, |ui| {
        ui.label(
            egui::RichText::new(
                "Load a pre-normalized transmission TIFF stack and its time or energy spectrum.",
            )
            .size(10.0)
            .color(ThemeColors::from_ctx(ui.ctx()).fg3),
        );
        ui.add_space(8.0);

        tiff_drop_zone(
            ui,
            &mut state.file_dialogs,
            DialogIntent::TiffSample,
            "Transmission",
            &state.sample_path,
        );

        ui.add_space(8.0);
        spectrum_section(ui, state);
    });

    let can_load = state.sample_path.is_some()
        && state.spectrum_path.is_some()
        && state.sample_data.is_none()
        && !state.load_error;
    if can_load {
        load_all_data(state);
    }

    load_status_ui(ui, state);
    show_loaded_info(ui, state);
}

/// TIFF drop zone: click-to-browse file, with "or browse folder" link below.
///
/// Opens a dialog tagged with `intent`; the pick (file or folder — both
/// land in the same path field) is applied by the dispatch handler.
fn tiff_drop_zone(
    ui: &mut egui::Ui,
    dialogs: &mut crate::file_dialog::FileDialogs,
    intent: DialogIntent,
    label: &str,
    path: &Option<std::path::PathBuf>,
) {
    let loaded = path.is_some();
    let display = path
        .as_ref()
        .map_or(format!("Click to select {label}..."), |p| {
            p.file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .to_string()
        });
    let hint = "TIFF file or folder of TIFFs";

    let resp = design::drop_zone(ui, loaded, &display, hint);
    if resp.clicked() {
        dialogs.pick_file(
            intent.clone(),
            DialogOptions {
                filters: vec![("TIFF", &["tif", "tiff"])],
                ..Default::default()
            },
        );
    }
    if ui.small_button("or browse folder\u{2026}").clicked() {
        dialogs.pick_folder(intent, Default::default());
    }
}

/// Select a spectrum file and its axis units.
fn spectrum_section(ui: &mut egui::Ui, state: &mut AppState) {
    ui.label(egui::RichText::new("Spectrum File").strong());

    let loaded = state.spectrum_path.is_some();
    let display =
        state
            .spectrum_path
            .as_ref()
            .map_or("Click to select spectrum file...".to_string(), |p| {
                p.file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .to_string()
            });
    let resp = design::drop_zone(
        ui,
        loaded,
        &display,
        "CSV/TXT/DAT with bin edges or centers",
    );
    if resp.clicked() {
        state.file_dialogs.pick_file(
            DialogIntent::SpectrumFile,
            DialogOptions {
                filters: vec![("Spectrum", &["csv", "txt", "dat"])],
                ..Default::default()
            },
        );
    }

    if state.input_mode == InputMode::TransmissionTiff
        && state
            .spectrum_path
            .as_deref()
            .is_some_and(|p| !tiff::is_frame_starts(p))
    {
        use nereids_io::spectrum::SpectrumUnit;
        let previous = state.spectrum_unit;
        ui.horizontal(|ui| {
            ui.label("Spectrum units");
            ui.radio_value(
                &mut state.spectrum_unit,
                SpectrumUnit::TofMicroseconds,
                "Time (µs)",
            );
            ui.radio_value(
                &mut state.spectrum_unit,
                SpectrumUnit::EnergyEv,
                "Energy (eV)",
            );
        });
        if previous != state.spectrum_unit {
            super::normalize::beamline_changed(state);
        }
    }
    if let Some(ref vals) = state.spectrum_values {
        ui.label(
            egui::RichText::new(format!("Parsed: {} values", vals.len()))
                .size(10.0)
                .color(ThemeColors::from_ctx(ui.ctx()).fg3),
        );
    }
}

/// Display loaded data info with a Reload button.
fn show_loaded_info(ui: &mut egui::Ui, state: &mut AppState) {
    let tc = ThemeColors::from_ctx(ui.ctx());
    if state.sample_data.is_none() && state.open_beam_data.is_none() {
        return;
    }
    ui.add_space(8.0);
    if let Some(ref data) = state.sample_data {
        let shape = data.shape();
        ui.label(
            egui::RichText::new(format!(
                "\u{2713} Sample: {} frames, {}×{} px",
                shape[0], shape[1], shape[2]
            ))
            .size(11.0)
            .color(tc.fg2),
        );
    }
    if let Some(ref data) = state.open_beam_data {
        let shape = data.shape();
        ui.label(
            egui::RichText::new(format!(
                "\u{2713} Open Beam: {} frames, {}×{} px",
                shape[0], shape[1], shape[2]
            ))
            .size(11.0)
            .color(tc.fg2),
        );
    }
    if ui.small_button("\u{21bb} Reload").clicked() {
        state.sample_data = None;
        state.open_beam_data = None;
        state.open_beam_tof_axis = None;
        state.load_error = false;
        state.nexus_probe_error = None;
        state.invalidate_results();
    }
}

/// HDF5 Histogram tab: load pre-histogrammed NeXus data.
fn hdf5_histogram_tab(ui: &mut egui::Ui, state: &mut AppState) {
    design::card(ui, |ui| {
        ui.label(
            egui::RichText::new("Load pre-histogrammed NeXus/HDF5 data.")
                .size(10.0)
                .color(ThemeColors::from_ctx(ui.ctx()).fg3),
        );
        ui.add_space(8.0);
        hdf5_drop_zone(ui, state);
        show_nexus_metadata(ui, state);
    });

    hdf5_ob_picker(ui, state);

    show_hdf5_tree(ui, state);

    let can_load = state.hdf5_path.is_some()
        && state
            .nexus_metadata
            .as_ref()
            .is_some_and(|m| m.has_histogram)
        && state.sample_data.is_none()
        && !state.load_error;
    if can_load {
        load_hdf5_histogram(state);
    }

    load_status_ui(ui, state);
    show_loaded_info(ui, state);
}

/// HDF5 Event tab: load raw neutron events and histogram them.
fn hdf5_event_tab(ui: &mut egui::Ui, state: &mut AppState) {
    design::card(ui, |ui| {
        ui.label(
            egui::RichText::new("Load raw neutron events from NeXus/HDF5 and histogram them.")
                .size(10.0)
                .color(ThemeColors::from_ctx(ui.ctx()).fg3),
        );
        ui.add_space(8.0);
        hdf5_drop_zone(ui, state);
        show_nexus_metadata(ui, state);
    });

    hdf5_ob_picker(ui, state);

    show_hdf5_tree(ui, state);

    show_loaded_info(ui, state);
}

/// Select an open beam for normalization and counts fitting.
fn hdf5_ob_picker(ui: &mut egui::Ui, state: &mut AppState) {
    design::card(ui, |ui| {
        ui.label(
            egui::RichText::new("Open beam (required for fitting)")
                .size(10.0)
                .color(ThemeColors::from_ctx(ui.ctx()).fg3),
        );
        ui.add_space(4.0);
        let loaded = state.open_beam_data.is_some();
        let display = state
            .hdf5_ob_path
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "Click to select open beam...".to_string());
        let resp = design::drop_zone(ui, loaded, &display, "Open beam HDF5 (.h5, .hdf5, .nxs)");
        if resp.clicked() {
            state.file_dialogs.pick_file(
                DialogIntent::Hdf5OpenBeam {
                    mode: state.input_mode,
                    event_params: nereids_io::nexus::EventBinningParams {
                        n_bins: state.event_n_bins,
                        tof_min_us: state.event_tof_min_us,
                        tof_max_us: state.event_tof_max_us,
                        height: state.event_height,
                        width: state.event_width,
                    },
                },
                DialogOptions {
                    filters: vec![("HDF5", &["h5", "hdf5", "nxs", "nx5"])],
                    ..Default::default()
                },
            );
        }
        if loaded && ui.small_button("Clear OB").clicked() {
            state.hdf5_ob_path = None;
            state.open_beam_data = None;
            state.open_beam_tof_axis = None;
            state.invalidate_fit_results();
            state.status_message = "Open beam cleared".into();
        }
    });
}

/// HDF5 file drop zone with auto-probe on selection.
fn hdf5_drop_zone(ui: &mut egui::Ui, state: &mut AppState) {
    let loaded = state.hdf5_path.is_some();
    let display =
        state
            .hdf5_path
            .as_ref()
            .map_or("Click to select NeXus/HDF5 file...".to_string(), |p| {
                p.file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .to_string()
            });
    let resp = design::drop_zone(ui, loaded, &display, "HDF5/NeXus (.h5, .hdf5, .nxs, .nx5)");
    if resp.clicked() {
        state.file_dialogs.pick_file(
            DialogIntent::Hdf5Sample,
            DialogOptions {
                filters: vec![("NeXus/HDF5", &["h5", "hdf5", "nxs", "nx5"])],
                ..Default::default()
            },
        );
    }
}

/// Display probed NeXus metadata (or inline probe error).
fn show_nexus_metadata(ui: &mut egui::Ui, state: &AppState) {
    if let Some(ref err) = state.nexus_probe_error {
        ui.add_space(4.0);
        ui.label(
            egui::RichText::new(err)
                .size(11.0)
                .color(crate::theme::semantic::RED),
        );
        return;
    }

    if let Some(ref meta) = state.nexus_metadata {
        let tc = ThemeColors::from_ctx(ui.ctx());
        ui.add_space(4.0);
        if meta.has_histogram {
            if let Some(shape) = meta.histogram_shape {
                ui.label(
                    egui::RichText::new(format!(
                        "Histogram: {}×{}×{} (rot×y×x), {} TOF bins",
                        shape[0], shape[1], shape[2], shape[3]
                    ))
                    .size(11.0)
                    .color(tc.fg2),
                );
            }
        } else {
            ui.label(
                egui::RichText::new("No histogram data.")
                    .size(11.0)
                    .color(tc.fg3),
            );
        }

        if meta.has_events {
            if let Some(n) = meta.n_events {
                ui.label(
                    egui::RichText::new(format!("Events: {} neutrons", n))
                        .size(11.0)
                        .color(tc.fg2),
                );
            }
        } else {
            ui.label(
                egui::RichText::new("No event data.")
                    .size(11.0)
                    .color(tc.fg3),
            );
        }

        if let Some(fp) = meta.flight_path_m {
            ui.label(
                egui::RichText::new(format!("Flight path: {:.2} m", fp))
                    .size(11.0)
                    .color(tc.fg2),
            );
        }
    }
}

/// Display the HDF5 file tree structure in a collapsing header.
fn show_hdf5_tree(ui: &mut egui::Ui, state: &AppState) {
    let tree = match state.hdf5_tree {
        Some(ref t) if !t.is_empty() => t,
        _ => return,
    };

    ui.add_space(4.0);
    egui::CollapsingHeader::new("HDF5 Structure")
        .default_open(false)
        .show(ui, |ui| {
            egui::ScrollArea::vertical()
                .max_height(200.0)
                .show(ui, |ui| {
                    for entry in tree {
                        let depth = entry.path.matches('/').count().saturating_sub(1);
                        let indent = "  ".repeat(depth);
                        let name = entry.path.rsplit('/').next().unwrap_or(&entry.path);
                        let label = match entry.kind {
                            nereids_io::nexus::Hdf5EntryKind::Group => {
                                format!("{indent}[G] {name}")
                            }
                            nereids_io::nexus::Hdf5EntryKind::Dataset => {
                                if let Some(ref shape) = entry.shape {
                                    format!(
                                        "{indent}[D] {name} ({})",
                                        crate::fit_display::dimensions(shape)
                                    )
                                } else {
                                    format!("{indent}[D] {name}")
                                }
                            }
                        };
                        ui.label(egui::RichText::new(label).monospace().small());
                    }
                });
        });
}

/// Show load error with retry button.
fn load_status_ui(ui: &mut egui::Ui, state: &mut AppState) {
    if state.load_error {
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new(&state.status_message).color(crate::theme::semantic::RED));
            if ui.button("Retry").clicked() {
                state.load_error = false;
                state.sample_data = None;
                state.open_beam_data = None;
                state.open_beam_tof_axis = None;
                state.spectrum_values = None;
            }
        });
    }
}

/// Load histogram data from HDF5 file.
fn load_hdf5_histogram(state: &mut AppState) {
    let path = match state.hdf5_path {
        Some(ref p) => p.clone(),
        None => return,
    };

    state.invalidate_results();

    match nereids_io::nexus::load_histogram(&path, nereids_io::nexus::MultiAngleMode::Sum) {
        Ok(data) => {
            let shape = data.counts.shape();
            state.preview_image = Some(data.counts.sum_axis(ndarray::Axis(0)));
            let angle_note = if data.n_rotation_angles > 1 {
                format!(
                    " ({} rotation angles summed — multi-angle analysis not yet supported, \
                     see #430)",
                    data.n_rotation_angles
                )
            } else {
                String::new()
            };
            state.status_message = format!(
                "HDF5 histogram loaded: {} frames, {}×{} px{angle_note}",
                shape[0], shape[1], shape[2]
            );

            state.spectrum_values = Some(Arc::new(data.tof_edges_us.clone()));
            state.spectrum_unit = nereids_io::spectrum::SpectrumUnit::TofMicroseconds;

            let n_frames = data.counts.shape()[0];
            let n_tof_vals = data.tof_edges_us.len();
            state.spectrum_kind = if n_tof_vals == n_frames + 1 {
                nereids_io::spectrum::SpectrumValueKind::BinEdges
            } else {
                nereids_io::spectrum::SpectrumValueKind::BinCenters
            };

            if let Some(fp) = data.flight_path_m
                && fp.is_finite()
                && fp > 0.0
            {
                state.beamline.flight_path_m = fp;
            }

            state.beamline.delay_us = 0.;

            state.file_dead_pixels = data.dead_pixels.clone();
            state.dead_pixels = data.dead_pixels;
            state.detected_dead_pixels = None;

            let shape = data.counts.shape();
            state.log_provenance(
                ProvenanceEventKind::DataLoaded,
                format!(
                    "Loaded HDF5 histogram: {} frames ({}x{})",
                    shape[0], shape[1], shape[2]
                ),
            );
            state.sample_data = Some(Arc::new(data.counts));
            pair_open_beam(state, None);
        }
        Err(e) => {
            state.status_message = format!("HDF5 load failed: {e}");
            state.load_error = true;
        }
    }
}

mod tiff;
use tiff::load_all_data;
pub(crate) use tiff::{on_spectrum_picked, on_tiff_open_beam_picked, on_tiff_sample_picked};

fn reset_nexus_flight_path(state: &mut AppState) {
    state.beamline.flight_path_m = state
        .nexus_metadata
        .as_ref()
        .and_then(|m| m.flight_path_m)
        .filter(|p| p.is_finite() && *p > 0.)
        .unwrap_or_default();
}

/// Sample NeXus/HDF5 file picked: reset derived state, probe the file,
/// and build the tree view.
pub(crate) fn on_hdf5_sample_picked(state: &mut AppState, file: std::path::PathBuf) {
    state.hdf5_path = Some(file.clone());
    state.invalidate_results();
    state.sample_data = None;
    state.open_beam_data = None;
    state.open_beam_tof_axis = None;
    state.hdf5_ob_path = None;
    state.load_error = false;
    state.nexus_probe_error = None;

    match nereids_io::nexus::probe_nexus(&file) {
        Ok(meta) => {
            if let Some(shape) = meta.histogram_shape {
                state.event_height = shape[1];
                state.event_width = shape[2];
            }
            state.nexus_metadata = Some(meta);
            state.status_message = "NeXus file probed".into();
        }
        Err(e) => {
            state.nexus_metadata = None;
            state.nexus_probe_error = Some(format!("Probe failed: {e}"));
            state.status_message = format!("Probe failed: {e}");
        }
    }

    reset_nexus_flight_path(state);

    match nereids_io::nexus::list_hdf5_tree(&file, 3) {
        Ok(tree) => state.hdf5_tree = Some(tree),
        Err(_) => state.hdf5_tree = None,
    }
}

/// Load the open beam with the captured binning and check its axes against the sample.
pub(crate) fn on_hdf5_ob_picked(
    state: &mut AppState,
    path: std::path::PathBuf,
    event_params: Option<&nereids_io::nexus::EventBinningParams>,
) {
    state.invalidate_fit_results();
    let result = if let Some(params) = event_params {
        nereids_io::nexus::load_nexus_events(&path, params)
    } else {
        nereids_io::nexus::load_histogram(&path, nereids_io::nexus::MultiAngleMode::Sum)
    };
    match result {
        Ok(ob) => {
            let n_rotation_angles = ob.n_rotation_angles;
            state.open_beam_data = Some(Arc::new(ob.counts));
            state.open_beam_tof_axis = Some(Arc::new(ob.tof_edges_us));
            state.hdf5_ob_path = Some(path);
            let angle_note = if n_rotation_angles > 1 {
                format!(
                    " ({} rotation angles summed — multi-angle analysis not yet supported, \
                     see #430)",
                    n_rotation_angles
                )
            } else {
                String::new()
            };
            state.status_message = format!("Open beam loaded{angle_note}");
            validate_open_beam(state);
        }
        Err(e) => {
            state.status_message = format!("Open beam load failed: {e}");
            state.open_beam_data = None;
            state.open_beam_tof_axis = None;
            state.hdf5_ob_path = None;
        }
    }
}

pub(super) fn pair_open_beam(
    state: &mut AppState,
    event_params: Option<&nereids_io::nexus::EventBinningParams>,
) {
    if state.open_beam_data.is_none()
        && let Some(path) = state.hdf5_ob_path.clone()
    {
        on_hdf5_ob_picked(state, path, event_params);
    } else {
        validate_open_beam(state);
    }
}

fn validate_open_beam(state: &mut AppState) {
    let (Some(sample), Some(edges), Some(beam)) = (
        &state.sample_data,
        &state.spectrum_values,
        &state.open_beam_data,
    ) else {
        return;
    };
    let beam_edges = state
        .open_beam_tof_axis
        .as_deref()
        .map(Vec::as_slice)
        .unwrap_or_default();
    let result = nereids_io::reduce::require_matching_edges(edges, beam_edges).and_then(|()| {
        if sample.dim() == beam.dim() {
            Ok(())
        } else {
            Err(nereids_io::error::IoError::ShapeMismatch(format!(
                "Open-beam dimensions {} differ from sample dimensions {}",
                crate::fit_display::dimensions(beam.shape()),
                crate::fit_display::dimensions(sample.shape())
            )))
        }
    });
    if let Err(error) = result {
        state.open_beam_data = None;
        state.open_beam_tof_axis = None;
        state.hdf5_ob_path = None;
        state.invalidate_fit_results();
        state.status_message = format!("Open beam rejected: {error}");
    }
}

#[cfg(test)]
mod tests;

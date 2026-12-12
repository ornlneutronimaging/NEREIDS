use crate::state::{DataType, FitInput, FittingType, GuidedStep};
use std::path::PathBuf;
use std::sync::Arc;

use crate::file_dialog::{DialogIntent, DialogOptions};
use crate::state::{AppState, InputMode, ProvenanceEventKind};
use crate::theme::ThemeColors;
use crate::widgets::design;
use ndarray::Axis;

const KINDS: [(InputMode, &str); 4] = [
    (InputMode::TiffPair, "Image stack"),
    (InputMode::TransmissionTiff, "Pre-normalized transmission"),
    (InputMode::Hdf5Histogram, "Histogram file"),
    (InputMode::Hdf5Event, "Event file"),
];

pub(crate) fn open_data(state: &mut AppState) {
    state.kind_override = None;
    state.guided_step = GuidedStep::Load;
    choose_sample(state);
}

fn choose_sample(state: &mut AppState) {
    state.file_dialogs.pick_file(
        DialogIntent::OpenData,
        DialogOptions {
            title: Some("Open sample data"),
            filters: vec![(
                "TIFF or NeXus",
                &["tif", "tiff", "h5", "hdf5", "nxs", "nx5"],
            )],
            ..Default::default()
        },
    );
}

fn select_kind(state: &mut AppState, kind: InputMode) {
    state.cached_session = None;
    state.invalidate_results();
    state.target = super::analyze::Selection::Pixel;
    state.input_mode = kind;
    state.fitting_type = Some(FittingType::Spatial);
    state.data_type = Some(match kind {
        InputMode::Hdf5Event => DataType::Events,
        InputMode::TransmissionTiff => DataType::Transmission,
        _ => DataType::PreNormalized,
    });
    state.fit_input = if kind == InputMode::TransmissionTiff {
        FitInput::NormalizedTransmission
    } else {
        FitInput::RawCounts
    };
    state.panels_initialized = false;
    state.project_file_path = None;
    state.sample_data = None;
    state.open_beam_data = None;
    state.open_beam_tof_axis = None;
    state.open_beam_path = None;
    state.hdf5_ob_path = None;
    state.uncertainties = None;
    state.unweighted = false;
    state.uncertainty_is_estimated = false;
    state.load_error = false;
    if matches!(kind, InputMode::TiffPair | InputMode::TransmissionTiff) {
        if state.hdf5_path.is_some() && state.calibration.is_none() {
            state.geometry.flight_path_m = None;
            state.geometry.time_zero_us = None;
        }
        state.hdf5_path = None;
        state.nexus_metadata = None;
        state.hdf5_tree = None;
    } else {
        state.sample_path = None;
        state.spectrum_path = None;
        reset_nexus_flight_path(state);
    }
}

pub(crate) fn recognize(state: &mut AppState, path: PathBuf) {
    let name = path
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .to_lowercase();
    let tiff = name.ends_with(".tiff") || name.ends_with(".tif") || path.is_dir();
    if state
        .kind_override
        .is_some_and(|k| matches!(k, InputMode::TiffPair | InputMode::TransmissionTiff) != tiff)
    {
        state.status_message =
            "Choose a file matching the selected input kind or change Input kind.".into();
        return;
    }
    if tiff {
        let transmission = name.contains("transmission") || name.contains("normalized");
        select_kind(
            state,
            state.kind_override.unwrap_or(if transmission {
                InputMode::TransmissionTiff
            } else {
                InputMode::TiffPair
            }),
        );
        state.spectrum_path = None;
        on_tiff_sample_picked(state, path);
    } else {
        on_hdf5_sample_picked(state, path);
        let events = state
            .nexus_metadata
            .as_ref()
            .is_some_and(|m| m.has_events && !m.has_histogram);
        select_kind(
            state,
            state.kind_override.unwrap_or(if events {
                InputMode::Hdf5Event
            } else {
                InputMode::Hdf5Histogram
            }),
        );
    }
    state.guided_step = GuidedStep::Load;
}

pub(crate) fn uncertainties(state: &mut AppState, path: PathBuf) {
    let options = nereids_io::tiff::TiffOptions {
        pixel_policy: nereids_io::tiff::PixelValuePolicy::Allow,
        sum_chunks: false,
    };
    match nereids_io::tiff::load(&path, None, &options) {
        Ok((cube, _)) => {
            if state
                .sample_data
                .as_ref()
                .is_some_and(|s| s.dim() != cube.dim())
            {
                state.status_message = "Supply one uncertainty per observation.".into();
                return;
            }
            state.invalidate_fit_results();
            state.uncertainty_is_estimated = false;
            state.uncertainties = Some(Arc::new(cube));
            state.unweighted = false;
            state.status_message = format!(
                "Uncertainties loaded from {}",
                path.file_name().unwrap_or_default().to_string_lossy()
            );
        }
        Err(e) => state.status_message = format!("Could not load uncertainties: {e}"),
    }
}

pub(crate) fn load_step(ui: &mut egui::Ui, state: &mut AppState) {
    super::continue_to(ui, state, GuidedStep::Configure);
    design::card_with_header(ui, "Data files", None, |ui| {
        let mut kind = state.input_mode;
        design::field(ui, "Input kind", "", "", |ui| {
            egui::ComboBox::from_id_salt("input_kind")
                .width(218.)
                .selected_text(KINDS.iter().find(|(k, _)| *k == kind).unwrap().1)
                .show_ui(ui, |ui| {
                    for (k, name) in KINDS {
                        ui.selectable_value(&mut kind, k, name);
                    }
                })
                .response
        });
        if kind != state.input_mode {
            state.kind_override = Some(kind);
            select_kind(state, kind);
        }
        let tiff = matches!(kind, InputMode::TiffPair | InputMode::TransmissionTiff);
        let filename = |path: &Option<PathBuf>| {
            path.as_deref()
                .and_then(|p| p.file_name())
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| "No file chosen".into())
        };
        let name = filename(if tiff {
            &state.sample_path
        } else {
            &state.hdf5_path
        });
        ui.horizontal(|ui| {
            if design::field(ui, "Sample", "", "", |ui| ui.button("Choose sample")).clicked() {
                choose_sample(state);
            }
            if tiff && ui.button("Sample folder").clicked() {
                state
                    .file_dialogs
                    .pick_folder(DialogIntent::OpenData, Default::default());
            }
            ui.label(name);
        });
        if kind != InputMode::TransmissionTiff {
            ui.horizontal(|ui| {
                let selected = state.open_beam_path.is_some()
                    || state.hdf5_ob_path.is_some()
                    || state.open_beam_data.is_some();
                if selected && !tiff {
                    if design::field(ui, "Open beam", "", "", |ui| ui.button("Clear open beam"))
                        .clicked()
                    {
                        clear_beam(state);
                    }
                } else if design::field(ui, "Open beam", "", "", |ui| ui.button("Choose open beam"))
                    .clicked()
                {
                    if tiff {
                        state.file_dialogs.pick_file(
                            DialogIntent::TiffOpenBeam,
                            DialogOptions {
                                filters: vec![("TIFF", &["tif", "tiff"])],
                                ..Default::default()
                            },
                        );
                    } else {
                        hdf5_ob_picker(state);
                    }
                }
                if tiff && ui.button("Open beam folder").clicked() {
                    state
                        .file_dialogs
                        .pick_folder(DialogIntent::TiffOpenBeam, Default::default());
                }
                if tiff && selected && ui.button("Clear open beam").clicked() {
                    clear_beam(state);
                }
                ui.label(filename(if tiff {
                    &state.open_beam_path
                } else {
                    &state.hdf5_ob_path
                }));
            });
        }
        let protected = state.normalized.is_some() || state.has_results();
        if protected
            && kind != InputMode::Hdf5Event
            && (state.sample_path.is_some() || state.hdf5_path.is_some())
            && ui.button("Reload files").clicked()
        {
            tiff::reload(state);
        }
        if tiff {
            spectrum_section(ui, state);
            if !protected
                && state.sample_path.is_some()
                && state.spectrum_path.is_some()
                && (kind == InputMode::TransmissionTiff || state.open_beam_path.is_some())
                && (state.sample_data.is_none()
                    || state.spectrum_values().is_none()
                    || kind == InputMode::TiffPair && state.open_beam_data.is_none())
                && !state.load_error
            {
                load_all_data(state);
            }
            if kind == InputMode::TransmissionTiff {
                ui.horizontal(|ui| {
                    if ui.button("Supply uncertainties").clicked() {
                        state.file_dialogs.pick_file(
                            DialogIntent::Uncertainties,
                            DialogOptions {
                                filters: vec![("TIFF", &["tif", "tiff"])],
                                ..Default::default()
                            },
                        );
                    }
                    if state
                        .uncertainties
                        .as_ref()
                        .zip(state.sample_data.as_ref())
                        .is_some_and(|(u, s)| u.dim() != s.dim())
                    {
                        ui.label("Supply one uncertainty per observation.");
                    } else if state.uncertainty_is_estimated {
                        ui.label("Estimated uncertainties");
                    } else if state.uncertainties.is_some()
                        || state.normalized.is_some() && !state.unweighted
                    {
                        ui.label("Supplied");
                    }
                    if ui
                        .checkbox(
                            &mut state.unweighted,
                            "Unweighted (scale errors by residual variance)",
                        )
                        .changed()
                    {
                        state.uncertainties = None;
                        state.uncertainty_is_estimated = false;
                        state.invalidate_fit_results();
                    }
                });
                if state.uncertainties.is_none() && !state.unweighted && state.normalized.is_none()
                {
                    ui.label("Supply transmission uncertainties or choose an unweighted fit.");
                }
            }
        } else {
            show_nexus_metadata(ui, state);
            if !protected
                && kind == InputMode::Hdf5Histogram
                && state
                    .nexus_metadata
                    .as_ref()
                    .is_some_and(|m| m.has_histogram)
                && state.sample_data.is_none()
                && !state.load_error
            {
                load_hdf5_histogram(state);
            }

            if state.expert {
                show_hdf5_tree(ui, state);
            }
        }
        load_status_ui(ui, state);
        show_loaded_info(ui, state);
    });
    let kind = state.input_mode;
    if kind == InputMode::Hdf5Event {
        super::bin::bin_step(ui, state);
    }
    if state.expert
        && has_required_data(state)
        && matches!(kind, InputMode::TiffPair | InputMode::Hdf5Histogram)
    {
        super::rebin::rebin_step(ui, state);
    }
}

pub(crate) fn has_required_data(state: &AppState) -> bool {
    !state.load_error
        && state.sample_data.is_some()
        && state.spectrum_values().is_some()
        && if state.input_mode == InputMode::TransmissionTiff {
            state.unweighted
                || state
                    .uncertainties
                    .as_ref()
                    .zip(state.sample_data.as_ref())
                    .is_some_and(|(u, s)| u.dim() == s.dim())
                || state.normalized.is_some()
        } else {
            state.open_beam_data.is_some()
        }
}

/// Select a spectrum file and its axis units.
fn spectrum_section(ui: &mut egui::Ui, state: &mut AppState) {
    ui.horizontal(|ui| {
        if design::field(ui, "Spectrum axis", "", "", |ui| ui.button("Spectrum file")).clicked() {
            state.file_dialogs.pick_file(
                DialogIntent::SpectrumFile,
                DialogOptions {
                    filters: vec![("Spectrum", &["csv", "txt", "dat"])],
                    ..Default::default()
                },
            );
        }
        if let Some(path) = &state.spectrum_path {
            ui.label(path.file_name().unwrap_or_default().to_string_lossy());
        }
    });
    if state.input_mode == InputMode::TransmissionTiff
        && state
            .spectrum_path
            .as_deref()
            .is_some_and(|p| !tiff::is_frame_starts(p))
    {
        use nereids_io::spectrum::SpectrumUnit;
        let previous = state.axis.unit;
        ui.horizontal(|ui| {
            ui.label("Spectrum units");
            ui.radio_value(
                &mut state.axis.unit,
                SpectrumUnit::TofMicroseconds,
                "Time (µs)",
            );
            ui.radio_value(&mut state.axis.unit, SpectrumUnit::EnergyEv, "Energy (eV)");
        });
        if previous != state.axis.unit {
            super::normalize::beamline_changed(state);
        }
    }
    if let Some(vals) = state.spectrum_values() {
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
    if state.expert
        && !state.has_results()
        && state.normalized.is_none()
        && ui.button("Reload files").clicked()
    {
        state.sample_data = None;
        state.open_beam_data = None;
        state.load_error = false;
        state.invalidate_results();
    }
}

fn clear_beam(state: &mut AppState) {
    state.invalidate_fit_results();
    state.hdf5_ob_path = None;
    state.open_beam_path = None;
    state.open_beam_data = None;
    state.open_beam_tof_axis = None;
    state.load_error = false;
    state.status_message = "Open beam cleared.".into();
}

/// Select an open beam for normalization and counts fitting.
fn hdf5_ob_picker(state: &mut AppState) {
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

    if state.expert
        && let Some(ref meta) = state.nexus_metadata
    {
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
                state.open_beam_data = None;
                state.open_beam_tof_axis = None;
                state.axis.values.clear();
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
                format!(" ({} rotation angles summed)", data.n_rotation_angles)
            } else {
                String::new()
            };
            state.status_message = format!(
                "HDF5 histogram loaded: {} frames, {}×{} px{angle_note}",
                shape[0], shape[1], shape[2]
            );

            state.axis.values = data.tof_edges_us.clone();
            state.axis.unit = nereids_io::spectrum::SpectrumUnit::TofMicroseconds;

            let n_frames = data.counts.shape()[0];
            let n_tof_vals = data.tof_edges_us.len();
            state.axis.kind = if n_tof_vals == n_frames + 1 {
                nereids_io::spectrum::SpectrumValueKind::BinEdges
            } else {
                nereids_io::spectrum::SpectrumValueKind::BinCenters
            };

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
use tiff::on_tiff_sample_picked;
pub(crate) use tiff::{on_spectrum_picked, on_tiff_open_beam_picked};

fn reset_nexus_flight_path(state: &mut AppState) {
    if state.calibration.is_some() {
        return;
    }
    state.geometry.time_zero_us = None;
    state.geometry.flight_path_m = state
        .nexus_metadata
        .as_ref()
        .and_then(|m| m.flight_path_m)
        .filter(|p| p.is_finite() && *p > 0.);
    state.file_geometry = state.geometry;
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
                format!(" ({} rotation angles summed)", n_rotation_angles)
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
        state.spectrum_values(),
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

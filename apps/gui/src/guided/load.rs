use crate::notice::Operation::{Nexus, Tiff};
use crate::quantity as q;
use crate::state::{DataType, FittingType, GuidedStep};
use std::path::PathBuf;
use std::sync::Arc;

use crate::file_dialog::{DialogIntent, DialogOptions};
use crate::state::{AppState, InputMode, ProvenanceEventKind};
use crate::theme::ThemeColors;
use crate::widgets::design;
use ndarray::Axis;

const KINDS: [(InputMode, &str); 4] = [
    (InputMode::TiffPair, "Image stack"),
    (InputMode::TransmissionTiff, q::PRE_NORMALIZED),
    (InputMode::Hdf5Histogram, "Histogram file"),
    (InputMode::Hdf5Event, "Event file"),
];

pub(crate) fn open_data(state: &mut AppState) {
    state.kind_override = None;
    state.guided_step = GuidedStep::Load;
    choose_sample(state);
}

pub(crate) fn choose_sample(state: &mut AppState) {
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
    state.applied_event_params = None;
    state.invalidate_results();
    state.target = super::analyze::Selection::Pixel;
    state.fitting_type = Some(FittingType::Spatial);
    state.data_type = Some(match kind {
        InputMode::Hdf5Event => DataType::Events,
        InputMode::TransmissionTiff => DataType::Transmission,
        _ => DataType::PreNormalized,
    });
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
    if state.input_mode != kind {
        state.input_mode = kind;
        if !state.panels_initialized {
            state.fit_input = kind.fit_input();
        }
    }
    if matches!(kind, InputMode::TiffPair | InputMode::TransmissionTiff) {
        state.hdf5_path = None;
        state.nexus_metadata = None;
        state.nexus_notes = Default::default();
        state.hdf5_tree = None;
    } else {
        state.sample_path = None;
        state.spectrum_path = None;
        if kind == InputMode::Hdf5Event
            && state.nexus_metadata.as_ref().is_some_and(|m| m.has_events)
        {
            state.pending_sample = state.measurement();
        }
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
        state.notices.io(
            crate::notice::Operation::Tiff,
            crate::notice::operation::FileError::WrongInputKind,
        );
        return;
    }
    let previous = state
        .pending_sample
        .clone()
        .or_else(|| state.reference_source.clone())
        .or_else(|| state.measurement());
    state.exposure_beam = state.beam_source().cloned();
    if tiff {
        let transmission = tiff::transmission_word(&name).is_some();
        select_kind(
            state,
            state.kind_override.unwrap_or(if transmission {
                InputMode::TransmissionTiff
            } else {
                InputMode::TiffPair
            }),
        );
        state.spectrum_path = None;
        state.sample_path = Some(path);
        load_all_data(state);
    } else {
        let resume_events = previous.as_ref().is_some_and(|(kind, source)| {
            *kind == InputMode::Hdf5Event
                && *source == path.canonicalize().unwrap_or_else(|_| path.clone())
        });
        on_hdf5_sample_picked(state, path);
        let events = state
            .nexus_metadata
            .as_ref()
            .is_some_and(|m| m.has_events && (resume_events || !m.has_histogram));
        select_kind(
            state,
            state.kind_override.unwrap_or(if events {
                InputMode::Hdf5Event
            } else {
                InputMode::Hdf5Histogram
            }),
        );
        match (state.input_mode, &state.nexus_metadata) {
            (InputMode::Hdf5Histogram, Some(m)) if m.has_histogram => load_hdf5_histogram(state),
            (_, Some(m)) if !m.has_histogram && !m.has_events => state.notices.error(
                crate::notice::Operation::Nexus,
                "Choose a NeXus file with a supported histogram or events.".into(),
                "Expected counts in /entry/histogram or events in /entry/neutrons.".into(),
                Some(crate::notice::Action::Sample),
            ),
            (InputMode::Hdf5Event, Some(m)) if m.has_events => {}
            (_, Some(_)) => state.notices.io(
                crate::notice::Operation::Nexus,
                crate::notice::operation::FileError::WrongInputKind,
            ),
            (_, None) => {}
        }
    }
    if previous != state.measurement()
        && state.notices.latest.severity != crate::notice::Severity::Error
    {
        state.clear_exposure();
    }
    state.guided_step = GuidedStep::Load;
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
            let name = KINDS.iter().find(|(k, _)| *k == kind).unwrap().1;
            crate::edits::replace(state, format!("switch to {name}"), move |state| {
                state.kind_override = Some(kind);
                select_kind(state, kind);
                state.clear_exposure();
                state.select_estimator();
                state.reset_data_pauses();
                state.history = Default::default();
                state.unsaved = false;
            });
            return;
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
        if tiff
            && state.sample_path.is_some()
            && state.kind_override.is_none()
            && state.project_file_path.is_none()
        {
            tiff::kind_hint(ui, kind, &name);
        }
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
                        confirm_clear_beam(state);
                    }
                } else if design::field(ui, "Open beam", "", "", |ui| ui.button("Choose open beam"))
                    .clicked()
                {
                    choose_beam(state);
                }
                if tiff && ui.button("Open beam folder").clicked() {
                    state
                        .file_dialogs
                        .pick_folder(DialogIntent::TiffOpenBeam, Default::default());
                }
                if tiff && selected && ui.button("Clear open beam").clicked() {
                    confirm_clear_beam(state);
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
            && Tiff.button(ui, state, "Reload files").clicked()
        {
            crate::edits::replace(state, "reload the selected files".into(), |s| {
                crate::jobs::start(s, Tiff, tiff::reload)
            });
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
                tiff::auto(state, Tiff, load_all_data);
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
                            "Unweighted (scale errors by residual standard deviation)",
                        )
                        .changed()
                    {
                        crate::edits::data_changed(state);
                        state.uncertainties = None;
                        state.uncertainty_is_estimated = false;
                        state.invalidate_fit_results();
                    }
                });
                if state.uncertainties.is_none() && !state.unweighted && state.normalized.is_none()
                {
                    ui.label(q::SUPPLY_ERRORS);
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
                tiff::auto(state, Nexus, load_hdf5_histogram);
            }

            if state.expert {
                show_hdf5_tree(ui, state);
            }
        }
        let op = if tiff { Tiff } else { Nexus };
        let retry = state.load_error || state.paused.contains(&op);
        if retry && op.button(ui, state, "Retry").clicked() {
            state.load_error = false;
            state.paused.remove(&op);
        }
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
    state.sample_data.is_some()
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
    let starts = state.spectrum_path.as_deref().map(tiff::is_frame_starts);
    if state.input_mode == InputMode::TransmissionTiff && starts == Some(false) {
        use nereids_io::spectrum::SpectrumUnit;
        let previous = state.axis.unit;
        ui.horizontal(|ui| {
            ui.label("Spectrum units");
            ui.radio_value(
                &mut state.axis.unit,
                SpectrumUnit::TofMicroseconds,
                q::TIME_AXIS,
            );
            ui.radio_value(&mut state.axis.unit, SpectrumUnit::EnergyEv, q::ENERGY_AXIS);
        });
        if previous != state.axis.unit {
            state.unsaved = true;
            state.check_calibration_axis();
            super::normalize::beamline_changed(state);
        }
    }
    if let Some(starts) = starts {
        tiff::axis_hint(ui, state, starts);
    }
}

/// Display loaded data info with a Reload button.
fn show_loaded_info(ui: &mut egui::Ui, state: &mut AppState) {
    let tc = ThemeColors::from_ctx(ui.ctx());
    if state.sample_data.is_none() && state.open_beam_data.is_none() {
        return;
    }
    ui.add_space(8.0);
    let arms = [
        ("Sample", &state.sample_data),
        ("Open Beam", &state.open_beam_data),
    ];
    for ((name, data), note) in arms.into_iter().zip(&state.nexus_notes) {
        let Some(data) = data else { continue };
        let (frames, rows, cols) = data.dim();
        ui.label(
            egui::RichText::new(format!("✓ {name}: {frames} frames, {rows}×{cols} px"))
                .size(crate::theme::size(ui, 11.0))
                .color(tc.fg2),
        );
        if let Some(note) = note {
            ui.label(note);
        }
    }
    if state.hdf5_ob_path.is_some() && state.sample_data.is_some() {
        ui.label("Changing the open beam keeps the loaded sample. Choose the sample again if it changed.");
    }
    if state.expert
        && state.input_mode != InputMode::Hdf5Event
        && !state.has_results()
        && state.normalized.is_none()
        && Tiff.button(ui, state, "Reload files").clicked()
    {
        crate::edits::replace(state, "reload the selected files".into(), |s| {
            crate::jobs::start(s, Tiff, tiff::reload)
        });
    }
}

fn confirm_clear_beam(state: &mut AppState) {
    crate::edits::request(
        state,
        true,
        "Clear the open beam, normalization and fit results?".into(),
        clear_beam,
    );
}
fn clear_beam(state: &mut AppState) {
    state
        .notices
        .active
        .retain(|n| n.action != Some(crate::notice::Action::ReviewFit));
    state.clear_exposure();
    state.clear_analyze_downstream();
    state.history = Default::default();
    state.unsaved = true;
    state.invalidate_fit_results();
    state.hdf5_ob_path = None;
    state.open_beam_path = None;
    state.open_beam_data = None;
    state.open_beam_tof_axis = None;
    clear_beam_mask(state);
    state.load_error = false;
    state.notices.info("Open beam cleared.".into());
}

pub(crate) fn choose_beam(state: &mut AppState) {
    if state.input_mode == InputMode::TiffPair {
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

/// Select an open beam for normalization and counts fitting.
fn hdf5_ob_picker(state: &mut AppState) {
    state.file_dialogs.pick_file(
        DialogIntent::Hdf5OpenBeam {
            mode: state.input_mode,
            event_params: state.active_binning(),
        },
        DialogOptions {
            filters: vec![("HDF5", &["h5", "hdf5", "nxs", "nx5"])],
            ..Default::default()
        },
    );
}

/// Display probed NeXus metadata.
fn show_nexus_metadata(ui: &mut egui::Ui, state: &AppState) {
    if state.expert
        && let Some(ref meta) = state.nexus_metadata
    {
        let tc = ThemeColors::from_ctx(ui.ctx());
        ui.add_space(4.0);
        if meta.has_histogram {
            if let Some(shape) = meta.histogram_shape {
                ui.label(
                    egui::RichText::new(format!(
                        "Histogram: {}×{}×{} (rot×y×x), {} {axis} bins",
                        shape[0],
                        shape[1],
                        shape[2],
                        shape[3],
                        axis = q::FLIGHT_TIME
                    ))
                    .size(crate::theme::size(ui, 11.0))
                    .color(tc.fg2),
                );
            }
        } else {
            ui.label(
                egui::RichText::new("No histogram data.")
                    .size(crate::theme::size(ui, 11.0))
                    .color(tc.fg2),
            );
        }

        if meta.has_events {
            if let Some(n) = meta.n_events {
                ui.label(
                    egui::RichText::new(format!("Events: {} neutrons", n))
                        .size(crate::theme::size(ui, 11.0))
                        .color(tc.fg2),
                );
            }
        } else {
            ui.label(
                egui::RichText::new("No event data.")
                    .size(crate::theme::size(ui, 11.0))
                    .color(tc.fg2),
            );
        }

        if let Some(fp) = meta.flight_path_m {
            ui.label(
                egui::RichText::new(format!("{}: {}", q::PATH.name, q::PATH.with_unit(fp)))
                    .size(crate::theme::size(ui, 11.0))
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
                                    format!("{indent}[D] {name} ({})", q::dimensions(shape))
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

/// Load histogram data from HDF5 file.
pub(crate) fn load_hdf5_histogram(state: &mut AppState) {
    let path = match state.hdf5_path {
        Some(ref p) => p.clone(),
        None => return,
    };

    let beam_mask = state.beam_dead_pixels.take();
    state.invalidate_results();
    state.beam_dead_pixels = beam_mask;

    match nereids_io::nexus::load_histogram(&path, nereids_io::nexus::MultiAngleMode::Sum) {
        Ok(data) => {
            let shape = data.counts.shape();
            state.preview_image = Some(data.counts.sum_axis(ndarray::Axis(0)));
            let angle_note = if data.n_rotation_angles > 1 {
                format!(" ({} rotation angles summed)", data.n_rotation_angles)
            } else {
                String::new()
            };
            state.notices.info(format!(
                "HDF5 histogram loaded: {} frames, {}×{} px{angle_note}",
                shape[0], shape[1], shape[2]
            ));

            state.axis.values = data.tof_edges_us.clone();
            state.axis.unit = nereids_io::spectrum::SpectrumUnit::TofMicroseconds;

            let n_frames = data.counts.shape()[0];
            let n_tof_vals = data.tof_edges_us.len();
            state.axis.kind = if n_tof_vals == n_frames + 1 {
                nereids_io::spectrum::SpectrumValueKind::BinEdges
            } else {
                nereids_io::spectrum::SpectrumValueKind::BinCenters
            };

            state.sample_loaded(recorded(&data));
            state.record_time_note(0, &path, data.time_note);
            state.file_dead_pixels = data.dead_pixels.clone();
            state.dead_pixels = data.dead_pixels;
            state.detected_dead_pixels = None;
            state.detected_total = None;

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
            state.notices.io(crate::notice::Operation::Nexus, e);
            state.load_error = true;
        }
    }
}

mod tiff;
pub(crate) use tiff::{load_all_data, on_spectrum_picked, on_tiff_open_beam_picked, uncertainties};

pub(super) fn recorded(data: &nereids_io::nexus::NexusHistogramData) -> nereids_analysis::Geometry {
    nereids_analysis::Geometry {
        flight_path_m: data.flight_path_m.filter(|p| p.is_finite() && *p > 0.),
        time_zero_us: nereids_analysis::defaults::recorded_origin(data.applied_offset_us),
    }
}

/// Sample NeXus/HDF5 file picked: reset derived state, probe the file,
/// and build the tree view.
pub(crate) fn on_hdf5_sample_picked(state: &mut AppState, file: std::path::PathBuf) {
    state.applied_event_params = None;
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
            state.notices.info("NeXus file probed".into());
        }
        Err(e) => {
            state.nexus_metadata = None;
            state.nexus_probe_error = Some(format!("Probe failed: {e}"));
            state.notices.io(crate::notice::Operation::Nexus, e);
        }
    }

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
            state.record_time_note(1, &path, ob.time_note);
            let n_rotation_angles = ob.n_rotation_angles;
            state.open_beam_data = Some(Arc::new(ob.counts));
            state.open_beam_tof_axis = Some(Arc::new(ob.tof_edges_us));
            state.hdf5_ob_path = Some(path);
            let angle_note = if n_rotation_angles > 1 {
                format!(" ({} rotation angles summed)", n_rotation_angles)
            } else {
                String::new()
            };
            state.notices.info(format!("Open beam loaded{angle_note}"));
            state.beam_dead_pixels = ob.dead_pixels;
            validate_open_beam(state);
        }
        Err(e) => {
            state.notices.io(crate::notice::Operation::Beam, e);
            state.open_beam_data = None;
            state.open_beam_tof_axis = None;
            state.hdf5_ob_path = None;
            clear_beam_mask(state);
        }
    }
}

fn clear_beam_mask(state: &mut AppState) {
    state.beam_dead_pixels = None;
    let _ = state.set_detected_dead_pixels(None);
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
        if let (Some(a), Some(b)) = (&state.file_dead_pixels, &state.beam_dead_pixels)
            && a.dim() != b.dim()
        {
            return Err(nereids_io::error::IoError::ShapeMismatch(
                "Check the sample and open-beam mask dimensions".into(),
            ));
        }
        if sample.dim() == beam.dim() {
            Ok(())
        } else {
            Err(nereids_io::error::IoError::ShapeMismatch(format!(
                "Open-beam dimensions {} differ from sample dimensions {}",
                q::dimensions(beam.shape()),
                q::dimensions(sample.shape())
            )))
        }
    });
    if let Err(error) = result {
        state.open_beam_data = None;
        state.open_beam_tof_axis = None;
        state.hdf5_ob_path = None;
        state.invalidate_fit_results();
        state.notices.beam_error(error, &state.nexus_notes);
        state.beam_dead_pixels = None;
    }
    let _ = state.set_detected_dead_pixels(None);
}

#[cfg(test)]
pub(crate) mod tests;

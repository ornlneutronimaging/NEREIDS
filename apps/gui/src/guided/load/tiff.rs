use super::*;

/// Describe frame adjustments and clipping encountered while loading the stack.
fn tiff_load_suffix(info: &nereids_io::tiff::TiffLoadInfo) -> String {
    let mut suffix = String::new();
    if info.n_chunks > 1 {
        let ids = info
            .chunk_ids
            .iter()
            .map(|id| id.to_string())
            .collect::<Vec<String>>()
            .join(", ");
        if info.chunks_summed {
            suffix.push_str(&format!(", summed {} DAQ chunks ({ids})", info.n_chunks));
        } else {
            suffix.push_str(&format!(
                ", detected {} DAQ chunks ({ids}) — {} mode, frames concatenated without summing",
                info.n_chunks,
                crate::quantity::TRANSMISSION,
            ));
        }
    }
    if info.n_unrecognized_files > 0 {
        suffix.push_str(&format!(
            ", {} file(s) did not match the chunk naming pattern (e.g. {}) — \
             chunk detection disabled, frames concatenated in numeric acquisition order",
            info.n_unrecognized_files,
            info.unrecognized_examples.join(", "),
        ));
    }
    if info.chunk_inconsistent {
        suffix.push_str(
            " — WARNING: DAQ chunks are internally inconsistent (ragged frame \
             counts/sets or duplicate frames); frames concatenated in numeric acquisition order",
        );
    }
    if info.n_clipped_pixels > 0 {
        suffix.push_str(&format!(
            ", {} negative pixels clipped to 0",
            info.n_clipped_pixels
        ));
    }
    suffix
}

use crate::notice::Operation;
use nereids_io::spectrum::SpectrumFormat;

#[derive(Clone, Default)]
pub(crate) struct Inputs {
    pub(crate) pending: Option<PathBuf>,
    pub(crate) interrupted: Option<(super::angles::Prompt, Option<crate::jobs::PendingInput>)>,
    pub(crate) axis: Option<(PathBuf, Option<nereids_io::spectrum::SpectrumUnit>)>,
    pub(super) ask_unit: bool,
    pub(crate) format: Option<SpectrumFormat>,
    reload: bool,
    sample: String,
    pub(super) beam: String,
    pub(super) uncertainty: String,
}

impl AppState {
    pub(crate) fn select_spectrum(&mut self, path: PathBuf) {
        let prior = self.tiff.ask_unit || self.spectrum_path.is_some();
        let unit =
            (!prior || self.input_mode != InputMode::TransmissionTiff).then_some(self.axis.unit);
        self.tiff.axis = Some((path, unit));
    }
}

impl Inputs {
    pub(crate) fn question(&self, op: Operation) -> bool {
        match op {
            Operation::Tiff => self.pending.is_some() || self.reload,
            Operation::Axis => self.axis.is_some(),
            _ => false,
        }
    }

    pub(crate) fn show_question(&mut self, q: Self) {
        self.pending = q.pending;
        self.axis = q.axis;
        self.reload = q.reload;
    }

    pub(crate) fn choosing(&self) -> bool {
        self.pending.is_some() || self.axis.is_some() || self.reload
    }
}

fn start_choice(
    state: &mut AppState,
    op: Operation,
    load: impl FnOnce(&mut AppState) + Send + 'static,
) {
    if crate::jobs::busy(state) {
        return;
    }
    crate::jobs::resume_input(state, op, load);
    if state.job.is_some() {
        state.pending_input = None;
        state.tiff.pending = None;
        state.tiff.axis = None;
        state.tiff.reload = false;
    }
}

pub(super) fn choose_kind(ui: &mut egui::Ui, state: &mut AppState) -> bool {
    let Some(path) = state.tiff.pending.clone() else {
        return false;
    };
    ui.label(format!(
        "What does {} contain?",
        path.file_name().unwrap_or_default().to_string_lossy()
    ));
    for (kind, label) in [
        (InputMode::TiffPair, "Sample counts"),
        (InputMode::TransmissionTiff, q::PRE_NORMALIZED),
    ] {
        if ui.button(label).clicked() {
            start_choice(state, Operation::Tiff, move |s| {
                s.kind_override = Some(kind);
                recognize(s, path)
            });
            return true;
        }
    }
    if ui.button("Cancel").clicked() {
        state.pending_input = None;
        state.tiff.pending = None;
        if let Some((angle, pending)) = state.tiff.interrupted.take() {
            state.angles.prompt = Some(angle);
            state.pending_input = pending;
        }
    }
    true
}

pub(super) fn choose_unit(ui: &mut egui::Ui, state: &mut AppState) {
    if state.input_mode == InputMode::TransmissionTiff
        && (state.tiff.axis.is_some()
            || state.tiff.format != Some(nereids_io::spectrum::SpectrumFormat::FrameStartsSeconds))
    {
        use nereids_io::spectrum::SpectrumUnit;
        let mut unit = state.tiff.axis.as_ref().map_or(
            (!state.tiff.ask_unit).then_some(state.axis.unit),
            |(_, unit)| *unit,
        );
        ui.horizontal(|ui| {
            ui.label("Spectrum units");
            ui.radio_value(&mut unit, Some(SpectrumUnit::TofMicroseconds), q::TIME_AXIS);
            ui.radio_value(&mut unit, Some(SpectrumUnit::EnergyEv), q::ENERGY_AXIS);
        });
        if let Some((_, pending)) = &mut state.tiff.axis {
            *pending = unit;
        } else if let Some(unit) = unit
            && (state.tiff.ask_unit || unit != state.axis.unit)
        {
            state.tiff.ask_unit = false;
            state.axis.unit = unit;
            state.unsaved = true;
            crate::guided::normalize::beamline_changed(state);
        }
    }
}

pub(super) fn choose_format(ui: &mut egui::Ui, state: &mut AppState) {
    let label = |format| match format {
        SpectrumFormat::AxisValues => "Axis values",
        SpectrumFormat::FrameStartsSeconds => "Frame starts in seconds",
    };
    if let Some((path, _)) = &state.tiff.axis {
        ui.label(format!(
            "Pending spectrum: {}",
            path.file_name().unwrap_or_default().to_string_lossy()
        ));
    } else if let Some(format) = state.tiff.format {
        ui.horizontal_wrapped(|ui| {
            ui.label(format!("Format: {}", label(format)));
            if !state.tiff.reload
                && state.spectrum_path.is_some()
                && ui.button("Change format").clicked()
            {
                state.tiff.reload = true;
            }
        });
        if !state.tiff.reload {
            return;
        }
    } else if state.spectrum_path.is_none() || !state.tiff.reload && state.sample_data.is_some() {
        return;
    }
    ui.horizontal_wrapped(|ui| {
        ui.label("Spectrum format");
        for format in [
            SpectrumFormat::AxisValues,
            SpectrumFormat::FrameStartsSeconds,
        ] {
            let missing =
                format == SpectrumFormat::AxisValues && matches!(state.tiff.axis, Some((_, None)));
            if missing {
                ui.label("Choose time or energy for this spectrum.");
            }
            if ui
                .add_enabled(!missing, egui::Button::new(label(format)))
                .clicked()
            {
                if state.tiff.axis.is_none()
                    && (!state.tiff.reload || state.tiff.format.is_some())
                    && (state.normalized.is_some() || state.has_results() || !state.rois.is_empty())
                {
                    crate::edits::replace(state, "reload the selected files".into(), move |s| {
                        confirm_format(s, format);
                    });
                } else {
                    confirm_format(state, format);
                }
            }
        }
        if state.tiff.choosing() && ui.button("Cancel spectrum change").clicked() {
            state.pending_input = None;
            state.tiff.axis = None;
            state.tiff.reload = false;
        }
    });
}

pub(crate) fn confirm_format(state: &mut AppState, format: SpectrumFormat) {
    start_choice(state, Operation::Axis, move |s| {
        let axis = s.tiff.axis.take();
        let reloading = std::mem::take(&mut s.tiff.reload);
        s.tiff.format = Some(format);
        if let Some((path, unit)) = axis {
            s.tiff.ask_unit = false;
            if !reloading {
                on_spectrum_picked(s, path);
            }
            if s.input_mode == InputMode::TransmissionTiff && format == SpectrumFormat::AxisValues {
                s.axis.unit = unit.expect("axis values require a unit");
            }
        }
        if reloading || s.normalized.is_some() || s.has_results() {
            continue_reload(s);
        } else if s.sample_path.is_some() {
            load_all_data(s);
        }
    });
}

pub(super) fn details(ui: &mut egui::Ui, state: &AppState) {
    for (arm, note) in [
        ("Sample", &state.tiff.sample),
        ("Open beam", &state.tiff.beam),
        ("Uncertainties", &state.tiff.uncertainty),
    ] {
        if !note.is_empty() {
            ui.label(format!("{arm}{}", note));
        }
    }
}

pub(crate) fn load_all_data(state: &mut AppState) {
    if state.spectrum_path.is_some() && state.tiff.format.is_none() {
        return;
    }
    state.invalidate_results();

    let options = if state.input_mode == InputMode::TransmissionTiff {
        nereids_io::tiff::TiffOptions {
            pixel_policy: nereids_io::tiff::PixelValuePolicy::Allow,
            sum_chunks: false,
        }
    } else {
        nereids_io::tiff::TiffOptions::default()
    };

    if state.sample_data.is_none()
        && let Some(ref path) = state.sample_path
    {
        let result = nereids_io::tiff::load_with_progress(path, None, &options, &|n, total| {
            state.progress.update(n, total)
        });
        match Source::record(&mut state.sources.sample, path, result) {
            Ok((data, info)) => {
                state.preview_image = Some(data.sum_axis(Axis(0)));
                let n_frames = data.shape()[0];
                state.tiff.sample = tiff_load_suffix(&info);
                state.log_provenance(
                    ProvenanceEventKind::DataLoaded,
                    format!(
                        "Loaded sample TIFF: {n_frames} frames from {}{}",
                        path.display(),
                        state.tiff.sample,
                    ),
                );
                state.sample_data = Some(Arc::new(data));
                state.notices.info("Sample loaded".into());
            }
            Err(e) => {
                state.notices.io(crate::notice::Operation::Tiff, e);
                state.load_error = true;
                return;
            }
        }
    }

    if state.input_mode == InputMode::TiffPair
        && let Some(ref path) = state.open_beam_path
    {
        let result = nereids_io::tiff::load_with_progress(path, None, &options, &|n, total| {
            state.progress.update(n, total)
        });
        match Source::record(&mut state.sources.beam, path, result) {
            Ok((data, info)) => {
                let suffix = tiff_load_suffix(&info);
                state.tiff.beam.clone_from(&suffix);
                if !suffix.is_empty() {
                    state.log_provenance(
                        ProvenanceEventKind::DataLoaded,
                        format!(
                            "Loaded open-beam TIFF: {} frames from {}{}",
                            data.shape()[0],
                            path.display(),
                            suffix,
                        ),
                    );
                }
                state.open_beam_data = Some(Arc::new(data));
                state.notices.info("Sample and open beam loaded".into());
            }
            Err(e) => {
                state.notices.io(crate::notice::Operation::Beam, e);
                state.open_beam_data = None;
                state.load_error = true;
                return;
            }
        }
    }

    if let (Some(sample), Some(ob)) = (&state.sample_data, &state.open_beam_data)
        && sample.dim() != ob.dim()
    {
        state.notices.io(
            crate::notice::Operation::Beam,
            nereids_io::error::IoError::ShapeMismatch(format!(
                "Sample dimensions {} differ from open beam {}",
                q::dimensions(sample.shape()),
                q::dimensions(ob.shape())
            )),
        );
        state.open_beam_data = None;
        state.open_beam_tof_axis = None;
        state.load_error = true;
        return;
    }

    if let Some(ref path) = state.spectrum_path {
        use nereids_io::spectrum::SpectrumValueKind;
        let Some(format) = state.tiff.format else {
            return;
        };
        let sidecar = format == SpectrumFormat::FrameStartsSeconds;
        let n_frames = state.sample_data.as_ref().map(|d| d.shape()[0]);
        let result = nereids_io::spectrum::read(path, format, n_frames);
        match Source::record(&mut state.sources.spectrum, path, result) {
            Ok(values) => {
                state.axis.kind = if sidecar || n_frames == Some(values.len() - 1) {
                    SpectrumValueKind::BinEdges
                } else if n_frames == Some(values.len()) {
                    SpectrumValueKind::BinCenters
                } else {
                    state.notices.analysis(
                        crate::notice::Operation::Axis,
                        crate::notice::operation::missing_sample(),
                    );
                    state.load_error = true;
                    return;
                };
                if sidecar || state.input_mode != InputMode::TransmissionTiff {
                    state.axis.unit = nereids_io::spectrum::SpectrumUnit::TofMicroseconds;
                }
                state.log_provenance(
                    ProvenanceEventKind::DataLoaded,
                    format!(
                        "Spectrum parser: {} produced {} values ({})",
                        if sidecar {
                            "frame starts in seconds"
                        } else {
                            "verbatim axis"
                        },
                        values.len(),
                        match state.axis.kind {
                            SpectrumValueKind::BinEdges => "bin edges",
                            SpectrumValueKind::BinCenters => "bin centers",
                        },
                    ),
                );
                state.axis.values = values;
                state.load_error = false;
                state.notices.info("All data loaded".into());
            }
            Err(e) => {
                state.notices.io(crate::notice::Operation::Axis, e);
                state.load_error = true;
            }
        }
    }
    if state.sample_data.is_some() && !state.load_error {
        state.sample_loaded();
    }
}

/// Select the sample TIFF path and invalidate results for the prior sample.
pub(crate) fn on_tiff_sample_picked(state: &mut AppState, path: std::path::PathBuf) {
    state.invalidate_results();
    state.uncertainties = None;
    state.sample_path = Some(path);
    state.sample_data = None;
    state.preparation_error = None;
    state.normalized = None;
    state.dead_pixels = None;
    state.file_dead_pixels = None;
    state.detected_dead_pixels = None;
    state.detected_total = None;
    state.energies = None;
    state.pixel_fit_result = None;
    state.spatial_result = None;
    state.load_error = false;
}

/// Open-beam TIFF stack picked.
pub(crate) fn on_tiff_open_beam_picked(state: &mut AppState, path: std::path::PathBuf) {
    state.invalidate_results();
    state.open_beam_path = Some(path);
    state.tiff.beam.clear();
    state.open_beam_data = None;
    state.open_beam_tof_axis = None;
    state.preparation_error = None;
    state.normalized = None;
    state.dead_pixels = None;
    state.file_dead_pixels = None;
    state.detected_dead_pixels = None;
    state.detected_total = None;
    state.energies = None;
    state.pixel_fit_result = None;
    state.spatial_result = None;
    state.load_error = false;
}

/// TOF spectrum file picked.
fn on_spectrum_picked(state: &mut AppState, path: std::path::PathBuf) {
    state.invalidate_results();
    state.spectrum_path = Some(path);
    state.axis.unit = nereids_io::spectrum::SpectrumUnit::TofMicroseconds;
    state.axis.values.clear();
    state.sample_data = None;
    state.open_beam_data = None;
    state.open_beam_tof_axis = None;
    state.energies = None;
    state.preparation_error = None;
    state.normalized = None;
    state.load_error = false;
}

pub(super) fn reload(state: &mut AppState) {
    state.check_choices();
    continue_reload(state);
}

pub(super) fn continue_reload(state: &mut AppState) {
    if let Some((path, error)) = [
        &state.sample_path,
        &state.open_beam_path,
        &state.spectrum_path,
        &state.hdf5_path,
        &state.hdf5_ob_path,
    ]
    .into_iter()
    .flatten()
    .find_map(|p| p.metadata().err().map(|e| (p, e)))
    {
        state.notices.io(
            crate::notice::Operation::Tiff,
            nereids_io::error::IoError::FileNotFound(path.display().to_string(), error),
        );
        return;
    }
    if state.spectrum_path.is_some() && state.tiff.format.is_none() {
        state.tiff.reload = true;
        return;
    }
    let mut next = AppState {
        tiff: state.tiff.clone(),
        input_mode: state.input_mode,
        sample_path: state.sample_path.clone(),
        open_beam_path: state.open_beam_path.clone(),
        spectrum_path: state.spectrum_path.clone(),
        angles: state.angles.clone(),
        units: state.units.clone(),
        hdf5_path: state.hdf5_path.clone(),
        hdf5_ob_path: state.hdf5_ob_path.clone(),
        ..Default::default()
    };
    next.axis.unit = state.axis.unit;
    next.notices.source = state.notices.source;
    next.progress = state.progress.clone();
    if state.input_mode == InputMode::Hdf5Histogram {
        if let Some(path) = state.hdf5_path.clone() {
            super::on_hdf5_sample_picked(&mut next, path);
            if next.nexus_metadata.is_none() {
                state.notices = next.notices;
                return;
            }
            next.hdf5_ob_path = state.hdf5_ob_path.clone();
        }
        super::load_hdf5_histogram(&mut next);
        if state.units.retry_reload(&mut next.units) {
            return;
        }
        if let Some(mut prompt) = next.angles.prompt {
            prompt.reload = true;
            state.angles.prompt = Some(prompt);
            state.notices = next.notices;
            return;
        }
    } else {
        load_all_data(&mut next);
    }
    let needs_beam = state.open_beam_data.is_some()
        || state.hdf5_ob_path.is_some()
        || state.open_beam_path.is_some();
    if next.load_error || needs_beam && next.open_beam_data.is_none() {
        if state.input_mode == InputMode::Hdf5Histogram
            && state.hdf5_ob_path.is_some()
            && next.units.answers[0].is_some()
            && state.units.answers[1].is_some()
            && next.notices.latest.operation == Some(Operation::Beam)
        {
            let mut note = next.notices.latest.clone();
            note.detail.push_str(" To correct both units, select Clear open beam, change the sample unit, then choose the open beam and enter its unit.");
            next.notices.route(note);
        }
        state.notices = next.notices;
        return;
    }
    let Some(sample) = &next.sample_data else {
        state.notices.io(
            crate::notice::Operation::Tiff,
            crate::notice::operation::FileError::MissingSample,
        );
        return;
    };
    if next.spectrum_values().is_none() {
        state.notices.io(
            crate::notice::Operation::Axis,
            crate::notice::operation::FileError::MissingSpectrum,
        );
        return;
    }
    let previous = state
        .sample_data
        .as_ref()
        .map(|a| a.dim())
        .or_else(|| state.normalized.as_ref().map(|n| n.transmission.dim()));
    let (bins, h, w) = sample.dim();
    let factor = if state.rebin_applied {
        state.rebin_factor.max(1)
    } else {
        1
    };
    let protected = state.has_results()
        || state.normalized.is_some()
        || !state.rois.is_empty()
        || state.is_fitting;
    if protected && previous.is_some_and(|dim| dim != (bins.div_ceil(factor), h, w))
        || state
            .spatial_result
            .as_ref()
            .is_some_and(|m| m.converged_map.dim() != (h, w))
    {
        state.notices.io(
            crate::notice::Operation::Tiff,
            crate::notice::operation::FileError::ChangedDimensions,
        );
        return;
    }
    state.invalidate_results();
    state.uncertainties = None;
    state.uncertainty_is_estimated = false;
    if state.input_mode == InputMode::TransmissionTiff && !state.unweighted {
        next.notices.warn(
            "Supply uncertainties for the reloaded data or choose an unweighted fit.",
            String::new(),
            crate::notice::Action::Uncertainties,
        );
    }
    state.load_error = false;
    next.tiff.uncertainty.clear();
    next.keep_settings(state);
    next.sources.pulse = state.sources.pulse.clone();
    next.sources.reference = state.sources.reference.clone();
    next.kind_override = state.kind_override;
    let mut history = std::mem::take(&mut state.provenance_log);
    history.append(&mut next.provenance_log);
    next.provenance_log = history;
    crate::jobs::PendingInput::capture(&next).install(state);
    state.sample_loaded();
    state.notices = next.notices;
}

pub(super) fn auto(s: &mut AppState, op: crate::notice::Operation, run: fn(&mut AppState)) {
    if s.job.is_none() && s.paused != Some(op) && s.confirm.is_none() {
        crate::jobs::start(s, op, run);
    }
}

pub(super) fn load_status_ui(ui: &mut egui::Ui, state: &mut AppState) {
    if !state.load_error && state.paused.is_none() {
        return;
    }
    let retained = state.load_error
        && match state.paused {
            Some(Operation::Beam) => state.open_beam_data.is_some(),
            Some(Operation::Axis) => state.spectrum_values().is_some(),
            Some(Operation::Tiff | Operation::Nexus) => state.sample_data.is_some(),
            _ => false,
        };
    if ui
        .button(if retained {
            "Keep current data"
        } else {
            "Retry"
        })
        .clicked()
    {
        if retained {
            let op = state.paused;
            state
                .notices
                .active
                .retain(|n| n.operation != op || n.severity != crate::notice::Severity::Error);
            state.notices.info("Kept the loaded data.".into());
        }
        state.load_error = false;
        state.paused = None;
    }
}

pub(crate) fn uncertainties(state: &mut AppState, path: PathBuf) {
    let options = nereids_io::tiff::TiffOptions {
        pixel_policy: nereids_io::tiff::PixelValuePolicy::Allow,
        sum_chunks: false,
    };
    let result = nereids_io::tiff::load_with_progress(&path, None, &options, &|n, total| {
        state.progress.update(n, total)
    });
    match Source::record(&mut state.sources.uncertainty, &path, result) {
        Ok((cube, info)) => {
            if state
                .sample_data
                .as_ref()
                .is_some_and(|s| s.dim() != cube.dim())
            {
                state.notices.io(
                    crate::notice::Operation::Uncertainty,
                    nereids_io::error::IoError::ShapeMismatch(
                        "Supply one uncertainty per observation.".into(),
                    ),
                );
                return;
            }
            state.invalidate_fit_results();
            state.uncertainty_is_estimated = false;
            state.uncertainty_revision += 1;
            state.tiff.uncertainty = tiff_load_suffix(&info);
            state.uncertainties = Some(Arc::new(cube));
            state.unweighted = false;
            state.notices.info(format!(
                "Uncertainties loaded from {}",
                path.file_name().unwrap_or_default().to_string_lossy()
            ));
        }
        Err(e) => state.notices.io(crate::notice::Operation::Uncertainty, e),
    }
}

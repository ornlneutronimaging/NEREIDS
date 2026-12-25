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

pub(super) fn transmission_word(name: &str) -> Option<&'static str> {
    ["transmission", "normalized"]
        .into_iter()
        .find(|word| name.contains(word))
}

pub(super) fn kind_hint(ui: &mut egui::Ui, kind: InputMode, name: &str) {
    match (kind, transmission_word(&name.to_lowercase())) {
        (InputMode::TransmissionTiff, Some(word)) => ui.label(format!("Transmission because the name contains ‘{word}’. Change Input kind if needed.")),
        (InputMode::TiffPair, None) => ui.label("Assumed counts because the name contains neither ‘transmission’ nor ‘normalized’. Change Input kind if needed."),
        _ => return,
    };
}

fn reading(starts: bool, selectable: bool) -> String {
    if starts {
        return "Assumed frame starts in seconds from _Spectra.txt. For a plain list, choose a copy named run.txt.".into();
    }
    let verb = if selectable { "Using" } else { "Assumed" };
    format!(
        "{verb} microseconds for a plain list. For frame starts, put one start time per frame, in seconds, in a copy named run_Spectra.txt."
    )
}

pub(super) fn axis_hint(ui: &mut egui::Ui, state: &AppState, starts: bool) {
    use nereids_io::spectrum::{SpectrumUnit, SpectrumValueKind};
    let v = &state.axis.values;
    let n = v.len();
    if n < 2 {
        return;
    }
    let energy = state.axis.unit == SpectrumUnit::EnergyEv;
    if !energy {
        ui.label(reading(
            starts,
            state.input_mode == InputMode::TransmissionTiff,
        ));
    }
    let unit = if energy { "eV" } else { "µs" };
    let edges = state.axis.kind == SpectrumValueKind::BinEdges;
    let kind = if edges { "edges" } else { "centres" };
    ui.label(format!(
        "{n} bin {kind} from {} to {} {unit}",
        v[0],
        v[n - 1]
    ));
    if energy && v[0] <= 0. {
        ui.label("Energies must be positive. Check Spectrum units.");
    } else if !energy
        && let Ok(scale) = nereids_analysis::energy_scale(state.geometry, true)
        && v[n - 1 - usize::from(edges)] <= scale.t0_us + scale.light_time_us()
    {
        ui.label("No bin starts after light arrives. Check the units and geometry.");
    }
}

pub(super) fn is_frame_starts(path: &std::path::Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.to_lowercase().ends_with("_spectra.txt"))
}

/// Load all data: TIFF stacks + spectrum file with validation and auto-detect.
pub(crate) fn load_all_data(state: &mut AppState) {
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
        match nereids_io::tiff::load_with_progress(path, None, &options, &|n, total| {
            state.progress.update(n, total)
        }) {
            Ok((data, info)) => {
                state.preview_image = Some(data.sum_axis(Axis(0)));
                let n_frames = data.shape()[0];
                state.log_provenance(
                    ProvenanceEventKind::DataLoaded,
                    format!(
                        "Loaded sample TIFF: {n_frames} frames from {}{}",
                        path.display(),
                        tiff_load_suffix(&info),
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
        match nereids_io::tiff::load_with_progress(path, None, &options, &|n, total| {
            state.progress.update(n, total)
        }) {
            Ok((data, info)) => {
                let suffix = tiff_load_suffix(&info);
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
        use nereids_io::spectrum::{SpectrumFormat, SpectrumValueKind};
        let sidecar = is_frame_starts(path);
        let format = if sidecar {
            SpectrumFormat::FrameStartsSeconds
        } else {
            SpectrumFormat::AxisValues
        };
        let n_frames = state.sample_data.as_ref().map(|d| d.shape()[0]);
        match nereids_io::spectrum::read(path, format, n_frames) {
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
                state.notices.info("All data loaded".into());
            }
            Err(e @ nereids_io::error::IoError::ShapeMismatch(_)) => {
                let name = path.file_name().unwrap_or_default().to_string_lossy();
                state.notices.error(
                    crate::notice::Operation::Axis,
                    format!(
                        "{name} has the wrong number of rows. {}",
                        if sidecar {
                            reading(true, false)
                        } else {
                            "Use one centre per frame or one more edge than frames.".into()
                        }
                    ),
                    e.to_string(),
                    Some(crate::notice::Action::Spectrum),
                );
                state.load_error = true;
            }
            Err(e) => {
                state.notices.io(crate::notice::Operation::Axis, e);
                state.load_error = true;
            }
        }
    }
    if state.sample_data.is_some() && !state.load_error {
        state.sample_loaded(Default::default());
    }
}

/// Open-beam TIFF stack picked.
pub(crate) fn on_tiff_open_beam_picked(state: &mut AppState, path: std::path::PathBuf) {
    state.invalidate_results();
    if state.spectrum_path.is_some() {
        state.sample_data = None;
    }
    state.open_beam_path = Some(path);
    state.open_beam_data = None;
    state.open_beam_tof_axis = None;
    state.load_error = false;
}

/// TOF spectrum file picked.
pub(crate) fn on_spectrum_picked(state: &mut AppState, path: std::path::PathBuf) {
    state.invalidate_results();
    state.spectrum_path = Some(path);
    state.axis.unit = nereids_io::spectrum::SpectrumUnit::TofMicroseconds;
    state.sample_data = None;
    state.open_beam_data = None;
    state.open_beam_tof_axis = None;
    state.load_error = false;
}

pub(super) fn reload(state: &mut AppState) {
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
    let mut next = AppState {
        input_mode: state.input_mode,
        sample_path: state.sample_path.clone(),
        open_beam_path: state.open_beam_path.clone(),
        spectrum_path: state.spectrum_path.clone(),
        hdf5_path: state.hdf5_path.clone(),
        hdf5_ob_path: state.hdf5_ob_path.clone(),
        ..Default::default()
    };
    next.axis.unit = state.axis.unit;
    next.notices.source = state.notices.source;
    next.progress = state.progress.clone();
    if state.input_mode == InputMode::Hdf5Histogram {
        super::load_hdf5_histogram(&mut next);
    } else {
        load_all_data(&mut next);
    }
    let needs_beam = state.open_beam_data.is_some()
        || state.hdf5_ob_path.is_some()
        || state.open_beam_path.is_some();
    if next.load_error || needs_beam && next.open_beam_data.is_none() {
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
    state.sample_data = next.sample_data;
    state.sample_loaded(next.file_geometry);
    state.open_beam_data = next.open_beam_data;
    state.open_beam_tof_axis = next.open_beam_tof_axis;
    state.axis = next.axis;
    state.nexus_notes = next.nexus_notes;
    state.preview_image = next.preview_image;
    state.file_dead_pixels = next.file_dead_pixels;
    state.beam_dead_pixels = next.beam_dead_pixels;
    state.dead_pixels = next.dead_pixels;
    state.provenance_log.extend(next.provenance_log);
    state.notices = next.notices;
}

pub(super) fn auto(s: &mut AppState, op: crate::notice::Operation, run: fn(&mut AppState)) {
    if s.job.is_none() && !s.paused.contains(&op) && s.confirm.is_none() {
        crate::jobs::start(s, op, run);
    }
}

pub(crate) fn uncertainties(state: &mut AppState, path: PathBuf) {
    let options = nereids_io::tiff::TiffOptions {
        pixel_policy: nereids_io::tiff::PixelValuePolicy::Allow,
        sum_chunks: false,
    };
    match nereids_io::tiff::load_with_progress(&path, None, &options, &|n, total| {
        state.progress.update(n, total)
    }) {
        Ok((cube, _)) => {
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

#[cfg(test)]
pub(super) fn check_panel_change(state: &AppState, transmission: PathBuf) {
    use crate::state::FitInput::*;
    if state.fit_input != RawCounts {
        return;
    }
    use nereids_analysis::Param;
    let notified =
        |s: &AppState, text: &str| s.notices.active.iter().any(|n| n.detail.contains(text));
    let mut picked = crate::jobs::snapshot(state)();
    let time = Some(Param::Fixed(0.));
    let flight = Some(Param::Free {
        start: 20.,
        lower: Some(19.),
        upper: Some(21.),
    });
    picked.transmission_settings.time_zero_us = time;
    picked.transmission_settings.flight_path_m = flight;
    picked.guided_step = GuidedStep::Load;
    picked.proton_charge_sample = Some(3.);
    let choose = |s: &mut AppState, path| {
        crate::jobs::start(s, crate::notice::Operation::Tiff, move |w| {
            recognize(w, path)
        });
        crate::jobs::wait(s);
    };
    choose(
        &mut picked,
        transmission.with_file_name("missing-transmission.tif"),
    );
    assert_eq!(picked.fit_input, RawCounts);
    assert_eq!(picked.proton_charge_sample, Some(3.));
    assert!(picked.notices.latest.severity == crate::notice::Severity::Error);
    assert!(!notified(&picked, q::FIT_DIRECT));
    choose(&mut picked, transmission);
    assert_eq!(picked.fit_input, NormalizedTransmission);
    assert_eq!(picked.proton_charge_sample, None);
    assert!(!notified(&picked, "proton charges"));
    assert_eq!(picked.notices.latest.step, GuidedStep::Load);
    assert!(picked.notices.latest.summary.contains(q::FIT_DIRECT));
    assert!(notified(&picked, q::FIT_DIRECT));
    assert!(picked.geometry.flight_path_m.is_none());
    recognize(&mut picked, state.sample_path.clone().unwrap());
    assert_eq!(picked.fit_input, NormalizedTransmission);
    on_spectrum_picked(&mut picked, state.spectrum_path.clone().unwrap());
    on_tiff_open_beam_picked(&mut picked, state.open_beam_path.clone().unwrap());
    crate::jobs::start(&mut picked, crate::notice::Operation::Tiff, load_all_data);
    crate::jobs::wait(&mut picked);
    assert_eq!(picked.fit_input, RawCounts);
    assert!(notified(&picked, q::FIT_PAIRED));
    assert_eq!(picked.transmission_settings.time_zero_us, time);
    assert_eq!(picked.transmission_settings.flight_path_m, flight);
}

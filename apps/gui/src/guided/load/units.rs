use super::*;
use crate::notice::Operation;
use nereids_io::nexus::EventBinningParams;

#[derive(Clone, Default)]
pub(crate) struct Choices {
    loaded: [Option<(&'static str, String)>; 2],
    pub(crate) answers: [Option<nereids_io::project::SuppliedUnit>; 2],
    prompt: Option<(bool, Option<EventBinningParams>)>,
    pub(crate) pending_beam: Option<PathBuf>,
    pending_sample: Option<PathBuf>,
    reload: bool,
}

impl Choices {
    pub(crate) fn require(&mut self, beam: bool, params: Option<EventBinningParams>) {
        self.prompt = Some((beam, params));
    }

    pub(super) fn retry_reload(&mut self, next: &mut Self) -> bool {
        self.prompt = next.prompt.take();
        self.reload = self.prompt.is_some();
        self.reload
    }
}

pub(super) fn ask(ui: &mut egui::Ui, state: &mut AppState) -> bool {
    let Some((beam, params)) = state.units.prompt.clone() else {
        return false;
    };
    let arm = if beam { "Open beam" } else { "Sample" };
    if let Some(current) = state
        .units
        .pending_beam
        .as_deref()
        .or_else(|| state.units.pending_sample.as_ref().map(PathBuf::as_path))
        .or_else(|| input(state, beam))
        .and_then(|p| state.units.answer(p, beam, params.is_some()))
    {
        ui.label(format!("Entered unit: {current}"));
        ui.label("Confirm the unit for the selected file.");
    }
    ui.label(format!(
        "{arm} time units are missing. Choose the unit recorded by the detector."
    ));
    ui.horizontal_wrapped(|ui| {
        for unit in ["ns", "µs", "ms", "s"] {
            if ui.button(unit).clicked() {
                apply(state, beam, params, unit);
                return;
            }
        }
        if ui.button("Cancel").clicked() {
            state.pending_input = None;
            state.units.reset_prompt();
        }
    });
    true
}

/// Select an open beam for normalization and counts fitting.
pub(super) fn hdf5_ob_picker(state: &mut AppState) {
    if state.applied_event_params.is_some() && !state.applied_window_entered {
        state
            .notices
            .info("Enter the event window and bin the sample before adding an open beam.".into());
        return;
    }
    let event_params = state.active_binning();
    if state.input_mode == InputMode::Hdf5Event && event_params.is_none() {
        state.notices.info(q::INVALID_TIME.into());
        return;
    }
    state.file_dialogs.pick_file(
        DialogIntent::Hdf5OpenBeam { event_params },
        DialogOptions {
            filters: vec![("HDF5", &["h5", "hdf5", "nxs", "nx5"])],
            ..Default::default()
        },
    );
}

impl AppState {
    pub(crate) fn restore_offset(&mut self, saved: Option<bool>) -> Option<&'static str> {
        use InputMode::{Hdf5Event, Hdf5Histogram};
        let nexus = matches!(self.input_mode, Hdf5Event | Hdf5Histogram);
        let zero = nexus && self.geometry.time_zero_us == Some(0.);
        self.offset_subtracted = if zero { saved } else { Some(false) };
        self.file_geometry.time_zero_us = self.geometry.time_zero_us;
        (zero && saved.is_none()).then_some("The saved time origin is 0 µs. The earlier build did not record whether the file offset had been subtracted.")
    }
}

impl Choices {
    pub(crate) fn answer(&self, path: &std::path::Path, beam: bool, events: bool) -> Option<&str> {
        self.answers[beam as usize]
            .as_ref()
            .filter(|a| a.events == events && a.path == path)
            .map(|a| a.unit.as_str())
    }

    pub(in crate::guided) fn read(
        &mut self,
        path: &std::path::Path,
        beam: bool,
        events: bool,
        load: impl Fn(
            Option<&str>,
        )
            -> Result<nereids_io::nexus::NexusHistogramData, nereids_io::error::IoError>,
    ) -> Result<nereids_io::nexus::NexusHistogramData, nereids_io::error::IoError> {
        use nereids_io::error::IoError;
        match load(None) {
            Err(IoError::MissingTimeUnits) => {
                let unit = self
                    .verified(path, beam, events)
                    .ok_or(IoError::MissingTimeUnits)?;
                load(Some(unit))
            }
            Ok(data) => {
                self.answers[beam as usize] = None;
                Ok(data)
            }
            Err(error) => Err(error),
        }
    }

    pub(in crate::guided) fn verified(
        &self,
        path: &std::path::Path,
        beam: bool,
        events: bool,
    ) -> Option<&str> {
        let unit = self.answer(path, beam, events)?;
        self.answers[beam as usize]
            .as_ref()?
            .matches_file()
            .then_some(unit)
    }

    pub(crate) fn linked(state: &AppState) -> [Option<nereids_io::project::SuppliedUnit>; 2] {
        [false, true].map(|beam| {
            let path = input(state, beam)?;
            let events = state.input_mode == InputMode::Hdf5Event;
            state.units.answer(path, beam, events)?;
            state.units.answers[beam as usize].clone()
        })
    }

    pub(crate) fn asking(&self) -> bool {
        self.prompt.is_some()
    }

    pub(crate) fn question(&self, sample: Option<&std::path::Path>) -> Self {
        let mut q = self.clone();
        if matches!(q.prompt, Some((false, None))) && !q.reload {
            q.pending_sample = sample.map(|p| p.to_owned());
        }
        q
    }

    pub(crate) fn show_question(&mut self, q: Self) {
        self.prompt = q.prompt;
        self.reload = q.reload;
        self.pending_sample = q.pending_sample;
        self.pending_beam = q.pending_beam;
    }

    pub(crate) fn reset_prompt(&mut self) {
        self.pending_sample = None;
        self.pending_beam = None;
        self.prompt = None;
        self.reload = false;
    }
}

fn input(state: &AppState, beam: bool) -> Option<&std::path::Path> {
    if beam {
        state.hdf5_ob_path.as_deref()
    } else {
        state.hdf5_path.as_deref()
    }
}

pub(super) fn show(ui: &mut egui::Ui, s: &mut AppState) {
    if !matches!(
        s.input_mode,
        InputMode::Hdf5Event | InputMode::Hdf5Histogram
    ) {
        return;
    }
    let summary = s.units.summary(s);
    if !summary.is_empty() {
        ui.label(summary);
    }
    let events = s.input_mode == InputMode::Hdf5Event;
    for (beam, arm) in [(false, "Sample"), (true, "Open beam")] {
        if let Some(path) = input(s, beam)
            && let Some(unit) = s.units.answer(path, beam, events)
            && ui
                .button(format!("{arm} unit: {unit} (entered) · Change"))
                .clicked()
        {
            if events && s.draft_binning().is_none() {
                s.notices.info(q::INVALID_TIME.into());
                return;
            }
            crate::edits::replace(
                s,
                format!("change the {arm} time unit and reload"),
                move |s| {
                    s.units.require(beam, s.draft_binning().filter(|_| events));
                    s.units.reload = !events;
                },
            );
        }
    }
}

#[cfg(test)]
pub(crate) fn confirm_sample(state: &mut AppState) {
    let (beam, params) = state.units.prompt.clone().unwrap();
    assert!(!beam);
    apply(state, false, params, "µs");
    crate::jobs::wait(state);
}

fn apply(state: &mut AppState, beam: bool, params: Option<EventBinningParams>, unit: &'static str) {
    let Some(path) = state
        .units
        .pending_beam
        .clone()
        .or_else(|| state.units.pending_sample.clone())
        .or_else(|| input(state, beam).map(std::path::Path::to_owned))
    else {
        return;
    };
    let events = params.is_some();
    let change =
        state.units.pending_beam.is_none() && state.units.answer(&path, beam, events).is_some();
    let op = if state.units.reload {
        Operation::Tiff
    } else if events && change {
        Operation::Events
    } else if beam {
        Operation::Beam
    } else if events {
        Operation::Events
    } else {
        Operation::Nexus
    };
    let replacement = state.units.pending_sample.clone();
    crate::jobs::resume_input(state, op, move |s| {
        s.units.reset_prompt();
        let slot = beam as usize;
        s.units.answers[slot] = Some(nereids_io::project::SuppliedUnit {
            sha256: nereids_io::project::SuppliedUnit::fingerprint(&path),
            path: path.clone(),
            events,
            unit: unit.into(),
        });
        let arm = if beam { "Open beam" } else { "Sample" };
        s.log_provenance(
            ProvenanceEventKind::DataLoaded,
            format!(
                "{arm} time unit supplied by the user: {unit} (no file unit) · {}",
                path.display()
            ),
        );
        match op {
            Operation::Tiff => super::tiff::continue_reload(s),
            Operation::Beam => super::on_hdf5_ob_picked(s, path, params.as_ref()),
            Operation::Events => crate::guided::bin::histogram_events(s),
            _ => {
                if let Some(path) = replacement {
                    super::angles::load_sample(s, path, s.angles.sample);
                } else {
                    super::load_hdf5_histogram(s)
                }
            }
        }
    });
}

#[cfg(test)]
pub(super) fn histogram_units(root: &std::path::Path) {
    let path = root.join("unlabelled.h5");
    {
        let group = hdf5::File::create(&path)
            .unwrap()
            .create_group("entry/histogram")
            .unwrap();
        group
            .new_dataset::<f64>()
            .shape([1, 1, 1, 2])
            .create("counts")
            .unwrap()
            .write_raw(&[1., 2.])
            .unwrap();
        group
            .new_dataset_builder()
            .with_data(&[1000., 2000., 3000.])
            .create("time_of_flight")
            .unwrap();
    }
    changed_axes(root, &path);
    let mut s = AppState::default();
    super::recognize(&mut s, path.clone());
    assert!(s.units.prompt.is_some());
    crate::jobs::start(&mut s, Operation::Export, |_| {});
    apply(&mut s, false, None, "ns");
    assert!(s.units.prompt.is_some() && s.units.answers[0].is_none());
    crate::jobs::wait(&mut s);
    apply(&mut s, false, None, "ns");
    crate::jobs::wait(&mut s);
    assert_eq!(s.axis.values, [1., 2., 3.]);
    assert_eq!(s.units.answer(&path, false, true), None);
    let cache = crate::state::SessionCache::from_state(&s).unwrap();
    let mut resumed = crate::state::resume_session(&cache);
    super::recognize(&mut resumed, path.clone());
    assert_eq!(resumed.axis.values, [1., 2., 3.]);
    resumed.units.reload = true;
    apply(&mut resumed, false, None, "µs");
    crate::jobs::wait(&mut resumed);
    assert_eq!(resumed.axis.values, [1000., 2000., 3000.]);
    let mut pair = AppState::default();
    super::recognize(&mut pair, path.clone());
    apply(&mut pair, false, None, "ms");
    crate::jobs::wait(&mut pair);
    super::on_hdf5_ob_picked(&mut pair, path.clone(), None);
    apply(&mut pair, true, None, "ms");
    crate::jobs::wait(&mut pair);
    let saved = root.join("linked.nrd.h5");
    let snap = crate::project::snapshot_from_state(&pair);
    nereids_io::project::save_project(&saved, &snap).unwrap();
    let mut reopened = AppState::default();
    crate::project::load_project_from_path(&mut reopened, &saved);
    crate::jobs::wait(&mut reopened);
    super::tiff::reload(&mut reopened);
    for s in [&mut pair, &mut reopened] {
        assert_eq!(s.units.answer(&path, true, false), Some("ms"));
        assert!(s.open_beam_data.is_some(), "{}", s.notices.latest.detail);
        s.units.reload = true;
        apply(s, false, None, "µs");
        crate::jobs::wait(s);
        assert_eq!(s.units.answer(&path, false, false), Some("ms"));
        let detail = s.notices.latest.detail.clone();
        super::clear_beam(s);
        assert_eq!(s.units.answer(&path, true, false), None);
        assert!(detail.contains("Clear open beam"), "{detail}");
        s.units.reload = true;
        apply(s, false, None, "µs");
        crate::jobs::wait(s);
        super::on_hdf5_ob_picked(s, path.clone(), None);
        assert!(s.units.prompt.is_some());
        apply(s, true, None, "µs");
        crate::jobs::wait(s);
        assert_eq!(s.axis.values, [1000., 2000., 3000.]);
        assert!(s.open_beam_data.is_some());
    }
    let labelled = root.join("labelled-beam.h5");
    std::fs::copy(&path, &labelled).unwrap();
    hdf5::File::open_rw(&labelled)
        .unwrap()
        .dataset("entry/histogram/time_of_flight")
        .unwrap()
        .new_attr::<hdf5::types::VarLenUnicode>()
        .create("units")
        .unwrap()
        .write_scalar(&"ns".parse::<hdf5::types::VarLenUnicode>().unwrap())
        .unwrap();
    let mut mixed = crate::jobs::snapshot(&pair)();
    mixed.hdf5_ob_path = Some(labelled);
    super::tiff::reload(&mut mixed);
    assert!(
        !mixed.notices.latest.detail.contains("Clear open beam"),
        "{}",
        mixed.notices.latest.detail
    );
    let cache = crate::state::SessionCache::from_state(&pair).unwrap();
    hdf5::File::open_rw(&path)
        .unwrap()
        .dataset("entry/histogram/counts")
        .unwrap()
        .write_raw(&[3., 4.])
        .unwrap();
    let mut replacement = crate::state::resume_session(&cache);
    super::recognize(&mut replacement, path.clone());
    assert!(replacement.units.prompt.is_some() && replacement.sample_data.is_none());
    assert_eq!(replacement.units.answer(&path, false, false), Some("µs"));
    super::on_hdf5_ob_picked(&mut replacement, path.clone(), None);
    assert!(
        matches!(replacement.units.prompt, Some((true, None)))
            && replacement.open_beam_data.is_none()
    );
    let stale = crate::state::SessionCache::from_state(&pair).unwrap();
    let ds = hdf5::File::open_rw(&path)
        .unwrap()
        .dataset("entry/histogram/time_of_flight")
        .unwrap();
    ds.new_attr::<hdf5::types::VarLenUnicode>()
        .create("units")
        .unwrap()
        .write_scalar(&"ns".parse::<hdf5::types::VarLenUnicode>().unwrap())
        .unwrap();
    drop(ds);
    let mut corrected = crate::state::resume_session(&stale);
    for answer in corrected.units.answers.iter_mut().flatten() {
        answer.sha256 = nereids_io::project::SuppliedUnit::fingerprint(&answer.path);
    }
    super::recognize(&mut corrected, path.clone());
    assert_eq!(corrected.axis.values, [1., 2., 3.]);
    super::on_hdf5_ob_picked(&mut corrected, path.clone(), None);
    assert!(
        corrected.open_beam_data.is_some() && corrected.units.answers.iter().all(Option::is_none)
    );
    assert!(
        nereids_io::nexus::load_histogram_with_unit(&path, corrected.angles.sample, Some("ms"))
            .is_err()
    );
}

impl Choices {
    pub(crate) fn clear_loaded(&mut self) {
        self.loaded = Default::default();
    }
    pub(super) fn clear_beam(&mut self) {
        self.answers[1] = None;
        self.reset_prompt();
        self.loaded[1] = None;
    }

    pub(in crate::guided) fn describe(
        &mut self,
        beam: bool,
        data: &nereids_io::nexus::NexusHistogramData,
    ) -> String {
        let arm = if beam { "Open beam" } else { "Sample" };
        let mut message = format!("{arm} time unit: {}", data.time_unit);
        if let Some(stats) = &data.event_stats {
            message.push_str(&format!(", {}/{} events kept", stats.kept, stats.total));
        }
        self.loaded[beam as usize] = Some((data.time_unit, message.clone()));
        message
    }
    fn summary(&self, s: &AppState) -> String {
        let events = s.input_mode == InputMode::Hdf5Event;
        let mut parts = Vec::new();
        let mut units = [None; 2];
        for (beam, arm, present) in [
            (false, "Sample", s.sample_data.is_some()),
            (true, "Open beam", s.open_beam_data.is_some()),
        ] {
            let i = beam as usize;
            if let Some((unit, line)) = &self.loaded[i] {
                units[i] = Some(*unit);
                parts.push(line.clone());
            } else if present {
                if let Some(unit) = input(s, beam).and_then(|p| self.answer(p, beam, events)) {
                    units[i] = Some(unit);
                    parts.push(format!("{arm} time unit: {unit} (entered)"));
                }
                if events {
                    parts.push(format!("{arm} events kept: not recorded"));
                }
            }
        }
        if let [Some(a), Some(b)] = units
            && a != b
        {
            parts.push("The sample and beam use different time units. Check both units.".into());
        }
        parts.join(". ")
    }
}

pub(super) fn invalidate_beam(s: &mut AppState) {
    s.beam_dead_pixels = None;
    s.dead_pixels = s.file_dead_pixels.clone();
    s.detected_dead_pixels = None;
    s.detected_total = None;
    s.preview_spectrum = None;
    s.invalidate_fit_results();
    s.clear_analyze_downstream();
}

pub(super) fn accept(s: &mut AppState, data: &nereids_io::nexus::NexusHistogramData) -> bool {
    if data.event_stats.is_none() && !data.counts.iter().any(|v| *v > 0.) {
        s.load_error = true;
        s.notices.error(
            Operation::Beam,
            "The open beam contains no counts.".into(),
            "Check the file and detector selection.".into(),
            None,
        );
        return false;
    }
    let message = s.units.describe(true, data);
    s.log_provenance(ProvenanceEventKind::DataLoaded, message);
    if data
        .event_stats
        .as_ref()
        .is_some_and(|stats| stats.kept == 0)
    {
        s.open_beam_data = None;
        s.open_beam_tof_axis = None;
        s.load_error = true;
        let summary = "No open-beam events in the window. Check the units, time range and detector size before normalization.";
        s.notices
            .error(Operation::Beam, summary.into(), s.units.summary(s), None);
        return false;
    }
    true
}

#[cfg(test)]
pub(super) fn replacement(root: &std::path::Path) {
    let path = root.join("replacement.h5");
    {
        let group = hdf5::File::create(&path)
            .unwrap()
            .create_group("entry/histogram")
            .unwrap();
        group
            .new_dataset::<f64>()
            .shape([1, 1, 1, 2])
            .create("counts")
            .unwrap()
            .write_raw(&[1., 2.])
            .unwrap();
        group
            .new_dataset_builder()
            .with_data(&[1000., 2000., 3000.])
            .create("time_of_flight")
            .unwrap();
    }
    let mut s = AppState {
        input_mode: InputMode::Hdf5Histogram,
        ..Default::default()
    };
    s.pixel_fit_result = Some(Default::default());
    s.spatial_result = Some(Default::default());
    let chosen = path.clone();
    s.file_dead_pixels = Some(ndarray::arr2(&[[false]]));
    s.set_detected_dead_pixels(Some(ndarray::arr2(&[[true]])))
        .unwrap();
    crate::jobs::start(&mut s, Operation::Beam, move |w| {
        super::on_hdf5_ob_picked(w, chosen, None)
    });
    crate::jobs::wait(&mut s);
    assert!(s.units.prompt.is_some() && s.has_results());
    assert_eq!(s.detected_total, Some(1));
    apply(&mut s, true, None, "ns");
    crate::jobs::wait(&mut s);
    assert_eq!(s.open_beam_data.as_ref().unwrap().sum(), 3.);
    assert!(s.detected_total.is_none());
    assert_eq!(s.dead_pixels, s.file_dead_pixels);
    assert!(!s.has_results());
    let saved = crate::project::snapshot_from_state(&s);
    assert!(saved.reports.fit.is_none() && saved.reports.map.is_none());
    s.pixel_fit_result = Some(Default::default());
    s.spatial_result = Some(Default::default());
    crate::jobs::start(&mut s, Operation::Nexus, move |w| super::recognize(w, path));
    crate::jobs::wait(&mut s);
    assert!(s.units.prompt.is_some() && s.has_results());
    apply(&mut s, false, None, "ns");
    crate::jobs::wait(&mut s);
    assert_eq!(s.sample_data.as_ref().unwrap().sum(), 3.);
    assert!(!s.has_results());
    let mut data = nereids_io::nexus::load_histogram_with_unit(
        s.hdf5_path.as_ref().unwrap(),
        s.angles.sample,
        Some("ns"),
    )
    .unwrap();
    data.counts.fill(0.);
    assert!(!accept(&mut s, &data));
    assert!(s.notices.latest.summary.contains("no counts"));
}

pub(super) fn mismatch(s: &mut AppState, error: nereids_io::error::IoError) {
    if matches!(error, nereids_io::error::IoError::EdgeMismatch { .. }) {
        let mut detail = format!("{error}. {}", s.units.summary(s));
        if s.input_mode == InputMode::Hdf5Histogram && s.units.answers.iter().all(Option::is_some) {
            detail.push_str(" To correct both units, select Clear open beam, change the sample unit, then choose the open beam and enter its unit.");
        }
        s.notices.error(
            Operation::Beam,
            error
                .summary_for(nereids_io::error::DataSource::OpenBeam)
                .into(),
            detail,
            Operation::Beam.file_action(),
        );
    } else {
        s.notices.io(Operation::Beam, error);
    }
    s.units.clear_beam();
}

#[cfg(test)]
fn changed_axes(root: &std::path::Path, template: &std::path::Path) {
    let sample = root.join("sample-unit.h5");
    let beam = root.join("beam-unit.h5");
    let write = |scale: f64| {
        for path in [&sample, &beam] {
            std::fs::copy(template, path).unwrap();
            hdf5::File::open_rw(path)
                .unwrap()
                .dataset("entry/histogram/time_of_flight")
                .unwrap()
                .write_raw(&[10.25 * scale, 11.25 * scale, 12.25 * scale])
                .unwrap();
        }
    };
    write(1000.);
    let mut s = AppState::default();
    super::recognize(&mut s, sample.clone());
    apply(&mut s, false, None, "ns");
    crate::jobs::wait(&mut s);
    super::on_hdf5_ob_picked(&mut s, beam.clone(), None);
    apply(&mut s, true, None, "ns");
    crate::jobs::wait(&mut s);
    let session = crate::state::SessionCache::from_state(&s).unwrap();
    write(1.);
    let mut next = crate::state::resume_session(&session);
    super::recognize(&mut next, sample);
    assert!(matches!(next.units.prompt, Some((false, None))));
    apply(&mut next, false, None, "µs");
    crate::jobs::wait(&mut next);
    super::on_hdf5_ob_picked(&mut next, beam, None);
    assert!(matches!(next.units.prompt, Some((true, None))));
    apply(&mut next, true, None, "µs");
    crate::jobs::wait(&mut next);
    assert_eq!(next.axis.values, [10.25, 11.25, 12.25]);
    assert!(next.open_beam_data.is_some());
}

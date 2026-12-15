use super::*;
use crate::notice::Operation;
use nereids_io::nexus::EventBinningParams;

#[derive(Clone, Default)]
pub(crate) struct Choices {
    loaded: [Option<(&'static str, String)>; 2],
    pub(crate) answers: [Option<nereids_io::project::SuppliedUnit>; 2],
    prompt: Option<(bool, Option<EventBinningParams>)>,
    pub(crate) pending_beam: Option<PathBuf>,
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
        .or_else(|| input(state, beam))
        .and_then(|p| state.units.answer(p, beam, params.is_some()))
    {
        ui.label(format!("Entered unit: {current}"));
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
            let changing = state.units.pending_beam.is_some()
                || input(state, beam)
                    .is_some_and(|p| state.units.answer(p, beam, params.is_some()).is_some());
            state.units.reset_prompt();
            if changing {
                return;
            }
            state.load_error = true;
            if beam {
                state.hdf5_ob_path = None;
            }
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

    pub(crate) fn linked(state: &AppState) -> [Option<nereids_io::project::SuppliedUnit>; 2] {
        [false, true].map(|beam| {
            let path = input(state, beam)?;
            let events = state.input_mode == InputMode::Hdf5Event;
            state.units.answer(path, beam, events)?;
            state.units.answers[beam as usize].clone()
        })
    }

    pub(crate) fn reset_prompt(&mut self) {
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
    let summary = s.units.summary();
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

fn apply(state: &mut AppState, beam: bool, params: Option<EventBinningParams>, unit: &'static str) {
    let Some(path) = state
        .units
        .pending_beam
        .clone()
        .or_else(|| input(state, beam).map(std::path::Path::to_owned))
    else {
        return;
    };
    let events = params.is_some();
    let change = state.units.answer(&path, beam, events).is_some();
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
    crate::jobs::start(state, op, move |s| {
        s.units.reset_prompt();
        let slot = beam as usize;
        s.units.answers[slot] = Some(nereids_io::project::SuppliedUnit {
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
            Operation::Tiff => super::tiff::reload(s),
            Operation::Beam => super::on_hdf5_ob_picked(s, path, params.as_ref()),
            Operation::Events => crate::guided::bin::histogram_events(s),
            _ => super::load_hdf5_histogram(s),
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
}

impl Choices {
    pub(crate) fn clear_loaded(&mut self) {
        self.loaded = Default::default();
    }
    pub(super) fn clear_beam(&mut self) {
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
    fn summary(&self) -> String {
        let mut parts: Vec<_> = self
            .loaded
            .iter()
            .flatten()
            .map(|(_, line)| line.as_str())
            .collect();
        if let [Some((a, _)), Some((b, _))] = &self.loaded
            && a != b
        {
            parts.push("The sample and beam use different time units. Check both units.");
        }
        parts.join(". ")
    }
}

pub(super) fn accept(s: &mut AppState, data: &nereids_io::nexus::NexusHistogramData) -> bool {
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
            .error(Operation::Beam, summary.into(), s.units.summary(), None);
        return false;
    }
    true
}

pub(super) fn mismatch(s: &mut AppState, error: nereids_io::error::IoError) {
    if matches!(error, nereids_io::error::IoError::EdgeMismatch { .. }) {
        s.notices.error(
            Operation::Beam,
            error
                .summary_for(nereids_io::error::DataSource::OpenBeam)
                .into(),
            format!("{error}. {}", s.units.summary()),
            None,
        );
    } else {
        s.notices.io(Operation::Beam, error);
    }
    s.units.clear_beam();
}

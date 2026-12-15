use super::*;
use crate::notice::Operation;
use nereids_io::nexus::EventBinningParams;

#[derive(Clone, Default)]
pub(crate) struct Choices {
    pub(crate) sample: Option<&'static str>,
    pub(crate) beam: Option<&'static str>,
    prompt: Option<(bool, Option<EventBinningParams>)>,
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
    ui.label(format!(
        "{arm} time units are missing. Choose the unit recorded by the detector."
    ));
    ui.horizontal_wrapped(|ui| {
        for unit in ["ns", "µs", "ms", "s"] {
            if ui.button(unit).clicked() {
                state.units.prompt = None;
                if beam {
                    state.units.beam = Some(unit)
                } else {
                    state.units.sample = Some(unit)
                }
                let op = if std::mem::take(&mut state.units.reload) {
                    Operation::Tiff
                } else if beam {
                    Operation::Beam
                } else if params.is_some() {
                    Operation::Events
                } else {
                    Operation::Nexus
                };
                crate::jobs::start(state, op, move |s| match op {
                    Operation::Tiff => super::tiff::reload(s),
                    Operation::Beam => super::pair_open_beam(s, params.as_ref()),
                    Operation::Events => crate::guided::bin::histogram_events(s),
                    _ => super::load_hdf5_histogram(s),
                });
                return;
            }
        }
        if ui.button("Cancel").clicked() {
            state.units.prompt = None;
            state.units.reload = false;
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

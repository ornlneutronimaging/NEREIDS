use super::AppState;
use crate::notice::Operation;
use nereids_io::nexus::{MultiAngleMode, probe_nexus};
use std::path::Path;

#[derive(Clone, Default)]
pub(crate) struct Choices {
    pub(crate) sample: MultiAngleMode,
    pub(crate) beam: MultiAngleMode,
    pub(crate) prompt: Option<Prompt>,
}

#[derive(Clone)]
pub(crate) struct Prompt {
    path: std::path::PathBuf,
    sample: MultiAngleMode,
    beam: bool,
    count: usize,
    index: usize,
    pub(super) reload: bool,
}

pub(super) fn needs_choice(s: &mut AppState, path: &Path, beam: bool) -> bool {
    let mode = if beam { s.angles.beam } else { s.angles.sample };
    if mode == MultiAngleMode::Error
        && let Some([count, ..]) = probe_nexus(path).ok().and_then(|m| m.histogram_shape)
        && count > 1
    {
        s.angles.prompt = Some(Prompt {
            path: path.into(),
            sample: s.angles.sample,
            beam,
            count,
            index: 0,
            reload: false,
        });
        s.notices
            .info("Choose a rotation angle or sum all angles.".into());
        return true;
    }
    false
}

pub(super) fn ask(ui: &mut egui::Ui, s: &mut AppState) -> bool {
    let Some(p) = s.angles.prompt.as_mut() else {
        return false;
    };
    let arm = if p.beam { "Open beam" } else { "Sample" };
    ui.label(format!(
        "{arm} has {} rotation angles. Indices start at 0.",
        p.count
    ));
    let mut choice = None;
    ui.horizontal_wrapped(|ui| {
        crate::widgets::design::field(ui, "Angle index", "", "", |ui| {
            ui.add(
                crate::quantity::NUMBER
                    .input(&mut p.index)
                    .range(0..=p.count - 1),
            )
        });
        if ui.button("Use this angle").clicked() {
            choice = Some(MultiAngleMode::SelectAngle(p.index));
        }
        if ui.button("Sum all angles").clicked() {
            choice = Some(MultiAngleMode::Sum);
        }
    });
    if ui.button("Cancel").clicked() {
        let beam = p.beam;
        if !p.reload && !p.beam && !s.has_results() && s.sample_data.is_none() {
            s.paused = Some(Operation::Nexus);
        }
        if beam && s.open_beam_data.is_none() {
            s.hdf5_ob_path = None;
            s.sources.beam = None;
            s.angles.beam = Default::default();
            s.units.clear_beam();
        }
        s.angles.prompt = None;
        s.notices.info("Angle selection cancelled.".into());
        return true;
    }
    if let Some(mode) = choice {
        let op = if p.reload {
            Operation::Tiff
        } else if p.beam {
            Operation::Beam
        } else {
            Operation::Nexus
        };
        crate::jobs::start(s, op, move |state| {
            let Some(prompt) = state.angles.prompt.take() else {
                return;
            };
            if prompt.beam {
                state.angles.sample = prompt.sample;
                state.angles.beam = mode;
            } else {
                state.angles.sample = mode;
            }
            match op {
                Operation::Tiff => super::tiff::reload(state),
                Operation::Beam => {
                    super::on_hdf5_ob_picked(state, prompt.path, None);
                }
                _ => load_sample(state, prompt.path, mode),
            }
        });
    }
    true
}

pub(super) fn load_sample(s: &mut AppState, path: std::path::PathBuf, mode: MultiAngleMode) {
    super::on_hdf5_sample_picked(s, path);
    super::select_kind(s, crate::state::InputMode::Hdf5Histogram);
    s.angles.sample = mode;
    super::load_hdf5_histogram(s);
}

pub(super) fn description(mode: MultiAngleMode, n: usize) -> String {
    match mode {
        MultiAngleMode::Sum if n > 1 => format!(" ({n} rotation angles summed)"),
        MultiAngleMode::SelectAngle(i) => {
            format!(" (rotation angle index {i}, zero-based, {n} angles)")
        }
        _ => String::new(),
    }
}

use super::AppState;
use crate::notice::Operation;
use nereids_io::nexus::{MultiAngleMode, probe_nexus};
use std::path::Path;

#[derive(Clone, Default)]
pub(crate) struct Choices {
    pub(crate) sample: MultiAngleMode,
    pub(crate) beam: MultiAngleMode,
    pub(super) prompt: Option<Prompt>,
}

#[derive(Clone)]
pub(super) struct Prompt {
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
    if let Some(mode) = choice {
        if p.beam {
            s.angles.beam = mode;
        } else {
            s.angles.sample = mode;
        }
        let op = if p.reload {
            Operation::Tiff
        } else if p.beam {
            Operation::Beam
        } else {
            Operation::Nexus
        };
        s.angles.prompt = None;
        crate::jobs::start(s, op, move |state| match op {
            Operation::Tiff => super::tiff::reload(state),
            Operation::Beam => super::pair_open_beam(state, None),
            _ => super::load_hdf5_histogram(state),
        });
    }
    true
}

pub(super) fn description(mode: MultiAngleMode, n: usize) -> String {
    match mode {
        MultiAngleMode::Sum if n > 1 => format!(" ({n} rotation angles summed)"),
        MultiAngleMode::SelectAngle(i) => format!(" (rotation angle index {i} of {n})"),
        _ => String::new(),
    }
}

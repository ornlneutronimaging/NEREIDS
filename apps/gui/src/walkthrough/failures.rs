use super::*;
use crate::guided::analyze::Selection;
use std::path::Path;
pub(super) fn exercise(gui: &mut Gui, root: &Path, mut visit: impl FnMut(&mut Gui, &str)) {
    let s = &mut gui.state_mut().state;
    s.notices = Default::default();
    s.target = Selection::Pixel;
    s.map_cursor = None;
    s.results_tab = 0;
    s.expert = false;
    s.rois.clear();
    step(gui, GuidedStep::Configure);
    let flight = gui.state().state.geometry.flight_path_m.unwrap();
    number(gui, "Flight path", flight + 1.);
    step(gui, GuidedStep::Results);
    gui.get_by_label("Flight path changed since this fit.");
    gui.get_by_label("Refit pixel");
    visit(gui, "stale-fit");
    shortcut(gui, egui::Modifiers::COMMAND, egui::Key::Z);
    assert_eq!(gui.state().state.geometry.flight_path_m, Some(flight));
    assert_eq!(crate::edits::stale(&gui.state().state), None);
    access::opener(gui, "✓ Ready");
    gui.get_by_label("✓ Ready").click_accesskit();
    gui.run_steps(3);
    assert!(gui.state().state.notices.details.is_some());
    access::dialog(gui);
    access::dismiss(gui, "Close", "✓ Ready");
    access::opener(gui, "Home");
    let path = copy_fixture(root, "single-pixel.h5");
    crate::project::load_project_from_path(&mut gui.state_mut().state, &path);
    gui.run_steps(3);
    gui.get_by_label("Open single-pixel.h5 and discard the unsaved project and results?");
    assert!(gui.get_by_label("Cancel").is_focused());
    access::dialog(gui);
    access::dismiss(gui, "Cancel", "Home");
    access::opener(gui, "Expert");
    gui.input_mut()
        .viewports
        .get_mut(&egui::ViewportId::ROOT)
        .unwrap()
        .events
        .push(egui::ViewportEvent::Close);
    gui.run_steps(3);
    gui.get_by_label("Discard");
    access::dialog(gui);
    access::dismiss(gui, "Cancel", "Expert");
    let s = &mut gui.state_mut().state;
    *s = Default::default();
    s.file_dialogs.test_picks = Some(Default::default());
    s.guided_step = GuidedStep::Load;
    gui.run_steps(3);
    pick_path(gui, "Choose sample", &root.join("missing.tif"));
    gui.run_steps(2);
    assert!(gui.state().state.load_error);
    visit(gui, "failure-missing-tiff");
}
pub(super) fn missing_flight_path(gui: &mut Gui) {
    use crate::guided::analyze::{Selection, run};
    use crate::state::{FitInput, InputMode};
    let dir = tempfile::tempdir().unwrap();
    let file = copy_fixture(dir.path(), "missing-flight-path.h5");
    pick(
        gui,
        "Open project",
        &copy_fixture(dir.path(), "single-pixel.h5"),
    );
    press(gui, "Replace");
    for mode in [InputMode::Hdf5Histogram, InputMode::Hdf5Event] {
        let s = &mut gui.state_mut().state;
        s.event_tof_min_us = 400.;
        s.event_tof_max_us = 560.;
        s.event_n_bins = 16;
        s.event_height = 1;
        s.event_width = 1;
        step(gui, GuidedStep::Load);
        pick(gui, "Choose sample", &file);
        press(gui, "Replace");
        if mode == InputMode::Hdf5Event {
            use crate::notice::{Operation, operation::FileError};
            gui.state_mut().state.notices.io(
                Operation::Save,
                FileError::Destination(std::io::ErrorKind::PermissionDenied.into()),
            );
            replace_kind(gui, "Event file");
            gui.get_by_label_contains("Choose a writable folder.");
            assert!(gui.query_by_label("Save as").is_none());
        }
        pick(gui, "Choose open beam", &file);
        if mode == InputMode::Hdf5Event {
            press(gui, "Bin events");
        }
        press(gui, "Continue to Set up");
        shortcut(gui, egui::Modifiers::ALT, egui::Key::ArrowRight);
        let s = &gui.state().state;
        assert!(s.sample_data.is_some() && s.open_beam_data.is_some());
        assert!(s.energies.is_none() && s.normalized.is_none());
        assert!(s.notices.latest.detail.contains("flight path is required"));
        let s = &mut gui.state_mut().state;
        for input in [FitInput::NormalizedTransmission, FitInput::RawCounts] {
            s.set_fit_input(input);
            for selection in [Selection::Pixel, Selection::Region, Selection::Map] {
                run(s, selection);
                crate::jobs::wait(s);
                assert!(
                    s.notices.latest.detail.contains("flight path is required"),
                    "{}",
                    s.notices.latest.detail
                );
                assert!(
                    !s.is_fitting && s.pixel_fit_result.is_none() && s.spatial_result.is_none()
                );
            }
        }
        s.clear_analyze_downstream();
        gui.run_steps(2);
        step(gui, GuidedStep::Configure);
        empty_number(gui, "Flight path");
        number(gui, "Flight path", 12.5);
        assert!(gui.state().state.geometry.time_zero_us.is_none());
        number(gui, "Time origin", 0.);
        combo(gui, "Family", "None");
        press(gui, "Continue to Normalize");
        number(gui, "Exposure ratio", 1.);
        press(gui, "Normalize");
        let s = &gui.state().state;
        assert!(s.normalized.is_some());
        let energies = s.energies.as_ref().unwrap();
        assert_eq!(energies.len(), 16);
        let e = |t: f64| super::fixture::reference_energy(12.5, t);
        assert!((energies[0] / e(405.) - 1.).abs() < 1e-8);
        step(gui, GuidedStep::Analyze);
        let mut transmission = open_transmission(gui);
        press(&mut transmission, "Fit pixel");
        assert!(pixel_fit(&transmission).converged);
        press(gui, "Fit pixel");
        assert!(pixel_fit(gui).converged);
    }
}

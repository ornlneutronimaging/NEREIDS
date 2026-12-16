use super::*;
use crate::guided::{self, analyze::Selection};
use crate::notice::Operation::{self, *};
use crate::notice::Severity;
use crate::state::{AppState, EndfStatus, RoiSelection};
use feedback::{pick_path, settle};
use std::path::Path;
use std::sync::Arc;

type Visit<'a> = dyn FnMut(&mut Gui, &str) + 'a;

fn capture_log() {
    // Parallel tests can register a shared notice callsite before the reporting thread.
    static CAPTURE: std::sync::Once = std::sync::Once::new();
    CAPTURE.call_once(|| {
        let subscriber = tracing_subscriber::fmt()
            .with_writer(|| crate::logging::Recent)
            .with_ansi(false)
            .finish();
        tracing::subscriber::set_global_default(subscriber).unwrap();
    });
}

fn check(gui: &mut Gui, visit: &mut Visit<'_>, op: Operation, expected: &str) {
    gui.run_steps(2);
    let n = gui
        .state()
        .state
        .notices
        .active
        .iter()
        .rev()
        .find(|n| n.operation == Some(op))
        .unwrap_or_else(|| panic!("{op:?}: {}", gui.state().state.notices.latest.detail));
    assert_eq!(n.summary, expected, "{}", n.detail);
    assert!(n.severity == Severity::Error, "{op:?} {}", n.detail);
    assert_eq!(n.operation, Some(op));
    if op == Map {
        assert!(n.summary.contains("total 1,"), "{}", n.summary);
        assert_eq!(
            gui.state()
                .state
                .spatial_result
                .as_ref()
                .unwrap()
                .n_converged,
            1
        );
    }
    assert_eq!(n.step, gui.state().state.guided_step);
    eprintln!(
        "Report | {} | {}",
        crate::notice::operation_name(op),
        n.summary
    );
    gui.get_by_label(&n.summary);
    gui.get_by_label("Show log");
    gui.get_by_label("Copy report");
    assert!(n.summary.trim_end_matches('.').split(". ").count() <= 2);
    for bad in [
        "{",
        "}",
        "Some(",
        "Err(",
        "IoError",
        "AnalysisError",
        "MAT number",
        "Method 2",
    ] {
        assert!(!n.summary.contains(bad));
    }
    assert!(
        [
            "Check", "Choose", "Select", "Supply", "Adjust", "Retry", "Reopen", "Fix", "Refine",
            "Free ", "Increase", "Widen", "Enter", "Load "
        ]
        .iter()
        .any(|v| n.summary.contains(v)),
        "{}",
        n.summary
    );
    assert!(
        n.lines
            .lines()
            .any(|line| line.contains(crate::notice::operation_name(op)) && line.contains("ERROR")),
        "{}",
        n.lines
    );
    let mut report = n.clone();
    let user = std::env::var("USER").unwrap_or_else(|_| "testperson".into());
    report.detail.push_str(&format!(
        " {user} /private/example data/hidden/file.tif C:\\folder\\more\\beam.tif"
    ));
    assert_eq!(
        crate::notice::redact_user("A report and/or errors for Ed.", "Ed"),
        "A report and/or errors for [user]."
    );
    let copy = report.copy_report();
    for forbidden in ["/", "\\", &user, "hidden", "folder\\more"] {
        assert!(!copy.contains(forbidden), "{copy}");
    }
    assert!(copy.contains("file.tif") && copy.contains("beam.tif"));
    report.detail = "Read and/or write to /tmp/private/report.txt and retry.".into();
    assert!(
        report
            .copy_report()
            .contains("Read and/or write to report.txt and retry.")
    );

    if op == Tiff && expected.contains("not be found") {
        visit(gui, "failure-missing-tiff");
    } else {
        visit(
            gui,
            &format!("failure-{}", crate::notice::operation_name(op)),
        );
    }
}

pub(super) fn exercise(gui: &mut Gui, root: &Path, mut visit: impl FnMut(&mut Gui, &str)) {
    capture_log();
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
    gui.get_by_label("Fit again");
    visit(gui, "stale-fit");
    shortcut(gui, egui::Modifiers::COMMAND, egui::Key::Z);
    assert_eq!(gui.state().state.geometry.flight_path_m, Some(flight));
    assert_eq!(crate::edits::stale(&gui.state().state), None);
    visit(gui, "after-undo");
    access::opener(gui, "✓ Ready");
    gui.get_by_label("✓ Ready").click_accesskit();
    gui.run_steps(3);
    assert!(gui.state().state.notices.details.is_some());
    visit(gui, "status-detail");
    access::dialog(gui);
    access::dismiss(gui, "Close", "✓ Ready");
    access::opener(gui, "Home");
    let path = copy_fixture(root, "single-pixel.h5");
    crate::project::load_project_from_path(&mut gui.state_mut().state, &path);
    gui.run_steps(3);
    gui.get_by_label("Open single-pixel.h5 and discard the unsaved project and results?");
    assert!(gui.get_by_label("Cancel").is_focused());
    visit(gui, "replace-confirmation");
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
    visit(gui, "close-unsaved");
    access::dialog(gui);
    access::dismiss(gui, "Cancel", "Expert");
    output(gui, root, &mut visit);
    fits(gui, &mut visit);
}

pub(super) fn tool_failures(gui: &mut Gui, root: &Path, visit: &mut Visit<'_>) {
    capture_log();
    tools(gui, root, visit);
    normalization(gui, visit);
}

fn running(gui: &mut Gui, button: &str, visit: &mut Visit<'_>) {
    gui.state_mut().state.pause_publish = true;
    gui.get(By::new().role(Role::Button).label(button))
        .click_accesskit();
    gui.run_steps(3);
    feedback::held_frame(gui, None);
    gui.run_steps(2);
    if access::matrix() {
        access::running(gui);
    }
    let text = gui.state().state.job.as_ref().unwrap().text();
    let ctx = gui.state().state.egui_ctx.as_ref().unwrap();
    if ctx.content_rect().width() >= 1440. {
        for (i, step) in GuidedStep::STEPS.into_iter().enumerate().skip(1) {
            let name = format!("{i}  {}", step.label());
            assert!(
                gui.output().shapes.iter().any(
                    |s| matches!(&s.shape,egui::Shape::Text(t) if t.galley.text().contains(&name))
                ),
                "missing step {name}"
            );
        }
    }
    let map = button == "Fit map";
    assert_eq!(text.contains(" of "), map, "{text}");
    gui.get_by_label("Cancel");
    visit(
        gui,
        if map {
            "running-map"
        } else {
            "running-elapsed"
        },
    );
    dispatch(gui, Role::Button, "Cancel");
    gui.state_mut().state.pause_publish = false;
    if access::matrix() {
        access::idle(gui);
    }
}

fn fits(gui: &mut Gui, visit: &mut Visit<'_>) {
    step(gui, GuidedStep::Analyze);
    let s = &mut gui.state_mut().state;
    s.set_fit_input(crate::state::FitInput::RawCounts);
    s.selected_pixel = Some((0, 0));
    s.fit_energy_range = Some((100000., 200000.));
    gui.run_steps(3);
    dispatch(gui, Role::Button, "Fit pixel");
    check(
        gui,
        visit,
        Pixel,
        "The fit window contains no usable bins. Widen the fit window.",
    );
    access::opener(gui, "Show log");
    dispatch(gui, Role::Button, "Show log");
    assert!(gui.state().state.notices.log.is_some());
    visit(gui, "log");
    access::dialog(gui);
    access::dismiss(gui, "Close", "Show log");
    dispatch(gui, Role::Button, "Use full range");
    assert!(gui.state().state.fit_energy_range.is_none());
    dispatch(gui, Role::Button, "Dismiss");
    let s = &mut gui.state_mut().state;
    s.expert = true;
    s.target = Selection::Region;
    let limit = std::mem::replace(&mut s.counts_max_iterations, 1);
    s.rois = vec![RoiSelection {
        x_start: 0,
        x_end: 1,
        y_start: 0,
        y_end: 1,
    }];
    s.selected_roi = Some(0);
    gui.run_steps(3);
    dispatch(gui, Role::Button, "Fit region");
    check(
        gui,
        visit,
        Region,
        "The fit stopped after one iteration. Increase the iteration limit.",
    );
    gui.state_mut().state.expert = false;
    gui.run_steps(3);
    dispatch(gui, Role::Button, "Show fit settings");
    assert!(gui.state().state.expert);
    dispatch(gui, Role::Button, "Dismiss");
    let s = &mut gui.state_mut().state;
    s.counts_max_iterations = limit;
    s.expert = false;
    s.selected_roi = None;
    s.target = Selection::Map;
    s.rois[0].x_end = 2;
    let sample = s.sample_data.clone();
    let beam = s.open_beam_data.clone();
    let mask = s.dead_pixels.take();
    let (n, h, w) = sample.as_ref().unwrap().dim();
    if w == 1 {
        for stack in [&mut s.sample_data, &mut s.open_beam_data] {
            let cube = stack.as_ref().unwrap();
            *stack = Some(Arc::new(cube.broadcast((n, h, 2)).unwrap().to_owned()));
        }
    }
    gui.run_steps(3);
    running(gui, "Fit map", visit);
    Arc::make_mut(gui.state_mut().state.sample_data.as_mut().unwrap())[[0, 0, 1]] = -1.;
    dispatch(gui, Role::Button, "Fit map");
    settle(gui);
    check(
        gui,
        visit,
        Map,
        "Failed pixels total 1, most often due to unreadable data. Check the failed pixels and adjust the fit range.",
    );
    let s = &mut gui.state_mut().state;
    let mut report = s.spatial_result.as_ref().unwrap().report.clone().unwrap();
    Arc::make_mut(&mut report).termination[[0, 0]] = nereids_analysis::ROUNDOFF_CODE;
    s.spatial_result = None;
    crate::jobs::start(s, Map, move |worker| {
        let message = nereids_analysis::map_failure(&report).unwrap();
        worker.notices.error(Map, message, String::new(), None);
        let (view, counts) = crate::fit_display::MapDisplay::from_report(report);
        worker.spatial_result = Some(Arc::new(view));
        worker.counts_spatial = counts;
    });
    crate::jobs::wait(s);
    let map = s.spatial_result.as_ref().unwrap();
    assert!(map.has_fit((0, 0)));
    assert_eq!((map.n_converged, map.n_failed), (0, Some(1)));
    s.sample_data = sample;
    s.open_beam_data = beam;
    s.dead_pixels = mask;
    s.notices = Default::default();
    s.rois.clear();
}
fn tools(gui: &mut Gui, root: &Path, visit: &mut Visit<'_>) {
    let s = &mut gui.state_mut().state;
    s.guided_step = GuidedStep::Configure;
    s.expert = true;
    s.resolution_enabled = false;
    s.geometry.time_zero_us.get_or_insert(0.);
    for settings in [&mut s.counts_settings, &mut s.transmission_settings] {
        settings.instrument = Some(nereids_analysis::TransmissionInstrument::NoBroadening);
        settings.spectrum.calibrate_time_zero = false;
        settings.spectrum.calibrate_flight_path = false;
    }
    gui.run_steps(3);
    configuration::reference_for_failure(gui);
    dispatch(gui, Role::Button, "Calibrate reference pixel");
    check(
        gui,
        visit,
        Calibrate,
        "Free at least one geometry or pulse parameter for calibration.",
    );
    dispatch(gui, Role::Button, "Dismiss");
    let pulse = root.join("pulse.txt");
    std::fs::write(&pulse, "time,weight\n0,unavailable\n").unwrap();
    combo(gui, "Family", "From file");
    pick_path(gui, "Load resolution file…", &pulse);
    check(
        gui,
        visit,
        Pulse,
        "The pulse file has invalid data. Choose a valid tabulated pulse file.",
    );
    dispatch(gui, Role::Button, "Dismiss");
    let s = &mut gui.state_mut().state;
    s.resolution_enabled = false;
    s.transmission_settings.instrument =
        Some(nereids_analysis::TransmissionInstrument::NoBroadening);
    s.counts_settings.instrument = s.transmission_settings.instrument.clone();
    let iso = nereids_core::types::Isotope::new(26, 60).unwrap();
    assert!(nereids_io::endf::mat_number(&iso, s.endf_library).is_none());
    let entry = crate::state::IsotopeEntry {
        z: 26,
        a: 60,
        symbol: "Fe-60".into(),
        initial_density: 0.01,
        enabled: true,
        resonance_data: None,
        endf_status: EndfStatus::Pending,
    };
    let entries = s.isotope_entries.clone();
    let groups = s.isotope_groups.clone();
    s.isotope_entries.push(entry.clone());
    gui.run_steps(3);
    let unavailable = "Fe-60 is not available in ENDF/B-VIII.1. Choose a library that lists it (JEFF-3.3, JENDL-5, TENDL-2023).";
    gui.get_by_label(unavailable);
    gui.get_by_label("Load local data");
    assert!(gui.state().state.notices.latest.severity == Severity::Warning);
    visit(gui, "nuclear-warning");
    dispatch(gui, Role::Button, "Dismiss");
    let s = &mut gui.state_mut().state;
    s.isotope_entries = vec![entry];
    s.isotope_groups.clear();
    gui.run_steps(3);
    check(gui, visit, Fetch, unavailable);
    let s = &mut gui.state_mut().state;
    s.isotope_entries = entries;
    s.isotope_groups = groups;
    s.notices = Default::default();
    s.guided_step = GuidedStep::ForwardModel;
    guided::forward_model::copy_config_to_fm(s);
    s.fm_resolution_enabled = Some(true);
    s.fm_resolution_mode = Default::default();
    s.fm_stale = true;
    gui.run_steps(3);
    settle(gui);
    check(
        gui,
        visit,
        Forward,
        "Enter both timing and path widths (µs and m) in Set up. At least one must be positive.",
    );
    let s = &mut gui.state_mut().state;
    s.guided_step = GuidedStep::Detectability;
    guided::detectability::copy_config_to_detect_matrix(s);
    s.detect_trace_entries = vec![crate::state::DetectTraceEntry {
        z: 9,
        a: 19,
        symbol: "F-19".into(),
        concentration_ppm: 1000.,
        resonance_data: Some((fixture::material(9, 19)).into()),
        endf_status: EndfStatus::Loaded,
    }];
    s.detect_stale = true;
    s.detect_matrix_entries[0].endf_status = EndfStatus::Failed;
    crate::edits::refit(s);
    assert!(s.job.is_none() && s.detect_stale);
    assert!(s.notices.latest.action == Some(crate::notice::Action::Repeat));
    s.detect_matrix_entries[0].endf_status = EndfStatus::Loaded;
    s.detect_resolution_enabled = Some(false);
    s.detect_energy_min = 20.;
    s.detect_energy_max = 10.;
    gui.run_steps(3);
    if gui.query_by_label("Minimum energy").is_none() {
        gui.get_by_label("Advanced").click_accesskit();
        gui.run_steps(14);
    }
    dispatch(gui, Role::Button, "Run Analysis");
    check(
        gui,
        visit,
        Detect,
        "Enter finite, positive energy limits in increasing order.",
    );
}

fn output(gui: &mut Gui, root: &Path, visit: &mut Visit<'_>) {
    let blocked = root.join("not-a-folder");
    std::fs::write(&blocked, b"keep").unwrap();
    press(gui, "Export");
    pick_path(gui, "Choose export folder", &blocked);
    dispatch(gui, Role::Button, "Export results");
    assert_eq!(std::fs::read(&blocked).unwrap(), b"keep");
    check(
        gui,
        visit,
        Export,
        "The selected path is a file. Choose a folder.",
    );
    let out = root.join("reports");
    std::fs::create_dir(&out).unwrap();
    std::fs::write(out.join("fit.json"), "original").unwrap();
    pick_path(gui, "Choose another folder", &out);
    dispatch(gui, Role::Button, "Export results");
    gui.get_by_label("Nothing was exported because fit.json already exists.");
    gui.get_by_label("Export as fit-2.json");
    assert!(gui.state().state.notices.latest.severity == Severity::Warning);
    visit(gui, "export-conflict");
    dispatch(gui, Role::Button, "Export as fit-2.json");
    assert_eq!(std::fs::read(out.join("fit.json")).unwrap(), b"original");
    assert!(out.join("fit-2.json").is_file());
    press(gui, "Fit");
    press(gui, "Save");
    activate(gui, Role::RadioButton, "Embed all data (for sharing)");
    let label = gui
        .get(By::new().role(Role::Button).label("Save project"))
        .accesskit_node()
        .label()
        .unwrap();
    pick_path(gui, &label, &root.join("removed/project.nrd.h5"));
    check(
        gui,
        visit,
        Save,
        "The destination folder is missing. Choose an existing folder.",
    );
    dispatch(gui, Role::Button, "Dismiss");
}

fn normalization(gui: &mut Gui, visit: &mut Visit<'_>) {
    let s = &mut gui.state_mut().state;
    s.notices = Default::default();
    s.guided_step = GuidedStep::Normalize;
    s.expert = false;
    s.normalized = None;
    s.counts_charge_ratio_override = None;
    (s.proton_charge_sample, s.proton_charge_ob) = (Some(2.), Some(2.));
    gui.run_steps(3);
    running(gui, "Normalize", visit);
    gui.state_mut().state.proton_charge_sample = Some(0.);
    dispatch(gui, Role::Button, "Normalize");
    check(
        gui,
        visit,
        Normalize,
        "Supply a positive finite sample proton charge, got 0.",
    );
}

pub(super) fn inputs(gui: &mut Gui, root: &Path, visit: &mut Visit<'_>) {
    capture_log();
    let fresh = |gui: &mut Gui, step| {
        let s = &mut gui.state_mut().state;
        *s = AppState::default();
        s.file_dialogs.test_picks = Some(Default::default());
        s.guided_step = step;
        gui.run_steps(3);
    };
    fresh(gui, GuidedStep::Landing);
    std::fs::write(root.join("interrupted.log"), "Unexpected shutdown").unwrap();
    gui.state_mut().state.notices.previous_crash(root);
    assert!(crate::logging::take_crash(root).is_none());
    check(
        gui,
        visit,
        Crash,
        "The application stopped unexpectedly. Reopen your last saved project.",
    );
    dispatch(gui, Role::Button, "Dismiss");
    pick_path(gui, "Open project", &root.join("missing.nrd.h5"));
    assert_eq!(
        gui.state().state.notices.latest.summary,
        "The file could not be found. Check the location or choose another file."
    );
    dispatch(gui, Role::Button, "Dismiss");
    let archive = root.join("truncated.nrd.h5");
    let bytes = std::fs::read(copy_fixture(root, "single-pixel.h5")).unwrap();
    std::fs::write(&archive, &bytes[..64]).unwrap();
    pick_path(gui, "Open project", &archive);
    check(
        gui,
        visit,
        Open,
        "The project archive could not be read. Choose an intact project file.",
    );
    fresh(gui, GuidedStep::Load);
    configuration::counts(gui, "Choose sample", &root.join("missing.tif"));
    check(
        gui,
        visit,
        Tiff,
        "The file could not be found. Check the location or choose another file.",
    );
    let folder = root.join("frames");
    std::fs::create_dir(&folder).unwrap();
    let wrong = folder.join("frame_0002.tif");
    for (file, side) in [(folder.join("frame_0001.tif"), 1), (wrong.clone(), 2)] {
        let mut writer =
            tiff::encoder::TiffEncoder::new(std::fs::File::create(file).unwrap()).unwrap();
        writer
            .write_image::<tiff::encoder::colortype::Gray32>(
                side,
                side,
                &vec![100; (side * side) as usize],
            )
            .unwrap();
    }
    configuration::counts(gui, "Sample folder", &folder);
    check(
        gui,
        visit,
        Tiff,
        "The TIFF frames have different sizes. Choose frames with matching dimensions.",
    );
    fresh(gui, GuidedStep::Load);
    combo(gui, "Input kind", "Histogram file");
    pick_path(gui, "Choose sample", &archive);
    check(
        gui,
        visit,
        Nexus,
        "The NeXus archive could not be read. Choose an intact NeXus file.",
    );
    fresh(gui, GuidedStep::Load);
    let events = copy_fixture(root, "missing-flight-path.h5");
    pick_path(gui, "Choose sample", &events);
    if gui.state().state.input_mode != crate::state::InputMode::Hdf5Event {
        replace_kind(gui, "Event file");
    }
    configuration::bin_window(gui);
    std::fs::rename(&events, root.join("moved.h5")).unwrap();
    dispatch(gui, Role::Button, "Bin events");
    check(
        gui,
        visit,
        Events,
        "The event file is missing. Choose the event file again before binning.",
    );
    fresh(gui, GuidedStep::Load);
    configuration::counts(gui, "Choose sample", &root.join("sample.tif"));
    configuration::axis(gui, &root.join("edges.txt"));
    pick_path(gui, "Choose open beam", &wrong);
    check(
        gui,
        visit,
        Beam,
        "The open beam and sample have different dimensions. Choose an open beam with the same shape.",
    );
    pick_path(gui, "Choose another beam", &root.join("open.tif"));
    let short = root.join("short.txt");
    std::fs::write(&short, "1\n2\n3\n").unwrap();
    pick_path(gui, "Spectrum file", &short);
    dispatch(gui, Role::Button, "Replace");
    dispatch(gui, Role::Button, "Axis values");
    check(
        gui,
        visit,
        Axis,
        "The spectrum length does not match the frame count. Supply one center per frame or all bin edges.",
    );
    let centers = root.join("centers.txt");
    let edges = std::fs::read_to_string(root.join("edges.txt")).unwrap();
    std::fs::write(
        &centers,
        edges.lines().skip(1).collect::<Vec<_>>().join("\n"),
    )
    .unwrap();
    pick_path(gui, "Choose another spectrum", &centers);
    dispatch(gui, Role::Button, "Replace");
    dispatch(gui, Role::Button, "Axis values");
    let s = &mut gui.state_mut().state;
    s.expert = true;
    s.rebin_factor = 2;
    guided::rebin::start(s);
    settle(gui);
    check(
        gui,
        visit,
        Rebin,
        "Rebinning requires bin edges. Supply the edges instead of the centers.",
    );
    fresh(gui, GuidedStep::Load);
    combo(gui, "Input kind", "Pre-normalized transmission");
    pick_path(gui, "Choose sample", &root.join("sample.tif"));
    configuration::axis(gui, &root.join("edges.txt"));
    pick_path(gui, "Supply uncertainties", &wrong);
    check(
        gui,
        visit,
        Uncertainty,
        "The uncertainty stack has a different shape. Supply one uncertainty per observation.",
    );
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
        s.event_height = 1;
        s.event_width = 1;
        step(gui, GuidedStep::Load);
        pick(gui, "Choose sample", &file);
        press(gui, "Replace");
        if mode == InputMode::Hdf5Event {
            replace_kind(gui, "Event file");
            configuration::bin_window(gui);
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
        assert_eq!(
            gui.get(By::new().role(Role::SpinButton).label("Flight path"))
                .value()
                .as_deref(),
            Some("Enter value")
        );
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
        gui.get_by_label("Estimator — Counts");
        press(gui, "Fit pixel");
        assert!(
            gui.state()
                .state
                .pixel_fit_result
                .as_ref()
                .unwrap()
                .converged
        );
    }
}

pub(super) fn late_spectrum(gui: &mut Gui, root: &std::path::Path) {
    let dialogs = &mut gui.state_mut().state.file_dialogs;
    dialogs
        .test_picks
        .as_mut()
        .unwrap()
        .push_back(root.join("edges.txt"));
    dialogs.pick_file(
        crate::file_dialog::DialogIntent::SpectrumFile,
        Default::default(),
    );
    gui.run_steps(3);
    gui.get_by_label_contains("then choose the file again.");
    gui.get_by_label("Check the file picker.");
    assert!(gui.state().state.spectrum_path.is_none());
}

pub(super) fn missing_report(gui: &mut Gui) {
    let fit = gui.state_mut().state.pixel_fit_result.as_mut().unwrap();
    let report = fit.report.take().unwrap();
    dispatch(gui, Role::Button, "Export results");
    gui.get_by_label("This fit has no report. Inspect the map or fit again.");
    assert!(gui.query_by_label("Choose another folder").is_none());
    dispatch(gui, Role::Button, "View fitted map");
    assert!(gui.state().state.inspecting_map());
    gui.state_mut()
        .state
        .pixel_fit_result
        .as_mut()
        .unwrap()
        .report = Some(report);
}

pub(super) fn check_reopened_marks(gui: &Gui) {
    let dir = tempfile::tempdir().unwrap();
    let state = &gui.state().state;
    assert_eq!(state.map_changed, Ok(true));
    assert_eq!(state.pixel_changed, Ok(false));
    let mut snap = crate::project::snapshot_from_state(state);
    snap.rois = vec![[1, 3, 1, 3]];
    let mut restored = crate::state::AppState::default();
    let embedded = nereids_io::project::EmbeddedData {
        sample: state.sample_data.as_deref(),
        open_beam: state.open_beam_data.as_deref(),
        spectrum: Some(&state.axis.values),
    };
    let report = snap.reports.fit.as_ref().unwrap();
    assert!(report.provenance.detected_count > 0);
    assert!(!state.sample_path.as_ref().unwrap().exists());
    let zero = ndarray::Array2::from_elem((8, 8), false);
    for (i, (mask, data, changed)) in [
        (snap.detected_dead_pixels.clone(), Some(&embedded), false),
        (Some(zero.clone()), Some(&embedded), true),
        (Some(zero), None, false),
        (None, None, false),
    ]
    .into_iter()
    .enumerate()
    {
        let path = dir.path().join(format!("reports-{i}.nrd.h5"));
        snap.detected_dead_pixels = mask;
        nereids_io::project::save_project_with_data(&path, &snap, data).unwrap();
        crate::project::load_project_from_path(&mut restored, &path);
        crate::jobs::wait(&mut restored);
        assert_eq!(restored.sample_data.is_some(), data.is_some());
        assert_eq!(restored.rois.len(), 1);
        assert!(restored.spatial_result.as_ref().unwrap().rois.is_empty());
        assert_eq!(restored.map_changed, Ok(true));
        assert_eq!(restored.pixel_changed, Ok(changed));
        if data.is_none() {
            assert_eq!(crate::edits::stale(&restored), Some("Detected pixels"));
            let _ = restored.set_detected_dead_pixels(state.detected_dead_pixels.clone());
            assert_eq!(crate::edits::stale(&restored), None);
        }
        if changed {
            assert_eq!(crate::edits::stale(&restored), Some("Detected pixels"));
            guided::normalize::normalize_data(&mut restored);
            assert_eq!(crate::edits::stale(&restored), None);
        }
    }
}

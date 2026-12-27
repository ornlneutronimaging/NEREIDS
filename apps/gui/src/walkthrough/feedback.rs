use super::*;
pub(super) fn export(s: &mut crate::state::AppState) {
    crate::jobs::start(s, Export, guided::result_widgets::run_export);
    crate::jobs::wait(s);
}
pub(super) fn settle(gui: &mut Gui) {
    settle_for(gui, None);
}
pub(super) fn settle_for(gui: &mut Gui, limit: impl Into<Option<Duration>>) {
    let limit = limit.into();
    let start = Instant::now();
    let slow = limit.is_some_and(|l| l.as_secs() > 2);
    let interval = Duration::from_millis(if slow { 10 } else { 1 });
    for _ in 0..24000 {
        if gui.state().state.job.is_none() && gui.state().state.retiring.is_empty() {
            gui.step();
            if gui.state().state.job.is_none() && gui.state().state.retiring.is_empty() {
                return;
            }
        }
        if let Some(limit) = limit {
            assert!(start.elapsed() < limit, "Job still running after {limit:?}");
        }
        std::thread::sleep(interval);
        gui.step();
    }
    panic!("Job still running after 24000 frames");
}

pub(super) fn pick(gui: &mut Gui, label: &str, path: &std::path::Path) {
    pick_path(gui, label, path);
    check_status(gui);
}

pub(super) fn pick_path(gui: &mut Gui, label: &str, path: &std::path::Path) {
    gui.state_mut()
        .state
        .file_dialogs
        .test_picks
        .as_mut()
        .unwrap()
        .push_back(path.to_owned());
    if label == "Open project" && gui.state().state.guided_step != GuidedStep::Landing {
        shortcut(gui, egui::Modifiers::COMMAND, egui::Key::O);
        feedback::settle(gui);
    } else {
        dispatch(gui, Role::Button, label);
    }
    assert!(
        gui.state()
            .state
            .file_dialogs
            .test_picks
            .as_ref()
            .unwrap()
            .is_empty()
    );
}

use crate::guided::{self, analyze::Selection};
use crate::notice::Operation::{self, *};
use crate::notice::Severity;
use crate::state::{AppState, RoiSelection, SaveDataMode};
use std::sync::Arc;

const FILE_JOBS: &[Operation] = &[
    Tiff,
    Nexus,
    Events,
    Beam,
    Axis,
    Uncertainty,
    Pulse,
    Fetch,
    Export,
    Open,
    Save,
];
const ANALYSIS_JOBS: &[Operation] = &[
    Rebin, Normalize, Pixel, Region, Map, Calibrate, Forward, Detect,
];

fn source(op: Operation) -> GuidedStep {
    match op {
        Open => GuidedStep::Landing,
        Save | Export => GuidedStep::Results,
        Pixel | Region | Map => GuidedStep::Analyze,
        Calibrate | Fetch | Pulse => GuidedStep::Configure,
        Normalize => GuidedStep::Normalize,
        Forward => GuidedStep::ForwardModel,
        Detect => GuidedStep::Detectability,
        _ => GuidedStep::Load,
    }
}
fn submit(s: &mut AppState, op: Operation, root: &std::path::Path) {
    let root = root.to_owned();
    let file = root.join("missing-flight-path.h5");
    let data = root.join("sample.tif");
    s.guided_step = source(op);
    s.notices.source = s.guided_step;
    let job = crate::jobs::start;
    match op {
        Open => {
            s.unsaved = false;
            crate::project::load_project_from_path(s, &root.join("single-pixel.h5"));
        }
        Save => {
            crate::project::on_save_project_picked(s, root.join("saved"), SaveDataMode::Embedded)
        }
        _ => job(s, op, move |s: &mut AppState| match op {
            Tiff | Axis => {
                s.sample_data = None;
                s.sample_path = Some(if op == Axis {
                    root.join("sample.tif")
                } else {
                    data
                });
                s.spectrum_path = Some(root.join("edges.txt"));
                s.open_beam_path = None;
                s.open_beam_data = None;
                guided::load::load_all_data(s);
            }
            Nexus => {
                s.hdf5_path = Some(file);
                guided::load::load_hdf5_histogram(s);
            }
            Events => {
                s.hdf5_path = Some(file);
                s.event_height = 1;
                s.event_width = 1;
                s.event_n_bins = 16;
                s.event_tof_min_us = 400.;
                s.event_tof_max_us = 560.;
                guided::bin::histogram_events(s);
            }
            Beam => guided::load::on_hdf5_ob_picked(s, file, None),
            Uncertainty => guided::load::uncertainties(s, data),
            Rebin => {
                s.rebin_factor = 2;
                if let Err(e) = guided::rebin::apply_rebin(s) {
                    s.notices.analysis(op, e);
                }
            }
            Pulse => crate::file_dialog::on_resolution_file_picked(
                s,
                crate::file_dialog::ResolutionTarget::Configure,
                root.join("missing-pulse.txt"),
            ),
            Normalize => {
                guided::normalize::normalize_data(s);
            }
            Pixel | Region | Map => {
                let target = match op {
                    Pixel => Selection::Pixel,
                    Region => Selection::Region,
                    _ => Selection::Map,
                };
                if let Err(e) = guided::analyze::run::execute(s, target) {
                    s.notices.analysis(op, e);
                }
            }
            Calibrate => {
                if let Err(e) = guided::analyze::calibrate_reference(s) {
                    s.notices.analysis(op, e);
                }
            }
            Forward => {
                guided::forward_model::copy_config_to_fm(s);
                s.fm_resolution_enabled = Some(false);
                guided::forward_model::predict_spectrum(s);
            }
            Detect => {
                guided::detectability::copy_config_to_detect_matrix(s);
                s.detect_trace_entries.push(crate::state::DetectTraceEntry {
                    z: 9,
                    a: 19,
                    symbol: "F-19".into(),
                    concentration_ppm: 1000.,
                    resonance_data: Some((fixture::material(9, 19)).into()),
                    endf_status: crate::state::EndfStatus::Loaded,
                });
                s.detect_n_energy_points = 100;
                s.detect_resolution_enabled = Some(false);
                guided::detectability::run_detectability(s);
            }
            Fetch => crate::jobs::receive(
                s,
                crate::state::EndfFetchResult {
                    z: 26,
                    a: 56,
                    symbol: "Fe-56".into(),
                    target: crate::state::FetchTarget::Configure,
                    result: Ok(fixture::material(26, 56)),
                },
            ),
            Export => {
                s.export_directory = Some(root);
                guided::result_widgets::run_export(s);
            }
            _ => unreachable!(),
        }),
    }
}

fn frame(gui: &mut Gui, deadline: Option<Instant>) {
    let start = Instant::now();
    gui.step();
    if let Some(deadline) = deadline {
        let elapsed = start.elapsed();
        assert!(elapsed < Duration::from_millis(50), "Frame {elapsed:?}");
        assert!(Instant::now() < deadline, "Job exceeded its budget");
    }
}

pub(super) fn held_frame(gui: &mut Gui, deadline: Option<Instant>) {
    let paused = gui.state().state.progress.paused.clone().unwrap();
    while !paused.load(std::sync::atomic::Ordering::Relaxed) {
        assert!(gui.state().state.job.is_some());
        std::thread::sleep(Duration::from_millis(2));
        frame(gui, deadline);
    }
    frame(gui, deadline);
    assert!(gui.state().state.job.is_some());
}
fn jobs(gui: &mut Gui, root: &std::path::Path, limit: Option<Duration>, operations: &[Operation]) {
    let _ = copy_fixture(root, "missing-flight-path.h5");
    let s = &mut gui.state_mut().state;
    s.rois = vec![RoiSelection {
        x_start: 0,
        y_start: 0,
        x_end: s.sample_data.as_ref().unwrap().dim().2,
        y_end: s.sample_data.as_ref().unwrap().dim().1,
    }];
    s.fm_spectrum = Some(vec![0.5]);
    s.detect_results.push((
        crate::theme::Curve::new("Fe-56", 26, 56),
        nereids_analysis::DetectabilityReport {
            provenance: nereids_analysis::InstrumentResponse::NoBroadening.provenance(),
            energies: vec![1.],
            delta_t_spectrum: vec![0.],
            peak_delta_t_per_ppm: 0.,
            peak_energy_ev: 1.,
            peak_snr: 0.,
            detectable: false,
            opaque_fraction: 0.,
            threshold: 3.,
            opaque: false,
        },
    ));
    s.spatial_result = Some(Arc::new(crate::fit_display::MapDisplay::default()));
    s.pause_publish = true;
    let original = s.sample_data.clone().unwrap();
    let normalized = s.normalized.clone().unwrap();
    let result = s.pixel_fit_result.as_ref().unwrap().report.clone().unwrap();
    let regions = s.rois.clone();
    let geometry = s.geometry;
    let calibration = s.calibration.as_ref().map(crate::project_calibration::save);
    let pulse = (s.resolution_enabled, s.resolution_mode.clone());
    let map = s.spatial_result.clone();
    let forward = s.fm_spectrum.clone();
    let traces = serde_json::to_vec(&s.detect_results).unwrap();
    let isotopes = |s: &AppState| {
        s.isotope_entries
            .iter()
            .chain(&s.fm_isotope_entries)
            .chain(&s.detect_matrix_entries)
            .map(|e| {
                (
                    e.z,
                    e.a,
                    e.symbol.clone(),
                    e.enabled,
                    e.endf_status,
                    e.resonance_data.as_ref().map(Arc::as_ptr),
                )
            })
            .collect::<Vec<_>>()
    };
    let expected = isotopes(s);
    let axis = s.axis.clone();
    let provenance = s.provenance_log.clone();
    let trace_entries = |s: &AppState| {
        s.detect_trace_entries
            .iter()
            .map(|t| {
                (
                    t.z,
                    t.a,
                    t.symbol.clone(),
                    t.concentration_ppm,
                    t.endf_status,
                    t.resonance_data.as_ref().map(Arc::as_ptr),
                )
            })
            .collect::<Vec<_>>()
    };
    s.detect_trace_entries.push(crate::state::DetectTraceEntry {
        z: 9,
        a: 19,
        symbol: "F-19".into(),
        concentration_ppm: 12.,
        resonance_data: Some(fixture::material(9, 19).into()),
        endf_status: crate::state::EndfStatus::Loaded,
    });
    let trace_list = trace_entries(s);
    let files = || {
        std::fs::read_dir(root)
            .unwrap()
            .map(|f| {
                let f = f.unwrap();
                (f.file_name(), f.metadata().unwrap().len())
            })
            .collect::<std::collections::BTreeMap<_, _>>()
    };
    let before = files();
    for &op in operations {
        let t = Instant::now();
        submit(&mut gui.state_mut().state, op, root);
        if limit.is_some() {
            assert!(t.elapsed() < Duration::from_millis(50), "{op:?}");
        }
        let deadline = limit.map(|l| t + l);
        frame(gui, deadline);
        let home = source(op) != GuidedStep::Landing;
        let selector = By::new().role(Role::Button);
        gui.get(if home {
            selector.label("Home")
        } else {
            selector.label_contains("1  Load")
        })
        .click_accesskit();
        frame(gui, deadline);
        frame(gui, deadline);
        assert_eq!(
            gui.state().state.guided_step,
            if home {
                GuidedStep::Landing
            } else {
                GuidedStep::Load
            }
        );
        held_frame(gui, deadline);
        gui.get(By::new().role(Role::Button).label("Cancel"))
            .click_accesskit();
        frame(gui, deadline);
        frame(gui, deadline);
        let s = &gui.state().state;
        assert!(s.job.is_none(), "{op:?}");
        assert!(Arc::ptr_eq(&original, s.sample_data.as_ref().unwrap()));
        assert!(Arc::ptr_eq(&normalized, s.normalized.as_ref().unwrap()));
        assert!(Arc::ptr_eq(
            &result,
            s.pixel_fit_result
                .as_ref()
                .unwrap()
                .report
                .as_ref()
                .unwrap()
        ));
        assert_eq!(s.rois, regions);
        assert_eq!(s.geometry, geometry);
        assert_eq!(
            s.calibration.as_ref().map(crate::project_calibration::save),
            calibration
        );
        assert_eq!((s.resolution_enabled, s.resolution_mode.clone()), pulse);
        assert_eq!(
            s.spatial_result.as_ref().map(Arc::as_ptr),
            map.as_ref().map(Arc::as_ptr)
        );
        assert_eq!(s.fm_spectrum, forward);
        assert_eq!(serde_json::to_vec(&s.detect_results).unwrap(), traces);
        assert_eq!(isotopes(s), expected);
        assert_eq!(trace_entries(s), trace_list);
        assert_eq!(s.axis, axis);
        assert_eq!(s.provenance_log, provenance);
        assert!(
            s.notices
                .active
                .iter()
                .all(|n| n.severity != Severity::Error)
        );
        assert!(!root.join("saved.nrd.h5").exists() && !root.join("fit.json").exists());
    }
    settle(gui);
    assert_eq!(files(), before);
    let original = std::mem::take(&mut gui.state_mut().state);
    for &op in operations {
        let mut fresh = crate::jobs::snapshot(&original)();
        fresh.file_dialogs.test_picks = Some(Default::default());
        submit(&mut fresh, op, root);
        if op == Save {
            crate::project::on_save_project_picked(
                &mut fresh,
                root.join("other.nrd.h5"),
                SaveDataMode::Embedded,
            );
            assert!(
                fresh
                    .notices
                    .latest
                    .summary
                    .starts_with("Save already in progress.")
            );
        } else if op == Map {
            assert!(crate::jobs::busy(&mut fresh));
        }
        if matches!(op, Save | Map) {
            assert!(fresh.notices.latest.action == Some(crate::notice::Action::Repeat));
            fresh.notices.details = Some(fresh.notices.latest.clone());
        }
        fresh.guided_step = GuidedStep::Landing;
        gui.state_mut().state = fresh;
        let deadline = limit.map(|l| Instant::now() + l);
        while gui.state().state.job.is_some() {
            std::thread::sleep(Duration::from_millis(if op == Map { 10 } else { 1 }));
            frame(gui, deadline);
        }
        if matches!(op, Save | Map) {
            check_expiry(gui);
            assert!(gui.state().state.notices.details.is_none());
            assert!(!root.join("other.nrd.h5").exists());
        }
    }
    gui.state_mut().state = original;
}
fn job_fixture() -> (Gui, tempfile::TempDir) {
    let mut gui = start();
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let path = copy_fixture(root, "single-pixel.h5");
    pick(&mut gui, "Open project", &path);
    let s = &mut gui.state_mut().state;
    for (data, name) in [
        (&mut s.sample_data, "sample.tif"),
        (&mut s.open_beam_data, "open.tif"),
    ] {
        let cube = data
            .as_ref()
            .unwrap()
            .broadcast((16, 8, 8))
            .unwrap()
            .to_owned();
        let mut writer =
            tiff::encoder::TiffEncoder::new(std::fs::File::create(root.join(name)).unwrap())
                .unwrap();
        for plane in cube.outer_iter() {
            writer
                .write_image::<tiff::encoder::colortype::Gray32Float>(
                    8,
                    8,
                    &plane.iter().map(|v| *v as f32).collect::<Vec<_>>(),
                )
                .unwrap();
        }
        *data = Some(Arc::new(cube));
    }
    std::fs::write(
        root.join("edges.txt"),
        s.axis
            .values
            .iter()
            .map(|v| format!("{v}\n"))
            .collect::<String>(),
    )
    .unwrap();
    s.file_dead_pixels = None;
    s.counts_charge_ratio_override = Some(1.);
    guided::normalize::normalize_data(s);
    select_no_broadening(&mut gui);
    step(&mut gui, GuidedStep::Analyze);
    gui.get_by_label(crate::quantity::FIT_PAIRED);
    press(&mut gui, "Fit pixel");
    (gui, dir)
}

#[test]
fn responsive_jobs() {
    let mut notices = crate::notice::Notices::default();
    notices.analysis(Calibrate, nereids_analysis::AnalysisError::Cancelled);
    assert!(notices.latest.severity == crate::notice::Severity::Info);
    super::check_job_wake();
    let (mut gui, dir) = job_fixture();
    jobs(&mut gui, dir.path(), None, ANALYSIS_JOBS);
}

#[test]
fn responsive_file_jobs() {
    super::configuration::unsaved_project();
    let (mut gui, dir) = job_fixture();
    jobs(&mut gui, dir.path(), None, FILE_JOBS);
    let s = &mut gui.state_mut().state;
    s.pause_publish = false;
    let (tx, rx) = std::sync::mpsc::channel();
    crate::jobs::start(s, Export, move |w| {
        w.progress.publish().unwrap();
        tx.send(()).unwrap();
    });
    rx.recv().unwrap();
    assert!(!crate::jobs::cancel(s));
    assert!(!s.allow_close && s.job.is_some());
    crate::jobs::wait(s);
    let (tx, rx) = std::sync::mpsc::channel();
    let (started, ready) = std::sync::mpsc::channel();
    crate::jobs::start(s, Nexus, move |_| {
        started.send(()).unwrap();
        let _ = rx.recv();
    });
    ready.recv().unwrap();
    gui.step();
    assert!(gui.state().state.job.is_some());
    gui.get_by_label("Running").click();
    gui.run_steps(2);
    gui.get_by_label("Running: Load NeXus");
    assert!(crate::jobs::cancel(&mut gui.state_mut().state));
    gui.run_steps(2);
    gui.get_by_label("Stopping: Load NeXus");
    gui.state_mut().state.notices.details = None;
    assert!(gui.query_by_label("✓ Ready").is_none());
    let s = &mut gui.state_mut().state;
    crate::jobs::start(s, Nexus, |_| panic!("Duplicate reader"));
    assert!(s.job.is_none() && s.notices.latest.summary.contains("still stopping"));
    gui.run_steps(2);
    gui.get_by_label_contains("is still stopping. Wait a moment and try again.");
    tx.send(()).unwrap();
    settle(&mut gui);
    check_expiry(&mut gui);
    let s = &mut gui.state_mut().state;
    let dir = tempfile::tempdir().unwrap();
    let restore = crate::logging::install_panic_hook(dir.path().to_owned());
    let _log = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_writer(|| crate::logging::Recent)
            .with_ansi(false)
            .finish(),
    );
    crate::jobs::start(s, Nexus, |_| panic!("Reader stopped"));
    settle(&mut gui);
    restore();
    assert!(crate::logging::tail().contains("panic: Reader stopped"));
    let s = &gui.state().state;
    assert!(s.notices.latest.severity == Severity::Error);
    assert_eq!(
        s.notices.latest.summary,
        "The worker stopped unexpectedly. Retry the operation or reopen the project."
    );
    assert!(crate::logging::take_crash(dir.path()).is_none());
    refused_open(Fetch, "1.0", "Retry nuclear data");
    refused_open(Forward, "2.0", "Run again");
}

fn refused_open(op: Operation, version: &str, retry: &str) {
    use crate::state::EndfStatus;
    let mut gui = start();
    let dir = tempfile::tempdir().unwrap();
    let path = copy_fixture(dir.path(), "single-pixel.h5");
    pick(&mut gui, "Open project", &path);
    let next = dir.path().join("next.h5");
    std::fs::copy(&path, &next).unwrap();
    hdf5::File::open_rw(&path)
        .unwrap()
        .group("meta")
        .unwrap()
        .attr("version")
        .unwrap()
        .write_scalar(&version.parse::<hdf5::types::VarLenUnicode>().unwrap())
        .unwrap();
    let s = &mut gui.state_mut().state;
    if op == Fetch {
        let entry = &mut s.isotope_entries[0];
        entry.a = 999; // No library lists Fe-999, so retry stays offline.
        entry.symbol = "Fe-999".into();
        entry.resonance_data = None;
        entry.endf_status = EndfStatus::Pending;
    } else {
        guided::forward_model::copy_config_to_fm(s);
        s.fm_resolution_enabled = Some(false);
    }
    submit(s, op, dir.path());
    assert!(crate::jobs::cancel(s));
    settle(&mut gui);
    let s = &mut gui.state_mut().state;
    let other = if op == Fetch { Forward } else { Fetch };
    crate::jobs::start(s, other, |_| {});
    assert!(crate::jobs::cancel(s));
    crate::project::load_project_from_path(s, &path);
    assert!(crate::jobs::cancel(s));
    settle(&mut gui);
    assert!(gui.state().state.paused.contains(&op));
    crate::project::load_project_from_path(&mut gui.state_mut().state, &path);
    settle(&mut gui);
    gui.run_steps(6);
    let s = &gui.state().state;
    assert!(s.notices.latest.summary.starts_with("An older version"));
    assert!(s.paused.contains(&op) && s.paused.contains(&other));
    assert!(s.job.is_none() && s.fm_spectrum.is_none());
    if op == Fetch {
        assert_eq!(s.isotope_entries[0].endf_status, EndfStatus::Pending);
    } else {
        let settings = crate::state::SessionCache::from_state(s).unwrap();
        settings.apply_to(&mut gui.state_mut().state);
        gui.run_steps(6);
        let s = &gui.state().state;
        assert!(s.paused.contains(&Forward) && s.job.is_none() && s.fm_spectrum.is_none());
    }
    dispatch(&mut gui, Role::Button, retry);
    let s = &gui.state().state;
    assert!(!s.paused.contains(&op) && s.paused.contains(&other));
    if op == Fetch {
        assert_eq!(s.isotope_entries[0].endf_status, EndfStatus::Failed);
    } else {
        assert!(s.fm_spectrum.is_some());
    }
    crate::project::load_project_from_path(&mut gui.state_mut().state, &next);
    settle(&mut gui);
    let s = &gui.state().state;
    assert_eq!(s.project_file_path.as_ref(), Some(&next));
    assert!(s.paused.is_empty());
}

#[test]
#[ignore = "slow: worker frame budget on the physical map"]
fn physical_jobs() {
    let (mut gui, dir) = super::experiment::ready();
    copy_fixture(dir.path(), "single-pixel.h5");
    gui.get_by_label("Fit pixel").click_accesskit();
    gui.run_steps(2);
    settle(&mut gui);
    let operations = [FILE_JOBS, ANALYSIS_JOBS].concat();
    let limit = Some(Duration::from_secs(20));
    jobs(&mut gui, dir.path(), limit, &operations);
}

fn check_expiry(gui: &mut Gui) {
    gui.run_steps(2);
    assert!(gui.query_by_label("Dismiss message").is_none());
    let notices = &gui.state().state.notices;
    let retry = Some(crate::notice::Action::Repeat);
    assert!(notices.latest.action != retry);
    assert!(notices.active.iter().all(|n| n.action != retry));
}

#[test]
fn undo_and_stale_results() {
    let (mut gui, _dir) = fitted_project();
    let gui = &mut gui;
    use crate::{edits, quantity::TEMPERATURE as TEMP};
    use egui::{Key, Modifiers};
    let undo = |gui: &mut Gui| shortcut(gui, Modifiers::COMMAND, Key::Z);
    let redo = |gui: &mut Gui| shortcut(gui, Modifiers::COMMAND | Modifiers::SHIFT, Key::Z);
    step(gui, GuidedStep::Configure);
    let flight = gui.state().state.geometry.flight_path_m.unwrap();
    number(gui, "Flight path", flight + 1.);
    undo(gui);
    assert_eq!(gui.state().state.geometry.flight_path_m, Some(flight));
    redo(gui);
    assert_eq!(gui.state().state.geometry.flight_path_m, Some(flight + 1.));
    step(gui, GuidedStep::Results);
    gui.get_by_label("Flight path changed since this fit.");
    press(gui, "Export");
    gui.get_by_label_contains("Export uses the settings saved with this fit.");
    let directory = tempfile::tempdir().unwrap();
    let s = &mut gui.state_mut().state;
    s.export_directory = Some(directory.path().to_owned());
    export(s);
    let report: nereids_analysis::FitReport =
        serde_json::from_slice(&std::fs::read(directory.path().join("fit.json")).unwrap()).unwrap();
    assert_eq!(report.provenance.geometry.flight_path_m, Some(flight));
    press(gui, "Refit pixel");
    assert!(edits::stale(&gui.state().state).is_none());
    step(gui, GuidedStep::Analyze);
    let region = RoiSelection {
        x_start: 0,
        y_start: 0,
        x_end: 1,
        y_end: 1,
    };
    let moved = RoiSelection {
        x_start: 1,
        x_end: 2,
        ..region
    };
    let resized = RoiSelection { y_end: 2, ..moved };
    for next in [
        vec![region],
        vec![moved],
        vec![resized],
        vec![resized, region],
        vec![region],
        vec![],
    ] {
        let s = &mut gui.state_mut().state;
        let old = s.rois.clone();
        let before = edits::before(s);
        s.rois = next.clone();
        edits::after(s, before, None);
        undo(gui);
        assert_eq!(gui.state().state.rois, old);
        redo(gui);
        assert_eq!(gui.state().state.rois, next);
    }
    let s = &mut gui.state_mut().state;
    s.unsaved = false;
    let was = s.selected_pixel;
    let prior = edits::before(s);
    s.selected_pixel = None;
    edits::after(s, prior, None);
    assert!(!s.unsaved);
    s.selected_pixel = was;
    let single = s.pixel_fit_result.as_ref().unwrap().report.clone().unwrap();
    s.target = Selection::Map;
    guided::analyze::run(s, Selection::Map);
    *s.temperature_k.as_mut().unwrap() += 1.;
    s.settings_changed();
    assert!(s.is_fitting);
    settle(gui);
    let s = &mut gui.state_mut().state;
    assert!(s.spatial_result.is_some(), "{}", s.notices.latest.detail);
    assert_eq!(edits::stale(s), Some("Free-gas effective temperature"));
    *s.temperature_k.as_mut().unwrap() -= 1.;
    assert_eq!(edits::stale(s), None);
    let map = s.spatial_result.clone().unwrap();
    for mapped in [false, true] {
        s.guided_step = GuidedStep::Results;
        s.map_cursor = mapped.then_some((0, 0));
        for (reason, change) in [
            (
                "Time origin",
                (|s: &mut AppState| s.geometry.time_zero_us = Some(1.25)) as fn(&mut AppState),
            ),
            ("Flight path", |s| s.geometry.flight_path_m = Some(9.)),
            (TEMP.name, |s| *s.temperature_k.as_mut().unwrap() += 2.),
            ("Fit window", |s| s.fit_energy_range = Some((0.2, 0.4))),
            ("Pulse settings", |s| {
                s.resolution_enabled = !s.resolution_enabled
            }),
            ("Nuclear data library", |s| {
                s.endf_library = nereids_io::endf::EndfLibrary::Jeff3_3
            }),
            ("Isotopes", |s| {
                s.isotope_groups.clear();
                s.isotope_entries.clear();
            }),
        ] {
            edits::checkpoint(s);
            change(s);
            assert_eq!(edits::stale(s), Some(reason));
            edits::undo(s, false);
            assert_eq!(edits::stale(s), None);
            assert!(Arc::ptr_eq(&map, s.spatial_result.as_ref().unwrap()));
            assert!(Arc::ptr_eq(
                &single,
                s.pixel_fit_result
                    .as_ref()
                    .unwrap()
                    .report
                    .as_ref()
                    .unwrap()
            ));
        }
    }
    s.map_cursor = None;
    s.results_tab = 4;
    s.rois = vec![region];
    assert_eq!(edits::stale(s), Some("Regions"));
    s.geometry.flight_path_m = Some(flight + 2.);
    edits::banner(s);
    assert!(
        s.notices.latest.summary.contains("Flight path")
            && s.notices.latest.summary.contains("Regions"),
        "{}",
        s.notices.latest.summary
    );
    s.rois.clear();
    s.geometry.flight_path_m = Some(flight + 1.);
    *s.temperature_k.as_mut().unwrap() += 1.;
    surface::refit_warning(gui);
    assert_eq!(edits::stale(&gui.state().state), None);
    assert!(gui.state().state.target == Selection::Map);
    calibration_edit(gui);
    redo(gui);
    gui.get_by_label_contains("Calibrated: flight path 20.2 m");
    undo(gui);
    configuration::pulse_edit(gui, &directory.path().join("pulse.nrd.h5"));
}

pub(super) fn focused_escape(gui: &mut Gui) {
    let (tx, rx) = std::sync::mpsc::channel();
    crate::jobs::start(
        &mut gui.state_mut().state,
        crate::notice::Operation::Inspect,
        move |_| {
            let _ = rx.recv();
        },
    );
    shortcut(gui, egui::Modifiers::NONE, egui::Key::Escape);
    assert!(gui.state().state.job.is_some());
    tx.send(()).unwrap();
    feedback::settle(gui);
}

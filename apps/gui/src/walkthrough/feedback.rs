use super::*;
pub(super) fn export(s: &mut crate::state::AppState) {
    crate::jobs::start(
        s,
        nereids_analysis::Operation::Export,
        crate::guided::result_widgets::run_export,
    );
    crate::jobs::wait(s);
}
pub(super) fn settle(gui: &mut Gui) {
    let start = Instant::now();
    while gui.state().state.job.is_some() || gui.state().state.confirm.is_some() {
        assert!(start.elapsed() < Duration::from_secs(15));
        if let Some(b) = gui.query_by_label("Replace") {
            b.click_accesskit();
        }
        std::thread::sleep(Duration::from_millis(1));
        gui.step();
    }
    gui.step();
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
use crate::notice::Severity;
use crate::state::{AppState, RoiSelection, SaveDataMode};
use nereids_analysis::Operation::{self, *};
use std::sync::Arc;

const JOBS: [Operation; 18] = [
    Tiff,
    Nexus,
    Events,
    Beam,
    Axis,
    Uncertainty,
    Pulse,
    Rebin,
    Normalize,
    Pixel,
    Region,
    Map,
    Calibrate,
    Forward,
    Detect,
    Fetch,
    Export,
    Open,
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

fn submit(s: &mut AppState, op: Operation, root: &std::path::Path, bad: bool) {
    let root = root.to_owned();
    let file = if bad {
        root.join("missing.h5")
    } else {
        root.join("missing-flight-path.h5")
    };
    let data = if bad {
        root.join("missing.tif")
    } else {
        root.join("sample.tif")
    };
    s.guided_step = source(op);
    s.notices.source = s.guided_step;
    let job = crate::jobs::start;
    match op {
        Open => {
            s.unsaved = false;
            crate::project::load_project_from_path(
                s,
                &if bad {
                    file
                } else {
                    root.join("single-pixel.h5")
                },
            );
        }
        Save => crate::project::on_save_project_picked(
            s,
            if bad {
                file.join("project")
            } else {
                root.join("saved")
            },
            SaveDataMode::Embedded,
        ),
        _ => job(s, op, move |s: &mut AppState| match op {
            Tiff | Axis => {
                s.sample_data = None;
                s.sample_path = Some(if op == Axis {
                    root.join("sample.tif")
                } else {
                    data
                });
                s.spectrum_path = Some(if bad {
                    root.join("missing.txt")
                } else {
                    root.join("edges.txt")
                });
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
                if bad {
                    s.axis.values.clear();
                }
                if let Err(e) = guided::rebin::apply_rebin(s) {
                    s.notices.fail(op, e);
                }
            }
            Pulse => crate::file_dialog::on_resolution_file_picked(
                s,
                crate::file_dialog::ResolutionTarget::Configure,
                root.join("missing-pulse.txt"),
            ),
            Normalize => {
                if bad {
                    s.axis.values.clear();
                }
                guided::normalize::normalize_data(s);
            }
            Pixel | Region | Map => {
                if bad && op == Map {
                    for cube in [&mut s.sample_data, &mut s.open_beam_data] {
                        let original = cube.as_ref().unwrap();
                        let (n, h, w) = original.dim();
                        let two = ndarray::Array3::from_shape_fn((n, 1, 2), |(i, _, _)| {
                            original[[i, h / 2, w / 2]]
                        });
                        *cube = Some(Arc::new(two));
                    }
                    Arc::make_mut(s.sample_data.as_mut().unwrap())[[0, 0, 1]] = -1.;
                    s.rois.clear();
                    s.dead_pixels = None;
                    s.selected_pixel = Some((0, 0));
                } else if bad {
                    s.normalization_reference_ev = Some(-1.);
                    s.geometry.flight_path_m = None;
                    s.energies = None;
                    s.axis.values.clear();
                }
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
                if bad {
                    s.selected_pixel = None;
                }
                if let Err(e) = guided::analyze::calibrate_pixel(s) {
                    s.notices.fail(op, e);
                }
            }
            Forward => {
                guided::forward_model::copy_config_to_fm(s);
                if bad {
                    s.fm_resolution_enabled = true;
                    s.fm_resolution_mode = crate::state::ResolutionMode::default();
                }
                guided::forward_model::predict_spectrum(s);
            }
            Detect => {
                if !bad {
                    guided::detectability::copy_config_to_detect_matrix(s);
                    s.detect_trace_entries.push(crate::state::DetectTraceEntry {
                        z: 9,
                        a: 19,
                        symbol: "F-19".into(),
                        concentration_ppm: 1000.,
                        resonance_data: Some(fixture::material(9, 19)),
                        endf_status: crate::state::EndfStatus::Loaded,
                    });
                    s.detect_n_energy_points = 100;
                } else {
                    s.detect_matrix_entries.clear();
                    s.detect_groups.clear();
                }
                guided::detectability::run_detectability(s);
            }
            Fetch => crate::jobs::receive(
                s,
                crate::state::EndfFetchResult {
                    z: 26,
                    a: 56,
                    symbol: "Fe-56".into(),
                    target: crate::state::FetchTarget::Configure,
                    result: if bad {
                        Err("Unavailable offline".into())
                    } else {
                        Ok(fixture::material(26, 56))
                    },
                },
            ),
            Export => {
                s.export_directory = Some(if bad { file } else { root });
                guided::result_widgets::run_export(s);
            }
            _ => unreachable!(),
        }),
    }
}

pub(super) fn failures(
    gui: &mut Gui,
    root: &std::path::Path,
    mut visit: impl FnMut(&mut Gui, &str),
) {
    let _log = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_writer(|| crate::logging::Recent)
            .with_ansi(false)
            .finish(),
    );
    for op in JOBS.into_iter().chain([Save, Crash]) {
        let s = &mut gui.state_mut().state;
        s.notices = Default::default();
        if op == Crash {
            let path = root.join("interrupted.log");
            std::fs::write(&path, "Unexpected shutdown").unwrap();
            s.guided_step = GuidedStep::Landing;
            s.notices
                .fail(op, crate::logging::take_crash(root).unwrap());
            assert!(crate::logging::take_crash(root).is_none());
        } else {
            submit(s, op, root, true);
            crate::jobs::wait(s);
        }
        gui.run_steps(2);
        let n = &gui.state().state.notices.latest;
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
        eprintln!("Report | {} | {}", op.label(), n.summary);
        gui.get_by_label(&n.summary);
        gui.get_by_label("Show log");
        gui.get_by_label("Copy report");
        assert!(n.summary.matches('.').count() <= 2);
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
                "Check", "Choose", "Select", "Supply", "Adjust", "Retry", "Reopen", "Fix", "Refine"
            ]
            .iter()
            .any(|v| n.summary.contains(v)),
            "{}",
            n.summary
        );
        assert!(
            n.lines
                .lines()
                .any(|line| line.contains(op.label()) && line.contains("ERROR")),
            "{}",
            n.lines
        );
        let mut report = n.clone();
        let user = std::env::var("USER").unwrap_or_else(|_| "testperson".into());
        report.detail.push_str(&format!(
            " {user} /private/example data/hidden/file.tif C:\\folder\\more\\beam.tif"
        ));
        let copy = report.copy_report();
        for forbidden in ["/", "\\", &user, "hidden", "folder\\more"] {
            assert!(!copy.contains(forbidden), "{copy}");
        }
        assert!(copy.contains("file.tif") && copy.contains("beam.tif"));
        visit(gui, &format!("failure-{}", op.label()));
    }
}

#[test]
fn reports_and_actions() {
    let mut gui = start();
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let _ = fixture::normalization_files(root);
    let path = copy_fixture(root, "single-pixel.h5");
    pick(&mut gui, "Open project", &path);
    step(&mut gui, GuidedStep::Analyze);
    press(&mut gui, "Fit pixel");
    history(&mut gui, &path);
    let s = &mut gui.state_mut().state;
    s.notices = Default::default();
    s.notices.source = GuidedStep::Load;
    s.notices.info("Project saved".into());
    assert!(s.notices.active.is_empty());
    s.notices.warn(
        "Check the file picker.",
        "System picker unavailable.".into(),
        crate::notice::Action::Log,
    );
    s.guided_step = GuidedStep::Landing;
    gui.run_steps(2);
    assert!(gui.query_by_label("Check the file picker.").is_none());
    step(&mut gui, GuidedStep::Load);
    gui.get_by_label("Check the file picker.");
    press(&mut gui, "Dismiss");
    assert!(gui.query_by_label("Check the file picker.").is_none());
    failures(&mut gui, root, |_, _| {});
    dispatch(&mut gui, Role::Button, "Show log");
    assert!(gui.state().state.notices.log.is_some());
}

fn timed(gui: &mut Gui, op: Operation) {
    let start = Instant::now();
    gui.step();
    assert!(
        start.elapsed() < Duration::from_millis(50),
        "{op:?} frame {:?}",
        start.elapsed()
    );
}

fn jobs(gui: &mut Gui, root: &std::path::Path) {
    let _ = copy_fixture(root, "missing-flight-path.h5");
    let s = &mut gui.state_mut().state;
    s.rois = vec![RoiSelection {
        x_start: 0,
        y_start: 0,
        x_end: s.sample_data.as_ref().unwrap().dim().2,
        y_end: s.sample_data.as_ref().unwrap().dim().1,
    }];
    s.pause_publish = true;
    let original = s.sample_data.clone().unwrap();
    let normalized = s.normalized.clone().unwrap();
    let result = s.pixel_fit_result.as_ref().unwrap().report.clone().unwrap();
    let regions = s.rois.clone();
    for op in JOBS.into_iter().chain([Save]) {
        let t = Instant::now();
        submit(&mut gui.state_mut().state, op, root, false);
        assert!(t.elapsed() < Duration::from_millis(50), "{op:?}");
        timed(gui, op);
        let home = source(op) != GuidedStep::Landing;
        let selector = By::new().role(Role::Button);
        gui.get(if home {
            selector.label("Home")
        } else {
            selector.label_contains("1  Load")
        })
        .click_accesskit();
        timed(gui, op);
        timed(gui, op);
        assert_eq!(
            gui.state().state.guided_step,
            if home {
                GuidedStep::Landing
            } else {
                GuidedStep::Load
            }
        );
        while !gui
            .state()
            .state
            .progress
            .paused
            .as_ref()
            .unwrap()
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            assert!(
                t.elapsed().as_secs() < 240 && gui.state().state.job.is_some(),
                "{op:?}"
            );
            std::thread::sleep(Duration::from_millis(2));
            timed(gui, op);
        }
        gui.get(By::new().role(Role::Button).label("Cancel"))
            .click_accesskit();
        timed(gui, op);
        timed(gui, op);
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
        assert!(
            s.notices
                .active
                .iter()
                .all(|n| n.severity != Severity::Error)
        );
        assert!(!root.join("saved.nrd.h5").exists() && !root.join("fit.json").exists());
    }
}

#[test]
fn responsive_jobs() {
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
    guided::normalize::normalize_data(s);
    step(&mut gui, GuidedStep::Analyze);
    press(&mut gui, "Fit pixel");
    jobs(&mut gui, root);
}

#[test]
#[ignore = "slow: worker frame budget on the physical map"]
fn physical_jobs() {
    let (mut gui, dir) = super::experiment::ready();
    copy_fixture(dir.path(), "single-pixel.h5");
    gui.get_by_label("Fit pixel").click_accesskit();
    gui.run_steps(2);
    settle(&mut gui);
    jobs(&mut gui, dir.path());
}

fn history(gui: &mut Gui, path: &std::path::Path) {
    use crate::edits;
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
    press(gui, "Fit again");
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
        edits::after(s, before, false);
        undo(gui);
        assert_eq!(gui.state().state.rois, old);
        redo(gui);
        assert_eq!(gui.state().state.rois, next);
    }
    let s = &mut gui.state_mut().state;
    let single = s.pixel_fit_result.as_ref().unwrap().report.clone().unwrap();
    s.target = Selection::Map;
    guided::analyze::run(s, Selection::Map);
    s.temperature_k += 1.;
    s.settings_changed();
    assert!(s.is_fitting);
    settle(gui);
    let s = &mut gui.state_mut().state;
    assert!(s.spatial_result.is_some(), "{}", s.notices.latest.detail);
    assert_eq!(edits::stale(s), Some("Temperature"));
    s.temperature_k -= 1.;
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
            ("Temperature", |s| s.temperature_k += 2.),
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
    s.map_cursor = Some((0, 0));
    s.temperature_k += 1.;
    gui.run_steps(3);
    press(gui, "Fit again");
    assert_eq!(edits::stale(&gui.state().state), None);
    let s = &mut gui.state_mut().state;
    let original = s.sample_data.clone().unwrap();
    crate::project::load_project_from_path(s, path);
    gui.run_steps(2);
    gui.get_by_label("Open single-pixel.h5 and discard the unsaved project and results?");
    press(gui, "Cancel");
    assert!(gui.state().state.unsaved);
    edits::replace(
        &mut gui.state_mut().state,
        "change input kind".into(),
        |s| s.invalidate_results(),
    );
    gui.run_steps(2);
    gui.get_by_label_contains("change input kind?");
    press(gui, "Cancel");
    assert!(Arc::ptr_eq(
        &original,
        gui.state().state.sample_data.as_ref().unwrap()
    ));
    press(gui, "Forward model");
    press(gui, "Copy from Set up");
    gui.get_by_label("Apply to Set up").click_accesskit();
    gui.run_steps(2);
    gui.get_by_label("Replace the isotope list and pulse settings in Set up?");
    press(gui, "Cancel");
    assert!(gui.state().state.has_results());
    for dirty in [false, true] {
        gui.state_mut().state.unsaved = dirty;
        gui.input_mut()
            .viewports
            .get_mut(&egui::ViewportId::ROOT)
            .unwrap()
            .events
            .push(egui::ViewportEvent::Close);
        gui.run_steps(2);
        assert_eq!(gui.query_by_label("Discard").is_some(), dirty);
        if dirty {
            press(gui, "Cancel");
        }
        assert!(!gui.state().state.allow_close);
    }
}

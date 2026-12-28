use super::*;
use nereids_core::units::EnergyScale;

pub(super) fn blank_geometry(source: &Gui) {
    let check = |gui: &Gui, page, fitted| {
        assert_eq!(gui.state().state.guided_step, page);
        gui.ctx.data(|d| {
            let (markers, _): ([Option<f64>; 2], Option<nereids_analysis::Geometry>) =
                d.get_temp(egui::Id::new("spectrum markers")).unwrap();
            let (_, _, curve): (f64, usize, bool) =
                d.get_temp(egui::Id::new("spectrum grid")).unwrap();
            assert_eq!(curve, fitted);
            assert_eq!(
                markers,
                [Some(1.75), Some(4.25)],
                "{page:?} {:?}",
                gui.state().state.geometry
            );
        });
    };
    for (path, origin) in [(None, None), (Some(10.), None), (None, Some(2.))] {
        for map in [false, true] {
            let mut gui = start();
            let s = &mut gui.state_mut().state;
            *s = crate::jobs::snapshot(&source.state().state)();
            s.geometry.flight_path_m = path;
            s.geometry.time_zero_us = origin;
            s.fit_energy_range = Some((1.75, 4.25));
            gui.run_steps(3);
            check(&gui, GuidedStep::Analyze, false);
            if map {
                launch_map(&mut gui);
                feedback::settle(&mut gui);
                assert!(crate::guided::analyze::map_pixel(&gui.state().state, 0, 0).is_some());
            } else {
                press(&mut gui, "Fit pixel");
            }
            check(&gui, GuidedStep::Results, true);
            step(&mut gui, GuidedStep::Analyze);
            check(&gui, GuidedStep::Analyze, true);
        }
    }
}

fn load(gui: &mut Gui, root: &Path, energy: bool, path: f64) {
    let sample = root.join("transmission.tif");
    step(gui, GuidedStep::Load);
    pick(gui, "Choose sample", &sample);
    press(gui, "Replace");
    pick(gui, "Spectrum file", &root.join("edges.txt"));
    pick(gui, "Supply uncertainties", &root.join("uncertainty.tif"));
    if energy {
        activate(gui, Role::RadioButton, "Energy (eV)");
    }
    step(gui, GuidedStep::Configure);
    if gui.state().state.calibration.is_none() || energy {
        if gui.state().state.calibration.is_some() {
            gui.get_by_label("Geometry used for the file’s energies");
        }
        number(gui, "Flight path", path);
        number(gui, "Time origin", fixture::T0_US);
    }
    step(gui, GuidedStep::Normalize);
    press(gui, "Prepare transmission");
    step(gui, GuidedStep::Analyze);
    set_temperature(gui, fixture::TEMPERATURE_K);
}

fn replace_axis(gui: &Gui, root: &Path, reference: bool) {
    let source = &gui.state().state;
    let new_axis = root.join("different.txt");
    let text = source
        .axis
        .values
        .iter()
        .map(|v| format!("{}\n", v * 1.01))
        .collect::<String>();
    std::fs::write(&new_axis, &text).unwrap();
    for action in ["Spectrum file", "Choose sample", "Reload files", "Units"] {
        let mut test = start();
        test.state_mut().state = crate::jobs::snapshot(source)();
        test.state_mut().state.file_dialogs.test_picks = Some(Default::default());
        test.run_steps(3);
        step(&mut test, GuidedStep::Load);
        if action == "Units" {
            let (a, b) = if source.axis.unit == nereids_analysis::SpectrumUnit::EnergyEv {
                (q::TIME_AXIS, q::ENERGY_AXIS)
            } else {
                (q::ENERGY_AXIS, q::TIME_AXIS)
            };
            crate::edits::checkpoint(&mut test.state_mut().state);
            activate(&mut test, Role::RadioButton, a);
            for redo in [false, true] {
                crate::edits::undo(&mut test.state_mut().state, redo);
                assert_eq!(test.state().state.calibration.is_none(), reference);
            }
            activate(&mut test, Role::RadioButton, b);
        } else if action == "Reload files" {
            let path = source.spectrum_path.as_ref().unwrap();
            let old = std::fs::read(path).unwrap();
            std::fs::write(path, &text).unwrap();
            press(&mut test, action);
            press(&mut test, "Replace");
            std::fs::write(path, old).unwrap();
        } else {
            if action == "Choose sample" {
                pick(&mut test, action, source.sample_path.as_ref().unwrap());
                press(&mut test, "Replace");
                assert!(test.state().state.axis.values.is_empty());
                assert!(test.state().state.calibration.is_some());
            } else {
                pick(&mut test, action, &new_axis);
                press(&mut test, "Cancel");
                assert_eq!(test.state().state.axis, source.axis);
                assert!(test.state().state.calibration.is_some());
            }
            pick(&mut test, "Spectrum file", &new_axis);
            if action == "Spectrum file" {
                press(&mut test, "Replace");
            }
        }
        let s = &test.state().state;
        assert_eq!(s.axis.values == source.axis.values, action == "Units");
        assert_eq!(s.calibration.is_none(), reference);
        assert_eq!(
            s.notices
                .active
                .iter()
                .any(|n| n.summary == "Reference calibration cleared."),
            reference
        );
    }
}

fn measure(energy: bool) -> (f64, Vec<f64>) {
    let (mut gui, dir) = ready();
    let write = |name: &str, gui: &Gui, flight_path_m| {
        let scale = EnergyScale {
            flight_path_m,
            t0_us: fixture::T0_US,
        };
        let root = dir.path().join(name);
        std::fs::create_dir(&root).unwrap();
        gallery::write_transmission(&root, gui, energy);
        let edges = (0..=fixture::BINS)
            .map(|i| {
                let v = if energy {
                    scale.energy_ev(fixture::edge(fixture::BINS - i))
                } else {
                    fixture::edge(i)
                };
                format!("{v}\n")
            })
            .collect::<String>();
        std::fs::write(root.join("edges.txt"), edges).unwrap();
        root
    };
    let sample = write("sample", &gui, 23.1);
    replace_pair(&mut gui, dir.path(), "reference.tif", "reference-open.tif");
    let foil = write("foil", &gui, 24.9);
    load(&mut gui, &foil, energy, 24.9);
    reference(&mut gui);
    checkbox(&mut gui, "Calibrate time origin", false);
    checkbox(&mut gui, "Calibrate flight path", true);
    check_calibration_status(&mut gui, "chi-square");
    let calibrated = gui.state().state.geometry.flight_path_m.unwrap();
    if energy {
        number(&mut gui, "Flight path", 24.8);
        assert!(gui.state().state.calibration.is_none());
        number(&mut gui, "Flight path", 24.9);
        check_calibration_status(&mut gui, "chi-square");
    }
    replace_axis(&gui, &foil, true);
    load(&mut gui, &sample, energy, 23.1);
    replace_axis(&gui, &sample, false);
    assert_eq!(gui.state().state.geometry.flight_path_m, Some(calibrated));
    let axis = gui.state().state.axis.clone();
    checkbox(&mut gui, "Limit fit window", true);
    press(&mut gui, "Fit pixel");
    let densities = pixel_fit(&gui).densities.clone();
    let saved = dir.path().join("calibrated.nrd.h5");
    for reopen in [false, true] {
        if reopen {
            press(&mut gui, "Save");
            activate(&mut gui, Role::RadioButton, "Link to source files");
            pick(&mut gui, "Save project", &saved);
            feedback::settle(&mut gui);
            gui = start();
            pick(&mut gui, "Open project", &saved);
        }
        let state = &gui.state().state;
        let r = pixel_fit(&gui).report.as_ref().unwrap();
        assert_eq!(state.axis, axis);
        assert_eq!(r.provenance.axis, axis);
        assert_eq!(
            state.energies.as_deref().unwrap(),
            nereids_analysis::result_energies(&r.provenance).unwrap()
        );
        assert_eq!(
            state.fit_energy_range,
            nereids_analysis::defaults::full_window(state.energies.as_ref().unwrap())
        );
        assert_eq!(r.residuals.values.iter().flatten().count(), fixture::BINS);
        assert_eq!(pixel_fit(&gui).densities, densities);
        gui.get_by_label("Residuals").click_accesskit();
        gui.run_steps(3);
        gui.get_by_label_contains("Root mean square residual");
    }
    step(&mut gui, GuidedStep::Analyze);
    let prior = pixel_fit(&gui).report.clone().unwrap();
    press(&mut gui, "Fit pixel");
    assert!(!std::sync::Arc::ptr_eq(
        &prior,
        pixel_fit(&gui).report.as_ref().unwrap()
    ));
    assert_eq!(pixel_fit(&gui).densities, densities);
    assert!(pixel_fit(&gui).report.as_ref().unwrap().grid.bin_averaged);
    if energy {
        step(&mut gui, GuidedStep::Analyze);
        launch_map(&mut gui);
        feedback::settle_for(&mut gui, Duration::from_secs(20));
        assert!(gui.state().state.spatial_result.is_some());
        shortcut(&mut gui, egui::Modifiers::COMMAND, egui::Key::S);
        feedback::settle(&mut gui);
        gui = start();
        pick(&mut gui, "Open project", &saved);
        step(&mut gui, GuidedStep::Configure);
        if gui.query_by_label("Clear reference calibration").is_none() {
            gui.get_by_label("Calibrate from a reference sample")
                .click_accesskit();
            gui.run_steps(12);
        }
        press(&mut gui, "Clear reference calibration");
        let s = &mut gui.state_mut().state;
        crate::guided::analyze::run::inspect(s, 0, 1).unwrap();
        let replay = crate::guided::analyze::run::map_pixel(s, 0, 1).unwrap();
        assert_eq!(replay.provenance.axis, axis);
        assert_eq!(
            replay.residuals.values.iter().flatten().count(),
            fixture::BINS
        );
    }
    (calibrated, densities)
}

pub(super) fn compare() {
    let (path, time) = measure(false);
    let (corrected, energy) = measure(true);
    assert!((path - corrected).abs() < 1e-7, "{path} {corrected}");
    assert_eq!((time.len(), energy.len()), (2, 2));
    for (a, b) in time.into_iter().zip(energy) {
        assert!((a - b).abs() < a * 1e-6, "{a} {b}");
    }
}

pub(super) fn restored_centres(gui: &mut Gui) {
    use crate::guided::analyze::{Selection, run};
    let state = &mut gui.state_mut().state;
    state.analyze_spectrum_axis = crate::state::SpectrumAxis::EnergyEv;
    state.selected_pixel = Some((0, 0));
    run(state, Selection::Pixel);
    crate::jobs::wait(state);
    assert!(
        state.pixel_fit_result.is_some(),
        "{}",
        state.notices.latest.detail
    );
    let ctx = state.egui_ctx.clone().unwrap();
    for visible in [true, false] {
        let x = &mut gui.state_mut().state.energies.as_mut().unwrap()[0];
        if !visible {
            *x += 0.1;
        }
        let x = *x;
        for step in [GuidedStep::Results, GuidedStep::Analyze] {
            gui.state_mut().state.guided_step = step;
            gui.run_steps(1);
            let grid = ctx
                .data_mut(|d| d.remove_temp::<(f64, usize, bool)>(egui::Id::new("spectrum grid")));
            assert_eq!(grid, Some((x, 4, visible)), "{step:?}");
        }
    }
}

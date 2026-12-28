mod calibrated_axis;
use super::*;
use crate::quantity as q;
use crate::state::FitInput;
use std::path::Path;

fn replace_pair(gui: &mut Gui, directory: &Path, sample: &str, open: &str) {
    step(gui, GuidedStep::Load);
    pick(gui, "Choose sample", &directory.join(sample));
    gui.get_by_label_contains(&format!("load {sample}?"));
    press(gui, "Replace");
    load_beam(gui, directory, open);
}

fn enter_geometry(gui: &mut Gui) {
    step(gui, GuidedStep::Configure);
    number(gui, "Flight path", fixture::PATH_M);
    number(gui, "Time origin", fixture::T0_US);
}

fn load_beam(gui: &mut Gui, directory: &Path, open: &str) {
    pick(gui, "Choose open beam", &directory.join(open));
    pick(gui, "Spectrum file", &directory.join("edges.txt"));
    if gui.state().state.isotope_entries.is_empty() {
        configure(gui);
    } else if gui.state().state.calibration.is_none() {
        enter_geometry(gui);
    }
    let s = &gui.state().state;
    assert!(
        s.sample_data.is_some() && s.open_beam_data.is_some() && !s.load_error,
        "{}",
        s.notices.latest.detail
    );
    step(gui, GuidedStep::Normalize);
    number(gui, "Exposure ratio", 1.);
    press(gui, "Normalize");
    assert_eq!(
        gui.state().state.notices.latest.detail,
        "Normalization complete"
    );
    step(gui, GuidedStep::Analyze);
    set_temperature(gui, fixture::TEMPERATURE_K);
}

fn load_transmission(gui: &mut Gui, root: &Path) {
    gallery::transmission(root, gui);
    step(gui, GuidedStep::Load);
    pick(gui, "Choose sample", &root.join("transmission.tif"));
    press(gui, "Replace");
    pick(gui, "Spectrum file", &root.join("edges.txt"));
    pick(gui, "Supply uncertainties", &root.join("uncertainty.tif"));
    if gui.state().state.calibration.is_none() {
        enter_geometry(gui);
    }
    step(gui, GuidedStep::Normalize);
    press(gui, "Prepare transmission");
    step(gui, GuidedStep::Analyze);
    gui.get_by_label(q::FIT_DIRECT);
    set_temperature(gui, fixture::TEMPERATURE_K);
}

pub(super) fn set_temperature(gui: &mut Gui, value: f64) {
    let menu = By::new().role(Role::Button).label(q::TEMPERATURE.name);
    let compact = gui.query(menu.clone()).is_some();
    if compact {
        press(gui, q::TEMPERATURE.name);
    }
    number(gui, q::TEMPERATURE.name, value);
    if compact {
        shortcut(gui, egui::Modifiers::NONE, egui::Key::Escape);
        assert!(
            gui.get(menu)
                .value()
                .unwrap()
                .starts_with(&format!("{value} K"))
        );
    }
    assert_eq!(gui.state().state.temperature_k, Some(value));
}

pub(super) fn ready() -> (Gui, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    fixture::generate(dir.path());
    let mut gui = start();

    step(&mut gui, GuidedStep::Load);
    pick(&mut gui, "Choose sample", &dir.path().join("sample.tif"));
    load_beam(&mut gui, dir.path(), "open.tif");
    (gui, dir)
}

fn fit(gui: &mut Gui, button: &str, truth: [f64; 2], limit: Duration) {
    let start = Instant::now();
    gui.get(By::new().role(Role::Button).label(button))
        .click_accesskit();
    gui.run_steps(2);
    super::feedback::settle_for(gui, limit);
    assert!(start.elapsed() < limit, "fit {button} exceeded {limit:?}");
    let state = &gui.state().state;
    let fit = pixel_fit(gui);
    assert!(
        state.last_fit_feedback.as_ref().unwrap().success,
        "{}",
        state.notices.latest.detail
    );
    assert_eq!(fit.densities.len(), 2);
    let reason = fit.termination.unwrap();
    let grid = fit.grid.unwrap();
    for ((&density, &error), expected) in fit
        .densities
        .iter()
        .zip(fit.uncertainties.as_ref().unwrap())
        .zip(truth)
    {
        assert!(error.is_finite() && error > 0.);
        assert!((density - expected).abs() <= 3. * error);
    }
    assert_eq!(state.guided_step, GuidedStep::Results);
    gui.get_by_label(reason);
    check_grid(gui, grid);
    step(gui, GuidedStep::Analyze);
}

pub(super) fn check_grid(gui: &Gui, grid: crate::fit_display::GridDiagnostics) {
    gui.get_by_label("Bin-averaged prediction");
    gui.get_by_label(&format!("Grid refinement level: {}", grid.level));
    gui.get_by_label(&format!(
        "Largest normalized grid change: {} (limit 0.1)",
        crate::quantity::NUMBER.value(grid.max_shift.unwrap())
    ));
}

pub(super) fn region(gui: &mut Gui) {
    let label = match gui.state().state.fit_input {
        FitInput::RawCounts => "Sample counts at the selected time bin",
        FitInput::NormalizedTransmission => "Transmission at the selected time bin",
    };
    let rect = gui.get(By::new().role(Role::Button).label(label)).rect();
    let at = |x, y| rect.min + egui::vec2(x * rect.width(), y * rect.height());
    let a = at(0.12, 0.2);
    let b = at(0.38, 0.6);
    for (pos, pressed) in [
        (a, None),
        (a, Some(true)),
        (a + egui::vec2(8., 0.), None),
        (b, None),
        (b, Some(false)),
    ] {
        let input = gui.input_mut();
        input.modifiers = egui::Modifiers::SHIFT;
        input.events.push(match pressed {
            Some(pressed) => egui::Event::PointerButton {
                pos,
                pressed,
                button: egui::PointerButton::Primary,
                modifiers: egui::Modifiers::SHIFT,
            },
            None => egui::Event::PointerMoved(pos),
        });
        gui.step();
    }
    gui.input_mut().modifiers = egui::Modifiers::NONE;
    gui.step();
    let roi = gui.state().state.rois.last().unwrap();
    assert!(roi.x_end <= 8 && roi.x_start < roi.x_end && roi.y_start < roi.y_end);
}

#[test]
#[ignore = "slow: physical two-isotope region fit and GUI round trip"]
fn transmission_region_on_measured_edges() {
    let (mut gui, dir) = ready();
    load_transmission(&mut gui, dir.path());
    assert_eq!(
        gui.state().state.fit_input,
        FitInput::NormalizedTransmission
    );
    region(&mut gui);
    fit(
        &mut gui,
        "Fit region",
        fixture::THIN,
        Duration::from_secs(2),
    );
}

fn advanced(gui: &mut Gui) {
    if !gui.state().state.expert {
        activate(gui, Role::CheckBox, "Expert");
    }
}

fn launch_map(gui: &mut Gui) {
    feedback::settle(gui);
    step(gui, GuidedStep::Analyze);
    if gui.state().state.target != crate::guided::analyze::Selection::Map {
        combo(gui, "Fit target", "Map");
    }
    press(gui, "Fit map");
}

fn reference(gui: &mut Gui) {
    step(gui, GuidedStep::Configure);
    if gui.query_by_label("Calibrate reference").is_none() {
        gui.get_by_label("Calibrate from a reference sample")
            .click_accesskit();
        gui.run_steps(12);
    }
    if gui.query_by_label("Use center pixel").is_some() {
        press(gui, "Use center pixel");
    }
    let temperature = "Reference free-gas effective temperature";
    number(gui, temperature, fixture::TEMPERATURE_K);
    let groups = gui.state().state.reference_groups.clone();
    assert_eq!(groups.len(), fixture::REFERENCE.len());
    for (group, density) in groups.iter().zip(fixture::REFERENCE) {
        number(gui, &group.name, density);
    }
}

fn map(gui: &mut Gui, cancel: bool) {
    use crate::guided::analyze::{map_pixel, selected_pixel_fit_result_for_overlay as overlay};
    use std::sync::Arc;
    let initial = &gui.state().state;
    let single = pixel_fit(gui).report.clone().unwrap();
    let counts = initial.counts_pixel.clone();
    let region = !initial.rois.is_empty();
    if !gui.state().state.rois.is_empty() {
        press(gui, "Clear regions");
    }
    if cancel {
        let s = &mut gui.state_mut().state;
        crate::jobs::start(s, crate::notice::Operation::Inspect, |_| {});
        assert!(crate::jobs::cancel(s));
        feedback::settle(gui);
    }
    launch_map(gui);
    if cancel {
        assert!(gui.state().state.is_fitting);
        let started = Instant::now();
        while gui.state().state.progress.done() == 0 {
            assert!(started.elapsed() < Duration::from_secs(20));
            std::thread::sleep(Duration::from_millis(1));
        }
        press(gui, "Cancel");
        assert!(!gui.state().state.is_fitting);
        assert_eq!(
            gui.state().state.notices.latest.detail,
            "Spatial mapping cancelled."
        );
        feedback::settle(gui);
        let state = &gui.state().state;
        assert!(state.spatial_result.is_none());
        assert_eq!(state.notices.latest.detail, "Spatial mapping cancelled.");
        launch_map(gui);
        press(gui, "Cancel");
        assert!(!gui.state().state.is_fitting);
        launch_map(gui);
    }
    feedback::settle_for(gui, Duration::from_secs(20));
    let state = &gui.state().state;
    let results = state
        .spatial_result
        .as_ref()
        .unwrap_or_else(|| panic!("{}", state.notices.latest.detail));
    assert_eq!(state.guided_step, GuidedStep::Results);
    assert_eq!(results.n_total, fixture::SIDE * fixture::SIDE);
    assert_eq!(results.n_converged, results.n_total);
    assert!(!results.partial());
    assert!(state.inspecting_map());
    assert!(!state.paused.contains(&crate::notice::Operation::Inspect));
    assert_eq!(crate::edits::stale(state), None);
    assert!(Arc::ptr_eq(
        &single,
        pixel_fit(gui).report.as_ref().unwrap()
    ));
    assert_eq!(state.counts_pixel.is_some(), counts.is_some());
    if let Some(counts) = counts {
        assert!(Arc::ptr_eq(&counts, state.counts_pixel.as_ref().unwrap()));
    }
    let selected = state.display_pixel().unwrap();
    let replay = map_pixel(state, selected.0, selected.1).unwrap();
    let displayed = |gui: &Gui| {
        overlay(&gui.state().state, selected.0, selected.1)
            .unwrap()
            .report
            .unwrap()
    };
    assert!(!Arc::ptr_eq(&single, &replay));
    assert!(Arc::ptr_eq(&displayed(gui), &replay));
    let grid = results.grid[selected].unwrap();
    let selected_reason = crate::guided::analyze::selected_pixel_fit_result_for_overlay(
        state, selected.0, selected.1,
    )
    .unwrap()
    .termination
    .unwrap();
    let mut pulls = [Vec::new(), Vec::new()];
    let mut worst: f64 = 0.;
    let mut outliers = [0; 2];
    let mut worst_pixel = (0, 0, 0, 0., 0.);
    for ((y, x), &converged) in results.converged_map.indexed_iter() {
        assert!(converged);
        let truth = if x < fixture::SIDE / 2 {
            fixture::THIN
        } else {
            fixture::THICK
        };
        for (i, expected) in truth.into_iter().enumerate() {
            let v = results.density_plane(i, false).unwrap()[[y, x]];
            let e = results.density_plane(i, true).unwrap()[[y, x]];
            assert!(e.is_finite() && e > 0. && v.is_finite());
            let pull = (v - expected) / e;
            pulls[i].push(pull);
            let z = pull.abs();
            if z > 3. {
                outliers[i] += 1;
            }
            if z > worst {
                worst = z;
                worst_pixel = (x, y, i, v, e);
            }
        }
    }
    let moments = pulls.map(|p| {
        let n = p.len() as f64;
        let mean = p.iter().sum::<f64>() / n;
        let sd = (p.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.)).sqrt();
        (mean, sd)
    });
    let expected_means = match state.fit_input {
        // Count ratios correlate with inverse variances computed from the same counts.
        FitInput::NormalizedTransmission => fixture::transmission_mean_pulls(),
        FitInput::RawCounts => [0.; 2],
    };
    let densities = (0..results.density_count())
        .map(|i| results.density_plane(i, false).unwrap().clone())
        .collect::<Vec<_>>();
    let errors = (0..results.density_count())
        .map(|i| results.density_plane(i, true).unwrap().clone())
        .collect::<Vec<_>>();
    assert_eq!(gui.state().state.guided_step, GuidedStep::Results);
    gui.get_by_label(selected_reason);
    check_grid(gui, grid);
    combo(gui, "View", "Single fit");
    assert!(Arc::ptr_eq(&displayed(gui), &single));
    assert_eq!(
        crate::edits::stale(&gui.state().state),
        region.then_some("Regions")
    );
    if region {
        gui.get_by_label("Regions changed since this fit.");
    }
    combo(gui, "View", "Map");
    assert!(Arc::ptr_eq(&displayed(gui), &replay));
    assert_eq!(crate::edits::stale(&gui.state().state), None);

    let dir = tempfile::tempdir().unwrap();
    let saved = dir.path().join("map.nrd.h5");
    save(gui, &saved);
    let mut fresh = start();
    pick(&mut fresh, "Open project", &saved);
    let restored = fresh.state().state.spatial_result.as_ref().unwrap();
    assert_eq!(restored.density_count(), densities.len());
    for (i, (density, error)) in densities.iter().zip(&errors).enumerate() {
        assert_eq!(restored.density_plane(i, false), Some(density));
        assert_eq!(restored.density_plane(i, true), Some(error));
    }
    let n = (fixture::SIDE * fixture::SIDE) as f64;
    for (((mean, sd), tails), expected) in moments.into_iter().zip(outliers).zip(expected_means) {
        assert!(
            (mean - expected).abs() <= 3. / n.sqrt(),
            "Mean pull {mean} differs from {expected} by over three standard errors."
        );
        assert!(
            (0.85..=1.15).contains(&sd),
            "pull dispersion must agree with unit Gaussian scale within 15%: {sd}"
        );
        assert!(
            tails <= 4,
            "99.9th percentile of Binomial(256, 0.0027) is four two-sided three-sigma exceedances: {tails}"
        );
    }
    assert!(
        worst <= 5.,
        "five-sigma guard against an extreme individual error: {worst} at {worst_pixel:?}"
    );
}

#[test]
#[ignore = "slow: 256 transmission fits with map cancellation, restart and project round trip"]
fn transmission_map_cancel_and_restart() {
    let (mut gui, dir) = ready();
    load_transmission(&mut gui, dir.path());
    fit(
        &mut gui,
        "Fit pixel",
        fixture::THICK,
        Duration::from_secs(20),
    );
    map(&mut gui, true);
}

#[test]
#[ignore = "slow: 256 Poisson fits and project round trip"]
fn counts_pixel_region_and_map() {
    let (mut gui, _dir) = ready();
    fit(
        &mut gui,
        "Fit pixel",
        fixture::THICK,
        Duration::from_secs(20),
    );
    region(&mut gui);
    fit(
        &mut gui,
        "Fit region",
        fixture::THIN,
        Duration::from_secs(20),
    );
    map(&mut gui, false);
}

#[test]
#[ignore = "slow: free-temperature transmission region fit and independent panels"]
fn panel_settings_and_region_temperature() {
    let (mut counts, _dir) = ready();
    let mut gui = open_transmission(&counts);
    advanced(&mut gui);
    activate(&mut gui, Role::CheckBox, q::FIT_TEMPERATURE);
    advanced(&mut counts);
    assert!(!counts.state().state.fit_temperature);
    assert!(gui.state().state.fit_temperature);
    region_temperature(&mut gui);
}

#[test]
#[ignore = "slow: free-temperature Poisson region fit and GUI round trip"]
fn counts_region_temperature() {
    let (mut gui, _dir) = ready();
    advanced(&mut gui);
    activate(&mut gui, Role::CheckBox, q::FIT_TEMPERATURE);
    region_temperature(&mut gui);
}

fn region_temperature(gui: &mut Gui) {
    region(gui);
    fit(gui, "Fit region", fixture::THIN, Duration::from_secs(20));
    let fit = gui.state().state.pixel_fit_result.as_ref().unwrap();
    let value = fit.temperature_k.unwrap();
    let error = fit.temperature_k_unc.unwrap();
    assert!(
        error.is_finite() && error > 0. && (value - fixture::TEMPERATURE_K).abs() <= 3. * error
    );
}

fn checkbox(gui: &mut Gui, label: &str, checked: bool) {
    let node = gui.get(By::new().role(Role::CheckBox).label(label));
    if node.accesskit_node().toggled() != Some(egui::accesskit::Toggled::from(checked)) {
        node.click_accesskit();
        gui.run_steps(2);
    }
}

#[test]
#[ignore = "slow: two constrained reference fits and calibrated count and transmission fits"]
fn reference_calibration_in_both_panels() {
    calibrated_axis::compare();
    use nereids_physics::calibration::CalibrationRole;
    let (mut gui, dir) = ready();
    replace_pair(&mut gui, dir.path(), "reference.tif", "reference-open.tif");
    load_transmission(&mut gui, dir.path());
    reference(&mut gui);
    for (time, role, truth) in [
        (true, CalibrationRole::TimeZero, fixture::T0_US),
        (false, CalibrationRole::FlightPath, fixture::PATH_M),
    ] {
        checkbox(&mut gui, "Calibrate time origin", time);
        checkbox(&mut gui, "Calibrate flight path", !time);
        let before = gui.state().state.geometry;
        check_calibration_status(&mut gui, "chi-square");
        let state = &gui.state().state;
        let calibration = state.calibration.as_ref().unwrap();
        assert_eq!(
            state.geometry.time_zero_us,
            Some(calibration.energy_scale.t0_us)
        );
        assert_eq!(
            state.geometry.flight_path_m,
            Some(calibration.energy_scale.flight_path_m)
        );
        let index = calibration
            .covariance_roles
            .iter()
            .position(|r| *r == role)
            .unwrap();
        let error = calibration.covariance[index][index].unwrap().sqrt();
        let estimate = calibration.values[index];
        assert!(
            error.is_finite() && error > 0. && (estimate - truth).abs() <= 3. * error,
            "{role:?} gave {estimate} ± {error} for truth {truth}. Three standard errors cover about 99.7% of Gaussian draws."
        );
        let (label, unit) = if time {
            ("Time origin", "µs")
        } else {
            ("Flight path", "m")
        };
        gui.get_by_label(&format!(
            "{label}: {} {unit}",
            crate::quantity::for_unit(unit).estimate(estimate, Some(error))
        ));
        if time {
            assert_eq!(calibration.energy_scale.flight_path_m, fixture::PATH_M);
        } else {
            assert_eq!(calibration.energy_scale.t0_us, fixture::T0_US);
        }
        crate::guided::load::tests::calibrated_projects(dir.path(), state);
        let calibrated = crate::project_calibration::save(calibration);
        replace_pair(&mut gui, dir.path(), "sample.tif", "open.tif");
        let mut tx = open_transmission(&gui);
        advanced(&mut tx);
        for gui in [&mut tx, &mut gui] {
            assert_eq!(
                crate::project_calibration::save(gui.state().state.calibration.as_ref().unwrap()),
                calibrated
            );
            fit(gui, "Fit pixel", fixture::THICK, Duration::from_secs(20));
        }
        if time {
            replace_pair(&mut gui, dir.path(), "reference.tif", "reference-open.tif");
            load_transmission(&mut gui, dir.path());
            reference(&mut gui);
            press(&mut gui, "Clear reference calibration");
            assert_eq!(gui.state().state.geometry, Default::default());
            enter_geometry(&mut gui);
            assert_eq!(gui.state().state.geometry, before);
        }
    }
    let saved_calibration =
        crate::project_calibration::save(gui.state().state.calibration.as_ref().unwrap());
    let saved = dir.path().join("calibrated.nrd.h5");
    save(&mut gui, &saved);
    let prior = &gui.state().state;
    let transmission = prior.transmission_settings.clone();
    let counts = crate::panel_settings::counts(prior);
    let densities = prior.pixel_fit_result.as_ref().unwrap().densities.clone();
    drop(gui);
    let mut fresh = start();
    pick(&mut fresh, "Open project", &saved);
    let state = &fresh.state().state;
    assert_eq!(
        crate::project_calibration::save(state.calibration.as_ref().unwrap()),
        saved_calibration
    );
    assert_eq!(state.transmission_settings, transmission);
    assert_eq!(state.counts_settings, counts);
    assert_eq!(
        state.pixel_fit_result.as_ref().unwrap().densities,
        densities
    );
    let root = dir.path();
    replace_pair(&mut fresh, root, "reference.tif", "reference-open.tif");
    region(&mut fresh);
    fresh.get_by_label(q::FIT_PAIRED);
    reference(&mut fresh);
    press(&mut fresh, "Clear reference calibration");
    assert_eq!(fresh.state().state.geometry, Default::default());
    enter_geometry(&mut fresh);
    checkbox(&mut fresh, "Calibrate time origin", true);
    checkbox(&mut fresh, "Calibrate flight path", false);
    check_calibration_status(&mut fresh, "deviance");
    fresh.get_by_label_contains("Calibrated · Region y:");
}

fn check_calibration_status(gui: &mut Gui, label: &str) {
    use nereids_analysis::Statistic as FitStatistic;
    let (_, quality) = crate::guided::analyze::calibrate_reference(&gui.state().state).unwrap();
    let value = match quality.statistic {
        FitStatistic::ChiSquare(x) | FitStatistic::Deviance(x) => x,
    };
    let warning = crate::notice::Action::Calibration;
    let notices = &mut gui.state_mut().state.notices;
    notices.warn("Old calibration", "Undetermined".into(), warning);
    gui.run_steps(3);
    let before = Instant::now();
    gui.get_by_label("Calibrate reference").click_accesskit();
    feedback::settle_for(gui, Duration::from_secs(20));
    assert!(before.elapsed() < Duration::from_secs(20));
    let notices = &gui.state().state.notices;
    assert!(notices.active.iter().all(|n| n.action != Some(warning)));
    let message = notices
        .latest
        .detail
        .strip_prefix("Reference calibration applied with ")
        .unwrap();
    assert_eq!(
        message,
        format!(
            "{label} {} for {} degrees of freedom.",
            crate::quantity::QUALITY.value(value),
            quality.degrees_of_freedom
        )
    );
}

pub(super) fn zero_open_beam_map(gui: &mut Gui) {
    step(gui, GuidedStep::Analyze);
    let s = &mut gui.state_mut().state;
    s.sample_data = Some(std::sync::Arc::new(ndarray::Array3::from_elem(
        (16, 1, 2),
        50.,
    )));
    let mut open = ndarray::Array3::from_elem((16, 1, 2), 100.);
    open[[7, 0, 1]] = 0.;
    s.open_beam_data = Some(std::sync::Arc::new(open));
    s.rois.clear();
    crate::guided::normalize::normalize_data(s);
    assert_eq!(
        s.normalized.as_ref().unwrap().uncertainty[[7, 0, 1]],
        f64::INFINITY
    );
    *gui = open_transmission(gui);
    launch_map(gui);
    feedback::settle(gui);
    let maps = gui.state().state.spatial_result.as_ref().unwrap();
    assert_eq!(maps.n_converged, 2, "{:?}", maps.warnings);
    for &density in maps.density_plane(0, false).unwrap() {
        assert!((density - std::f64::consts::LN_2).abs() < 1e-5);
    }
    assert!(
        maps.density_plane(0, true).unwrap()[[0, 1]] > maps.density_plane(0, true).unwrap()[[0, 0]]
    );
    let previous = maps.report.clone().unwrap();
    let mut empty = (*previous).clone();
    empty.complete = false;
    empty.estimates.clear();
    empty.names.clear();
    empty.status.fill(nereids_analysis::UNVISITED);
    empty.status_counts = [("unvisited".into(), 2)].into();
    let empty = crate::fit_display::MapDisplay::from_report(empty.into());
    step(gui, GuidedStep::Analyze);
    for escape in [true, false] {
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        let state = &mut gui.state_mut().state;
        let (started, ready) = std::sync::mpsc::channel();
        crate::jobs::start(state, crate::notice::Operation::Map, move |_| {
            started.send(()).unwrap();
            let _ = rx.recv_timeout(Duration::from_secs(1));
        });
        ready.recv().unwrap();
        gui.step();
        if escape {
            shortcut(gui, egui::Modifiers::NONE, egui::Key::Escape);
        } else {
            gui.get_by_label("Cancel").click_accesskit();
            gui.step();
        }
        assert!(!gui.state().state.is_fitting);
        gui.run_steps(2);
        super::configuration::map_disabled(gui, true);
        drop(tx);
        feedback::settle(gui);
        let state = &gui.state().state;
        assert_eq!(state.notices.latest.detail, "Spatial mapping cancelled.");
        assert!(state.job.is_none());
        assert!(state.progress.stopped());
        super::configuration::map_disabled(gui, false);
        let kept = state.spatial_result.as_ref().unwrap();
        assert_eq!(kept.n_converged, 2);
        assert!(std::sync::Arc::ptr_eq(
            &previous,
            kept.report.as_ref().unwrap()
        ));
    }
    gui.state_mut().state.spatial_result = Some(empty.0.into());
    step(gui, GuidedStep::Results);
    gui.get_by_label("Unfitted");
    press(gui, "Previous step");
    gui.get(
        By::new()
            .role(Role::Button)
            .label("Transmission at the selected time bin"),
    );
    press(gui, "Fit map");
    feedback::settle(gui);
    let state = &gui.state().state;
    assert_eq!(state.guided_step, GuidedStep::Results);
    let restarted = state.spatial_result.as_ref().unwrap();
    assert!(!restarted.partial());
    assert_eq!(restarted.n_converged, 2);
    assert!(restarted.density_plane(0, false).is_some());
    gui.get_by_label("Density (atoms/barn)");
    super::zoom::loading(state);
}

pub(super) fn energy_axis_without_path(gui: &mut Gui, dir: &Path) {
    use tiff::encoder::{TiffEncoder, colortype::Gray32Float};
    let sample = dir.join("transmission.tif");
    let axis = dir.join("energy.txt");
    {
        let mut stack = TiffEncoder::new(std::fs::File::create(&sample).unwrap()).unwrap();
        for _ in 0..4 {
            stack.write_image::<Gray32Float>(1, 1, &[0.5]).unwrap();
        }
    }
    std::fs::write(&axis, (1..=5).map(|i| format!("{i}\n")).collect::<String>()).unwrap();
    let temp = tempfile::tempdir().unwrap();
    let project = copy_fixture(temp.path(), "single-pixel.h5");
    pick(gui, "Open project", &project);
    gui.get_by_label_contains("discard the unsaved project and results?");
    press(gui, "Replace");
    step(gui, GuidedStep::Configure);
    number(gui, "Flight path", 0.);
    step(gui, GuidedStep::Load);
    pick(gui, "Choose sample", &sample);
    gui.get_by_label_contains("load transmission.tif?");
    press(gui, "Replace");
    pick(gui, "Spectrum file", &axis);
    checkbox(
        gui,
        "Unweighted (scale errors by residual standard deviation)",
        true,
    );
    press(gui, "Continue to Set up");
    assert!(
        gui.state()
            .state
            .fit_path_requirement()
            .unwrap()
            .contains("measured times")
    );
    step(gui, GuidedStep::Load);
    activate(gui, Role::RadioButton, "Energy (eV)");
    press(gui, "Continue to Set up");
    combo(gui, "Family", "None");
    press(gui, "Continue to Normalize");
    press(gui, "Prepare transmission");
    let s = &gui.state().state;
    assert!(s.preparation_error.is_none());
    let scale = nereids_core::units::EnergyScale::nominal(1.);
    assert_eq!(
        s.energies.as_ref().unwrap()[0],
        scale.energy_ev(scale.tof_us(1.).midpoint(scale.tof_us(2.)))
    );
    let linked = dir.join("linked.nrd.h5");
    let mut snapshot = crate::project::snapshot_from_state(s);
    assert_eq!(snapshot.spectrum_values, Some(vec![1., 2., 3., 4., 5.]));
    for has_axis in [true, false] {
        nereids_io::project::save_project(&linked, &snapshot).unwrap();
        let mut restored = start();
        pick(&mut restored, "Open project", &linked);
        step(&mut restored, GuidedStep::Load);
        let state = &restored.state().state;
        assert!(state.spectrum_path.is_some());
        assert_eq!(state.spectrum_values(), snapshot.spectrum_values.as_ref());
        let edges = restored.query_by_label("5 bin edges from 1 to 5 eV");
        assert_eq!(edges.is_some(), has_axis);
        assert!(
            restored
                .query_by_label_contains("microseconds for a plain list")
                .is_none()
        );
        if !has_axis {
            calibrated_axis::restored_centres(&mut restored);
        }
        snapshot.spectrum_values = None;
    }
    step(gui, GuidedStep::Analyze);
    calibrated_axis::blank_geometry(gui);
    press(gui, "Fit pixel");
    let state = &gui.state().state;
    let fit = state.pixel_fit_result.as_ref().unwrap();
    assert!(fit.converged && (fit.densities[0] - std::f64::consts::LN_2).abs() < 1e-5);
    assert!(fit.energy_scale_flight_path_m.is_none());
    assert!(
        fit.report
            .as_ref()
            .map(|r| r.predicted.as_slice())
            .unwrap()
            .iter()
            .all(|v| (v - 0.5).abs() < 1e-5)
    );
    step(gui, GuidedStep::Analyze);
    advanced(gui);
    activate(gui, Role::CheckBox, "Fit energy scale");
    assert!(
        gui.state()
            .state
            .fit_path_requirement()
            .unwrap()
            .contains("fit the energy scale")
    );
    activate(gui, Role::CheckBox, "Fit energy scale");
    step(gui, GuidedStep::Configure);
    combo(gui, "Family", "Gaussian");
    assert_eq!(
        gui.state().state.fit_path_requirement(),
        Some(crate::state::BROADENING_PATH_REQUIRED)
    );
}

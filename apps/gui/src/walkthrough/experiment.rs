use super::*;
use crate::quantity as q;
use crate::state::FitInput;
use std::path::Path;

fn replace_pair(gui: &mut Gui, directory: &Path, sample: &str, open: &str) {
    step(gui, GuidedStep::Load);
    pick(gui, "Choose sample", &directory.join(sample));
    gui.get_by_label_contains(&format!("load {sample}?"));
    press(gui, "Replace");
    press(gui, "Sample counts");
    load_beam(gui, directory, open);
}

fn load_beam(gui: &mut Gui, directory: &Path, open: &str) {
    pick(gui, "Choose open beam", &directory.join(open));
    configuration::axis(gui, &directory.join("edges.txt"));
    if gui.state().state.isotope_entries.is_empty() {
        configure(gui);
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
    let restore = supply(gui);
    set_temperature(gui, fixture::TEMPERATURE_K);
    restore(&mut gui.state_mut().state);
    gui.run_steps(2);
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
    configuration::counts(&mut gui, "Choose sample", &dir.path().join("sample.tif"));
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
    let fit = state
        .pixel_fit_result
        .as_ref()
        .unwrap_or_else(|| panic!("{}", state.notices.latest.detail));
    assert!(
        state.last_fit_feedback.as_ref().unwrap().success,
        "{}",
        state.notices.latest.detail
    );
    assert_eq!(fit.densities.len(), 2);
    eprintln!(
        "densities {:?}, uncertainties {:?}, {}",
        fit.densities, fit.uncertainties, state.notices.latest.detail
    );
    let reason = fit.termination.unwrap();
    let grid = fit.grid.unwrap();
    eprintln!("Prediction grid {grid:?}");
    let temperature = fit.temperature_k.zip(fit.temperature_k_unc);
    if let Some((t, e)) = temperature {
        eprintln!("Temperature {t} ± {e} K");
    }
    for ((&density, &error), expected) in fit
        .densities
        .iter()
        .zip(fit.uncertainties.as_ref().unwrap())
        .zip(truth)
    {
        eprintln!(
            "{:?}, {button}: {density} ± {error} vs {expected}, {:?}, {:?}",
            state.fit_input,
            fit.termination,
            start.elapsed()
        );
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
        "Largest grid shift: {} standard errors",
        crate::quantity::NUMBER.value(grid.max_shift.unwrap())
    ));
}

pub(super) fn region(gui: &mut Gui) {
    let start = Instant::now();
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
    eprintln!("Region selection: {:?}", start.elapsed());
    let roi = gui.state().state.rois.last().unwrap();
    assert!(roi.x_end <= 8 && roi.x_start < roi.x_end && roi.y_start < roi.y_end);
}

#[test]
#[ignore = "slow: physical two-isotope region fit and GUI round trip"]
fn transmission_region_on_measured_edges() {
    let (mut gui, _dir) = ready();
    let _restore = supply(&mut gui);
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
    if gui.query_by_label("Calibrate reference pixel").is_none() {
        gui.get_by_label("Calibrate from a reference sample")
            .click_accesskit();
        gui.run_steps(12);
    }
    number(
        gui,
        "Reference free-gas effective temperature",
        fixture::TEMPERATURE_K,
    );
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
    let single = initial
        .pixel_fit_result
        .as_ref()
        .unwrap()
        .report
        .clone()
        .unwrap();
    let counts = initial.counts_pixel.clone();
    let region = !initial.rois.is_empty();
    if !gui.state().state.rois.is_empty() {
        press(gui, "Clear regions");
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
    let since = Instant::now();
    feedback::settle_for(gui, Duration::from_secs(20));
    let state = &gui.state().state;
    let results = state
        .spatial_result
        .as_ref()
        .unwrap_or_else(|| panic!("{}", state.notices.latest.detail));
    assert_eq!(state.guided_step, GuidedStep::Results);
    assert_eq!(results.n_total.unwrap(), fixture::SIDE * fixture::SIDE);
    assert_eq!(results.n_converged, results.n_total.unwrap());
    assert!(!results.partial());
    assert!(state.inspecting_map());
    assert_eq!(crate::edits::stale(state), None);
    assert!(Arc::ptr_eq(
        &single,
        state
            .pixel_fit_result
            .as_ref()
            .unwrap()
            .report
            .as_ref()
            .unwrap()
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
    eprintln!(
        "Map elapsed {:?}, levels {:?}..{:?}, largest shift {:?}",
        since.elapsed(),
        results.grid.iter().flatten().map(|g| g.level).min(),
        results.grid.iter().flatten().map(|g| g.level).max(),
        results
            .grid
            .iter()
            .flatten()
            .filter_map(|g| g.max_shift)
            .reduce(f64::max)
    );
    let grid = results.grid[selected].unwrap();
    eprintln!("Selected map pixel grid {grid:?}");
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
    eprintln!(
        "{:?} map: {} fits, max absolute standardized error {worst}",
        state.fit_input,
        results.n_total.unwrap()
    );
    eprintln!("Outliers {outliers:?}, worst pixel (x,y,isotope,value,error) {worst_pixel:?}");
    let moments = pulls.map(|p| {
        let n = p.len() as f64;
        let mean = p.iter().sum::<f64>() / n;
        let sd = (p.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.)).sqrt();
        (mean, sd)
    });
    eprintln!("Per-isotope (mean,sample SD): {moments:?}");
    let expected_means = match state.fit_input {
        // Count ratios correlate with inverse variances computed from the same counts.
        FitInput::NormalizedTransmission => fixture::transmission_mean_pulls(),
        FitInput::RawCounts => [0.; 2],
    };
    eprintln!("Predicted mean pulls: {expected_means:?}");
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
        "five-sigma guard against an extreme individual error: {worst}"
    );
}

#[test]
#[ignore = "slow: 256 transmission fits with map cancellation, restart and project round trip"]
fn transmission_map_cancel_and_restart() {
    let (mut gui, _dir) = ready();
    let _restore = supply(&mut gui);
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
#[ignore = "slow: free-temperature transmission region fit and GUI panel switches"]
fn panel_settings_and_region_temperature() {
    let (mut gui, _dir) = ready();
    let restore = supply(&mut gui);
    advanced(&mut gui);
    activate(&mut gui, Role::CheckBox, q::FIT_TEMPERATURE);
    restore(&mut gui.state_mut().state);
    gui.run_steps(2);
    assert!(!gui.state().state.fit_temperature);
    let _restore = supply(&mut gui);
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
    eprintln!(
        "region temperature {value} ± {error} K vs {}",
        fixture::TEMPERATURE_K
    );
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
    use nereids_physics::calibration::CalibrationRole;
    let (mut gui, dir) = ready();
    replace_pair(&mut gui, dir.path(), "reference.tif", "reference-open.tif");
    let mut restore_counts = Some(supply(&mut gui));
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
        eprintln!("{role:?}: {estimate} ± {error} vs {truth}");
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
        let calibrated = crate::project_calibration::save(calibration);
        restore_counts.take().unwrap()(&mut gui.state_mut().state);
        replace_pair(&mut gui, dir.path(), "sample.tif", "open.tif");
        for name in ["Transmission", "Counts"] {
            let restore = (name == "Transmission").then(|| supply(&mut gui));
            assert_eq!(
                crate::project_calibration::save(gui.state().state.calibration.as_ref().unwrap()),
                calibrated
            );
            fit(
                &mut gui,
                "Fit pixel",
                fixture::THICK,
                Duration::from_secs(20),
            );
            if let Some(restore) = restore {
                restore(&mut gui.state_mut().state);
                gui.run_steps(2);
            }
        }
        if time {
            replace_pair(&mut gui, dir.path(), "reference.tif", "reference-open.tif");
            restore_counts = Some(supply(&mut gui));
            reference(&mut gui);
            press(&mut gui, "Clear reference calibration");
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
    replace_pair(
        &mut fresh,
        dir.path(),
        "reference.tif",
        "reference-open.tif",
    );
    fresh.get_by_label("Estimator — Counts");
    reference(&mut fresh);
    press(&mut fresh, "Clear reference calibration");
    checkbox(&mut fresh, "Calibrate time origin", true);
    checkbox(&mut fresh, "Calibrate flight path", false);
    check_calibration_status(&mut fresh, "deviance");
}

fn check_calibration_status(gui: &mut Gui, label: &str) {
    use nereids_analysis::Statistic as FitStatistic;
    let (_, quality) = crate::guided::analyze::calibrate_pixel(&gui.state().state).unwrap();
    let value = match quality.statistic {
        FitStatistic::ChiSquare(x) | FitStatistic::Deviance(x) => x,
    };
    let before = Instant::now();
    gui.get_by_label("Calibrate reference pixel")
        .click_accesskit();
    feedback::settle_for(gui, Duration::from_secs(20));
    assert!(before.elapsed() < Duration::from_secs(20));
    let message = gui
        .state()
        .state
        .notices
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
    gui.get_by_label("Estimator — Counts");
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
    launch_map(gui);
    feedback::settle(gui);
    let maps = gui.state().state.spatial_result.as_ref().unwrap();
    assert_eq!(maps.n_converged, 2, "{:?}", maps.warnings);
    let plane = maps.density_plane(0, false).unwrap();
    for (pixel, total) in [1600_f64, 1500.].into_iter().enumerate() {
        assert!((plane[[0, pixel]] - (total / 800.).ln()).abs() < 1e-5);
    }
    assert!(
        maps.density_plane(0, true).unwrap()[[0, 1]] > maps.density_plane(0, true).unwrap()[[0, 0]]
    );
    let previous = maps.report.clone().unwrap();
    super::configuration::map_outcomes(gui, &previous);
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
        crate::jobs::start(state, crate::notice::Operation::Map, move |_| {
            let _ = rx.recv_timeout(Duration::from_secs(1));
        });
        gui.step();
        if escape {
            shortcut(gui, egui::Modifiers::NONE, egui::Key::Escape);
        } else {
            gui.get_by_label("Cancel").click_accesskit();
            gui.step();
        }
        assert!(!gui.state().state.is_fitting);
        drop(tx);
        feedback::settle(gui);
        let state = &gui.state().state;
        assert_eq!(state.notices.latest.detail, "Spatial mapping cancelled.");
        assert!(state.job.is_none());
        assert!(state.progress.stopped());
        assert!(
            !gui.get(By::new().role(Role::Button).label("Fit map"))
                .accesskit_node()
                .is_disabled()
        );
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
            .label("Sample counts at the selected time bin"),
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
    configuration::tiff_kind(gui, false);
    configuration::axis(gui, &axis);
    checkbox(gui, "Unweighted (scale errors by residual variance)", true);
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
    step(gui, GuidedStep::Analyze);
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

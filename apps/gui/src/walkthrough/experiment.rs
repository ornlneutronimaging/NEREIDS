use super::*;
use crate::state::FitInput;
use std::path::Path;

fn pair(gui: &mut Gui, directory: &Path, sample: &str, open: &str) {
    activate(gui, Role::Link, "Load");
    let initial = gui.state().state.sample_path.is_none();
    let previous = |path: &Option<std::path::PathBuf>, fallback: &str| {
        path.as_ref().map_or_else(
            || fallback.to_owned(),
            |p| p.file_name().unwrap().to_str().unwrap().to_owned(),
        )
    };
    let sample_label = previous(&gui.state().state.sample_path, "Click to select Sample...");
    let open_label = previous(
        &gui.state().state.open_beam_path,
        "Click to select Open Beam...",
    );
    pick(gui, &sample_label, &directory.join(sample));
    pick(gui, &open_label, &directory.join(open));
    if initial {
        pick(
            gui,
            "Click to select spectrum file...",
            &directory.join("edges.txt"),
        );
    }
    let s = &gui.state().state;
    assert!(
        s.sample_data.is_some() && s.open_beam_data.is_some() && !s.load_error,
        "{}",
        s.status_message
    );
    activate(gui, Role::Link, "Normalize");
    press(gui, "Normalize");
    assert_eq!(gui.state().state.status_message, "Normalization complete");
    activate(gui, Role::Link, "Analyze");
}

fn ready() -> (Gui, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    fixture::generate(dir.path());
    let mut gui = start();
    start_pair(&mut gui);
    configure(&mut gui);
    pair(&mut gui, dir.path(), "sample.tif", "open.tif");
    (gui, dir)
}

fn fit(gui: &mut Gui, button: &str, truth: [f64; 2], limit: Duration) {
    let start = Instant::now();
    gui.get(By::new().role(Role::Button).label(button))
        .click_accesskit();
    gui.run_steps(2);
    assert!(start.elapsed() < limit, "fit {button} exceeded {limit:?}");
    let state = &gui.state().state;
    let fit = state
        .pixel_fit_result
        .as_ref()
        .unwrap_or_else(|| panic!("{}", state.status_message));
    assert!(
        state.last_fit_feedback.as_ref().unwrap().success,
        "{}",
        state.status_message
    );
    assert_eq!(fit.densities.len(), 2);
    eprintln!(
        "densities {:?}, uncertainties {:?}, {}",
        fit.densities, fit.uncertainties, state.status_message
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
    press(gui, "i");
    gui.get_by_label(reason);
    check_grid(gui, grid);
    press(gui, "Close window");
}

pub(super) fn check_grid(gui: &Gui, grid: crate::fit_display::GridDiagnostics) {
    gui.get_by_label("Bin-averaged prediction");
    gui.get_by_label(&format!("Grid refinement level: {}", grid.level));
    gui.get_by_label(&format!(
        "Largest grid shift: {:.3e} standard errors",
        grid.max_shift.unwrap()
    ));
}

pub(super) fn region(gui: &mut Gui) {
    let start = Instant::now();
    let label = match gui.state().state.fit_input {
        FitInput::RawCounts => "Sample counts (TOF slice):",
        FitInput::NormalizedTransmission => "Transmission (TOF slice):",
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
    choose_panel(&mut gui, "Normalized transmission");
    assert_eq!(
        gui.state().state.fit_input,
        FitInput::NormalizedTransmission
    );
    region(&mut gui);
    fit(&mut gui, "▣", fixture::THIN, Duration::from_secs(2));
}

fn advanced(gui: &mut Gui) {
    if let Some(button) = gui.query(By::new().role(Role::Button).label("⚙ Advanced ▼")) {
        button.click_accesskit();
        gui.run_steps(2);
    }
    gui.get(By::new().role(Role::CheckBox).label("Fit temperature"));
}

fn map(gui: &mut Gui, cancel: bool) {
    if !gui.state().state.rois.is_empty() {
        press(gui, "⊘");
    }
    press(gui, "▦");
    if cancel {
        assert!(gui.state().state.is_fitting);
        let started = Instant::now();
        while gui.state().state.fitting_progress.as_ref().unwrap().done() == 0 {
            assert!(started.elapsed() < Duration::from_secs(20));
            std::thread::sleep(Duration::from_millis(1));
        }
        press(gui, "Cancel map");
        assert!(!gui.state().state.is_fitting);
        assert_eq!(
            gui.state().state.status_message,
            "Spatial mapping cancelled."
        );
        while gui.state().state.pending_spatial.is_some() {
            assert!(started.elapsed() < Duration::from_secs(20));
            gui.step();
        }
        let state = &gui.state().state;
        let partial = state.spatial_result.as_ref().unwrap();
        assert!(partial.partial());
        assert!((1..partial.n_total).contains(&partial.n_converged));
        assert!(
            partial
                .report
                .as_ref()
                .unwrap()
                .pixel(0, 0)
                .unwrap()
                .is_ok()
        );
        assert_eq!(state.status_message, "Spatial mapping cancelled.");
        press(gui, "▦");
        press(gui, "Cancel map");
        assert!(!gui.state().state.is_fitting);
        press(gui, "▦");
        assert!(gui.state().state.is_fitting);
    }
    let since = Instant::now();
    while gui.state().state.is_fitting {
        assert!(
            since.elapsed() < Duration::from_secs(20),
            "map exceeded twenty seconds"
        );
        std::thread::sleep(Duration::from_millis(10));
        gui.step();
    }
    let state = &gui.state().state;
    let results = state
        .spatial_result
        .as_ref()
        .unwrap_or_else(|| panic!("{}", state.status_message));
    assert_eq!(results.n_total, fixture::SIDE * fixture::SIDE);
    assert_eq!(results.n_converged, results.n_total);
    assert!(!results.partial());
    assert!(state.pixel_fit_result.is_none() && state.counts_pixel.is_none());
    let selected = state.selected_pixel.unwrap();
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
        state.fit_input, results.n_total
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
    press(gui, "i");
    gui.get_by_label(selected_reason);
    check_grid(gui, grid);
    press(gui, "Close window");
    let dir = tempfile::tempdir().unwrap();
    let saved = dir.path().join("map.nrd.h5");
    save(gui, &saved);
    let mut fresh = start();
    pick(&mut fresh, "📂 Open", &saved);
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
    choose_panel(&mut gui, "Normalized transmission");
    fit(&mut gui, "●", fixture::THICK, Duration::from_secs(20));
    map(&mut gui, true);
}

#[test]
#[ignore = "slow: 256 Poisson fits and project round trip"]
fn counts_pixel_region_and_map() {
    let (mut gui, _dir) = ready();
    fit(&mut gui, "●", fixture::THICK, Duration::from_secs(20));
    region(&mut gui);
    fit(&mut gui, "▣", fixture::THIN, Duration::from_secs(20));
    map(&mut gui, false);
}

#[test]
#[ignore = "slow: free-temperature transmission region fit and GUI panel switches"]
fn panel_settings_and_region_temperature() {
    let (mut gui, _dir) = ready();
    choose_panel(&mut gui, "Normalized transmission");
    advanced(&mut gui);
    activate(&mut gui, Role::CheckBox, "Fit temperature");
    choose_panel(&mut gui, "Raw counts");
    assert!(!gui.state().state.fit_temperature);
    choose_panel(&mut gui, "Normalized transmission");
    assert!(gui.state().state.fit_temperature);
    region_temperature(&mut gui);
}

#[test]
#[ignore = "slow: free-temperature Poisson region fit and GUI round trip"]
fn counts_region_temperature() {
    let (mut gui, _dir) = ready();
    advanced(&mut gui);
    activate(&mut gui, Role::CheckBox, "Fit temperature");
    region_temperature(&mut gui);
}

fn region_temperature(gui: &mut Gui) {
    region(gui);
    fit(gui, "▣", fixture::THIN, Duration::from_secs(20));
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
    pair(&mut gui, dir.path(), "reference.tif", "reference-open.tif");
    choose_panel(&mut gui, "Normalized transmission");
    advanced(&mut gui);
    for (time, role, truth) in [
        (true, CalibrationRole::TimeZero, fixture::T0_US),
        (false, CalibrationRole::FlightPath, fixture::PATH_M),
    ] {
        checkbox(&mut gui, "Calibrate time zero", time);
        checkbox(&mut gui, "Calibrate flight path", !time);
        check_calibration_status(&mut gui, "chi-square");
        let state = &gui.state().state;
        let calibration = state.calibration.as_ref().unwrap();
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
            ("Time zero", "μs")
        } else {
            ("Flight path", "m")
        };
        gui.get_by_label(&format!("{label}: {estimate:.6} ± {error:.6} {unit}"));
        if time {
            assert_eq!(calibration.energy_scale.flight_path_m, fixture::PATH_M);
        } else {
            assert_eq!(calibration.energy_scale.t0_us, fixture::T0_US);
        }
        let calibrated = crate::project_calibration::save(calibration);
        pair(&mut gui, dir.path(), "sample.tif", "open.tif");
        for name in ["Normalized transmission", "Raw counts"] {
            choose_panel(&mut gui, name);
            assert_eq!(
                crate::project_calibration::save(gui.state().state.calibration.as_ref().unwrap()),
                calibrated
            );
            fit(&mut gui, "●", fixture::THICK, Duration::from_secs(20));
        }
        if time {
            pair(&mut gui, dir.path(), "reference.tif", "reference-open.tif");
            choose_panel(&mut gui, "Normalized transmission");
            advanced(&mut gui);
            press(&mut gui, "Clear reference calibration");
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
    pick(&mut fresh, "📂 Open", &saved);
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
    pair(
        &mut fresh,
        dir.path(),
        "reference.tif",
        "reference-open.tif",
    );
    choose_panel(&mut fresh, "Raw counts");
    advanced(&mut fresh);
    press(&mut fresh, "Clear reference calibration");
    checkbox(&mut fresh, "Calibrate time zero", true);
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
    gui.get_by_label("Calibrate on selected reference pixel")
        .click_accesskit();
    gui.run_steps(2);
    assert!(before.elapsed() < Duration::from_secs(20));
    let message = gui
        .state()
        .state
        .status_message
        .strip_prefix("Reference calibration applied with ")
        .unwrap();
    assert_eq!(
        message,
        format!(
            "{label} {value:.1} for {} degrees of freedom.",
            quality.degrees_of_freedom
        )
    );
}

pub(super) fn zero_open_beam_map(gui: &mut Gui) {
    activate(gui, Role::Link, "Analyze");
    choose_panel(gui, "Normalized transmission");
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
    press(gui, "▦");
    let start = Instant::now();
    while gui.state().state.is_fitting {
        assert!(start.elapsed() < Duration::from_secs(2));
        gui.step();
    }
    let maps = gui.state().state.spatial_result.as_ref().unwrap();
    assert_eq!(maps.n_converged, 2, "{:?}", maps.warnings);
    for &density in maps.density_plane(0, false).unwrap() {
        assert!((density - std::f64::consts::LN_2).abs() < 1e-5);
    }
    assert!(
        maps.density_plane(0, true).unwrap()[[0, 1]] > maps.density_plane(0, true).unwrap()[[0, 0]]
    );
    let mut empty = maps.report.as_deref().unwrap().clone();
    empty.complete = false;
    empty.estimates.clear();
    empty.names.clear();
    empty.status.fill(nereids_analysis::UNVISITED);
    empty.status_counts = [("unvisited".into(), 2)].into();
    let empty = crate::fit_display::MapDisplay::from_report(empty.into());
    for reply in [
        Err(nereids_analysis::AnalysisError::Cancelled),
        Ok(empty.clone()),
    ] {
        let (tx, rx) = std::sync::mpsc::channel();
        let state = &mut gui.state_mut().state;
        state.pending_spatial = Some(rx);
        state.is_fitting = true;
        state.fitting_progress = Some(crate::state::FittingProgress::new(2).0);
        gui.step();
        press(gui, "Cancel map");
        assert!(!gui.state().state.is_fitting);
        tx.send(reply).unwrap();
        gui.step();
        let state = &gui.state().state;
        assert_eq!(state.status_message, "Spatial mapping cancelled.");
        assert!(state.pending_spatial.is_none());
        assert!(state.fitting_progress.is_none());
        gui.get(By::new().role(Role::Button).label("▦"));
        assert_eq!(state.spatial_result.as_ref().unwrap().n_converged, 2);
    }
    gui.state_mut().state.spatial_result = Some(empty.0);
    gui.step();
    gui.get(
        By::new()
            .role(Role::Button)
            .label("Transmission (TOF slice):"),
    );
    gui.get(By::new().role(Role::Button).label("▦"));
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
    let project = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/single-pixel.h5");
    pick(gui, "📂 Open", &project);
    activate(gui, Role::Link, "Configure");
    number(gui, "Flight Path (m):", 0.);
    activate(gui, Role::Link, "Load");
    gui.get_by_label("Transmission TIFF").click_accesskit();
    gui.run_steps(2);
    pick(gui, "Click to select Transmission...", &sample);
    pick(gui, "Click to select spectrum file...", &axis);
    activate(gui, Role::Link, "Normalize");
    let s = &mut gui.state_mut().state;
    assert!(
        s.preparation_error
            .as_deref()
            .unwrap()
            .contains("measured times")
    );
    assert!(s.normalized.is_none() && s.energies.is_none());
    s.status_message = "Unchanged inputs".into();
    gui.run_steps(3);
    assert_eq!(gui.state().state.status_message, "Unchanged inputs");
    activate(gui, Role::Link, "Load");
    activate(gui, Role::RadioButton, "Energy (eV)");
    activate(gui, Role::Link, "Normalize");
    checkbox(
        gui,
        "Fit unweighted (scale errors by residual variance)",
        true,
    );
    let s = &gui.state().state;
    assert!(s.preparation_error.is_none());
    let scale = nereids_core::units::EnergyScale::nominal(1.);
    assert_eq!(
        s.energies.as_ref().unwrap()[0],
        scale.energy_ev(scale.tof_us(1.).midpoint(scale.tof_us(2.)))
    );
    activate(gui, Role::Link, "Analyze");
    press(gui, "●");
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
    advanced(gui);
    activate(
        gui,
        Role::CheckBox,
        "Fit detector time offset and flight path",
    );
    assert!(
        gui.state()
            .state
            .fit_path_requirement()
            .unwrap()
            .contains("fit the energy scale")
    );
    activate(
        gui,
        Role::CheckBox,
        "Fit detector time offset and flight path",
    );
    activate(gui, Role::Link, "Configure");
    activate(gui, Role::CheckBox, "Enable broadening");
    assert_eq!(
        gui.state().state.fit_path_requirement(),
        Some(crate::state::BROADENING_PATH_REQUIRED)
    );
}

use crate::app::NereidsApp;
use crate::guided::analyze::{Selection, run};
use crate::state::FitInput;

fn embedded_panels(dir: &std::path::Path) -> (NereidsApp, NereidsApp) {
    let mut app = NereidsApp::new(&egui::Context::default(), None);
    let state = &mut app.state;
    let fixture = crate::walkthrough::copy_fixture(dir, "single-pixel.h5");
    state.reference.temperature_k = Some(300.);
    crate::project::load_project_from_path(state, &fixture);
    crate::jobs::wait(state);
    assert!(state.response_missing());
    let notice = &state.notices.latest;
    assert!(notice.summary.contains("No instrument response"));
    assert_eq!(state.reference.temperature_k, None);
    assert_eq!(state.fit_input, FitInput::RawCounts);
    assert!(notice.detail.contains(crate::quantity::FIT_PAIRED));
    assert!(state.proton_charge_sample.is_none() && state.proton_charge_ob.is_none());
    assert!(state.notices.latest.detail.contains("no exposure"));
    state.set_counts_charge_ratio_override(Some(1.));
    state.transmission_settings.instrument =
        Some(nereids_analysis::TransmissionInstrument::NoBroadening);
    state.counts_settings.instrument = state.transmission_settings.instrument.clone();
    state.selected_pixel = Some((0, 0));
    crate::guided::normalize::normalize_data(state);
    let file = crate::walkthrough::transmission_file(state, dir);
    let mut tx = NereidsApp::new(&egui::Context::default(), None);
    let state = &mut tx.state;
    crate::project::load_project_from_path(state, &file);
    crate::jobs::wait(state);
    assert_eq!(state.fit_input, FitInput::NormalizedTransmission);
    state.selected_pixel = Some((0, 0));
    run(state, Selection::Pixel);
    crate::jobs::wait(state);
    (app, tx)
}

#[test]
fn restores_legacy_map_and_reference_calibration() {
    let temp = tempfile::tempdir().unwrap();
    let (app, mut tx) = embedded_panels(temp.path());
    crate::walkthrough::surface::map_exposure(&app.state);
    let state = &mut tx.state;
    legacy_map(state, app.state.project_file_path.as_deref().unwrap());
    state.transmission_settings.spectrum.calibrate_time_zero = true;
    let missing = crate::guided::analyze::calibrate_reference(state).unwrap_err();
    assert!(missing.to_string().contains("reference temperature"));
    state.reference.temperature_k = Some(0.);
    let missing = crate::guided::analyze::calibrate_reference(state).unwrap_err();
    assert!(missing.to_string().contains("reference density"));
    state.reference_groups = crate::panel_settings::transmission(state).spectrum.groups;
    state.reference.densities = vec![Some(0.4)];
    let mut worker = crate::jobs::snapshot(state)();
    crate::walkthrough::surface::reference_selection(crate::jobs::snapshot(&worker)());
    let (calibration, report) = crate::guided::analyze::calibrate_reference(&worker).unwrap();
    assert_eq!(
        report.reference_selection,
        Some((nereids_analysis::Selection::Pixel(0, 0), 1))
    );
    worker.apply_calibration(calibration, Some(report));
    check_undetermined(crate::jobs::snapshot(&worker)(), temp.path());
    let mut clear = crate::jobs::snapshot(&worker)();
    clear.clear_calibration();
    let mut forward = crate::jobs::snapshot(&worker)();
    forward.fm_resolution_enabled = Some(false);
    crate::guided::forward_model::push_fm_to_config(&mut forward);
    assert_eq!(forward.geometry, clear.geometry);
    assert_eq!(forward.energies, clear.energies);
    assert_eq!(
        forward.notices.latest.summary,
        "Reference calibration cleared."
    );
    let mut card = crate::jobs::snapshot(&worker)();
    card.set_response(Some(false));
    assert_eq!(card.notices.latest.summary, forward.notices.latest.summary);
    assert_eq!(card.geometry, clear.geometry);
    assert_eq!(card.energies, clear.energies);
    let events = crate::jobs::snapshot(&worker)();
    let table = temp.path().join("replacement.dat");
    std::fs::write(&table, "delay\n----\n1 0\n-1 0\n1 1\n3 0").unwrap();
    use crate::file_dialog::{DialogIntent, ResolutionTarget};
    let warning = crate::notice::Action::Calibration;
    worker
        .notices
        .warn("Old calibration", "Undetermined".into(), warning);
    worker.file_dialogs.inject(
        DialogIntent::ResolutionFile(ResolutionTarget::Configure),
        table,
    );
    crate::file_dialog::dispatch_results(&mut worker);
    crate::jobs::wait(&mut worker);
    assert!(
        worker
            .notices
            .active
            .iter()
            .all(|n| n.action != Some(warning))
    );
    assert_eq!(worker.geometry, clear.geometry);
    assert_eq!(worker.energies, clear.energies);
    assert_eq!(worker.geometry, state.geometry);
    assert_eq!(
        worker.notices.latest.summary,
        "Reference calibration cleared."
    );
    assert!(
        worker.before_calibration.is_none()
            && worker.calibration.is_none()
            && worker.calibration_report.is_none()
    );
    assert!(matches!(
        worker.resolution_mode,
        crate::state::ResolutionMode::Tabulated { data: Some(_), .. }
    ));
    assert!(
        worker.resolution_enabled
            && worker.counts_settings.instrument.is_none()
            && worker.transmission_settings.instrument.is_none()
    );
    crate::guided::load::tests::acquisition_changes(temp.path(), &events, &worker);
    state.transmission_settings.spectrum.calibrate_time_zero = false;
    state.transmission_settings.spectrum.calibrate_flight_path = false;
    let calibration = crate::guided::analyze::calibrate_reference(state).unwrap_err();
    assert_eq!(
        calibration.to_string(),
        "Free at least one geometry or pulse parameter for calibration."
    );
    let saved_path = state.geometry.flight_path_m.take();
    let error = crate::guided::analyze::calibrate_reference(state).unwrap_err();
    assert_eq!(
        error.summary(),
        "A flight path is required to apply the reference calibration. Supply its value in metres."
    );
    state.geometry.flight_path_m = saved_path;
    state.normalization_reference_ev = Some(-1.);
    run(state, Selection::Pixel);
    crate::jobs::wait(state);
    assert_eq!(
        state.notices.latest.detail,
        "Supply a positive normalization reference energy or include an energy bin."
    );
    state.normalization_reference_ev = None;
}

fn check_plot_grid(mut masked: crate::state::AppState, tx: &NereidsApp) {
    masked.dead_pixels = Some(ndarray::Array2::from_elem((1, 1), true));
    run(&mut masked, Selection::Map);
    crate::jobs::wait(&mut masked);
    assert!(masked.spatial_result.is_none() && masked.notices.latest.summary.contains("mask"));
    use crate::state::{
        GuidedStep::{Analyze, Results},
        SpectrumAxis::{EnergyEv, TofMicroseconds},
    };
    let check = |s: &mut crate::state::AppState, step, axis, expected| {
        s.guided_step = step;
        s.analyze_spectrum_axis = axis;
        let _view = egui_kittest::Harness::builder().build_ui(|ui| {
            if step == Results {
                crate::guided::results::results_step(ui, s);
            } else {
                crate::guided::analyze::analyze_step(ui, s);
            }
            let plot =
                ui.data(|d| d.get_temp::<(f64, usize, bool)>(egui::Id::new("spectrum grid")));
            assert_eq!(plot, Some(expected));
        });
    };
    let mut changed = crate::jobs::snapshot(&tx.state)();
    let (mut shifted, x) = crate::walkthrough::configuration::shift_scale(&tx.state);
    check(&mut shifted, Analyze, EnergyEv, (x, 16, true));
    check(&mut shifted, Results, EnergyEv, (x, 16, true));
    let fitted = changed.energies.as_ref().unwrap()[0];
    changed.geometry.flight_path_m = Some(11.);
    crate::guided::normalize::beamline_changed(&mut changed);
    let current = changed.energies.as_ref().unwrap()[0];
    assert_ne!(fitted, current);
    check(&mut changed, Results, EnergyEv, (fitted, 16, true));
    check(&mut changed, Analyze, EnergyEv, (current, 16, false));
    masked.dead_pixels = None;
    crate::walkthrough::surface::window(crate::jobs::snapshot(&masked)());
    run(&mut masked, Selection::Pixel);
    crate::jobs::wait(&mut masked);
    check(&mut masked, Results, TofMicroseconds, (405., 16, true));
    masked.rebin_factor = 2;
    crate::guided::rebin::start(&mut masked);
    crate::jobs::wait(&mut masked);
    crate::guided::normalize::normalize_data(&mut masked);
    let energy = masked.energies.as_ref().unwrap()[0];
    assert!(masked.pixel_fit_result.is_some());
    for step in [Results, Analyze] {
        check(&mut masked, step, TofMicroseconds, (410., 8, false));
        check(&mut masked, step, EnergyEv, (energy, 8, false));
    }
}

#[test]
fn fits_embedded_project_in_both_panels() {
    crate::widgets::image_view::check_small_marker();
    let temp = tempfile::tempdir().unwrap();
    let (mut app, tx) = embedded_panels(temp.path());
    check_plot_grid(crate::jobs::snapshot(&app.state)(), &tx);
    let state = &tx.state;
    confirm_free_temperature(state.project_file_path.as_deref().unwrap());
    let result = state
        .pixel_fit_result
        .as_ref()
        .unwrap_or_else(|| panic!("{}", state.notices.latest.detail));
    let transmission = result.report.clone().unwrap();
    let mut trial = (*transmission).clone();
    trial.statistic = nereids_analysis::Statistic::ChiSquare(180.);
    trial.degrees_of_freedom = 100;
    trial.errors_scaled_by_residual_variance = false;
    assert_eq!(
        crate::guided::result_widgets::quality(&trial),
        "Fit quality · χ² per degree of freedom 1.8 · 100 degrees of freedom"
    );
    assert!(result.converged, "{result:?}");
    assert!(
        (result.densities[0] - std::f64::consts::LN_2).abs() < 1e-5,
        "{result:?}"
    );
    let state = &mut app.state;
    run(state, Selection::Pixel);
    crate::jobs::wait(state);
    let result = state
        .counts_pixel
        .as_ref()
        .unwrap_or_else(|| panic!("{}", state.notices.latest.detail));
    assert!(
        (result.densities[0] - std::f64::consts::LN_2).abs() < 1e-5,
        "{result:?}"
    );
    if let Some(path) = std::env::var_os("NEREIDS_GUI_REPORTS") {
        let counts = state
            .pixel_fit_result
            .as_ref()
            .unwrap()
            .report
            .as_ref()
            .unwrap();
        let reports = serde_json::to_vec(&[transmission.as_ref(), counts.as_ref()]).unwrap();
        std::fs::write(path, reports).unwrap();
    }
    assert_eq!(result.expected_sample.len(), 16);
    assert_eq!(result.expected_open.len(), 16);
    for (&sample, &open) in result.expected_sample.iter().zip(&result.expected_open) {
        assert!((sample - 50.).abs() < 1e-3 && (open - 100.).abs() < 1e-3);
    }

    let region = crate::state::RoiSelection {
        y_start: 0,
        y_end: 1,
        x_start: 0,
        x_end: 1,
    };
    state.rois = vec![region];
    run(state, Selection::Map);
    state.rois.clear();
    state.log_provenance(
        crate::state::ProvenanceEventKind::ConfigChanged,
        "Region removed",
    );
    state.selected_roi = None;
    state.results_tab = 2;
    state.guided_step = crate::state::GuidedStep::Configure;
    crate::jobs::wait(state);
    assert_eq!(state.results_tab, 2);
    assert!(
        state
            .provenance_log
            .iter()
            .any(|v| v.message == "Region removed")
    );
    let old = state.endf_library;
    state.endf_library = nereids_io::endf::EndfLibrary::Jeff3_3;
    state.selected_pixel = None;
    let saved = temp.path().join("changed.nrd.h5");
    #[cfg(unix)]
    use std::os::unix::fs::PermissionsExt;
    #[cfg(unix)]
    {
        std::fs::write(&saved, []).unwrap();
        std::fs::set_permissions(&saved, std::fs::Permissions::from_mode(0o600)).unwrap();
    }
    crate::project::on_save_project_picked(
        state,
        saved.clone(),
        crate::state::SaveDataMode::Embedded,
    );
    crate::jobs::wait(state);
    assert!(saved.exists(), "{}", state.notices.latest.detail);
    #[cfg(unix)]
    assert_eq!(
        saved.metadata().unwrap().permissions().mode() & 0o777,
        0o600
    );
    state.fm_spectrum = Some(vec![1.]);
    state.fm_provenance = Some(nereids_analysis::InstrumentResponse::NoBroadening.provenance());
    state.fm_isotope_entries = state.isotope_entries.clone();
    state.detect_matrix_entries = state.isotope_entries.clone();
    crate::project::load_project_from_path(state, &saved);
    crate::jobs::wait(state);
    assert!(
        state.fm_spectrum.is_none()
            && state.fm_provenance.is_none()
            && state.fm_isotope_entries.is_empty()
            && state.detect_matrix_entries.is_empty()
    );
    assert!(state.rois.is_empty());
    assert_eq!(state.selected_pixel, None);
    let map = state.spatial_result.as_ref().unwrap();
    assert_eq!(map.rois, [region]);
    let report = map.report.as_ref().unwrap();
    check_statistics(report);
    check_limits(report);
    assert_eq!(report.threads_used, Some(1));
    assert_eq!(report.provenance.settings.threads, None);
    assert_eq!(crate::edits::stale(state), Some("Nuclear data library"));
    state.map_cursor = Some((0, 0));
    assert_eq!(crate::edits::stale(state), Some("Nuclear data library"));
    state.endf_library = old;
    state.counts_settings.threads = Some(3);
    assert_eq!(crate::edits::stale(state), Some("Regions"));
    state.rois.push(region);
    assert_eq!(crate::edits::stale(state), None);
    state.rois.clear();
    assert_eq!(crate::edits::stale(state), Some("Regions"));
    state.rois.push(region);
    state.counts_settings.threads = None;
    state.map_cursor = None;
    assert_eq!(crate::edits::stale(state), Some("Selected pixel"));
    state.selected_pixel = Some((0, 0));
    assert_eq!(crate::edits::stale(state), None);
    let detected = ndarray::Array2::from_elem((1, 1), true);
    let _ = state.set_detected_dead_pixels(Some(detected));
    assert_eq!(crate::edits::stale(state), Some("Detected pixels"));
    let _ = state.set_detected_dead_pixels(None);
    assert_eq!(crate::edits::stale(state), None);

    state.rois = vec![region];
    state.selected_roi = Some(0);
    run(state, Selection::Region);
    crate::jobs::wait(state);
    let report = state
        .pixel_fit_result
        .as_ref()
        .unwrap()
        .report
        .as_ref()
        .unwrap();
    assert!(matches!(
        report.selection,
        nereids_analysis::Selection::Region(_)
    ));
    crate::walkthrough::surface::fit_text(crate::jobs::snapshot(state)());
    let regional = temp.path().join("regional.nrd.h5");
    crate::project::on_save_project_picked(
        state,
        regional.clone(),
        crate::state::SaveDataMode::Embedded,
    );
    crate::jobs::wait(state);
    let preview = |s: &crate::state::AppState| {
        crate::guided::normalize::preview_spectrum(
            s,
            crate::guided::analyze::run::selected_region(s),
        )
        .unwrap()
    };
    let saved = preview(state);
    crate::project::load_project_from_path(state, &regional);
    crate::jobs::wait(state);
    assert!(state.preview_spectrum.borrow().is_none());
    assert!(!std::sync::Arc::ptr_eq(&saved, &preview(state)));
    assert_eq!(state.project_file_path.as_ref(), Some(&regional));
    assert_eq!(state.pixel_changed, Ok(false));
    assert_eq!(state.selected_roi, Some(0));
    assert_eq!(crate::edits::stale(state), None);
    let path = state
        .pixel_fit_result
        .as_ref()
        .unwrap()
        .report
        .as_ref()
        .unwrap();
    assert_eq!(
        crate::panel_settings::settings(state, path.provenance.settings.path).unwrap(),
        path.provenance.settings
    );

    crate::walkthrough::surface::regional(crate::jobs::snapshot(state)(), temp.path());
    state.pixel_fit_result.as_mut().unwrap().report = None;
    assert!(state.spatial_result.is_some() && state.export_kind().is_none());
    let out = tempfile::tempdir().unwrap();
    state.export_directory = Some(out.path().to_owned());
    crate::jobs::start(state, crate::notice::Operation::Export, |w| {
        crate::guided::result_widgets::run_export_as(w, 2)
    });
    crate::jobs::wait(state);
    assert_eq!(
        state.notices.latest.summary,
        "This fit has no report. Inspect the map or fit again."
    );
    assert!(state.notices.latest.action == Some(crate::notice::Action::InspectMap));
    assert_eq!(out.path().read_dir().unwrap().count(), 0);
    state.map_cursor = Some((0, 0));
    assert!(state.export_kind().is_some());
}

fn check_undetermined(mut worker: crate::state::AppState, dir: &std::path::Path) {
    use egui_kittest::{Harness, kittest::Queryable};
    worker.input_mode = crate::state::InputMode::TiffPair;
    worker.restore_exposure(1., 1., None, Some(false));
    worker.file_dead_pixels = Some(ndarray::Array2::from_elem((2, 2), true));
    let file = dir.join("reference.nrd.h5");
    crate::project::on_save_project_picked(
        &mut worker,
        file.clone(),
        crate::state::SaveDataMode::Embedded,
    );
    crate::jobs::wait(&mut worker);
    let mut restored = crate::state::AppState::default();
    crate::project::load_project_from_path(&mut restored, &file);
    crate::jobs::wait(&mut restored);
    let mut page = Harness::builder().build_ui(|ui| crate::notice::present(ui, &mut restored));
    page.run_steps(3);
    page.get_by_label_contains("The calibration could not determine the time origin.");
    page.get_by_label_contains("no exposure");
    drop(page);
    let warning = restored.notices.latest.detail.clone();
    assert!(warning.contains("declared mask dropped"), "{warning}");
    let cal = restored.calibration.clone().unwrap();
    restored.clear_calibration();
    let mut page = Harness::builder().build_ui(|ui| crate::notice::present(ui, &mut restored));
    page.run_steps(3);
    page.get_by_label_contains("no exposure");
    assert!(
        page.query_by_label_contains("could not determine")
            .is_none()
    );
    drop(page);
    assert_eq!(restored.notices.latest.detail, warning);
    assert!(restored.notices.active.iter().any(|n| n.detail == warning));
    assert_eq!(
        cal.active_bounds,
        [Some(
            nereids_physics::calibration::CalibrationBound::Undetermined
        )]
    );
    assert_eq!(cal.covariance, [[None]]);
    let mut gui = Harness::builder()
        .build_ui(move |ui| crate::guided::analyze::results::calibration_summary(ui, &cal));
    gui.run_steps(2);
    gui.get_by_label_contains("The calibration could not determine the time origin.");
    hdf5::File::open_rw(&file)
        .unwrap()
        .group("calibration/active_bounds/0")
        .unwrap()
        .attr("value")
        .unwrap()
        .write_scalar(&"unknown".parse::<hdf5::types::VarLenUnicode>().unwrap())
        .unwrap();
    assert!(nereids_analysis::load_project(&file).is_err());

    restored.calibration_report = worker.calibration_report;
    let expected = serde_json::to_value(restored.calibration_report.as_ref().unwrap()).unwrap();
    for name in ["report.nrd.h5", "resaved.nrd.h5"] {
        let path = dir.join(name);
        crate::project::on_save_project_picked(
            &mut restored,
            path.clone(),
            crate::state::SaveDataMode::Embedded,
        );
        crate::jobs::wait(&mut restored);
        restored = crate::state::AppState::default();
        crate::project::load_project_from_path(&mut restored, &path);
        crate::jobs::wait(&mut restored);
        assert!(restored.calibration.is_none());
        assert_eq!(
            serde_json::to_value(&restored.calibration_report).unwrap(),
            expected
        );
    }
}

fn check_statistics(report: &nereids_analysis::MapReport) {
    use egui_kittest::{Harness, kittest::Queryable};
    use nereids_analysis::FitPath;
    use std::sync::Arc;
    for (path, name) in [
        (FitPath::Counts, "reduced_deviance"),
        (FitPath::Transmission, "reduced_chi_squared"),
        (FitPath::Transmission, "residual_variance"),
        (FitPath::Transmission, "reduced_statistic"),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let mut map = report.clone();
        Arc::make_mut(&mut map.provenance).settings.path = path;
        map.unweighted = name == "residual_variance";
        map.statistic[[0, 0]] = 54.;
        map.degrees_of_freedom[[0, 0]] = 30;
        let (mut view, counts) = crate::fit_display::MapDisplay::from_report(Arc::new(map));
        let mut gui = Harness::builder().build_ui(|ui| {
            crate::guided::result_widgets::summary_card(ui, &view, false, counts.as_ref());
        });
        gui.run_steps(2);
        gui.get_by_label("100% converged");
        gui.get_by_label_contains(if name == "residual_variance" {
            "residual variance 1.8"
        } else {
            "per degree of freedom 1.8"
        });
        drop(gui);
        if name == "reduced_statistic" {
            view.density_maps = (0..view.density_count())
                .map(|i| view.density_plane(i, false).unwrap().clone())
                .collect();
            view.uncertainty_maps = (0..view.density_count())
                .map(|i| view.density_plane(i, true).unwrap().clone())
                .collect();
            view.report = None;
        }
        let mut state = crate::state::AppState {
            spatial_result: Some(Arc::new(view)),
            counts_spatial: counts,
            export_directory: Some(dir.path().to_owned()),
            export_format: crate::state::ExportFormat::Hdf5,
            ..Default::default()
        };
        crate::guided::result_widgets::run_export(&mut state);
        let output = hdf5::File::open(dir.path().join("nereids_results.hdf5")).unwrap();
        let first = |name| output.dataset(name).unwrap().read_raw::<f64>().unwrap()[0];
        if name == "reduced_statistic" {
            assert_eq!(first(name), 1.8);
            assert!(first("degrees_of_freedom").is_nan());
            assert!(
                !output
                    .attr_names()
                    .unwrap()
                    .iter()
                    .any(|n| n == "unweighted")
            );
            continue;
        }
        let record: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.path().join("fit-settings.json")).unwrap())
                .unwrap();
        assert_eq!(record["unweighted"], name == "residual_variance");
        assert_eq!(
            output
                .attr("unweighted")
                .unwrap()
                .read_scalar::<bool>()
                .unwrap(),
            name == "residual_variance"
        );
        assert_eq!(
            output.link_exists("reduced_chi_squared"),
            name == "reduced_chi_squared"
        );
        assert_eq!(first(name), 1.8);
        assert_eq!(first("degrees_of_freedom"), 30.);
        assert!(!output.link_exists("chi_squared"));
        if path == FitPath::Counts {
            assert_eq!(first("half_deviance"), 27.);
        }
    }
}

fn confirm_free_temperature(fixture: &std::path::Path) {
    use nereids_io::project::{save_project, settings::FitParameter::Free};
    let mut snap = nereids_analysis::load_project(fixture).unwrap();
    let free = |start| Free {
        start,
        lower: Some(1.),
        upper: Some(650.),
    };
    snap.transmission.spectrum.temperature = Some(free(293.6));
    snap.endf_cache[0].1 = crate::walkthrough::fixture::material(26, 56);
    snap.flight_path_m = 45.;
    snap.isotope_density[0] = 0.0004;
    snap.transmission.spectrum.groups[0].density = nereids_analysis::defaults::density(0.0004);
    let file = fixture.with_file_name("free.h5");
    save_project(&file, &snap).unwrap();
    hdf5::File::open_rw(&file)
        .unwrap()
        .unlink("config/temperature_entered")
        .unwrap();
    let mut app = NereidsApp::new(&egui::Context::default(), None);
    let s = &mut app.state;
    crate::project::load_project_from_path(s, &file);
    crate::jobs::wait(s);
    assert_eq!(s.temperature_k, None);
    assert!(s.fit_temperature);
    assert!(
        s.notices.latest.detail.contains("Transmission")
            && s.notices.latest.detail.contains("293.6 K")
    );
    s.set_counts_charge_ratio_override(Some(1.));
    s.transmission_settings.instrument =
        Some(nereids_analysis::TransmissionInstrument::NoBroadening);
    s.selected_pixel = Some((0, 0));
    run(s, Selection::Pixel);
    crate::jobs::wait(s);
    assert!(
        s.notices.latest.detail.contains("temperature"),
        "{}",
        s.notices.latest.detail
    );
    assert!(s.pixel_fit_result.is_none());
    s.set_fit_input(FitInput::RawCounts);
    s.set_fit_input(FitInput::NormalizedTransmission);
    assert!(s.fit_temperature && s.temperature_k.is_none());
    s.temperature_k = Some(301.);
    run(s, Selection::Pixel);
    crate::jobs::wait(s);
    let result = s
        .pixel_fit_result
        .as_ref()
        .unwrap_or_else(|| panic!("{}", s.notices.latest.detail));
    assert_eq!(
        result
            .report
            .as_ref()
            .unwrap()
            .provenance
            .settings
            .spectrum
            .temperature,
        Some(free(301.))
    );
}

fn legacy_map(state: &mut crate::state::AppState, fixture: &std::path::Path) {
    use crate::guided::analyze::run::inspect;
    use std::sync::Arc;
    let mut old = nereids_analysis::load_project(fixture).unwrap();
    old.exposure_entered = Some(true);
    old.counts_charge_ratio_override = Some(1.);
    let single = state.pixel_fit_result.as_ref().unwrap();
    let expected = single.report.clone().unwrap();
    run(state, Selection::Map);
    crate::jobs::wait(state);
    let mut snapshot = crate::project::snapshot_from_state(state);
    old.normalized = snapshot.normalized;
    old.normalized_uncertainty = snapshot.normalized_uncertainty;
    old.energies = snapshot.energies;
    let map = std::sync::Arc::make_mut(snapshot.reports.map.as_mut().unwrap());
    let p = Arc::make_mut(&mut map.provenance);
    p.exposure = Some(nereids_analysis::Exposure::Override(1.));
    p.evaluations[0].evaluation.sha256 = Some("a".repeat(64));
    old.endf_cache[0].1.evaluation.sha256 = Some("a".repeat(64));
    old.reports = snapshot.reports;
    let path = fixture.with_file_name("prior.nrd.h5");
    nereids_io::project::save_project(&path, &old).unwrap();
    let mut reopened = crate::state::AppState::default();
    crate::project::load_project_from_path(&mut reopened, &path);
    crate::jobs::wait(&mut reopened);
    assert_eq!(reopened.fit_input, FitInput::RawCounts);
    assert!(
        reopened
            .notices
            .latest
            .detail
            .contains(crate::quantity::FIT_PAIRED)
    );
    assert_eq!(reopened.guided_step, crate::state::GuidedStep::Results);
    reopened.map_cursor = Some((0, 0));
    inspect(&mut reopened, 0, 0).unwrap();
    let pixel = crate::guided::analyze::map_pixel(&reopened, 0, 0).unwrap();
    assert_eq!(
        pixel.provenance.settings.path,
        nereids_analysis::FitPath::Transmission
    );
    assert_eq!(pixel.estimates[0].value, expected.estimates[0].value);
    assert_eq!(pixel.predicted, expected.predicted);
    let dir = tempfile::tempdir().unwrap();
    reopened.export_directory = Some(dir.path().to_owned());
    crate::jobs::start(
        &mut reopened,
        crate::notice::Operation::Export,
        crate::guided::result_widgets::run_export,
    );
    crate::jobs::wait(&mut reopened);
    for (name, value) in [
        ("Fe-56_density", pixel.estimates[0].value),
        ("temperature", pixel.estimates[1].value),
    ] {
        let file = dir.path().join(format!("{name}.tiff"));
        let (image, _) = nereids_io::tiff::load(&file, None, &Default::default()).unwrap();
        assert_eq!(image[[0, 0, 0]] as f32, value as f32);
    }
    old.endf_cache[0].1.evaluation.sha256 = Some("b".repeat(64));
    nereids_io::project::save_project(&path, &old).unwrap();
    crate::project::load_project_from_path(&mut reopened, &path);
    crate::jobs::wait(&mut reopened);
    let err = inspect(&mut reopened, 0, 0).unwrap_err();
    assert!(err.to_string().contains("original evaluation or refit"));
    assert!(crate::guided::analyze::map_pixel(&reopened, 0, 0).is_none());
    let stored = reopened.spatial_result.as_ref().unwrap();
    assert_eq!(
        stored.density_plane(0, false).unwrap()[[0, 0]],
        pixel.estimates[0].value
    );
    assert_eq!(
        stored.chi_squared_map[[0, 0]],
        pixel.statistic.reduced(pixel.degrees_of_freedom).unwrap()
    );
    let map = Arc::make_mut(old.reports.map.as_mut().unwrap());
    Arc::make_mut(&mut map.provenance).evaluations.clear();
    old.sample_data.as_mut().unwrap()[[0, 0, 0]] += 0.5;
    old.transmission.spectrum.energy_range_ev = Some((1., 100.));
    nereids_io::project::save_project(&path, &old).unwrap();
    crate::project::load_project_from_path(&mut reopened, &path);
    crate::jobs::wait(&mut reopened);
    assert_eq!(reopened.fit_input, FitInput::NormalizedTransmission);
    assert_eq!(reopened.fit_energy_range, Some((1., 100.)));
    let note = &reopened.notices.latest;
    assert!(!note.detail.contains(crate::quantity::FIT_PAIRED));
    let err = inspect(&mut reopened, 0, 0).unwrap_err();
    assert!(err.to_string().contains("original dataset"));
    old.sample_data.as_mut().unwrap()[[0, 0, 0]] -= 0.5;
    nereids_io::project::save_project(&path, &old).unwrap();
    crate::project::load_project_from_path(&mut reopened, &path);
    crate::jobs::wait(&mut reopened);
    inspect(&mut reopened, 0, 0).unwrap();
    let legacy = crate::guided::analyze::map_pixel(&reopened, 0, 0).unwrap();
    let warnings = &legacy.provenance.warnings;
    assert!(warnings.iter().any(|w| w.contains("cannot be checked")));
}

fn check_limits(report: &nereids_analysis::MapReport) {
    use egui_kittest::kittest::Queryable;
    use ndarray::arr2;
    let mut t = nereids_analysis::EstimateMap {
        value: arr2(&[[300., 320., 500.]]),
        standard_error: arr2(&[[f64::NAN; 3]]),
        bound: arr2(&[[0, 0, 2]]),
        determined: arr2(&[[1; 3]]),
    };
    let summary = |plane: &nereids_analysis::EstimateMap| {
        let mut notes = vec![];
        crate::fit_display::temperature_notes(
            plane,
            &arr2(&[[nereids_analysis::FITTED; 3]]),
            &arr2(&[[true; 3]]),
            &mut notes,
        );
        notes.join(" ")
    };
    assert!(summary(&t).contains("310.00 K (2 pixels, standard deviation 10.00 K)"));
    t.determined.fill(0);
    for start in [300., 350.] {
        t.value.fill(start);
        assert_eq!(summary(&t), "Pixels with undetermined temperature: 2");
    }
    t.bound.fill(3);
    assert_eq!(summary(&t), "Temperature held at 350 K");
    let mut map = report.clone();
    assert!(map.at_limit("missing").is_none());
    map.estimates.get_mut("temperature").unwrap().bound[[0, 0]] = 2;
    let (mut view, counts) = crate::fit_display::MapDisplay::from_report(std::sync::Arc::new(map));
    assert_eq!(view.limit_counts["temperature"], 1);
    view.temperature_map = Some(arr2(&[[300.]]));
    let mut ui = egui_kittest::Harness::builder().build_ui(|ui| {
        crate::guided::result_widgets::summary_card(ui, &view, false, counts.as_ref())
    });
    ui.run_steps(3);
    ui.get_by_label_contains("temperature at a limit in 1 pixel");
    assert!(ui.query_by_label_contains("Mean Free-gas").is_none());
    drop(ui);
    let dir = tempfile::tempdir().unwrap();
    let mut state = crate::state::AppState {
        spatial_result: Some(std::sync::Arc::new(view)),
        counts_spatial: counts,
        export_directory: Some(dir.path().to_owned()),
        export_format: crate::state::ExportFormat::Hdf5,
        ..Default::default()
    };
    crate::guided::result_widgets::run_export(&mut state);
    let file = hdf5::File::open(dir.path().join("nereids_results.hdf5")).unwrap();
    assert_eq!(
        file.dataset("at_limit_temperature")
            .unwrap()
            .read_raw::<f64>()
            .unwrap(),
        [1.]
    );
    assert!(
        file.dataset("temperature_standard_error")
            .unwrap()
            .read_raw::<f64>()
            .unwrap()[0]
            .is_nan()
    );
    let settings: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.path().join("fit-settings.json")).unwrap())
            .unwrap();
    assert_eq!(settings["limit_counts"]["temperature"], 1);
}

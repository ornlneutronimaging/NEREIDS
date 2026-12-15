use crate::app::NereidsApp;
use crate::guided::analyze::{Selection, run};
use crate::state::FitInput;

#[test]
fn fits_embedded_project_in_both_panels() {
    implicit_exposure("implicit-counts.nrd.h5", true);
    implicit_exposure("implicit-transmission.nrd.h5", false);
    let mut app = NereidsApp::new(&egui::Context::default(), None);
    let state = &mut app.state;
    let temp = tempfile::tempdir().unwrap();
    let fixture = crate::walkthrough::copy_fixture(temp.path(), "single-pixel.h5");
    confirm_free_temperature(&fixture);
    weighted_replay(&fixture);
    state.reference.temperature_k = Some(300.);
    crate::project::load_project_from_path(state, &fixture);
    crate::jobs::wait(state);
    assert!(state.response_missing());
    let notice = &state.notices.latest;
    assert!(notice.summary.contains("No instrument response"));
    assert_eq!(state.reference.temperature_k, None);
    assert_eq!(state.fit_input, FitInput::RawCounts);
    assert!(state.proton_charge_sample.is_none() && state.proton_charge_ob.is_none());
    assert!(state.notices.latest.detail.contains("no exposure"));
    state.set_counts_charge_ratio_override(Some(1.));
    state.transmission_settings.instrument =
        Some(nereids_analysis::TransmissionInstrument::NoBroadening);
    state.counts_settings.instrument = state.transmission_settings.instrument.clone();
    state.selected_pixel = Some((0, 0));
    crate::guided::normalize::normalize_data(state);
    let restore = supplied_transmission(state);
    run(state, Selection::Pixel);
    crate::jobs::wait(state);
    let result = state
        .pixel_fit_result
        .as_ref()
        .unwrap_or_else(|| panic!("{}", state.notices.latest.detail));
    let transmission = result.report.clone().unwrap();
    assert!(transmission.weight_warning.is_some());
    assert!(result.converged, "{result:?}");
    assert!(
        (result.densities[0] - std::f64::consts::LN_2).abs() < 1e-5,
        "{result:?}"
    );
    state.transmission_settings.spectrum.calibrate_time_zero = true;
    let missing = crate::guided::analyze::calibrate_pixel(state).unwrap_err();
    assert!(missing.to_string().contains("reference temperature"));
    state.reference.temperature_k = Some(0.);
    let missing = crate::guided::analyze::calibrate_pixel(state).unwrap_err();
    assert!(missing.to_string().contains("reference density"));
    state.reference_groups = crate::panel_settings::transmission(state).spectrum.groups;
    state.reference.densities = vec![Some(0.4)];
    let worker = crate::jobs::snapshot(state)();
    let (_, report) = crate::guided::analyze::calibrate_pixel(&worker).unwrap();
    assert_eq!(report.weight_warning, transmission.weight_warning);
    state.transmission_settings.spectrum.calibrate_time_zero = false;
    state.transmission_settings.spectrum.calibrate_flight_path = false;
    let calibration = crate::guided::analyze::calibrate_pixel(state).unwrap_err();
    assert_eq!(
        calibration.to_string(),
        "Free at least one geometry or pulse parameter for calibration."
    );
    let saved_path = state.geometry.flight_path_m.take();
    let error = crate::guided::analyze::calibrate_pixel(state).unwrap_err();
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
    restore(state);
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

    resave::masked_report(state);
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
    parsed_pixel_checks(state, temp.path());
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
    if let Some(path) = std::env::var_os("NEREIDS_GUI_REPORTS") {
        std::fs::write(
            std::path::Path::new(&path).with_extension("map.json"),
            serde_json::to_vec(&map.error_summary).unwrap(),
        )
        .unwrap();
    }
    crate::guided::result_widgets::export_markdown(temp.path(), &[], &[], map, &[]).unwrap();
    let markdown = std::fs::read_to_string(temp.path().join("nereids_report.md")).unwrap();
    assert!(map.error_summary.lines.iter().all(|s| markdown.contains(s)));
    let report = map.report.as_ref().unwrap();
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
    let regional = temp.path().join("regional.nrd.h5");
    crate::project::on_save_project_picked(
        state,
        regional.clone(),
        crate::state::SaveDataMode::Embedded,
    );
    crate::jobs::wait(state);
    crate::project::load_project_from_path(state, &regional);
    crate::jobs::wait(state);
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

    damaged_inputs(&regional);
    state.set_counts_charge_ratio_override(None);
    crate::edits::restored(state, None, None);
    for cursor in [None, Some((0, 0))] {
        state.map_cursor = cursor;
        assert_ne!(crate::edits::stale(state), Some("Exposure"));
        state.set_counts_charge_ratio_override(Some(2.));
        assert_eq!(crate::edits::stale(state), Some("Exposure"));
        state.set_counts_charge_ratio_override(None);
        state.proton_charge_sample = Some(3.);
        state.proton_charge_ob = Some(3.);
        assert_ne!(crate::edits::stale(state), Some("Exposure"));
        state.proton_charge_sample = None;
        state.proton_charge_ob = None;
    }
    state.set_counts_charge_ratio_override(Some(1.));

    state.guided_step = crate::state::GuidedStep::Results;
    state.map_cursor = None;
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

mod resave;

fn confirm_free_temperature(fixture: &std::path::Path) {
    use nereids_io::project::{save_project, settings::FitParameter::Free};
    let mut snap = nereids_analysis::load_project(fixture).unwrap();
    let free = |start| Free {
        bound_source: nereids_analysis::BoundSource::Unknown,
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
    assert_eq!(s.fit_input, FitInput::RawCounts);
    assert!(
        s.notices.latest.detail.contains("Transmission")
            && s.notices.latest.detail.contains("293.6 K")
    );
    s.set_counts_charge_ratio_override(Some(1.));
    crate::guided::normalize::normalize_data(s);
    let _restore = supplied_transmission(s);
    assert_eq!(s.temperature_k, None);
    assert!(s.fit_temperature);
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

fn damaged_inputs(path: &std::path::Path) {
    use nereids_analysis::load_project;
    use nereids_io::project::save_project;
    let mut project = load_project(path).unwrap();
    let inputs = project.reports.inputs.as_ref().unwrap();
    for context in [&inputs.single, &inputs.map] {
        let context = context.as_ref().unwrap();
        assert!(context.pulse.is_none() && !context.unweighted);
    }
    project.unweighted = true;
    project.resolution_enabled = true;
    project.resolution_kind = "gaussian".into();
    project.delta_t_us = Some(2.);
    project.delta_l_m = Some(0.);
    let copy = path.with_file_name("damaged.h5");
    save_project(&copy, &project).unwrap();
    let mut app = NereidsApp::new(&egui::Context::default(), None);
    let state = &mut app.state;
    for damaged in [false, true] {
        if damaged {
            let file = hdf5::File::open_rw(&copy).unwrap();
            file.unlink("results/inputs/uncertainty_revision").unwrap();
        }
        crate::project::load_project_from_path(state, &copy);
        crate::jobs::wait(state);
        assert!(state.unweighted && state.resolution_enabled);
        assert!(state.pixel_fit_result.as_ref().unwrap().report.is_some());
        assert!(state.spatial_result.as_ref().unwrap().report.is_some());
        state.guided_step = crate::state::GuidedStep::Results;
        for cursor in [None, Some((0, 0))] {
            state.map_cursor = cursor;
            assert_eq!(crate::edits::unknown_inputs(state), damaged);
            crate::edits::banner(state);
            let expected = if damaged {
                "Saved fit inputs are unknown."
            } else {
                "Pulse settings changed since this fit."
            };
            assert_eq!(state.notices.latest.summary, expected);
        }
    }
    let reports = crate::project::snapshot_from_state(state).reports;
    assert!(reports.fit.is_some() && reports.map.is_some());
    let saved = reports.inputs.unwrap();
    assert!(saved.single.is_none() && saved.map.is_none());
}

fn weighted_replay(fixture: &std::path::Path) {
    use crate::guided::{analyze::run::inspect, load, normalize};
    use crate::state::{InputMode, SaveDataMode};
    let mut app = NereidsApp::new(&egui::Context::default(), None);
    let state = &mut app.state;
    let saved = fixture.with_file_name("weighted.nrd.h5");
    let open = |s: &mut crate::state::AppState, path: &std::path::Path| {
        crate::project::load_project_from_path(s, path);
        crate::jobs::wait(s);
        assert_eq!(s.project_file_path.as_deref(), Some(path));
    };
    open(state, fixture);
    state.input_mode = InputMode::TransmissionTiff;
    state.open_beam_data = None;
    state.sample_data = Some(ndarray::Array3::from_elem((16, 1, 1), 0.5).into());
    state.uncertainties = Some(ndarray::Array3::from_elem((16, 1, 1), 0.01).into());
    state.unweighted = false;
    state.transmission_settings.instrument =
        Some(nereids_analysis::TransmissionInstrument::NoBroadening);
    state.invalidate_fit_results();
    normalize::prepare_transmission(state);
    run(state, Selection::Map);
    crate::jobs::wait(state);
    let map = state
        .spatial_result
        .as_ref()
        .unwrap()
        .report
        .as_ref()
        .unwrap();
    assert!(!map.unweighted && map.provenance.exposure.is_none());
    crate::project::on_save_project_picked(state, saved.clone(), SaveDataMode::Embedded);
    crate::jobs::wait(state);
    open(state, &saved);
    assert!(state.map_inputs.is_none());
    state.map_cursor = Some((0, 0));
    let ratio = state.counts_charge_ratio_override;
    state.counts_charge_ratio_override = Some(1.7);
    assert_ne!(crate::edits::stale(state), Some("Exposure"));
    state.counts_charge_ratio_override = ratio;
    inspect(state, 0, 0).unwrap();
    hdf5::File::open_rw(&saved)
        .unwrap()
        .unlink("results/inputs/uncertainty_revision")
        .unwrap();
    open(state, &saved);
    let sigma = fixture.with_file_name("sigma.tiff");
    {
        let mut stack =
            tiff::encoder::TiffEncoder::new(std::fs::File::create(&sigma).unwrap()).unwrap();
        for _ in 0..16 {
            stack
                .write_image::<tiff::encoder::colortype::Gray32Float>(1, 1, &[0.02])
                .unwrap();
        }
    }
    load::uncertainties(state, sigma);
    normalize::prepare_transmission(state);
    assert_eq!(
        state.normalized.as_ref().unwrap().uncertainty[[0, 0, 0]],
        0.02_f32 as f64
    );
    let resaved = fixture.with_file_name("resaved.nrd.h5");
    crate::project::on_save_project_picked(state, resaved.clone(), SaveDataMode::Embedded);
    crate::jobs::wait(state);
    open(state, &resaved);
    assert!(
        state.map_inputs.is_none() && crate::guided::analyze::run::map_pixel(state, 0, 0).is_none()
    );
    assert!(
        inspect(state, 0, 0)
            .unwrap_err()
            .to_string()
            .contains("original uncertainties")
    );
    assert!(crate::edits::saved(state).map.is_none());
    state.geometry.flight_path_m = Some(48.);
    assert_eq!(crate::edits::stale(state), Some(crate::quantity::PATH.name));
}

fn parsed_pixel_checks(state: &crate::state::AppState, dir: &std::path::Path) {
    use crate::state::{SessionCache, resume_session};
    use nereids_analysis::{Isotopes, Param, defaults, load_project, map, predict_pixel};
    use nereids_io::project::{read_project_review, save_project};
    use std::sync::Arc;
    let iron =
        nereids_endf::parser::parse_endf(include_str!("../../../tests/data/rml/Fe-56-lrf3.endf"))
            .unwrap();
    let isotopes = Isotopes::from([((26, 56), Arc::new(iron.clone()))]);
    let (data, _) = state.map_inputs.as_deref().unwrap();
    let mut project = crate::project::snapshot_from_state(state);
    project.endf_cache = vec![("Fe-56".into(), iron)];
    let mut settings = state
        .spatial_result
        .as_ref()
        .unwrap()
        .report
        .as_ref()
        .unwrap()
        .provenance
        .settings
        .clone();
    settings.spectrum.temperature = Some(Param::Fixed(0.));
    settings.spectrum.reference_ev = Some(10.);
    settings.spectrum.normalization[1] = Param::Free {
        start: 0.,
        lower: Some(0.),
        upper: Some(0.2),
        bound_source: Default::default(),
    };
    let mask = ndarray::Array2::from_elem((1, 1), true);
    let report = Arc::new(map(data, &mask, &isotopes, &settings, None, &|_, _, _| false).unwrap());
    let pixel = predict_pixel(data, &isotopes, &report, 0, 0).unwrap();
    let expected = &report.pixel_checks;
    assert_eq!(pixel.pixel_checks.as_ref(), Some(&expected[&0]));
    assert!(!expected[&0].conditional_covariance.is_empty());
    assert!(
        !expected[&0].bound_effects.is_empty(),
        "{:?}",
        pixel.estimates
    );
    project.counts = settings;
    project.reports.map = Some(report.clone());
    project.reports.fit = Some(Arc::new(pixel));
    project.sample_data = state.sample_data.as_deref().cloned();
    project.open_beam_data = state.open_beam_data.as_deref().cloned();
    for mode in ["linked", "embedded"] {
        project.data_mode = mode.into();
        let path = dir.join(format!("iron-{mode}.h5"));
        save_project(&path, &project).unwrap();
        let saved = load_project(&path).unwrap();
        let review = read_project_review(&path, |p| defaults::fit(vec![], p)).unwrap();
        for r in [saved.reports, review.reports] {
            let reopened = r.map.unwrap();
            let exposure = Some(nereids_analysis::RecordedExposure::Override(1.));
            assert_eq!(reopened.provenance.exposure, exposure);
            assert_eq!(r.fit.as_ref().unwrap().provenance.exposure, exposure);
            assert_eq!(&reopened.pixel_checks, expected);
            assert_eq!(r.fit.unwrap().pixel_checks.as_ref(), Some(&expected[&0]));
            assert_eq!(
                predict_pixel(data, &isotopes, &reopened, 0, 0)
                    .unwrap()
                    .pixel_checks
                    .as_ref(),
                Some(&expected[&0])
            );
        }
        let key = "results/map_report/pixel_checks";
        let mut invalid = expected.clone();
        invalid.get_mut(&0).unwrap().bound_effects[0].target = report.names.len();
        {
            let file = hdf5::File::open_rw(&path).unwrap();
            file.unlink(key).unwrap();
            file.new_dataset_builder()
                .with_data(&serde_json::to_vec(&invalid).unwrap())
                .create(key)
                .unwrap();
        }
        let recovered = load_project(&path).unwrap();
        let plane = recovered.reports.map.unwrap();
        assert_eq!(plane.status, report.status);
        assert!(plane.checks(0, 0).is_none());
        assert_eq!(plane.pixel_checks.len() + 1, expected.len());
        assert_eq!(
            recovered.reports.fit.unwrap().pixel_checks.as_ref(),
            Some(&expected[&0])
        );
        assert!(recovered.load_notice.unwrap().contains("diagnostic"));
        {
            let file = hdf5::File::open_rw(&path).unwrap();
            file.unlink(key).unwrap();
            file.new_dataset_builder()
                .with_data(b"{".as_slice())
                .create(key)
                .unwrap();
        }
        let partial = read_project_review(&path, |p| defaults::fit(vec![], p)).unwrap();
        assert!(partial.notice.unwrap().contains("diagnostic"));
        assert_eq!(partial.reports.map.unwrap().status, report.status);
        hdf5::File::open_rw(&path).unwrap().unlink(key).unwrap();
        let old = load_project(&path).unwrap().reports.map.unwrap();
        assert!(
            predict_pixel(data, &isotopes, &old, 0, 0)
                .unwrap()
                .pixel_checks
                .is_none()
        );
    }
    let mut hot = data.clone();
    let center = nereids_core::units::EnergyScale::nominal(project.flight_path_m).tof_us(27791.)
        + project.delay_us;
    hot.axis.values = (0..=16)
        .map(|i| center + 0.02 * (f64::from(i) - 8.))
        .collect();
    project.measured_edges_us = Some(hot.axis.values.clone());
    project.counts.spectrum.temperature = Some(Param::Free {
        start: 300.,
        lower: Some(100.),
        upper: Some(600.),
        bound_source: Default::default(),
    });
    project.counts.spectrum.normalization[1] = Param::Fixed(0.);
    project.counts.spectrum.groups[0].density = defaults::density(0.002);
    let retried = map(&hot, &mask, &isotopes, &project.counts, None, &|_, _, _| {
        false
    })
    .unwrap();
    let fit = predict_pixel(&hot, &isotopes, &retried, 0, 0).unwrap();
    let attempts = fit.pixel_checks.clone().unwrap();
    assert!(matches!(
        attempts.temperature,
        nereids_analysis::RetryStatus::Attempted(_)
    ));
    project.reports.fit = Some(Arc::new(fit));
    project.reports.map = Some(Arc::new(retried));
    let path = dir.join("iron-retry.h5");
    save_project(&path, &project).unwrap();
    let reopened = load_project(&path).unwrap().reports;
    assert!(attempts.shape.as_ref().is_some_and(|s| !s.is_empty()));
    assert_eq!(reopened.fit.unwrap().pixel_checks.as_ref(), Some(&attempts));
    assert_eq!(reopened.map.unwrap().checks(0, 0), Some(&attempts));
    let mut session = crate::state::AppState::default();
    session.fitting_type = state.fitting_type;
    session.data_type = state.data_type;
    session.spatial_result = Some(Arc::new(
        crate::fit_display::MapDisplay::from_report(report.clone()).0,
    ));
    let cache = SessionCache::from_state(&session).unwrap();
    let restored = resume_session(&cache);
    assert_eq!(&restored.archived_checks.as_ref().unwrap().pixels, expected);
    assert!(restored.spatial_result.is_none());
    let mut old = serde_json::to_value(cache).unwrap();
    old.as_object_mut().unwrap().remove("checks");
    assert!(
        serde_json::from_value::<SessionCache>(old)
            .unwrap()
            .checks
            .is_none()
    );
}

fn implicit_exposure(name: &str, counts: bool) {
    let temp = tempfile::tempdir().unwrap();
    let original = crate::walkthrough::copy_fixture(temp.path(), name);
    let saved = temp.path().join("saved.nrd.h5");
    for path in [&original, &saved] {
        let state = &mut crate::state::AppState::default();
        crate::project::load_project_from_path(state, path);
        crate::jobs::wait(state);
        let notice = &state.notices.latest;
        assert!(
            notice.detail.contains("assumed equal exposure"),
            "{}",
            notice.detail
        );
        assert_eq!(state.fit_input, FitInput::RawCounts);
        assert_eq!(
            notice.detail.contains("Saved fit used transmission ratios"),
            !counts
        );
        assert!(state.exposure().is_err());
        let fit = state
            .pixel_fit_result
            .as_ref()
            .unwrap()
            .report
            .as_ref()
            .unwrap();
        let map = state
            .spatial_result
            .as_ref()
            .unwrap()
            .report
            .as_ref()
            .unwrap();
        for provenance in [&fit.provenance, &map.provenance] {
            assert_eq!(
                serde_json::to_value(provenance).unwrap()["exposure"],
                "Equal"
            );
        }
        assert!((fit.estimates[0].value - std::f64::consts::LN_2).abs() < 1e-5);
        assert!((map.estimates[&map.names[0]].value[[0, 0]] - std::f64::consts::LN_2).abs() < 1e-5);
        if path == &saved {
            use std::sync::Arc;
            let display = Arc::make_mut(state.spatial_result.as_mut().unwrap());
            let recorded = Arc::make_mut(display.report.as_mut().unwrap());
            let density = std::f64::consts::LN_2 * 2.;
            recorded
                .estimates
                .get_mut(&recorded.names[0])
                .unwrap()
                .value[[0, 0]] = density;
            recorded.iterations[[0, 0]] = 317;
            assert!(state.map_inputs.is_none());
            run::inspect(state, 0, 0).unwrap();
            let pixel = run::map_pixel(state, 0, 0).unwrap();
            assert_eq!(pixel.estimates[0].value, density);
            assert_eq!(pixel.iterations, 317);
            let original = run::result_spectrum(state, &pixel).unwrap();
            assert_eq!(original.values, vec![0.5; 16]);
            state.counts_charge_ratio_override = Some(2.);
            let live = run::display_spectrum(
                state,
                state.normalized.as_deref().unwrap(),
                pixel.selection.clone(),
            )
            .unwrap();
            assert_eq!(live.values, vec![0.25; 16]);
            let mut region = (*pixel).clone();
            region.selection = nereids_analysis::Selection::Region(vec![nereids_analysis::Rect {
                y_start: 0,
                y_end: 1,
                x_start: 0,
                x_end: 1,
            }]);
            assert_eq!(
                run::result_spectrum(state, &region).unwrap().values,
                original.values
            );
            let restored = run::result_spectrum(state, &pixel).unwrap();
            assert_eq!(restored.values, original.values);
            assert_eq!(restored.axis.values, pixel.provenance.axis.values);
            state.counts_charge_ratio_override = None;
            let beam = state.open_beam_data.take();
            assert!(
                run::result_spectrum(state, &pixel)
                    .unwrap_err()
                    .contains("open-beam")
            );
            state.open_beam_data = beam;
            if counts {
                state.map_cursor = None;
                let display = state.pixel_fit_result.as_mut().unwrap();
                let fit = Arc::make_mut(display.report.as_mut().unwrap());
                let arms = Arc::make_mut(fit.counts.as_mut().unwrap());
                for i in [0, 7, 15] {
                    arms.sample[i] = 0;
                    arms.open[i] = 0;
                    fit.residuals.values[i] = None;
                }
                state.export_directory = Some(temp.path().into());
                crate::jobs::start(
                    state,
                    crate::notice::Operation::Export,
                    crate::guided::result_widgets::run_export,
                );
                crate::jobs::wait(state);
                let file = std::fs::read(temp.path().join("fit.json")).unwrap();
                let saved: serde_json::Value = serde_json::from_slice(&file).unwrap();
                assert_eq!(saved["counts"]["sample"], serde_json::json!(vec![50; 16]));
                assert_eq!(saved["counts"]["open"], serde_json::json!(vec![100; 16]));
                assert!(saved["residuals"]["values"][7].is_null());
            }
            assert_eq!(pixel.counts.is_some(), counts);
            assert_eq!(pixel.predicted.len(), 16);
            assert!(pixel.predicted.iter().all(|v| (v - 0.25).abs() < 1e-6));
            assert!(state.exposure().is_err());
        } else {
            crate::project::on_save_project_picked(
                state,
                saved.clone(),
                crate::state::SaveDataMode::Embedded,
            );
            crate::jobs::wait(state);
        }
    }
}

pub(crate) fn supplied_transmission(
    state: &mut crate::state::AppState,
) -> impl FnOnce(&mut crate::state::AppState) + use<> {
    let pair = (
        state.sample_data.take(),
        state.open_beam_data.take(),
        state.input_mode,
        state.uncertainty_is_estimated,
    );
    state.input_mode = crate::state::InputMode::TransmissionTiff;
    state.sample_data = Some(state.normalized.as_ref().unwrap().transmission.clone());
    state.uncertainty_is_estimated = false;
    state.set_fit_input(FitInput::NormalizedTransmission);
    move |s| {
        (
            s.sample_data,
            s.open_beam_data,
            s.input_mode,
            s.uncertainty_is_estimated,
        ) = pair;
        s.set_fit_input(FitInput::RawCounts);
    }
}

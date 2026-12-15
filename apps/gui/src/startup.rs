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

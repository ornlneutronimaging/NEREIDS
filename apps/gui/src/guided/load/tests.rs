mod pair;
use super::*;

#[test]
fn open_beam_grid_in_either_load_order() {
    let dir = tempfile::tempdir().unwrap();
    reference_measurement(dir.path());
    pair::estimator(dir.path());
    let mut events = AppState::default();
    recognize(
        &mut events,
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/io/events.h5"),
    );
    events.event_height = 1;
    events.event_width = 2;
    events.event_n_bins = 2;
    events.event_tof_min_us = 97.;
    events.event_tof_max_us = 108.;
    super::super::bin::histogram_events(&mut events);
    let note = events.nexus_notes[0].as_deref().unwrap();
    assert!(
        note.contains("Unit missing. Read as nanoseconds.")
            && note.contains("add the units attribute")
    );
    assert!(
        events
            .provenance_log
            .iter()
            .any(|e| e.message.contains("Sample events.h5. Unit missing."))
    );
    use egui_kittest::{Harness, kittest::Queryable};
    let text = note.to_owned();
    let view = Harness::builder().build_ui(|ui| show_loaded_info(ui, &mut events));
    view.get_by_label(&text);
    let path = dir.path().join("angles.h5");
    std::fs::copy(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/io/angles.h5"),
        &path,
    )
    .unwrap();
    for unit_missing in [false, true] {
        let beam = dir.path().join("mismatch.h5");
        std::fs::copy(&path, &beam).unwrap();
        let times = [1., 3., 9.];
        {
            let h = hdf5::File::open_rw(&beam)
                .unwrap()
                .group("entry/histogram")
                .unwrap();
            if unit_missing {
                h.unlink("time_of_flight").unwrap();
                h.new_dataset_builder()
                    .with_data(&times)
                    .create("time_of_flight")
                    .unwrap();
            } else {
                h.dataset("time_of_flight")
                    .unwrap()
                    .write_raw(&times)
                    .unwrap();
            }
        }
        let mut state = AppState::default();
        recognize(&mut state, path.clone());
        state.file_dialogs.test_picks = Some([beam].into());
        hdf5_ob_picker(&mut state);
        crate::file_dialog::dispatch_results(&mut state);
        crate::jobs::wait(&mut state);
        assert!(state.sample_data.is_some() && state.open_beam_data.is_none());
        let notice = &state.notices.latest;
        assert_eq!(notice.operation, Some(crate::notice::Operation::Beam));
        let reason = "The sample and open beam use different bin edges. Choose matching time bins.";
        let note = if unit_missing {
            " Open beam. Unit missing. Read as nanoseconds. No bins start after light arrival \
             at the nominal geometry. Check the flight path and add the units attribute to the file."
        } else {
            ""
        };
        assert_eq!(notice.summary, format!("{reason}{note}"));
    }
    let other = dir.path().join("other.h5");
    std::fs::copy(&path, &other).unwrap();
    hdf5::File::open_rw(&path)
        .unwrap()
        .dataset("entry/pixel_masks/dead")
        .unwrap()
        .write_raw(&[1u8, 0, 1, 0])
        .unwrap();
    hdf5::File::open_rw(&other)
        .unwrap()
        .dataset("entry/pixel_masks/dead")
        .unwrap()
        .write_raw(&[1u8, 1, 0, 0])
        .unwrap();
    for beam_first in [true, false] {
        let mut state = AppState {
            hdf5_path: Some(path.clone()),
            ..Default::default()
        };
        if beam_first {
            on_hdf5_ob_picked(&mut state, other.clone(), None);
        }
        load_hdf5_histogram(&mut state);
        if !beam_first {
            on_hdf5_ob_picked(&mut state, other.clone(), None);
        }
        let combined = ndarray::arr2(&[[true, true], [true, false]]);
        assert_eq!(state.dead_pixels.as_ref(), Some(&combined));
        assert_eq!(
            crate::project::snapshot_from_state(&state).dead_pixels,
            Some(combined)
        );
        on_hdf5_ob_picked(&mut state, path.clone(), None);
        assert_eq!(state.dead_pixels, state.file_dead_pixels);
        on_hdf5_ob_picked(&mut state, other.clone(), None);
        clear_beam(&mut state);
        assert_eq!(state.dead_pixels, state.file_dead_pixels);
    }
    let clean = dir.path().join("clean.h5");
    std::fs::copy(&path, &clean).unwrap();
    hdf5::File::open_rw(&clean)
        .unwrap()
        .unlink("entry/pixel_masks/dead")
        .unwrap();
    for sample in [&path, &clean] {
        let mut state = AppState {
            input_mode: InputMode::Hdf5Histogram,
            hdf5_path: Some(sample.clone()),
            ..Default::default()
        };
        load_hdf5_histogram(&mut state);
        let expected = state.file_dead_pixels.clone();
        on_hdf5_ob_picked(&mut state, other.clone(), None);
        let file = dir.path().join("pair.nrd.h5");
        crate::project::on_save_project_picked(
            &mut state,
            file.clone(),
            crate::state::SaveDataMode::Embedded,
        );
        crate::jobs::wait(&mut state);
        let mut reopened = AppState::default();
        crate::project::load_project_from_path(&mut reopened, &file);
        crate::jobs::wait(&mut reopened);
        assert_eq!(reopened.dead_pixels, state.dead_pixels);
        assert_eq!(reopened.beam_dead_pixels, state.beam_dead_pixels);
        on_hdf5_ob_picked(&mut reopened, clean.clone(), None);
        assert!(
            reopened.open_beam_data.is_some(),
            "{}",
            reopened.notices.latest.detail
        );
        assert_eq!(reopened.dead_pixels, expected);
        hdf5::File::open_rw(&file)
            .unwrap()
            .dataset("intermediate/beam_dead_pixels")
            .unwrap()
            .write_raw(&[0u8; 4])
            .unwrap();
        crate::project::load_project_from_path(&mut reopened, &file);
        crate::jobs::wait(&mut reopened);
        assert_eq!(reopened.dead_pixels, state.dead_pixels);
        assert_eq!(reopened.file_dead_pixels, state.dead_pixels);
        assert!(reopened.beam_dead_pixels.is_none());
    }
    let mut session = AppState {
        input_mode: InputMode::Hdf5Histogram,
        hdf5_path: Some(path.clone()),
        hdf5_ob_path: Some(path.clone()),
        ..Default::default()
    };
    tiff::reload(&mut session);
    let sample = session.sample_data.clone().unwrap();
    session.sample_data = Some(Arc::new(ndarray::Array3::zeros((sample.dim().0 + 1, 1, 1))));
    tiff::reload(&mut session);
    assert_eq!(session.sample_data.as_ref().unwrap().dim(), sample.dim());
    let sample = session.sample_data.clone().unwrap();
    let beam = session.open_beam_data.clone().unwrap();
    session.rebin_factor = 2;
    session.rois.push(crate::state::RoiSelection {
        y_start: 0,
        y_end: 1,
        x_start: 0,
        x_end: 1,
    });
    let bad = dir.path().join("bad.h5");
    std::fs::write(&bad, b"invalid").unwrap();
    session.hdf5_ob_path = Some(bad.clone());
    tiff::reload(&mut session);
    assert!(session.notices.latest.operation == Some(crate::notice::Operation::Beam));
    session.hdf5_path = Some(bad);
    tiff::reload(&mut session);
    assert!(session.notices.latest.operation == Some(crate::notice::Operation::Nexus));
    assert!(Arc::ptr_eq(&sample, session.sample_data.as_ref().unwrap()));
    assert!(Arc::ptr_eq(&beam, session.open_beam_data.as_ref().unwrap()));
    assert_eq!((session.rebin_factor, session.rois.len()), (2, 1));
    for beam_first in [true, false] {
        let mut state = AppState::default();
        if beam_first {
            on_hdf5_ob_picked(&mut state, path.clone(), None);
            assert!(state.open_beam_data.is_some());
        }
        state.sample_data = Some(Arc::new(ndarray::Array3::zeros((2, 2, 2))));
        state.axis.values = vec![1., 3.0_f64.next_up(), 9.];
        if beam_first {
            pair_open_beam(&mut state, None);
        } else {
            on_hdf5_ob_picked(&mut state, path.clone(), None);
        }
        assert!(state.open_beam_data.is_none());
        assert!(state.hdf5_ob_path.is_none());
        assert!(
            state
                .notices
                .latest
                .detail
                .contains("TOF bin edges must match at index 1")
        );
    }
    use nereids_physics::resolution::{GaussianParams, Resolution};
    let mut calibrated = AppState::default();
    pick(&mut calibrated, DialogIntent::OpenData, &path);
    let unsupported = dir.path().join("unsupported.nxs");
    hdf5::File::create(&unsupported)
        .unwrap()
        .create_group("entry")
        .unwrap();
    let kept = calibrated.sample_data.clone().unwrap();
    crate::jobs::start(&mut calibrated, crate::notice::Operation::Nexus, move |s| {
        recognize(s, unsupported)
    });
    crate::jobs::wait(&mut calibrated);
    assert!(calibrated.load_error && calibrated.notices.latest.summary.contains("histogram"));
    assert!(Arc::ptr_eq(&kept, calibrated.sample_data.as_ref().unwrap()));
    calibrated.apply_calibration(
        nereids_physics::calibration::Calibration::new(
            nereids_core::units::EnergyScale::nominal(20.2),
            Resolution::Gaussian(GaussianParams::new(20.2, 0., 0., 0.).unwrap()),
        ),
        None,
    );
    hdf5::File::open_rw(&path)
        .unwrap()
        .dataset("entry/histogram/time_of_flight")
        .unwrap()
        .write_raw(&[1000., 4000., 9000.])
        .unwrap();
    reload(&mut calibrated);
    assert_eq!(calibrated.axis.values, [1., 4., 9.]);
    assert!(calibrated.calibration.is_none());
}

fn reload(s: &mut AppState) {
    crate::jobs::start(s, crate::notice::Operation::Tiff, tiff::reload);
    crate::jobs::wait(s);
    assert!(!s.load_error, "{}", s.notices.latest.detail);
}

fn reference_measurement(dir: &std::path::Path) {
    use crate::state::SessionCache;
    let original = crate::walkthrough::copy_fixture(dir, "offset-histogram.h5");
    let other = crate::walkthrough::copy_fixture(dir, "missing-flight-path.h5");
    let mut pending = AppState {
        kind_override: Some(InputMode::Hdf5Event),
        ..Default::default()
    };
    pick(&mut pending, DialogIntent::OpenData, &other);
    let saved = SessionCache::from_state(&pending).unwrap();
    let mut resumed = crate::state::resume_session(&saved);
    pick(&mut resumed, DialogIntent::OpenData, &other);
    assert_eq!(resumed.input_mode, InputMode::Hdf5Event);
    let mut state = AppState {
        fitting_type: Some(FittingType::Single),
        data_type: Some(DataType::PreNormalized),
        input_mode: InputMode::Hdf5Histogram,
        hdf5_path: Some(original.clone()),
        ..Default::default()
    };
    load_hdf5_histogram(&mut state);
    assert!(state.sample_data.is_some());
    state.isotope_entries.push(crate::state::IsotopeEntry {
        z: 26,
        a: 56,
        symbol: "Fe-56".into(),
        initial_density: 0.1,
        resonance_data: None,
        enabled: true,
        endf_status: crate::state::EndfStatus::Pending,
    });
    state.reference_groups = crate::panel_settings::transmission(&state).spectrum.groups;
    state.reference.temperature_k = Some(312.);
    state.reference.densities = vec![Some(0.08)];
    let saved = SessionCache::from_state(&state).unwrap();
    let mut resumed = crate::state::resume_session(&saved);
    assert!(
        resumed.reference_matches(
            &crate::panel_settings::transmission(&resumed)
                .spectrum
                .groups
        )
    );
    assert_eq!(resumed.reference, state.reference);
    assert!(!resumed.panels_initialized);
    resumed.isotope_entries[0].initial_density = 0.25;
    crate::panel_settings::initialize(&mut resumed);
    for panel in [&resumed.transmission_settings, &resumed.counts_settings] {
        assert_eq!(panel.spectrum.groups[0].density.start(), 0.25);
    }
    resumed.hdf5_path = Some(dir.join("absent.h5"));
    load_hdf5_histogram(&mut resumed);
    assert!(resumed.load_error);
    assert_eq!(resumed.reference, state.reference);
    on_hdf5_sample_picked(&mut resumed, original);
    load_hdf5_histogram(&mut resumed);
    assert!(resumed.sample_data.is_some());
    assert_eq!(resumed.reference, state.reference);
    resumed.rebin_factor = 2;
    crate::guided::rebin::apply_rebin(&mut resumed).unwrap();
    assert_eq!(resumed.reference, state.reference);
    tiff::reload(&mut resumed);
    assert!(!resumed.rebin_applied);
    assert_eq!(resumed.reference, state.reference);
    let mut resumed = crate::state::resume_session(&saved);
    on_hdf5_sample_picked(&mut resumed, other);
    load_hdf5_histogram(&mut resumed);
    assert_eq!(resumed.sample_data.as_ref().unwrap().dim().0, 16);
    assert_eq!(resumed.reference, Default::default());
}

pub(crate) fn acquisition_changes(
    dir: &std::path::Path,
    calibrated: &AppState,
    replaced: &AppState,
) {
    let input: &std::path::Path = &crate::walkthrough::copy_fixture(dir, "missing-flight-path.h5");
    use crate::file_dialog::DialogIntent;
    let mut state = AppState::default();
    pick(&mut state, DialogIntent::OpenData, input);
    let sample = state.sample_data.clone().unwrap();
    state.geometry.flight_path_m = Some(19.);
    for path in [input.to_owned(), dir.join("other-beam.h5")] {
        if path != input {
            std::fs::copy(input, &path).unwrap();
        }
        state.proton_charge_sample = Some(2.);
        state.proton_charge_ob = Some(1.);
        let beam = DialogIntent::Hdf5OpenBeam {
            mode: state.input_mode,
            event_params: state.draft_binning(),
        };
        pick(&mut state, beam, &path);
        assert!(state.open_beam_data.is_some() && !state.exposure_entered());
        assert!(state.notices.latest.detail.contains("proton charges"));
        assert!(Arc::ptr_eq(&sample, state.sample_data.as_ref().unwrap()));
        assert_eq!(state.geometry.flight_path_m, Some(19.));
    }
    state.counts_charge_ratio_override = Some(2.);
    let beam = state.hdf5_ob_path.clone().unwrap();
    let attach = |s: &mut AppState| {
        pick(
            s,
            DialogIntent::Hdf5OpenBeam {
                mode: s.input_mode,
                event_params: s.draft_binning(),
            },
            &beam,
        )
    };
    state.proton_charge_sample = Some(3.);
    state.proton_charge_ob = Some(2.);
    attach(&mut state);
    for resume in [false, true] {
        if resume {
            state = crate::state::resume_session(
                &crate::state::SessionCache::from_state(&state).unwrap(),
            );
        }
        pick(&mut state, DialogIntent::OpenData, input);
        attach(&mut state);
        assert_eq!(state.proton_charge_sample, Some(3.));
        assert_eq!(state.proton_charge_ob, Some(2.));
        assert_eq!(state.counts_charge_ratio_override, Some(2.));
    }
    let missing = DialogIntent::Hdf5OpenBeam {
        mode: state.input_mode,
        event_params: state.draft_binning(),
    };
    pick(&mut state, missing, &dir.join("missing-beam.h5"));
    assert!(state.notices.latest.severity == crate::notice::Severity::Error);
    assert_eq!(state.hdf5_ob_path.as_ref(), Some(&beam));
    assert_eq!(state.counts_charge_ratio_override, Some(2.));
    clear_beam(&mut state);
    assert!(!state.exposure_entered());
    state.kind_override = Some(InputMode::Hdf5Event);
    for length in [10., 20.] {
        let events = dir.join(format!("events-{length}.h5"));
        std::fs::copy(input, &events).unwrap();
        {
            let entry = hdf5::File::open_rw(&events)
                .unwrap()
                .group("entry")
                .unwrap();
            for (name, value) in [("flight_path_m", length), ("tof_offset_ns", 0.)] {
                entry
                    .new_attr::<f64>()
                    .create(name)
                    .unwrap()
                    .write_scalar(&value)
                    .unwrap();
            }
        }
        if length == 20. {
            state = crate::jobs::snapshot(calibrated)();
            state.kind_override = Some(InputMode::Hdf5Event);
        }
        state.counts_charge_ratio_override = Some(2.);
        pick(&mut state, DialogIntent::OpenData, &events);
        assert!(!state.exposure_entered());
        state.event_height = 1;
        state.event_width = 1;
        state.event_tof_min_us = 400.;
        state.event_tof_max_us = 560.;
        for (bins, expected) in [(16, (length, 0.)), (8, (10.25, 1.5))] {
            state.event_n_bins = bins;
            crate::jobs::start(
                &mut state,
                crate::notice::Operation::Events,
                crate::guided::bin::histogram_events,
            );
            crate::jobs::wait(&mut state);
            assert_eq!(state.sample_data.as_ref().unwrap().dim().0, bins);
            if state.calibration.is_some() {
                assert_eq!(state.geometry, calibrated.geometry);
                state.clear_calibration();
                assert_eq!(state.geometry.flight_path_m, Some(20.));
                state.event_n_bins = 12;
                crate::jobs::start(
                    &mut state,
                    crate::notice::Operation::Events,
                    crate::guided::bin::histogram_events,
                );
                crate::jobs::wait(&mut state);
                assert_eq!(state.sample_data.as_ref().unwrap().dim().0, 12);
            }
            let g = state.geometry;
            assert_eq!(g.flight_path_m.zip(g.time_zero_us), Some(expected));
            state.geometry.flight_path_m = Some(10.25);
            state.geometry.time_zero_us = Some(1.5);
        }
        let cache = crate::state::SessionCache::from_state(&state).unwrap();
        let mut resumed = crate::state::resume_session(&cache);
        pick(&mut resumed, DialogIntent::OpenData, &events);
        assert_eq!(resumed.input_mode, InputMode::Hdf5Event);
    }

    let mut history = crate::jobs::snapshot(replaced)();
    let pulse = match &history.resolution_mode {
        crate::state::ResolutionMode::Tabulated { path, .. } => path.clone(),
        _ => unreachable!(),
    };
    let edges = crate::walkthrough::fixture::normalization_files(dir);
    let tiff = |s: &mut AppState| {
        pick(s, DialogIntent::OpenData, &dir.join("sample.tif"));
        pick(s, DialogIntent::TiffOpenBeam, &dir.join("open.tif"));
        pick(s, DialogIntent::SpectrumFile, &edges);
        assert_eq!(s.fit_input, crate::state::FitInput::RawCounts);
    };
    let histogram = dir.join("path.h5");
    std::fs::copy(input, &histogram).unwrap();
    let set_attr = |name, value| {
        hdf5::File::open_rw(&histogram)
            .unwrap()
            .group("entry")
            .unwrap()
            .new_attr::<f64>()
            .create(name)
            .unwrap()
            .write_scalar(&value)
            .unwrap();
    };
    set_attr("flight_path_m", 20.);
    let mut transfer = AppState::default();
    let correct = |s: &mut AppState| {
        s.geometry.flight_path_m = Some(10.25);
        s.geometry.time_zero_us = Some(1.5);
        s.apply_calibration(calibrated.calibration.clone().unwrap(), None);
    };
    tiff(&mut transfer);
    correct(&mut transfer);
    for fit_rebinned in [false, true] {
        let mut trial = crate::jobs::snapshot(&transfer)();
        trial.rebin_factor = 2;
        crate::guided::rebin::start(&mut trial);
        crate::jobs::wait(&mut trial);
        assert!(trial.rebin_applied && trial.calibration.is_some());
        if fit_rebinned {
            correct(&mut trial);
        }
        let old = std::fs::read(&edges).unwrap();
        reload(&mut trial);
        assert!(trial.calibration.is_some());
        std::fs::write(&edges, "1\n2\n3\n4\n5").unwrap();
        reload(&mut trial);
        assert!(trial.calibration.is_none());
        std::fs::write(&edges, old).unwrap();
    }
    pick(&mut transfer, DialogIntent::OpenData, &histogram);
    assert_eq!(transfer.geometry, calibrated.geometry);
    attach(&mut transfer);
    transfer.counts_charge_ratio_override = Some(1.);
    crate::guided::normalize::normalize_data(&mut transfer);
    assert!(
        transfer.normalized.is_some(),
        "{}",
        transfer.notices.latest.detail
    );
    pick(
        &mut transfer,
        DialogIntent::ResolutionFile(crate::file_dialog::ResolutionTarget::Configure),
        &pulse,
    );
    assert!(transfer.calibration.is_some());
    assert!(
        transfer
            .notices
            .latest
            .detail
            .contains("Clear the reference calibration"),
        "{}",
        transfer.notices.latest.detail
    );
    assert!(
        !transfer
            .notices
            .active
            .iter()
            .any(|n| n.summary.contains("calibration cleared"))
    );
    let mut edit = crate::jobs::snapshot(&transfer)();
    edit.set_response(Some(false));
    assert_eq!(
        edit.notices.latest.summary,
        "Reference calibration cleared."
    );
    set_attr("tof_offset_ns", 0.);
    pick(&mut transfer, DialogIntent::OpenData, &histogram);
    assert_eq!(transfer.acquisition_geometry().time_zero_us, Some(0.));
    tiff(&mut transfer);
    pick(&mut transfer, DialogIntent::OpenData, &histogram);
    assert_eq!(transfer.acquisition_geometry().flight_path_m, Some(20.));
    assert_eq!(transfer.acquisition_geometry().time_zero_us, Some(0.));
    tiff(&mut transfer);
    transfer.clear_calibration();
    assert_eq!(transfer.geometry, Default::default());

    pick(&mut transfer, DialogIntent::OpenData, &histogram);
    attach(&mut transfer);
    correct(&mut transfer);
    let typed = transfer.acquisition_geometry();
    assert_ne!(typed, transfer.geometry);
    let cache = crate::state::SessionCache::from_state(&transfer).unwrap();
    let mut resumed = crate::state::resume_session(&cache);
    assert!(resumed.calibration.is_none());
    let reminder = "The reference calibration is not kept. Calibrate again.";
    assert_eq!(resumed.notices.latest.summary, reminder);
    assert!(
        resumed
            .notices
            .active
            .iter()
            .any(|n| n.step == GuidedStep::Load && n.summary == reminder)
    );
    assert_eq!(resumed.geometry, typed);
    pick(&mut resumed, DialogIntent::OpenData, &histogram);
    assert_eq!(resumed.geometry, typed);
    transfer.rebin_factor = 2;
    crate::guided::rebin::start(&mut transfer);
    crate::jobs::wait(&mut transfer);
    assert!(transfer.rebin_applied);
    crate::walkthrough::undo_rebin(&mut transfer);
    assert_eq!(transfer.geometry, calibrated.geometry);
    transfer.clear_calibration();
    assert_eq!(transfer.geometry, typed);
    let cache = crate::state::SessionCache::from_state(&transfer).unwrap();
    assert!(
        !crate::state::resume_session(&cache)
            .notices
            .latest
            .detail
            .contains(reminder)
    );

    let mut fresh = AppState {
        isotope_entries: replaced.isotope_entries.clone(),
        counts_fit_anorm: false,
        ..Default::default()
    };
    let spectrum = &mut fresh.counts_settings.spectrum;
    spectrum.groups = replaced.counts_settings.spectrum.groups.clone();
    spectrum.calibrate_time_zero = false;
    spectrum.calibrate_flight_path = false;
    for (s, replay) in [(&mut history, true), (&mut fresh, false)] {
        pick(s, DialogIntent::OpenData, input);
        attach(s);
        assert_eq!(s.fit_input, crate::state::FitInput::RawCounts);
        assert_eq!(s.geometry, Default::default());
        s.temperature_k = Some(333.);
        s.fit_temperature = false;
        s.fit_energy_range = Some((2., 5.));
        s.geometry.flight_path_m = Some(10.);
        s.geometry.time_zero_us = Some(0.);
        s.counts_charge_ratio_override = Some(1.);
        if replay {
            let cache = crate::state::SessionCache::from_state(s).unwrap();
            *s = crate::state::resume_session(&cache);
            pick(s, DialogIntent::OpenData, input);
            attach(s);
            assert_eq!(s.fit_input, crate::state::FitInput::RawCounts);
            assert_eq!(s.geometry.flight_path_m, Some(10.));
            assert_eq!(s.geometry.time_zero_us, Some(0.));
            assert_eq!(s.temperature_k, Some(333.));
            assert!(!s.fit_temperature);
            assert_eq!(s.fit_energy_range, Some((2., 5.)));
        }
        pick(
            s,
            DialogIntent::ResolutionFile(crate::file_dialog::ResolutionTarget::Configure),
            &pulse,
        );
        s.rebin_factor = 2;
        crate::guided::rebin::start(s);
        crate::jobs::wait(s);
        assert!(s.rebin_applied);
        if replay {
            let path = dir.join("sequence.nrd.h5");
            crate::project::on_save_project_picked(
                s,
                path.clone(),
                crate::state::SaveDataMode::Embedded,
            );
            crate::jobs::wait(s);
            *s = AppState::default();
            crate::project::load_project_from_path(s, &path);
            crate::jobs::wait(s);
        }
    }
    assert_eq!(history.sample_data, fresh.sample_data);
    assert_eq!(history.open_beam_data, fresh.open_beam_data);
    assert_eq!(history.axis, fresh.axis);
    assert_eq!(history.geometry, fresh.geometry);
    assert_eq!(history.exposure().unwrap(), fresh.exposure().unwrap());
    assert!(history.calibration.is_none());
    let resolved =
        |s| crate::panel_settings::settings(s, nereids_analysis::FitPath::Counts).unwrap();
    assert_eq!(resolved(&history), resolved(&fresh));
}

fn pick(s: &mut AppState, intent: DialogIntent, path: &std::path::Path) {
    s.file_dialogs.inject(intent, path.to_owned());
    crate::file_dialog::dispatch_results(s);
    if let Some(crate::edits::Confirm::Replace(_, accept)) = s.confirm.take() {
        accept(s);
    }
    crate::jobs::wait(s);
    assert_eq!(s.load_error, !path.exists(), "{}", s.notices.latest.detail);
}

pub(crate) fn calibrated_projects(dir: &std::path::Path, calibrated: &AppState) {
    let mut transfer = crate::jobs::snapshot(calibrated)();
    let typed = transfer.acquisition_geometry();
    let sample = transfer.sample_path.clone().unwrap();
    assert_ne!(typed, transfer.geometry);
    use crate::state::SaveDataMode::{Embedded, Linked};
    for (name, mode) in [("linked", Linked), ("embedded", Embedded)] {
        let path = dir.join(format!("calibrated-{name}.nrd.h5"));
        crate::project::on_save_project_picked(&mut transfer, path.clone(), mode);
        crate::jobs::wait(&mut transfer);
        assert!(path.exists(), "{}", transfer.notices.latest.detail);
        let snap = nereids_analysis::load_project(&path).unwrap();
        assert_eq!(snap.flight_path_m, typed.flight_path_m.unwrap());
        assert_eq!(snap.delay_us, typed.time_zero_us.unwrap());
        assert_eq!(
            snap.calibration,
            transfer
                .calibration
                .as_ref()
                .map(crate::project_calibration::save)
        );
        let mut opened = AppState::default();
        pick(&mut opened, DialogIntent::OpenProject, &path);
        assert_eq!(opened.sample_data.is_some(), name == "embedded");
        assert_eq!(opened.geometry, calibrated.geometry);
        assert_eq!(opened.acquisition_geometry(), typed);
        pick(&mut opened, DialogIntent::OpenData, &sample);
        assert_eq!(opened.geometry, calibrated.geometry);
        opened.clear_calibration();
        assert_eq!(opened.geometry, typed);
    }
}

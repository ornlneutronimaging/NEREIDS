use super::*;

#[test]
fn open_beam_grid_in_either_load_order() {
    let dir = tempfile::tempdir().unwrap();
    reference_measurement(dir.path());
    estimator_for_pair(dir.path());
    let path = dir.path().join("angles.h5");
    std::fs::copy(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/io/angles.h5"),
        &path,
    )
    .unwrap();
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
}

fn reference_measurement(dir: &std::path::Path) {
    use crate::state::SessionCache;
    let original = crate::walkthrough::copy_fixture(dir, "offset-histogram.h5");
    let other = crate::walkthrough::copy_fixture(dir, "missing-flight-path.h5");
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

fn estimator_for_pair(dir: &std::path::Path) {
    use crate::state::FitInput::*;
    let axis = dir.join("times.txt");
    let stack = |name: &str, value: f32| {
        let file = dir.join(name);
        let mut out =
            ::tiff::encoder::TiffEncoder::new(std::fs::File::create(&file).unwrap()).unwrap();
        for _ in 0..2 {
            out.write_image::<::tiff::encoder::colortype::Gray32Float>(1, 1, &[value])
                .unwrap();
        }
        file
    };
    let sample = stack("sample.tif", 80.);
    let mut state = AppState::default();
    recognize(&mut state, sample);
    for (value, times, path) in [
        (100.5, "1\n2\n3", NormalizedTransmission),
        (100., "1\n2\n3", RawCounts),
        (100., "1\n2", NormalizedTransmission),
    ] {
        std::fs::write(&axis, times).unwrap();
        on_tiff_open_beam_picked(&mut state, stack("beam.tif", value));
        on_spectrum_picked(&mut state, axis.clone());
        crate::jobs::start(&mut state, crate::notice::Operation::Tiff, load_all_data);
        crate::jobs::wait(&mut state);
        assert_eq!(state.fit_input, path);
        crate::panel_settings::initialize(&mut state);
        if value == 100.5 {
            use crate::notice::Operation;
            let mut switched = crate::jobs::snapshot(&state)();
            for (beam, free, window) in [
                ("whole.tif", false, (2., 5.)),
                ("fraction.tif", true, (1., 4.)),
            ] {
                on_tiff_open_beam_picked(
                    &mut switched,
                    stack(beam, if free { 100.5 } else { 100. }),
                );
                crate::jobs::start(&mut switched, Operation::Beam, load_all_data);
                crate::jobs::wait(&mut switched);
                assert_eq!(
                    switched.fit_input,
                    if free {
                        NormalizedTransmission
                    } else {
                        RawCounts
                    }
                );
                switched.temperature_k = Some(333.);
                switched.fit_temperature = free;
                switched.fit_energy_range = Some(window);
            }
            let saved = crate::state::SessionCache::from_state(&switched).unwrap();
            let mut resumed = crate::state::resume_session(&saved);
            let pick = |s: &mut AppState, intent, file| {
                s.file_dialogs.inject(intent, file);
                crate::file_dialog::dispatch_results(s);
                if let Some(crate::edits::Confirm::Replace(_, accept)) = s.confirm.take() {
                    accept(s);
                }
                crate::jobs::wait(s);
                assert!(s.panels_initialized);
                assert_eq!(s.fit_input, path);
                assert!(!s.notices.latest.detail.contains(q::FIT_PAIRED));
            };
            pick(&mut resumed, DialogIntent::OpenData, dir.join("sample.tif"));
            assert!(resumed.sample_data.is_some() && resumed.open_beam_data.is_none());
            on_spectrum_picked(&mut resumed, axis.clone());
            on_tiff_open_beam_picked(&mut resumed, dir.join("whole.tif"));
            crate::jobs::start(&mut resumed, Operation::Tiff, load_all_data);
            crate::jobs::wait(&mut resumed);
            assert_eq!(resumed.fit_input, RawCounts);
            let counts = crate::panel_settings::counts(&resumed).spectrum;
            let ratios = crate::panel_settings::transmission(&resumed).spectrum;
            assert_eq!(
                counts.temperature,
                Some(nereids_analysis::Param::Fixed(333.))
            );
            assert_eq!(counts.energy_range_ev, Some((2., 5.)));
            assert!(matches!(
                ratios.temperature,
                Some(nereids_analysis::Param::Free { start: 333., .. })
            ));
            assert_eq!(ratios.energy_range_ev, Some((1., 4.)));
            resumed.counts_charge_ratio_override = Some(1.);
            resumed
                .file_dialogs
                .inject(DialogIntent::TiffOpenBeam, dir.join("fraction.tif"));
            crate::file_dialog::dispatch_results(&mut resumed);
            if let Some(crate::edits::Confirm::Replace(_, accept)) = resumed.confirm.take() {
                accept(&mut resumed);
            }
            crate::jobs::wait(&mut resumed);
            assert_eq!(resumed.fit_input, NormalizedTransmission);
            assert!(resumed.notices.latest.summary.contains("proton charges"));
            assert!(resumed.notices.latest.summary.contains(resumed.fit_label()));
            let prior = resumed.notices.latest.summary.clone();
            assert!(resumed.notices.active.iter().any(|n| n.summary == prior));
            clear_beam(&mut resumed);
            assert!(!resumed.notices.active.iter().any(|n| n.summary == prior));
            assert!(
                resumed
                    .notices
                    .active
                    .iter()
                    .any(|n| n.summary.contains("proton charges"))
            );
            state.reference.temperature_k = Some(333.);
            let linked = dir.join("linked.nrd.h5");
            crate::project::on_save_project_picked(
                &mut state,
                linked.clone(),
                crate::state::SaveDataMode::Linked,
            );
            crate::jobs::wait(&mut state);
            let mut restored = AppState::default();
            crate::project::load_project_from_path(&mut restored, &linked);
            crate::jobs::wait(&mut restored);
            assert!(restored.sample_data.is_none());
            assert_eq!(restored.fit_input, path);
            assert_eq!(restored.reference.temperature_k, Some(333.));
            assert!(!restored.notices.latest.detail.contains(q::FIT_PAIRED));
            let mut staged = crate::jobs::snapshot(&restored)();
            pick(&mut staged, DialogIntent::OpenData, dir.join("sample.tif"));
            assert!(staged.sample_data.is_some() && staged.open_beam_data.is_none());
            assert_eq!(staged.reference.temperature_k, Some(333.));
            crate::jobs::start(&mut restored, Operation::Tiff, tiff::reload);
            crate::jobs::wait(&mut restored);
            assert!(has_required_data(&restored));
            assert_eq!(restored.axis.values, state.axis.values);
            assert_eq!(restored.fit_input, path);
            clear_beam(&mut restored);
            pick(&mut restored, DialogIntent::SpectrumFile, axis.clone());
            assert!(restored.fit_label().starts_with("Load the sample"));
            pick(
                &mut restored,
                DialogIntent::TiffOpenBeam,
                stack("beam.tif", value),
            );
            assert_eq!(restored.reference.temperature_k, Some(333.));
            crate::edits::checkpoint(&mut restored);
            restored.rebin_factor = 2;
            crate::guided::rebin::start(&mut restored);
            crate::jobs::wait(&mut restored);
            assert!(
                restored.notices.latest.detail.contains(q::FIT_PAIRED),
                "{}",
                restored.notices.latest.detail
            );
            let saved = restored.temperature_k;
            crate::edits::checkpoint(&mut restored);
            restored.temperature_k = Some(321.);
            for (redo, temperature) in [(false, saved), (false, saved), (true, Some(321.))] {
                crate::edits::undo(&mut restored, redo);
                assert_eq!(restored.temperature_k, temperature);
                assert_eq!(restored.fit_input, RawCounts);
            }
            let reference = |s: &mut AppState| {
                let mut card = egui_kittest::Harness::builder().build_ui(|ui| {
                    crate::guided::analyze::reference(ui, s);
                });
                card.run_steps(2);
            };
            let set = |s: &mut AppState, symbol: &str, z, a, density| {
                s.isotope_entries.push(crate::state::IsotopeEntry {
                    z,
                    a,
                    symbol: symbol.into(),
                    initial_density: 0.1,
                    resonance_data: None,
                    enabled: true,
                    endf_status: crate::state::EndfStatus::Pending,
                });
                reference(s);
                s.reference.densities[0] = Some(density);
            };
            let check = |state: &AppState, expected| {
                let (panel, name, density) = match expected {
                    RawCounts => (crate::panel_settings::counts(state), "Ta-181", 0.7),
                    NormalizedTransmission => {
                        (crate::panel_settings::transmission(state), "Fe-56", 0.4)
                    }
                };
                assert_eq!(panel.spectrum.groups.len(), 1);
                assert_eq!(panel.spectrum.groups[0].name, name);
                assert_eq!(state.reference_for(&panel).densities, [Some(density)]);
            };
            set(&mut state, "Fe-56", 26, 56, 0.4);
            for (v, expected, temperature) in [
                (100., RawCounts, None),
                (100.5, NormalizedTransmission, Some(333.)),
                (100., RawCounts, Some(290.)),
                (100.5, NormalizedTransmission, Some(333.)),
            ] {
                if expected == NormalizedTransmission && state.reference.temperature_k.is_none() {
                    state.reference.temperature_k = Some(290.);
                    set(&mut state, "Ta-181", 73, 181, 0.7);
                    clear_beam(&mut state);
                    assert_eq!(state.reference.temperature_k, Some(290.));
                    assert_eq!(state.fit_input, RawCounts);
                    recognize(&mut state, dir.join("sample.tif"));
                    on_spectrum_picked(&mut state, axis.clone());
                    on_tiff_open_beam_picked(&mut state, stack("whole.tif", 100.));
                    crate::jobs::start(&mut state, Operation::Tiff, load_all_data);
                    crate::jobs::wait(&mut state);
                    reference(&mut state);
                    check(&state, RawCounts);
                }
                on_tiff_open_beam_picked(&mut state, stack("other.tif", v));
                crate::jobs::start(&mut state, Operation::Beam, load_all_data);
                crate::jobs::wait(&mut state);
                assert_eq!(state.fit_input, expected);
                assert_eq!(state.reference.temperature_k, temperature);
                if temperature.is_some() {
                    check(&state, expected);
                }
                assert!(
                    state.notices.latest.detail.contains(state.fit_label()),
                    "{}",
                    state.notices.latest.detail
                );
            }
        }
        let settings = crate::state::SessionCache::from_state(&state).unwrap();
        let restored = crate::state::resume_session(&settings);
        assert_eq!(restored.fit_input, path);
        assert!(!restored.notices.latest.detail.contains(q::FIT_PAIRED));
        tiff::check_panel_change(&state, stack("transmission.tif", 0.8));
    }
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
            assert_eq!(
                state
                    .geometry
                    .flight_path_m
                    .zip(state.geometry.time_zero_us),
                Some(expected)
            );
            state.geometry.flight_path_m = Some(10.25);
            state.geometry.time_zero_us = Some(1.5);
        }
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
        s.apply_calibration(calibrated.calibration.clone().unwrap());
    };
    tiff(&mut transfer);
    correct(&mut transfer);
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
    let mut old = serde_json::to_value(&cache).unwrap();
    assert_eq!(
        old.as_object_mut().unwrap().remove("calibrated"),
        Some(true.into())
    );
    let older = crate::state::resume_session(&serde_json::from_value(old).unwrap());
    assert!(!older.notices.latest.detail.contains(reminder));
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

    let mut fresh = AppState::default();
    fresh.isotope_entries = replaced.isotope_entries.clone();
    fresh.counts_fit_anorm = false;
    fresh.counts_settings.spectrum.groups = replaced.counts_settings.spectrum.groups.clone();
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
    assert_eq!(
        serde_json::to_value(resolved(&history)).unwrap(),
        serde_json::to_value(resolved(&fresh)).unwrap()
    );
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

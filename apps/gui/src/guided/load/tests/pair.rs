use super::*;

pub(super) fn estimator(dir: &std::path::Path) {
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
            let mut again = crate::jobs::snapshot(&state)();
            again.proton_charge_sample = Some(2.);
            again.proton_charge_ob = Some(3.);
            again.set_counts_charge_ratio_override(Some(1.));
            stack("sample.tif", 100.);
            let beam = stack("beam.tif", 200.);
            pick(&mut again, DialogIntent::TiffOpenBeam, &beam);
            assert_eq!(
                again.proton_charge_sample.zip(again.proton_charge_ob),
                Some((2., 3.))
            );
            assert_eq!(again.counts_charge_ratio_override, Some(1.));
            assert_eq!(again.sample_data.as_ref().unwrap()[[0, 0, 0]], 100.);
            stack("sample.tif", 80.);
            stack("beam.tif", value);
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
            let sample = resumed.sample_data.clone().unwrap();
            let beam = dir.join("fraction.tif");
            pick(&mut resumed, DialogIntent::TiffOpenBeam, beam);
            assert!(Arc::ptr_eq(resumed.sample_data.as_ref().unwrap(), &sample));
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
            resumed.set_counts_charge_ratio_override(Some(1.));
            assert_eq!(resumed.notices.latest.summary, resumed.fit_label());
            assert!(
                resumed
                    .notices
                    .active
                    .iter()
                    .any(|n| n.action == Some(crate::notice::Action::ReviewFit)
                        && !n.detail.contains("proton charges"))
            );
            clear_beam(&mut resumed);
            assert!(!resumed.notices.active.iter().any(|n| n.summary == prior));
            assert!(
                resumed
                    .notices
                    .active
                    .iter()
                    .any(|n| n.summary.contains("proton charges"))
            );
            resumed.set_counts_charge_ratio_override(Some(1.));
            assert!(
                !resumed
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

pub(super) fn pending_events(dir: &std::path::Path, dual: &std::path::Path) {
    use InputMode::{Hdf5Event, Hdf5Histogram};
    for kind_override in [Some(Hdf5Event), None] {
        let mut state = AppState {
            kind_override,
            ..Default::default()
        };
        pick(&mut state, DialogIntent::OpenData, dual);
        if kind_override.is_none() {
            assert_eq!(state.input_mode, Hdf5Histogram);
            state.reference.temperature_k = Some(312.);
            state.reference.densities = vec![Some(0.08)];
            state.geometry.flight_path_m = Some(10.25);
            select_kind(&mut state, Hdf5Event);
            let mut back = crate::jobs::snapshot(&state)();
            select_kind(&mut back, Hdf5Histogram);
            load_hdf5_histogram(&mut back);
            assert_eq!(back.reference.temperature_k, Some(312.));
            assert_eq!(back.reference.densities, [Some(0.08)]);
            assert_eq!(back.geometry.flight_path_m, Some(10.25));
        }
        let saved = crate::state::SessionCache::from_state(&state).unwrap();
        let mut resumed = crate::state::resume_session(&saved);
        pick(&mut resumed, DialogIntent::OpenData, dual);
        assert_eq!(resumed.input_mode, Hdf5Event);
        if kind_override.is_none() {
            assert_eq!(resumed.geometry.flight_path_m, Some(10.25));
            resumed.event_tof_min_us = 400.;
            resumed.event_tof_max_us = 560.;
            resumed.event_n_bins = 2;
            crate::guided::bin::histogram_events(&mut resumed);
            assert!(resumed.sample_data.is_some());
            assert_eq!(resumed.reference, Default::default());
            assert_eq!(resumed.geometry.flight_path_m, None);
        }
    }
    let mut state = AppState::default();
    pick(&mut state, DialogIntent::OpenData, dual);
    state.reference.temperature_k = Some(312.);
    let kept = state.sample_data.clone().unwrap();
    for (kind, missing) in [
        (Hdf5Event, "neutrons"),
        (Hdf5Histogram, "histogram"),
        (Hdf5Event, "neutrons/x"),
        (Hdf5Event, "neutrons/y"),
    ] {
        let file = dir.join("mismatch.h5");
        std::fs::copy(dual, &file).unwrap();
        hdf5::File::open_rw(&file)
            .unwrap()
            .unlink(&format!("entry/{missing}"))
            .unwrap();
        state.kind_override = Some(kind);
        state.file_dialogs.inject(DialogIntent::OpenData, file);
        crate::file_dialog::dispatch_results(&mut state);
        let Some(crate::edits::Confirm::Replace(_, accept)) = state.confirm.take() else {
            panic!("expected confirmation")
        };
        accept(&mut state);
        crate::jobs::wait(&mut state);
        assert!(state.load_error, "{missing}");
        assert!(Arc::ptr_eq(&kept, state.sample_data.as_ref().unwrap()));
        assert_eq!(state.reference.temperature_k, Some(312.));
    }
}

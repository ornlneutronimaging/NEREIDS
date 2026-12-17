use super::*;

pub(super) fn event_inputs(path: &std::path::Path) {
    let detector = AppState {
        input_mode: InputMode::Hdf5Event,
        event_height: 200,
        event_width: 300,
        ..Default::default()
    };
    save_project(path, &snapshot_from_state(&detector)).unwrap();
    let mut restored = AppState::default();
    state_from_snapshot(load_project(path).unwrap(), &mut restored, path).unwrap();
    assert_eq!((restored.event_height, restored.event_width), (200, 300));
    assert!(restored.draft_binning().is_none());
    for saved in [Some(false), Some(true), None] {
        let mut snap = snapshot_from_state(&AppState::default());
        snap.input_mode = "hdf5_event".into();
        snap.delay_us = 0.;
        snap.offset_subtracted = saved;
        save_project(path, &snap).unwrap();
        let mut s = AppState::default();
        state_from_snapshot(load_project(path).unwrap(), &mut s, path).unwrap();
        assert_eq!(s.geometry.time_zero_us, Some(0.));
        assert_eq!(s.offset_subtracted, saved);
        assert_eq!(
            s.notices.latest.detail.contains("file offset"),
            saved.is_none()
        );
    }
    for (kind, value, saved) in [
        ("tiff_pair", 0., None),
        ("transmission_tiff", 0., None),
        ("hdf5_histogram", -5., Some(true)),
        ("hdf5_event", 5., None),
    ] {
        let mut snap = snapshot_from_state(&AppState::default());
        snap.input_mode = kind.into();
        snap.delay_us = value;
        snap.offset_subtracted = saved;
        let mut s = AppState::default();
        save_project(path, &snap).unwrap();
        state_from_snapshot(load_project(path).unwrap(), &mut s, path).unwrap();
        assert_eq!(s.geometry.time_zero_us, Some(value));
        assert_ne!(s.offset_subtracted, Some(true));
        assert!(!s.notices.latest.detail.contains("file offset"));
    }
    let mut tiff = AppState::default();
    tiff.geometry.time_zero_us = Some(0.);
    assert!(tiff.restore_offset(None).is_none());
    for (entered, bins, expected) in [
        (false, 500, None),
        (false, 501, Some(501.)),
        (true, 500, Some(500.)),
    ] {
        let mut snap = snapshot_from_state(&AppState::default());
        snap.input_mode = "hdf5_event".into();
        snap.event_n_bins = bins;
        snap.event_tof_min_us = 1000.;
        snap.event_tof_max_us = 20000.;
        snap.event_height = 1;
        snap.event_width = 1;
        snap.event_window_entered = entered;
        save_project(path, &snap).unwrap();
        let mut s = AppState::default();
        state_from_snapshot(load_project(path).unwrap(), &mut s, path).unwrap();
        assert_eq!(s.event_n_bins, expected);
        assert_eq!(s.event_tof_min_us, expected.map(|_| 1000.));
        assert_eq!(s.event_tof_max_us, expected.map(|_| 20000.));
        assert_eq!(
            s.notices.latest.detail.contains("saved event window"),
            expected.is_none()
        );
    }
}

pub(super) fn confirm_presets(source: &std::path::Path, dir: &std::path::Path) {
    let open = |path: &Path| {
        let mut s = AppState::default();
        load_project_from_path(&mut s, path);
        crate::jobs::wait(&mut s);
        s
    };
    let path = dir.join("confirm.nrd.h5");
    let save = |s: &mut AppState| {
        on_save_project_picked(s, path.clone(), SaveDataMode::Linked);
        crate::jobs::wait(s);
        open(&path)
    };
    let legacy = dir.join("solver.nrd.h5");
    std::fs::copy(
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../crates/nereids-io/tests/data/project-v1.h5"
        ),
        &legacy,
    )
    .unwrap();
    {
        let file = hdf5::File::open_rw(&legacy).unwrap();
        file.group("config/solver")
            .unwrap()
            .attr("temperature_k")
            .unwrap()
            .write_scalar(&296.)
            .unwrap();
    }
    let mut shared = open(&legacy);
    for _ in 0..2 {
        shared = save(&mut shared);
        assert_eq!(shared.unconfirmed.temperatures, [Some(296.); 2]);
        let detail = &shared.notices.latest.detail;
        assert!(detail.contains("Transmission held 296 K") && detail.contains("Counts held 296 K"));
    }
    let valid = std::fs::read(&path).unwrap();
    hdf5::File::open_rw(&path)
        .unwrap()
        .unlink("config/unconfirmed_inputs/unit_charges")
        .unwrap();
    let mut damaged = open(&path);
    let detail = &damaged.notices.latest.detail;
    assert!(detail.contains("config/unconfirmed_inputs"), "{detail}");
    assert!(detail.contains("Confirm missing"));
    assert_eq!(damaged.counts_max_iterations, 125);
    assert!(damaged.temperature_k.is_none());
    assert!(damaged.unconfirmed.temperatures.iter().all(Option::is_none));
    let bytes = std::fs::read(&path).unwrap();
    let reopened = save(&mut damaged);
    assert!(
        std::fs::read(&path).unwrap() == bytes,
        "Damaged confirmation record lost on save"
    );
    assert!(
        reopened
            .notices
            .latest
            .detail
            .contains("config/unconfirmed_inputs")
    );
    std::fs::write(&path, valid).unwrap();
    let mut state = open(source);
    let resume = |s: &AppState| {
        crate::state::resume_session(&crate::state::SessionCache::from_state(s).unwrap())
    };
    let cache = crate::state::SessionCache::from_state(&state).unwrap();
    let mut saved = serde_json::to_value(cache).unwrap();
    for field in [
        "unconfirmed",
        "temperature_entered",
        "exposure_entered",
        "reference",
    ] {
        saved.as_object_mut().unwrap().remove(field);
    }
    saved["temperature_k"] = 293.6.into();
    saved["proton_charge_sample"] = 1.0.into();
    saved["proton_charge_ob"] = 1.0.into();
    let mut session = crate::state::resume_session(&serde_json::from_value(saved).unwrap());
    for _ in 0..2 {
        state = save(&mut state);
        session = resume(&session);
        for s in [&state, &session] {
            assert_eq!(s.temperature_k, None);
            assert!(s.exposure().is_err());
            assert_eq!(s.reference, Default::default());
            let detail = &s.notices.latest.detail;
            assert!(
                detail.contains("Counts") && detail.contains("293.6 K"),
                "{detail}"
            );
            assert!(detail.contains("1 and 1"), "{detail}");
            assert!(detail.contains(AppState::REFERENCE_REQUIRED), "{detail}");
        }
    }
    for s in [&mut state, &mut session] {
        crate::edits::checkpoint(s);
        s.temperature_k = Some(310.);
        crate::panel_settings::capture(s);
        assert_eq!(s.unconfirmed_inputs().temperatures[1], None);
        crate::edits::undo(s, false);
        assert_eq!(s.temperature_k, None);
        assert_eq!(s.unconfirmed_inputs().temperatures[1], Some(293.6));
        s.temperature_k = Some(310.);
        crate::panel_settings::capture(s);
        s.temperature_k = None;
        crate::panel_settings::capture(s);
        s.reference_groups = crate::panel_settings::counts(s).spectrum.groups;
        s.reference.densities = vec![None];
        assert!(s.reference_matches(&s.reference_groups));
        s.reference.temperature_k = Some(311.);
    }
    for reopened in [save(&mut state), resume(&session)] {
        let detail = &reopened.notices.latest.detail;
        assert!(detail.contains(AppState::REFERENCE_REQUIRED), "{detail}");
        assert!(detail.contains("Counts held 293.6 K"), "{detail}");
    }
    state.reference.densities = vec![Some(0.05)];
    state.reference_groups.clear();
    let mismatched = save(&mut state);
    assert!(mismatched.reference.densities.is_empty());
    assert!(
        mismatched
            .notices
            .latest
            .detail
            .contains(AppState::REFERENCE_REQUIRED)
    );
    for s in [&mut state, &mut session] {
        s.temperature_k = Some(293.6);
        s.set_counts_charge_ratio_override(Some(1.));
        s.reference_groups = crate::panel_settings::counts(s).spectrum.groups;
        s.reference.temperature_k = Some(293.6);
        s.reference.densities = vec![Some(1e-3)];
    }
    for s in [save(&mut state), resume(&session)] {
        assert_eq!(s.temperature_k, Some(293.6));
        assert_eq!(s.exposure().unwrap().ratio(), 1.);
        assert_eq!(s.reference, state.reference);
        let detail = &s.notices.latest.detail;
        assert!(
            !detail.contains("Counts held")
                && !detail.contains("1 and 1")
                && !detail.contains(AppState::REFERENCE_REQUIRED),
            "{detail}"
        );
    }
}

pub(super) fn legacy_geometry(fixture: &std::path::Path, external: &std::path::Path) {
    use nereids_io::project::settings::FitParameter;
    let mut legacy = load_project(fixture).unwrap();
    legacy.flight_path_m = 0.;
    legacy.delay_us = 0.;
    let free = |start, lower, upper| {
        Some(FitParameter::Free {
            start,
            lower: Some(lower),
            upper: Some(upper),
            bound_source: nereids_analysis::BoundSource::Unknown,
        })
    };
    legacy.transmission.time_zero_us = free(4., -6., 14.);
    legacy.transmission.flight_path_m = free(20., 19., 21.);
    save_project(external, &legacy).unwrap();
    let mut restored = AppState::default();
    state_from_snapshot(load_project(external).unwrap(), &mut restored, external).unwrap();
    assert!(!restored.notices.latest.detail.contains("Replaced custom"));
    let saved = snapshot_from_state(&restored);
    assert_eq!(
        saved.transmission.time_zero_us,
        legacy.transmission.time_zero_us
    );
    assert_eq!(
        saved.transmission.flight_path_m,
        legacy.transmission.flight_path_m
    );
}

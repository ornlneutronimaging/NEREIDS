mod inputs;
use super::*;

#[test]
fn open_beam_grid_in_either_load_order() {
    let dir = tempfile::tempdir().unwrap();
    reference_measurement(dir.path());
    inputs::compare(dir.path());
    units::replacement(dir.path());
    crate::walkthrough::configuration::replace_beam(dir.path());
    let mut events = AppState {
        input_mode: InputMode::Hdf5Event,
        sample_data: Some(Arc::new(ndarray::Array3::ones((1, 1, 1)))),
        open_beam_data: Some(Arc::new(ndarray::Array3::ones((1, 1, 1)))),
        open_beam_tof_axis: Some(Arc::new(vec![398., 558.])),
        ..Default::default()
    };
    events.axis.values = vec![400., 560.];
    validate_open_beam(&mut events);
    assert!(events.open_beam_data.is_none());
    assert!(events.notices.latest.summary.contains("offset"));
    assert!(matches!(
        events.notices.latest.action,
        Some(crate::notice::Action::Beam)
    ));
    assert!(
        events
            .notices
            .latest
            .detail
            .contains("events kept: not recorded")
    );
    units::histogram_units(dir.path());
    let path = dir.path().join("angles.h5");
    std::fs::copy(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/io/angles.h5"),
        &path,
    )
    .unwrap();
    let mut session = AppState {
        input_mode: InputMode::Hdf5Histogram,
        hdf5_path: Some(path.clone()),
        hdf5_ob_path: Some(path.clone()),
        ..Default::default()
    };
    tiff::reload(&mut session);
    assert!(session.sample_data.is_none() && session.angles.prompt.is_some());
    let other = crate::walkthrough::copy_fixture(dir.path(), "offset-histogram.h5");
    let mut pending = AppState {
        input_mode: InputMode::Hdf5Histogram,
        angles: session.angles.clone(),
        ..Default::default()
    };
    pending.file_dialogs.test_picks = Some([other.clone()].into());
    choose_beam(&mut pending);
    crate::file_dialog::dispatch_results(&mut pending);
    crate::jobs::wait(&mut pending);
    assert!(pending.angles.prompt.is_none());
    assert_eq!(pending.hdf5_ob_path.as_ref(), Some(&other));
    assert!(pending.open_beam_data.is_some());
    session.angles = angles::Choices {
        sample: nereids_io::nexus::MultiAngleMode::SelectAngle(0),
        beam: nereids_io::nexus::MultiAngleMode::Sum,
        ..Default::default()
    };
    tiff::reload(&mut session);
    let sample = session.sample_data.clone().unwrap();
    assert_eq!(sample[[0, 0, 0]], 1.);
    assert_eq!(session.open_beam_data.as_ref().unwrap()[[0, 0, 0]], 10.);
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
        state.angles.beam = nereids_io::nexus::MultiAngleMode::Sum;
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
    let project = dir.join("linked.h5");
    let bytes = std::fs::read(&original).unwrap();
    std::fs::copy(&other, &original).unwrap();
    nereids_io::project::save_project(&project, &crate::project::snapshot_from_state(&state))
        .unwrap();
    let mut reopened = AppState::default();
    crate::project::load_project_from_path(&mut reopened, &project);
    crate::jobs::wait(&mut reopened);
    assert!(reopened.notices.latest.detail.contains("Source changed:"));
    assert!(
        reopened
            .notices
            .latest
            .detail
            .contains("offset-histogram.h5")
    );
    assert_eq!(reopened.reference, state.reference);
    assert_eq!(reopened.hdf5_path.as_ref(), Some(&original));
    std::fs::write(&original, bytes).unwrap();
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

    let original = state.hdf5_path.as_ref().unwrap();
    let bytes = std::fs::read(original).unwrap();
    std::fs::copy(dir.join("missing-flight-path.h5"), original).unwrap();
    let mut switched = crate::state::resume_session(&saved);
    select_kind(&mut switched, InputMode::TiffPair);
    let mut switched = crate::state::resume_session(&SessionCache::from_state(&switched).unwrap());
    assert_eq!(switched.reference, state.reference);
    select_kind(&mut switched, InputMode::Hdf5Histogram);
    on_hdf5_sample_picked(&mut switched, original.clone());
    load_hdf5_histogram(&mut switched);
    assert!(switched.sample_data.is_some());
    assert_eq!(switched.reference, Default::default());
    let mut earlier = serde_json::to_value(&saved).unwrap();
    earlier.as_object_mut().unwrap().remove("sources");
    earlier.as_object_mut().unwrap().remove("reference_file");
    let previous = crate::state::resume_session(&serde_json::from_value(earlier).unwrap());
    assert!(!previous.notices.latest.detail.contains("Source changed:"));
    let upgraded = SessionCache::from_state(&previous).unwrap();
    let replaced = crate::state::resume_session(&saved);
    assert!(
        replaced
            .notices
            .latest
            .detail
            .contains("offset-histogram.h5")
    );
    assert_eq!(replaced.reference, state.reference);
    let mut replaced = crate::state::resume_session(&SessionCache::from_state(&replaced).unwrap());
    assert!(replaced.notices.latest.detail.contains("Source changed:"));
    on_hdf5_sample_picked(&mut replaced, original.clone());
    load_hdf5_histogram(&mut replaced);
    assert_eq!(replaced.sample_data.as_ref().unwrap().dim().0, 16);
    assert_eq!(replaced.reference, Default::default());

    let mut loaded_project = AppState::default();
    crate::project::load_project_from_path(&mut loaded_project, &project);
    crate::jobs::wait(&mut loaded_project);
    assert_eq!(loaded_project.reference, state.reference);
    tiff::reload(&mut loaded_project);
    assert_eq!(loaded_project.sample_data.as_ref().unwrap().dim().0, 16);
    assert_eq!(loaded_project.reference, Default::default());

    std::fs::write(original, bytes).unwrap();
    assert!(
        crate::state::resume_session(&upgraded)
            .notices
            .latest
            .detail
            .contains("Source changed:")
    );
    let mut same = crate::state::resume_session(&saved);
    assert!(!same.notices.latest.detail.contains("Source changed:"));
    on_hdf5_sample_picked(&mut same, original.clone());
    load_hdf5_histogram(&mut same);
    assert_eq!(same.reference, state.reference);
}

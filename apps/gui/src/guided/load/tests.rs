use super::*;

#[test]
fn open_beam_grid_in_either_load_order() {
    let dir = tempfile::tempdir().unwrap();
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

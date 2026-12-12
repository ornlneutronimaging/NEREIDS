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
                .status_message
                .contains("TOF bin edges must match at index 1")
        );
    }
}

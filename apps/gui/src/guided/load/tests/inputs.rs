use super::*;
use crate::jobs::{start, wait};
use crate::notice::Operation;
use std::path::Path;

fn pick(s: &mut AppState, path: &Path, beam: bool) {
    let intent = if beam {
        DialogIntent::Hdf5OpenBeam {
            event_params: s.active_binning(),
        }
    } else {
        DialogIntent::OpenData
    };
    s.file_dialogs.inject(intent, path.into());
    crate::file_dialog::dispatch_results(s);
    if let Some(crate::edits::Confirm::Replace(_, replace)) = s.confirm.take() {
        replace(s);
    }
    wait(s);
}

fn histogram(path: &Path, distance: f64, offset: f64) {
    let g = hdf5::File::create(path)
        .unwrap()
        .create_group("entry")
        .unwrap();
    for (key, value) in [("flight_path_m", distance), ("tof_offset_ns", offset)] {
        g.new_attr::<f64>()
            .create(key)
            .unwrap()
            .write_scalar(&value)
            .unwrap();
    }
    let h = g.create_group("histogram").unwrap();
    h.new_dataset::<f64>()
        .shape([1, 1, 1, 2])
        .create("counts")
        .unwrap()
        .write_raw(&[5., 4.])
        .unwrap();
    labelled(&h, "time_of_flight", &[701., 721., 741.]);
}

fn labelled(group: &hdf5::Group, name: &str, times: &[f64]) {
    let ds = group
        .new_dataset_builder()
        .with_data(times)
        .create(name)
        .unwrap();
    ds.new_attr::<hdf5::types::VarLenUnicode>()
        .create("units")
        .unwrap()
        .write_scalar(&"us".parse::<hdf5::types::VarLenUnicode>().unwrap())
        .unwrap();
}

fn events(path: &Path) {
    let g = hdf5::File::create(path)
        .unwrap()
        .create_group("entry/neutrons")
        .unwrap();
    g.new_dataset_builder()
        .with_data(&[0., 2., 2., 2., 3., 0., 0.])
        .create("x")
        .unwrap();
    g.new_dataset_builder()
        .with_data(&[0.; 7])
        .create("y")
        .unwrap();
    labelled(&g, "event_time_offset", &[2., 4., 5., 6., 7., 8., 8.]);
}

pub(super) fn compare(root: &Path) {
    let file = root.join("flight.h5");
    histogram(&file, 25., 1000.);
    let mut s = AppState::default();
    pick(&mut s, &file, false);
    pick(&mut s, &file, true);
    s.proton_charge_sample = Some(6.);
    s.proton_charge_ob = Some(3.);
    assert_eq!(s.geometry.flight_path_m, Some(25.));
    histogram(&file, 30., 2000.);
    start(&mut s, Operation::Tiff, tiff::reload);
    wait(&mut s);
    let mut fresh = AppState::default();
    pick(&mut fresh, &file, false);
    pick(&mut fresh, &file, true);
    assert_eq!(s.axis.values, [699., 719., 739.]);
    assert_eq!(s.axis, fresh.axis);
    assert_eq!(s.geometry, fresh.geometry);
    assert_eq!(s.geometry.flight_path_m, Some(30.));
    assert_eq!(s.file_geometry, fresh.file_geometry);
    assert_eq!(
        crate::guided::normalize::compute_energies(&s, 2).unwrap(),
        crate::guided::normalize::compute_energies(&fresh, 2).unwrap()
    );
    assert!(s.exposure().is_err());
    let event = root.join("positions.h5");
    events(&event);
    for mut state in [s, AppState::default()] {
        pick(&mut state, &event, false);
        state.event_n_bins = Some(2.);
        state.event_tof_min_us = Some(2.);
        state.event_tof_max_us = Some(8.);
        state.geometry.time_zero_us = Some(-1.);
        start(
            &mut state,
            Operation::Events,
            crate::guided::bin::histogram_events,
        );
        wait(&mut state);
        let data = state.sample_data.unwrap();
        assert_eq!(data.dim(), (2, 512, 512));
        assert_eq!(data.sum(), 5.);
    }
}

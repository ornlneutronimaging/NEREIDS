use super::*;
use ndarray::array;
use std::path::PathBuf;

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/data/io")
        .join(name)
}

#[test]
fn histogram_angles_and_axes() {
    let path = fixture("angles.h5");
    for (mode, expected) in [
        (
            MultiAngleMode::SelectAngle(0),
            array![[[1., 3.], [5., 7.]], [[2., 4.], [6., 8.]]],
        ),
        (
            MultiAngleMode::Sum,
            array![[[10., 14.], [18., 22.]], [[12., 16.], [20., 24.]]],
        ),
    ] {
        let data = load_histogram_with_unit(&path, mode, None).unwrap();
        assert_eq!(data.counts, expected);
        assert_eq!(data.tof_edges_us, [1., 3., 9.]);
        assert_eq!(data.n_rotation_angles, 2);
        assert_eq!(data.flight_path_m, Some(20.));
        assert_eq!(
            data.dead_pixels.unwrap(),
            array![[false, true], [false, false]]
        );
    }
    let dir = tempfile::tempdir().unwrap();
    let unlabelled = dir.path().join("unlabelled.h5");
    {
        let group = hdf5::File::create(&unlabelled)
            .unwrap()
            .create_group("entry/histogram")
            .unwrap();
        group
            .new_dataset::<f64>()
            .shape([1, 1, 1, 2])
            .create("counts")
            .unwrap();
        group
            .new_dataset_builder()
            .with_data(&[1000., 2000., 3000.])
            .create("time_of_flight")
            .unwrap();
    }
    let meta = probe_nexus(&unlabelled).unwrap();
    assert!(meta.has_histogram && meta.tof_edges_us.is_none());
    let shifted = dir.path().join("shifted.h5");
    std::fs::copy(&path, &shifted).unwrap();
    {
        let file = hdf5::File::open_rw(&shifted).unwrap();
        file.group("entry")
            .unwrap()
            .new_attr::<f64>()
            .create("tof_offset_ns")
            .unwrap()
            .write_scalar(&250.)
            .unwrap();
    }
    let data = load_histogram_with_unit(&shifted, MultiAngleMode::Sum, None).unwrap();
    assert_eq!(data.tof_edges_us, [0.75, 2.75, 8.75]);
    for offset in [1000., 1100.] {
        hdf5::File::open_rw(&shifted)
            .unwrap()
            .group("entry")
            .unwrap()
            .attr("tof_offset_ns")
            .unwrap()
            .write_scalar(&offset)
            .unwrap();
        assert!(
            load_histogram_with_unit(&shifted, MultiAngleMode::Sum, None)
                .unwrap_err()
                .to_string()
                .contains("positive")
        );
    }
}

#[test]
fn invalid_histogram_inputs() {
    for (name, mode, message) in [
        ("angles.h5", MultiAngleMode::Error, "2 rotation angles"),
        ("angles.h5", MultiAngleMode::SelectAngle(2), "out of range"),
        ("bad_rank.h5", MultiAngleMode::Sum, "Expected 4D"),
        ("bad_axis.h5", MultiAngleMode::Sum, "TOF axis length"),
        ("bad_time.h5", MultiAngleMode::Sum, "finite and positive"),
        (
            "bad_mask.h5",
            MultiAngleMode::Sum,
            "dead-pixel mask shape 1×2",
        ),
        ("empty_axis.h5", MultiAngleMode::Sum, "zero-sized y axis"),
        ("bad_counts.h5", MultiAngleMode::Sum, "Invalid count NaN"),
    ] {
        let err = load_histogram_with_unit(&fixture(name), mode, None).unwrap_err();
        assert!(err.to_string().contains(message), "{name}: {err}");
    }
}

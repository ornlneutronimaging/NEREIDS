use super::*;
#[test]
fn test_probe_missing_dataset() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("empty.h5");

    let file = hdf5::File::create(&path).expect("create");
    file.create_group("entry").expect("create entry");
    drop(file);

    let meta = probe_nexus(&path).unwrap();
    assert!(!meta.has_histogram);
    assert!(!meta.has_events);
    assert!(meta.histogram_shape.is_none());
    assert!(meta.n_events.is_none());
}

fn create_test_events(
    path: &Path,
    tof_ns: &[u64],
    x: &[f64],
    y: &[f64],
    flight_path_m: Option<f64>,
) {
    let file = hdf5::File::create(path).expect("create");
    let entry = file.create_group("entry").expect("create entry");

    if let Some(fp) = flight_path_m {
        entry
            .new_attr::<f64>()
            .shape(())
            .create("flight_path_m")
            .expect("create attr")
            .write_scalar(&fp)
            .expect("write attr");
    }

    let neutrons = entry.create_group("neutrons").expect("create neutrons");
    neutrons
        .new_dataset::<u64>()
        .shape([tof_ns.len()])
        .create("event_time_offset")
        .expect("create tof")
        .write_raw(tof_ns)
        .expect("write tof");
    neutrons
        .new_dataset::<f64>()
        .shape([x.len()])
        .create("x")
        .expect("create x")
        .write_raw(x)
        .expect("write x");
    neutrons
        .new_dataset::<f64>()
        .shape([y.len()])
        .create("y")
        .expect("create y")
        .write_raw(y)
        .expect("write y");
}

#[test]
fn test_histogram_known_events() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("events.h5");

    let tof_ns = vec![1_500_000, 2_500_000, 1_800_000];
    let x = vec![1.0, 1.0, 1.0];
    let y = vec![0.0, 0.0, 0.0];
    create_test_events(&path, &tof_ns, &x, &y, Some(25.0));

    let params = EventBinningParams {
        n_bins: 2,
        tof_min_us: 1000.0,
        tof_max_us: 3000.0,
        height: 2,
        width: 3,
    };

    assert!(matches!(
        load_nexus_events_with_unit(&path, &params, None),
        Err(IoError::MissingTimeUnits)
    ));
    let data = load_nexus_events_with_unit(&path, &params, Some("ns")).unwrap();
    assert_eq!(data.counts.shape(), &[2, 2, 3]);

    assert_eq!(data.counts[[0, 0, 1]], 2.0);
    assert_eq!(data.counts[[1, 0, 1]], 1.0);

    assert_eq!(data.flight_path_m, Some(25.0));
    assert_eq!(data.tof_edges_us.len(), 3);

    let stats = data
        .event_stats
        .as_ref()
        .expect("event_stats should be Some");
    assert_eq!(stats.total, 3);
    assert_eq!(stats.kept, 3);
    assert_eq!(stats.dropped_non_finite, 0);
    assert_eq!(stats.dropped_tof_range, 0);
    assert_eq!(stats.dropped_spatial, 0);
    let path = dir.path().join("fractional.h5");
    create_test_events_with_units(
        &path,
        &[0.00125, 0.00175, f64::NAN],
        &[0.; 3],
        &[0.; 3],
        Some("s"),
    );
    let params = EventBinningParams {
        n_bins: 2,
        tof_min_us: 1000.,
        tof_max_us: 2000.,
        height: 1,
        width: 1,
    };
    assert!(
        load_nexus_events_with_unit(&path, &params, Some("ns"))
            .unwrap_err()
            .to_string()
            .contains("conflicts")
    );
    let data = load_nexus_events_with_unit(&path, &params, Some("seconds")).unwrap();
    assert_eq!(data.counts.into_raw_vec_and_offset().0, [1., 1.]);
    assert_eq!(data.event_stats.unwrap().dropped_non_finite, 1);
}

#[test]
fn test_filter_out_of_range_events() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("events_oob.h5");

    let tof_ns = vec![1_500_000, 500_000, 1_500_000];
    let x = vec![0.0, 0.0, 5.0];
    let y = vec![0.0, 0.0, 0.0];
    create_test_events(&path, &tof_ns, &x, &y, None);

    let params = EventBinningParams {
        n_bins: 2,
        tof_min_us: 1000.0,
        tof_max_us: 3000.0,
        height: 2,
        width: 3,
    };

    let data = load_nexus_events_with_unit(&path, &params, Some("ns")).unwrap();

    let total: f64 = data.counts.iter().sum();
    assert_eq!(total, 1.0);
    assert_eq!(data.counts[[0, 0, 0]], 1.0);

    let stats = data
        .event_stats
        .as_ref()
        .expect("event_stats should be Some");
    assert_eq!(stats.total, 3);
    assert_eq!(stats.kept, 1);
    assert_eq!(stats.dropped_non_finite, 0);
    assert_eq!(stats.dropped_tof_range, 1);
    assert_eq!(stats.dropped_spatial, 1);
}

#[test]
fn test_empty_events() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("empty_events.h5");

    create_test_events(&path, &[], &[], &[], None);

    let params = EventBinningParams {
        n_bins: 10,
        tof_min_us: 1000.0,
        tof_max_us: 20000.0,
        height: 4,
        width: 4,
    };

    let data = load_nexus_events_with_unit(&path, &params, Some("ns")).unwrap();
    assert_eq!(data.counts.shape(), &[10, 4, 4]);

    let total: f64 = data.counts.iter().sum();
    assert_eq!(total, 0.0);

    let stats = data
        .event_stats
        .as_ref()
        .expect("event_stats should be Some");
    assert_eq!(stats.total, 0);
    assert_eq!(stats.kept, 0);
    assert_eq!(stats.dropped_non_finite, 0);
    assert_eq!(stats.dropped_tof_range, 0);
    assert_eq!(stats.dropped_spatial, 0);
}

#[test]
fn test_probe_with_events() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("with_events.h5");

    create_test_events(
        &path,
        &[1000, 2000, 3000],
        &[0.0, 1.0, 2.0],
        &[0.0, 0.0, 1.0],
        None,
    );

    let meta = probe_nexus(&path).unwrap();
    assert!(!meta.has_histogram);
    assert!(meta.has_events);
    assert_eq!(meta.n_events, Some(3));
}

#[test]
fn test_list_hdf5_tree() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tree.h5");

    {
        let file = hdf5::File::create(&path).expect("create file");
        let g1 = file.create_group("entry").expect("create entry");
        let g2 = g1.create_group("histogram").expect("create histogram");
        g2.new_dataset::<f64>()
            .shape([3])
            .create("data")
            .expect("create data")
            .write_raw(&[1.0, 2.0, 3.0])
            .expect("write data");
    }

    let tree = list_hdf5_tree(&path, 10).unwrap();
    assert!(!tree.is_empty());

    let paths: Vec<&str> = tree.iter().map(|e| e.path.as_str()).collect();
    assert!(paths.contains(&"/entry"));
    assert!(paths.contains(&"/entry/histogram"));
    assert!(paths.contains(&"/entry/histogram/data"));

    let data_entry = tree
        .iter()
        .find(|e| e.path == "/entry/histogram/data")
        .unwrap();
    assert!(data_entry.shape.is_some());
}

#[test]
fn test_nan_xy_coords_dropped() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("nan_xy.h5");

    let tof_ns = vec![1_500_000, 1_500_000, 1_500_000, 2_500_000];
    let x = vec![0.0, f64::NAN, 0.0, 1.0];
    let y = vec![0.0, 0.0, f64::INFINITY, 0.0];
    create_test_events(&path, &tof_ns, &x, &y, None);

    let params = EventBinningParams {
        n_bins: 2,
        tof_min_us: 1000.0,
        tof_max_us: 3000.0,
        height: 2,
        width: 3,
    };

    let data = load_nexus_events_with_unit(&path, &params, Some("ns")).unwrap();

    let total_counts: f64 = data.counts.iter().sum();
    assert_eq!(total_counts, 2.0);

    let stats = data
        .event_stats
        .as_ref()
        .expect("event_stats should be Some");
    assert_eq!(stats.total, 4);
    assert_eq!(stats.kept, 2);
    assert_eq!(stats.dropped_non_finite, 2);
    assert_eq!(stats.dropped_tof_range, 0);
    assert_eq!(stats.dropped_spatial, 0);
}

fn write_units_attr(ds: &hdf5::Dataset, units: &str) {
    let val: VarLenUnicode = units.parse().expect("parse units string");
    ds.new_attr::<VarLenUnicode>()
        .shape(())
        .create("units")
        .expect("create units attr")
        .write_scalar(&val)
        .expect("write units attr");
}

fn create_test_events_with_units<T: hdf5::H5Type>(
    path: &Path,
    tof_values: &[T],
    x: &[f64],
    y: &[f64],
    units: Option<&str>,
) {
    let file = hdf5::File::create(path).expect("create");
    let entry = file.create_group("entry").expect("create entry");
    let neutrons = entry.create_group("neutrons").expect("create neutrons");
    let tof_ds = neutrons
        .new_dataset::<T>()
        .shape([tof_values.len()])
        .create("event_time_offset")
        .expect("create tof");
    tof_ds.write_raw(tof_values).expect("write tof");
    if let Some(u) = units {
        write_units_attr(&tof_ds, u);
    }
    neutrons
        .new_dataset::<f64>()
        .shape([x.len()])
        .create("x")
        .expect("create x")
        .write_raw(x)
        .expect("write x");
    neutrons
        .new_dataset::<f64>()
        .shape([y.len()])
        .create("y")
        .expect("create y")
        .write_raw(y)
        .expect("write y");
}

#[test]
fn test_tof_scale_to_us_table() {
    assert!(matches!(
        axis_scale(Some(" "), None),
        Err(IoError::MissingTimeUnits)
    ));
    assert_eq!(axis_scale(Some(""), Some("us")).unwrap(), 1.);
    assert!(axis_scale(Some("us"), Some("ns")).is_err());
    assert_eq!(axis_scale(Some("microseconds"), Some("us")).unwrap(), 1.);
    assert!(
        axis_scale(Some("us"), Some("ticks"))
            .unwrap_err()
            .to_string()
            .contains("Supplied")
    );
    assert!(matches!(
        tof_scale_to_us(None),
        Err(IoError::MissingTimeUnits)
    ));
    for (spelling, expected) in &[
        ("ns", 1e-3),
        ("Ns", 1e-3),
        ("NS", 1e-3),
        ("nanoseconds", 1e-3),
        ("us", 1.0),
        ("US", 1.0),
        ("microseconds", 1.0),
        ("µs", 1.0),
        ("ms", 1e3),
        ("milliseconds", 1e3),
        ("s", 1e6),
        ("seconds", 1e6),
        ("  s  ", 1e6),
    ] {
        let got = tof_scale_to_us(Some(*spelling))
            .unwrap_or_else(|e| panic!("spelling {spelling:?} unexpectedly errored: {e}"));
        assert!(
            (got - expected).abs() < 1e-15,
            "spelling {spelling:?}: expected scale {expected}, got {got}"
        );
    }
    for bad in &["picoseconds", "ticks", "us per channel", "", "garbage"] {
        let err = tof_scale_to_us(Some(*bad)).expect_err("unknown units must error");
        let msg = err.to_string();
        assert!(
            msg.contains("Unsupported NeXus TOF units"),
            "error for {bad:?} should mention 'Unsupported NeXus TOF units', got: {msg}"
        );
    }
}

#[test]
fn test_load_nexus_events_units_us_no_rescale() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("events_units_us.h5");

    let tof_us = vec![1500u64, 2500u64, 1800u64];
    let x = vec![1.0, 1.0, 1.0];
    let y = vec![0.0, 0.0, 0.0];
    create_test_events_with_units(&path, &tof_us, &x, &y, Some("us"));

    let params = EventBinningParams {
        n_bins: 2,
        tof_min_us: 1000.0,
        tof_max_us: 3000.0,
        height: 2,
        width: 3,
    };
    let data =
        load_nexus_events_with_unit(&path, &params, None).expect("load events with units=us");
    for origin in [params.tof_min_us, f64::NAN] {
        assert!(load_nexus_events_at_origin(&path, &params, None, origin).is_err());
    }

    assert_eq!(data.counts[[0, 0, 1]], 2.0);
    assert_eq!(data.counts[[1, 0, 1]], 1.0);
    let stats = data.event_stats.as_ref().expect("event stats");
    assert_eq!(stats.kept, 3);
    assert_eq!(stats.dropped_tof_range, 0);
}

#[test]
fn test_load_nexus_events_units_unknown_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("events_units_bad.h5");
    let tof = vec![1_500_000u64];
    let x = vec![0.0];
    let y = vec![0.0];
    create_test_events_with_units(&path, &tof, &x, &y, Some("clock-ticks"));

    let params = EventBinningParams {
        n_bins: 2,
        tof_min_us: 1000.0,
        tof_max_us: 3000.0,
        height: 2,
        width: 3,
    };
    let err =
        load_nexus_events_with_unit(&path, &params, None).expect_err("unknown units must error");
    let msg = err.to_string();
    assert!(
        msg.contains("Unsupported NeXus TOF units") && msg.contains("clock-ticks"),
        "error should name the offending value, got: {msg}"
    );
}

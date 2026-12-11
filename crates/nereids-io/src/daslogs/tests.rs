use super::*;

fn write_run(path: &Path, duration: Option<f64>, pvs: &[(&str, &[f64], &[f64])]) {
    let file = hdf5::File::create(path).expect("create test file");
    let entry = file.create_group("entry").expect("create entry");
    if let Some(d) = duration {
        entry
            .new_dataset::<f64>()
            .shape(())
            .create("duration")
            .expect("create duration")
            .write_scalar(&d)
            .expect("write duration");
    }
    let das = entry.create_group("DASlogs").expect("create DASlogs");
    for (name, time, value) in pvs {
        let group = das.create_group(name).expect("create pv group");
        group
            .new_dataset::<f64>()
            .shape([time.len()])
            .create("time")
            .expect("create time")
            .write_raw(time)
            .expect("write time");
        group
            .new_dataset::<f64>()
            .shape([value.len()])
            .create("value")
            .expect("create value")
            .write_raw(value)
            .expect("write value");
    }
}

#[test]
fn test_pause_fraction_basic() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("run.h5");
    write_run(
        &path,
        Some(100.0),
        &[("pause", &[0.0, 10.0, 20.0], &[0.0, 1.0, 0.0])],
    );

    let health = run_health(&path, &RunHealthOptions::default()).unwrap();
    assert_eq!(health.pause_fraction, Some(0.1));
    assert_eq!(health.duration_s, Some(100.0));
    assert_eq!(health.n_pause_entries, 3);
    assert_eq!(health.beam_dip_fraction, None);
    assert_eq!(health.median_power, None);
    assert_eq!(health.n_power_entries, 0);
}

#[test]
fn test_absent_pause_pv_is_none() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("run.h5");
    write_run(
        &path,
        Some(100.0),
        &[("proton_charge", &[0.0, 50.0], &[10.0, 10.0])],
    );

    let health = run_health(&path, &RunHealthOptions::default()).unwrap();
    assert_eq!(health.pause_fraction, None);
    assert_eq!(health.n_pause_entries, 0);
    assert!(health.beam_dip_fraction.is_some());
}

#[test]
fn test_single_entry_holds_whole_window() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("run.h5");
    write_run(&path, Some(100.0), &[("pause", &[10.0], &[1.0])]);

    let health = run_health(&path, &RunHealthOptions::default()).unwrap();
    assert_eq!(health.pause_fraction, Some(1.0));
    assert_eq!(health.n_pause_entries, 1);
}

#[test]
fn test_beam_dip_fraction_and_median() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("run.h5");
    write_run(
        &path,
        Some(40.0),
        &[(
            "proton_charge",
            &[0.0, 10.0, 20.0, 30.0],
            &[10.0, 1.0, 10.0, 10.0],
        )],
    );

    let health = run_health(&path, &RunHealthOptions::default()).unwrap();
    assert_eq!(health.median_power, Some(10.0));
    assert_eq!(health.beam_dip_fraction, Some(0.25));
    assert_eq!(health.n_power_entries, 4);
}

#[test]
fn test_length_mismatch_errors() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("run.h5");
    write_run(
        &path,
        Some(100.0),
        &[("pause", &[0.0, 10.0, 20.0], &[0.0, 1.0])],
    );

    let err = run_health(&path, &RunHealthOptions::default()).unwrap_err();
    assert!(
        matches!(err, IoError::InvalidParameter(_)),
        "Expected InvalidParameter, got: {:?}",
        err,
    );
    assert!(format!("{err}").contains("time has 3 entries but value has 2"));
}

#[test]
fn test_non_ascending_time_errors() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("run.h5");
    write_run(
        &path,
        Some(100.0),
        &[("pause", &[0.0, 20.0, 10.0], &[0.0, 1.0, 0.0])],
    );

    let err = run_health(&path, &RunHealthOptions::default()).unwrap_err();
    assert!(
        format!("{err}").contains("ascending"),
        "Expected ascending-time error, got: {err}",
    );
}

#[test]
fn test_subnormal_reconnect_records_dropped() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("run.h5");
    let sub = 6.9e-310_f64;
    assert!(sub.is_finite() && sub != 0.0 && sub.abs() < f64::MIN_POSITIVE);
    write_run(
        &path,
        Some(100.0),
        &[(
            "proton_charge",
            &[0.0, 10.0, 30.0, 0.0, 60.0],
            &[sub, 20.0, 20.0, sub, 20.0],
        )],
    );
    let health = run_health(&path, &RunHealthOptions::default()).unwrap();
    assert_eq!(health.n_power_entries, 3);
    assert_eq!(health.median_power, Some(20.0));
    assert_eq!(health.beam_dip_fraction, Some(0.0));
}

#[test]
fn test_duration_fallback_and_zero_window() {
    let dir = tempfile::tempdir().unwrap();

    let path = dir.path().join("fallback.h5");
    write_run(
        &path,
        None,
        &[("pause", &[0.0, 10.0, 20.0], &[0.0, 1.0, 0.0])],
    );
    let health = run_health(&path, &RunHealthOptions::default()).unwrap();
    assert_eq!(health.duration_s, Some(20.0));
    assert_eq!(health.pause_fraction, Some(0.5));

    let path = dir.path().join("zero.h5");
    write_run(&path, None, &[("pause", &[0.0], &[1.0])]);
    let err = run_health(&path, &RunHealthOptions::default()).unwrap_err();
    assert!(
        matches!(err, IoError::InvalidParameter(_)),
        "Expected InvalidParameter, got: {:?}",
        err,
    );
}

#[test]
fn test_missing_daslogs_group_all_none() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("run.h5");
    let file = hdf5::File::create(&path).unwrap();
    let entry = file.create_group("entry").unwrap();
    entry
        .new_dataset::<f64>()
        .shape(())
        .create("duration")
        .unwrap()
        .write_scalar(&100.0)
        .unwrap();
    drop(file);

    let health = run_health(&path, &RunHealthOptions::default()).unwrap();
    assert_eq!(health.pause_fraction, None);
    assert_eq!(health.beam_dip_fraction, None);
    assert_eq!(health.median_power, None);
    assert_eq!(health.duration_s, Some(100.0));
    assert_eq!(health.n_pause_entries, 0);
    assert_eq!(health.n_power_entries, 0);
}

#[test]
fn test_nonpositive_duration_errors() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("run.h5");
    write_run(&path, Some(0.0), &[("pause", &[0.0], &[0.0])]);

    let err = run_health(&path, &RunHealthOptions::default()).unwrap_err();
    assert!(format!("{err}").contains("duration"));
}

#[test]
fn test_zero_median_power_dip_is_none() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("run.h5");
    write_run(
        &path,
        Some(40.0),
        &[(
            "proton_charge",
            &[0.0, 10.0, 20.0, 30.0],
            &[0.0, 0.0, 0.0, 10.0],
        )],
    );

    let health = run_health(&path, &RunHealthOptions::default()).unwrap();
    assert_eq!(health.median_power, Some(0.0));
    assert_eq!(health.beam_dip_fraction, None);
    assert_eq!(health.n_power_entries, 4);
    assert_eq!(health.duration_s, Some(40.0));
}

#[test]
fn test_negative_power_errors_negative_pause_allowed() {
    let dir = tempfile::tempdir().unwrap();

    let path = dir.path().join("neg_power.h5");
    write_run(
        &path,
        Some(100.0),
        &[("proton_charge", &[0.0, 10.0], &[10.0, -1.0])],
    );
    let err = run_health(&path, &RunHealthOptions::default()).unwrap_err();
    assert!(
        format!("{err}").contains("negative"),
        "Expected negative-power error, got: {err}",
    );

    let path = dir.path().join("neg_pause.h5");
    write_run(
        &path,
        Some(100.0),
        &[("pause", &[0.0, 10.0, 20.0], &[0.0, -1.0, 0.0])],
    );
    let health = run_health(&path, &RunHealthOptions::default()).unwrap();
    assert_eq!(health.pause_fraction, Some(0.1));
}

#[test]
fn test_empty_pv_is_none_other_pv_survives() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("run.h5");
    write_run(
        &path,
        Some(100.0),
        &[
            ("pause", &[], &[]),
            ("proton_charge", &[0.0, 50.0], &[10.0, 10.0]),
        ],
    );

    let health = run_health(&path, &RunHealthOptions::default()).unwrap();
    assert_eq!(health.pause_fraction, None);
    assert_eq!(health.n_pause_entries, 0);
    assert_eq!(health.median_power, Some(10.0));
    assert_eq!(health.beam_dip_fraction, Some(0.0));
    assert_eq!(health.n_power_entries, 2);
}

#[test]
fn test_invalid_dip_fraction_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("run.h5");
    write_run(&path, Some(100.0), &[("pause", &[0.0], &[0.0])]);

    let options = RunHealthOptions {
        power_dip_fraction: f64::NAN,
        ..Default::default()
    };
    let err = run_health(&path, &options).unwrap_err();
    assert!(format!("{err}").contains("power_dip_fraction"));
}

use super::*;

#[test]
fn step_semantics_pause_transition_log() {
    let times = [0.0, 1000.0, 20000.0, 21500.0, 42589.0, 44100.0, 44338.0];
    let values = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0];
    let live = intervals_where(&times, &values, 44339.0, Some(-0.5), Some(0.5)).unwrap();
    assert_eq!(live.len(), 4);
    assert_eq!(live[0], (0.0, 1000.0));
    assert_eq!(live[1], (20000.0, 21500.0));
    assert_eq!(live[2], (42589.0, 44100.0));
    assert_eq!(live[3].0, 44338.0);
    assert!(live[3].1 >= 44339.0);
    let live_total: f64 = live.iter().map(|(a, b)| b - a).sum();
    let entry_mean = values.iter().sum::<f64>() / values.len() as f64;
    assert!((entry_mean - 3.0 / 7.0).abs() < 1e-12);
    assert!(live_total / 44339.0 < 0.11, "live fraction {live_total}");
}

#[test]
fn last_value_persists_to_duration_and_pre_log_time_excluded() {
    let iv = intervals_where(&[100.0], &[1.0], 500.0, Some(0.5), None).unwrap();
    assert_eq!(iv.len(), 1);
    assert_eq!(iv[0].0, 100.0);
    assert!(iv[0].1 >= 500.0 && iv[0].1 < 500.001);
}

#[test]
fn adjacent_matching_segments_merge() {
    let iv = intervals_where(&[0.0, 10.0, 20.0], &[1.0, 2.0, 0.0], 30.0, Some(0.5), None).unwrap();
    assert_eq!(iv, vec![(0.0, 20.0)]);
}

#[test]
fn nan_values_never_match_and_bounds_validate() {
    let iv = intervals_where(&[0.0, 10.0], &[f64::NAN, 1.0], 20.0, Some(0.0), None).unwrap();
    assert_eq!(iv[0].0, 10.0);
    assert!(iv[0].1 >= 20.0);
    assert!(intervals_where(&[0.0], &[1.0], 10.0, Some(2.0), Some(1.0)).is_err());
    assert!(intervals_where(&[0.0], &[1.0], f64::NAN, None, None).is_err());
    assert!(intervals_where(&[10.0, 5.0], &[1.0, 1.0], 20.0, None, None).is_err());
    assert!(intervals_where(&[f64::NAN], &[1.0], 10.0, None, None).is_err());
}

fn create_test_daslogs(path: &std::path::Path, pv: &str, times: &[f64], values: &[f64]) {
    let file = hdf5::File::create(path).expect("create test file");
    let entry = file.create_group("entry").expect("entry");
    entry
        .new_dataset_builder()
        .with_data(&[44339.29_f64])
        .create("duration")
        .expect("duration");
    let g = entry
        .create_group(&format!("DASlogs/{pv}"))
        .expect("pv group");
    let t = g
        .new_dataset_builder()
        .with_data(times)
        .create("time")
        .expect("time");
    t.new_attr::<hdf5::types::VarLenUnicode>()
        .create("start")
        .expect("attr")
        .write_scalar(
            &"2026-06-22T19:01:07.183368667-04:00"
                .parse::<hdf5::types::VarLenUnicode>()
                .unwrap(),
        )
        .expect("write");
    g.new_dataset_builder()
        .with_data(values)
        .create("value")
        .expect("value");
}

#[test]
fn corrupt_reconnect_record_dropped_and_counted() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("reconnect.h5");
    create_test_daslogs(
        &path,
        "ch1",
        &[0.0, 2.0, 1194.96, 1226.96, 0.0, 1228.99],
        &[6.9e-310, 27.7, 27.75, 27.79, 6.9e-310, 27.78],
    );
    let log = read_run_log(&path, "ch1").expect("must read despite reconnect records");
    assert_eq!(log.n_dropped_corrupt, 2);
    assert_eq!(log.times.len(), 4);
    assert!(!log.values.contains(&6.9e-310));
    let iv = intervals_where(&log.times, &log.values, log.duration_s, Some(27.0), None)
        .expect("cleaned log must be ascending");
    assert_eq!(iv.len(), 1);
    assert_eq!(iv[0].0, 2.0);
}

#[test]
fn read_run_log_round_trip_and_missing_pv() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("das.h5");
    create_test_daslogs(&path, "pause", &[0.0, 3622.9, 43720.9], &[0.0, 1.0, 0.0]);
    let log = read_run_log(&path, "pause").expect("read");
    assert_eq!(log.times.len(), 3);
    assert_eq!(log.n_dropped_corrupt, 0);
    assert_eq!(log.values, vec![0.0, 1.0, 0.0]);
    assert!((log.duration_s - 44339.29).abs() < 1e-9);
    assert!(log.offset_iso.unwrap().starts_with("2026-06-22"));
    let live = intervals_where(
        &log.times,
        &log.values,
        log.duration_s,
        Some(-0.5),
        Some(0.5),
    )
    .unwrap();
    assert_eq!(live.len(), 2);
    assert!((live[0].1 - 3622.9).abs() < 1e-9);
    assert!(live[1].1 >= 44339.29);
    assert!(read_run_log(&path, "no_such_pv").is_err());
}

#[test]
fn final_pulse_survives_f32_duration_quantization() {
    let duration_f32 = 10.883_51_f32 as f64;
    let last_pulse = 10.883_51_f64;
    assert!(last_pulse > duration_f32);
    let iv = intervals_where(&[0.0], &[0.0], duration_f32, Some(-0.5), Some(0.5)).unwrap();
    assert_eq!(iv.len(), 1);
    assert!(
        iv[0].1 > last_pulse,
        "padded end {} <= pulse {last_pulse}",
        iv[0].1
    );
}

#[test]
fn intersect_basic_disjoint_nested_touching_and_unsorted() {
    let a = [(0.0, 10.0), (20.0, 30.0)];
    let b = [(5.0, 25.0)];
    assert_eq!(
        intervals_intersect(&a, &b).unwrap(),
        vec![(5.0, 10.0), (20.0, 25.0)]
    );
    assert_eq!(intervals_intersect(&a, &[]).unwrap(), vec![]);
    assert_eq!(
        intervals_intersect(&[(0.0, 5.0)], &[(5.0, 9.0)]).unwrap(),
        vec![]
    );
    assert_eq!(
        intervals_intersect(&[(0.0, 100.0)], &[(10.0, 20.0), (30.0, 40.0)]).unwrap(),
        vec![(10.0, 20.0), (30.0, 40.0)]
    );
    assert_eq!(
        intervals_intersect(&[(20.0, 30.0), (0.0, 10.0)], &[(5.0, 25.0)]).unwrap(),
        vec![(5.0, 10.0), (20.0, 25.0)]
    );
    assert_eq!(
        intervals_intersect(&[(0.0, 10.0), (5.0, 20.0)], &[(0.0, 20.0)]).unwrap(),
        vec![(0.0, 20.0)]
    );
    assert!(intervals_intersect(&[(5.0, 5.0)], &[(0.0, 1.0)]).is_err());
    assert!(intervals_intersect(&[(f64::NAN, 1.0)], &[(0.0, 1.0)]).is_err());
}

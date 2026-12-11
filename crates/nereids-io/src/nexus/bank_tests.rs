use super::*;

fn create_test_bank(
    path: &Path,
    bank: &str,
    pulse_times_s: &[f64],
    events_per_pulse: &[Vec<f64>],
    tof_units: Option<&str>,
    tof_store_scale: f64,
) {
    assert_eq!(pulse_times_s.len(), events_per_pulse.len());
    let file = hdf5::File::create(path).expect("create test file");
    let entry = if let Ok(g) = file.group("entry") {
        g
    } else {
        file.create_group("entry").expect("create entry")
    };
    let g = entry.create_group(bank).expect("create bank");
    let mut index: Vec<u64> = Vec::new();
    let mut tofs: Vec<f64> = Vec::new();
    for evs in events_per_pulse {
        index.push(tofs.len() as u64);
        tofs.extend(evs.iter().map(|t| t * tof_store_scale));
    }
    let etz = g
        .new_dataset_builder()
        .with_data(pulse_times_s)
        .create("event_time_zero")
        .expect("etz");
    etz.new_attr::<hdf5::types::VarLenUnicode>()
        .create("units")
        .expect("attr")
        .write_scalar(&"second".parse::<hdf5::types::VarLenUnicode>().unwrap())
        .expect("write");
    etz.new_attr::<hdf5::types::VarLenUnicode>()
        .create("offset")
        .expect("attr")
        .write_scalar(
            &"2026-06-22T19:01:07.183368667-04:00"
                .parse::<hdf5::types::VarLenUnicode>()
                .unwrap(),
        )
        .expect("write");
    g.new_dataset_builder()
        .with_data(&index)
        .create("event_index")
        .expect("ei");
    let eto = g
        .new_dataset_builder()
        .with_data(&tofs)
        .create("event_time_offset")
        .expect("eto");
    if let Some(u) = tof_units {
        eto.new_attr::<hdf5::types::VarLenUnicode>()
            .create("units")
            .expect("attr")
            .write_scalar(&u.parse::<hdf5::types::VarLenUnicode>().unwrap())
            .expect("write");
    }
}

fn params(n_bins: usize, lo: f64, hi: f64) -> BankBinningParams {
    BankBinningParams {
        n_bins,
        tof_min_us: lo,
        tof_max_us: hi,
    }
}

#[test]
fn unfiltered_spectrum_counts_all_events() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bank.h5");
    create_test_bank(
        &path,
        "monitor1",
        &[0.0, 1.0, 2.0],
        &[vec![100.0, 900.0], vec![500.0], vec![100.0, 500.0, 900.0]],
        Some("microsecond"),
        1.0,
    );
    let s =
        load_nexus_bank_spectrum(&path, "monitor1", &params(2, 0.0, 1000.0), None).expect("load");
    assert_eq!(s.pulses_total, 3);
    assert_eq!(s.pulses_kept, 3);
    assert_eq!(s.events_total, 6);
    assert_eq!(s.events_kept, 6);
    assert_eq!(s.counts, vec![2, 4]);
    assert_eq!(s.tof_edges_us, vec![0.0, 500.0, 1000.0]);
    assert!(s.pulse_time_offset_iso.unwrap().starts_with("2026-06-22"));
}

#[test]
fn interval_filter_keeps_only_matching_pulses_with_boundary_semantics() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bank.h5");
    create_test_bank(
        &path,
        "monitor1",
        &[0.0, 10.0, 20.0, 30.0],
        &[vec![50.0], vec![50.0; 2], vec![50.0; 4], vec![50.0; 8]],
        Some("microsecond"),
        1.0,
    );
    let s = load_nexus_bank_spectrum(
        &path,
        "monitor1",
        &params(1, 0.0, 100.0),
        Some(&[(10.0, 30.0)]),
    )
    .expect("load");
    assert_eq!(s.pulses_kept, 2);
    assert_eq!(s.events_kept, 6);
    assert_eq!(s.counts, vec![6]);
    let s2 = load_nexus_bank_spectrum(
        &path,
        "monitor1",
        &params(1, 0.0, 100.0),
        Some(&[(15.0, 30.0), (10.0, 20.0)]),
    )
    .expect("load");
    assert_eq!(s2.events_kept, 6);
    let s3 = load_nexus_bank_spectrum(&path, "monitor1", &params(1, 0.0, 100.0), Some(&[]))
        .expect("load");
    assert_eq!((s3.pulses_kept, s3.events_kept), (0, 0));
    assert_eq!(s3.counts, vec![0]);
}

#[test]
fn empty_bank_loads_gracefully() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bank.h5");
    create_test_bank(
        &path,
        "bank100_events",
        &[0.0, 1.0, 2.0],
        &[vec![], vec![], vec![]],
        Some("microsecond"),
        1.0,
    );
    let s = load_nexus_bank_spectrum(
        &path,
        "bank100_events",
        &params(4, 0.0, 1000.0),
        Some(&[(0.5, 2.5)]),
    )
    .expect("empty bank must load");
    assert_eq!(s.pulses_total, 3);
    assert_eq!(s.pulses_kept, 2);
    assert_eq!(s.events_total, 0);
    assert_eq!(s.counts, vec![0, 0, 0, 0]);
}

#[test]
fn tof_units_are_scaled_and_required() {
    let dir = tempfile::tempdir().unwrap();
    let p_ns = dir.path().join("ns.h5");
    create_test_bank(&p_ns, "m", &[0.0], &[vec![250.0, 750.0]], Some("ns"), 1e3);
    let s = load_nexus_bank_spectrum(&p_ns, "m", &params(2, 0.0, 1000.0), None).unwrap();
    assert_eq!(s.counts, vec![1, 1]);
    let p_none = dir.path().join("none.h5");
    create_test_bank(&p_none, "m", &[0.0], &[vec![250.0]], None, 1.0);
    let err = load_nexus_bank_spectrum(&p_none, "m", &params(2, 0.0, 1000.0), None)
        .expect_err("must refuse to guess units");
    assert!(err.to_string().contains("units"), "{err}");
    {
        let file = hdf5::File::open_rw(&p_none).unwrap();
        file.dataset("entry/m/event_time_offset")
            .unwrap()
            .new_attr::<u16>()
            .create("units")
            .unwrap()
            .write_scalar(&1)
            .unwrap();
    }
    let err = load_nexus_bank_spectrum(&p_none, "m", &params(2, 0.0, 1000.0), None).unwrap_err();
    assert!(
        err.to_string()
            .contains("'units' is not a string (stored as uint16)"),
        "{err}"
    );
}

#[test]
fn fixed_length_ascii_attributes_read_correctly() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fixed.h5");
    create_test_bank(&path, "m", &[0.0], &[vec![250.0, 750.0]], None, 1.0);
    {
        let file = hdf5::File::open_rw(&path).expect("reopen");
        let eto = file.dataset("entry/m/event_time_offset").expect("eto");
        let units = hdf5::types::FixedAscii::<16>::from_ascii(b"microsecond").unwrap();
        eto.new_attr::<hdf5::types::FixedAscii<16>>()
            .create("units")
            .expect("attr")
            .write_scalar(&units)
            .expect("write");
    }
    let s = load_nexus_bank_spectrum(&path, "m", &params(2, 0.0, 1000.0), None)
        .expect("fixed-ascii units must parse");
    assert_eq!(s.counts, vec![1, 1]);
}

#[test]
fn non_finite_pulse_time_fails_loud() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("nanpulse.h5");
    create_test_bank(
        &path,
        "m",
        &[0.0, f64::NAN],
        &[vec![100.0], vec![200.0]],
        Some("us"),
        1.0,
    );
    let err = load_nexus_bank_spectrum(&path, "m", &params(1, 0.0, 1000.0), None)
        .expect_err("non-finite pulse time must error");
    assert!(err.to_string().contains("not finite"), "{err}");
}

#[test]
fn orphan_head_events_fail_loud() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("orphan.h5");
    create_test_bank(&path, "m", &[0.0], &[vec![100.0, 200.0]], Some("us"), 1.0);
    {
        let file = hdf5::File::open_rw(&path).expect("reopen");
        let ei = file.dataset("entry/m/event_index").expect("ei");
        ei.write(&ndarray::arr1(&[1u64])).expect("overwrite");
    }
    let err = load_nexus_bank_spectrum(&path, "m", &params(1, 0.0, 1000.0), None)
        .expect_err("orphan head events must error");
    assert!(err.to_string().contains("precede the first pulse"), "{err}");
}

#[test]
fn malformed_inputs_error() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bank.h5");
    create_test_bank(
        &path,
        "m",
        &[0.0, 1.0],
        &[vec![1.0], vec![2.0]],
        Some("us"),
        1.0,
    );
    for bad in [(5.0, 5.0), (5.0, 1.0), (f64::NAN, 1.0)] {
        assert!(load_nexus_bank_spectrum(&path, "m", &params(1, 0.0, 10.0), Some(&[bad])).is_err());
    }
    assert!(load_nexus_bank_spectrum(&path, "m", &params(0, 0.0, 10.0), None).is_err());
    assert!(load_nexus_bank_spectrum(&path, "m", &params(1, 10.0, 10.0), None).is_err());
    assert!(load_nexus_bank_spectrum(&path, "nope", &params(1, 0.0, 10.0), None).is_err());
}

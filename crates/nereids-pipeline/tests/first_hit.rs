use nereids_pipeline::first_hit::{FirstHit, Shutter};

fn acquisition() -> FirstHit {
    FirstHit {
        shutters: vec![
            Shutter {
                start_us: 0.0,
                end_us: 2.0,
                triggers: 10,
            },
            Shutter {
                start_us: 2.0,
                end_us: 4.0,
                triggers: 20,
            },
        ],
        preceding_counts: None,
    }
}

#[test]
fn shutter_resets_crop_history_and_exhaustion_preserve_risk_sets() {
    let a = acquisition();
    let full = a
        .observations(&[0., 1., 2., 3., 4.], &[3., 7., 20., 0.])
        .unwrap();
    let mean = 2.0;
    for (o, (risk, triggers)) in full
        .iter()
        .zip([(10., 10.), (7., 10.), (20., 20.), (0., 20.)])
    {
        assert_eq!(o.recorded_mean(mean), risk * -(-mean / triggers).exp_m1());
    }
    let cropped = FirstHit {
        preceding_counts: Some(3),
        ..a.clone()
    }
    .observations(&[1., 2., 3., 4.], &[7., 20., 0.])
    .unwrap();
    assert_eq!(cropped, full[1..]);
    assert_eq!(full[3].half_deviance(mean), 0.0);
    assert_eq!(full[3].information(mean), 0.0);
    // Excluding a row from the objective must not remove it from later history.
    let excluded = full[0].with_weight(0.0).unwrap();
    assert_eq!(excluded.half_deviance(mean), 0.0);
    assert_eq!(full[1].recorded_mean(mean), 7.0 * -(-mean / 10.0).exp_m1());
}

#[test]
fn invalid_first_hit_metadata_and_counts_are_refused() {
    let a = acquisition();
    let edges = [0., 1., 2., 3., 4.];
    let counts = [3., 4., 5., 6.];
    assert!(a.observations(&[], &[]).is_err());
    assert!(a.observations(&edges, &counts[..3]).is_err());
    for bad in [f64::NAN, f64::INFINITY, -1., 0.5, 11.] {
        let mut c = counts;
        c[0] = bad;
        assert!(a.observations(&edges, &c).is_err(), "{bad}");
    }
    for bad in [f64::NAN, f64::INFINITY, 0., 3.] {
        let mut e = edges;
        e[1] = bad;
        assert!(a.observations(&e, &counts).is_err(), "{bad}");
    }
    assert!(a.observations(&[1., 2., 3., 4.], &counts[1..]).is_err());
    for preceding in [Some(0), Some(3), Some(11)] {
        assert!(
            FirstHit {
                preceding_counts: preceding,
                ..a.clone()
            }
            .observations(&edges, &counts)
            .is_err()
        );
    }
    assert!(
        FirstHit {
            preceding_counts: Some(11),
            ..a.clone()
        }
        .observations(&[1., 2., 3., 4.], &counts[1..])
        .is_err()
    );
    for triggers in [0, (1_u64 << 53) + 1] {
        let mut b = a.clone();
        b.shutters[0].triggers = triggers;
        assert!(b.observations(&edges, &counts).is_err());
    }
    for (start, end) in [
        (f64::NAN, 2.),
        (0., f64::INFINITY),
        (0., 0.),
        (0., 1.5),
        (0., 2.5),
        (0.5, 2.),
    ] {
        let mut b = a.clone();
        b.shutters[0].start_us = start;
        b.shutters[0].end_us = end;
        assert!(b.observations(&edges, &counts).is_err());
    }
    let mut b = a;
    b.shutters.clear();
    assert!(b.observations(&edges, &counts).is_err());
}

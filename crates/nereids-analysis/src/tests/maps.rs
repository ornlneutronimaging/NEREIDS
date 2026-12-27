use super::*;

pub(super) fn parallel_maps(
    d: &Dataset,
    mask: &Array2<bool>,
    isotopes: &Isotopes,
    settings: &FitSettings,
) {
    let mut selected = mask.clone();
    selected[[0, 1]] = false;
    let mut exclusions = ndarray::Array3::from_elem(d.shape(), false);
    exclusions[[1, 0, 2]] = true;
    let excluded = (settings.path == FitPath::Transmission).then_some(&exclusions);
    // Stop during preparation, before any pixel (including the bad one) is visited.
    let polls = std::sync::atomic::AtomicUsize::new(0);
    let mut pooled = settings.clone();
    pooled.uniform_flux = false;
    let cancelled = map(
        d,
        &selected,
        isotopes,
        &pooled,
        None,
        RunControl {
            progress: &|_, _, _| panic!("pixel fits started after cancellation"),
            stop: &|| polls.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 1,
        },
    )
    .unwrap();
    assert_eq!(cancelled.status_counts["unvisited"], 8);
    let mut bad = d.clone();
    let after_failure = if let Measurement::Counts { open_beam, .. } = &mut bad.measurement {
        Arc::make_mut(open_beam)[[0, 0, 4]] = -1.;
        let mut mismatched = d.clone();
        let Measurement::Counts { open_beam, .. } = &mut mismatched.measurement else {
            unreachable!()
        };
        *open_beam = Arc::new(ndarray::Array3::ones((65, 1, 9)));
        assert!(matches!(
            map(&mismatched, mask, isotopes, &pooled, None, &|_, _, _| false),
            Err(AnalysisError::Input(e)) if e.to_string().contains("same dimensions")
        ));
        3
    } else {
        2
    };
    let only_bad = Array2::from_shape_fn(mask.dim(), |p| p == (0, 4));
    polls.store(0, std::sync::atomic::Ordering::Relaxed);
    let cancelled = map(
        &bad,
        &only_bad,
        isotopes,
        &pooled,
        None,
        RunControl {
            progress: &|_, _, _| panic!("no usable pixels"),
            stop: &|| polls.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= after_failure,
        },
    )
    .unwrap();
    assert!(!cancelled.complete);
    assert_eq!(cancelled.status_counts["unvisited"], 1);
    assert_eq!(cancelled.status_counts["masked"], 8);
    assert!(cancelled.failure_messages.is_empty() && cancelled.solver_failures.is_empty());
    let run = |threads, stop| {
        let mut settings = settings.clone();
        settings.threads = Some(threads);
        let last = std::cell::Cell::new(0);
        use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
        let cancelled = AtomicBool::new(false);
        let (report, _) = map_with_region(
            d,
            &selected,
            isotopes,
            &settings,
            None,
            RunControl {
                progress: &|done, total, _| {
                    assert_eq!(total, 8);
                    assert!(last.replace(done) <= done);
                    if done == stop {
                        cancelled.store(true, Relaxed);
                    }
                    false
                },
                stop: &|| cancelled.load(Relaxed),
            },
            excluded,
        )
        .unwrap();
        report
    };
    for stop in [usize::MAX, 5] {
        let serial = run(1, stop);
        let parallel = run(3, stop);
        assert_eq!(serial.complete, stop == usize::MAX);
        assert_eq!(serial.status_counts["masked"], 1);
        assert!(serial.pixel(0, 1).is_none());
        assert!(serial.pixel(0, 4).unwrap().is_err());
        assert_eq!(
            serial.status_counts["fitted"],
            if serial.complete { 7 } else { 4 }
        );
        if !serial.complete {
            assert!(serial.status.row(0).iter().skip(6).all(|&v| v == UNVISITED));
        }
        if excluded.is_some() {
            assert_eq!(
                serial.degrees_of_freedom[[0, 2]] + 1,
                serial.degrees_of_freedom[[0, 0]]
            );
        }
        same_map(&serial, &parallel);
    }
}

fn same_map(serial: &MapReport, parallel: &MapReport) {
    let bits = |plane: &Array2<f64>| plane.mapv(f64::to_bits);
    assert_eq!(serial.complete, parallel.complete);
    assert_eq!(serial.status, parallel.status);
    assert_eq!(serial.failure_messages, parallel.failure_messages);
    assert_eq!(serial.solver_failures, parallel.solver_failures);
    assert_eq!(serial.status_counts, parallel.status_counts);
    assert_eq!(serial.degrees_of_freedom, parallel.degrees_of_freedom);
    assert_eq!(serial.iterations, parallel.iterations);
    assert_eq!(serial.termination, parallel.termination);
    assert_eq!(serial.refinement_level, parallel.refinement_level);
    assert_eq!(serial.dropped_bins, parallel.dropped_bins);
    assert_eq!(serial.domain_excluded, parallel.domain_excluded);
    assert_eq!(bits(&serial.statistic), bits(&parallel.statistic));
    assert_eq!(bits(&serial.max_shift), bits(&parallel.max_shift));
    assert_eq!(bits(&serial.reference_ev), bits(&parallel.reference_ev));
    assert_eq!(
        serial.max_pre_origin_fraction.as_ref().map(bits),
        parallel.max_pre_origin_fraction.as_ref().map(bits)
    );
    assert_eq!(
        serial.provenance.incident_flux,
        parallel.provenance.incident_flux
    );
    assert_eq!(serial.uniform_fallback_bins, parallel.uniform_fallback_bins);
    assert_eq!(serial.names, parallel.names);
    assert_eq!(serial.parameter_names, parallel.parameter_names);
    assert_eq!(serial.estimates.len(), parallel.estimates.len());
    for (name, a) in &serial.estimates {
        let b = &parallel.estimates[name];
        assert_eq!(bits(&a.value), bits(&b.value));
        assert_eq!(bits(&a.standard_error), bits(&b.standard_error));
        assert_eq!(a.bound, b.bound);
        assert_eq!(a.determined, b.determined);
    }
}

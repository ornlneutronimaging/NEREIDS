use super::*;

pub(super) fn counting_weights() {
    let implied =
        |t: &[f64], s: &[f64], skip: &[bool]| weights::implied(t, s, skip, t, &vec![1.; t.len()]);
    for (n, trigger) in [(64, false), (2000, true)] {
        let line: Vec<_> = (0..n)
            .map(|i| (-0.1 - 0.9 * i as f64 / (n - 1) as f64).exp())
            .collect();
        let sigma: Vec<_> = line
            .iter()
            .map(|&y| (y * (1. + y) / 3000.).sqrt())
            .collect();
        assert_eq!(implied(&line, &sigma, &vec![false; n]).is_some(), trigger);
    }
    let mut continuum = [0.6_f64; 64];
    continuum[..4].copy_from_slice(&[0.2, 0.3, 0.4, 0.5]);
    let sigma = continuum.map(|t| (t * (1. + t) / 500.).sqrt());
    assert!(implied(&continuum, &sigma, &[false; 64]).is_some());
    assert_eq!(
        weights::implied(&continuum, &sigma, &[false; 64], &continuum, &[0.6; 64]),
        None
    );
    assert!(weights::warning(1.).contains("1 effective open count per bin"));

    let shallow = [0.93_f64, 0.95, 0.98, 0.99];
    let sigma = shallow.map(|v| (v * (1. + v) / 30.).sqrt());
    assert_eq!(implied(&shallow, &sigma, &[false; 4]), None);
    let mut t = [1.0_f64; 64];
    t[..4].copy_from_slice(&[0.2, 0.4, 0.6, 0.8]);
    let mut errors = t.map(|v| (v * (1. + v) / 10000.).sqrt());
    for s in &mut errors[..4] {
        *s *= (10000.0_f64 / 20.).sqrt();
    }
    let mut skip = [false; 64];
    assert!((implied(&t, &errors, &skip).unwrap() - 20.).abs() < 1e-12);
    assert_eq!(implied(&t, &[0.1; 64], &skip), None);
    for (n, warn) in [(84., true), (85., false)] {
        let sigma = t.map(|v| (v * (1. + v) / n).sqrt());
        assert_eq!(implied(&t, &sigma, &skip).is_some(), warn);
    }
    skip[..4].fill(true);
    assert_eq!(implied(&t, &errors, &skip), None);
    errors[..4].fill(f64::INFINITY);
    assert_eq!(implied(&t, &errors, &[false; 64]), None);
}

pub(super) fn replay(data: &Dataset, isotopes: &Isotopes, map: &mut MapReport) {
    let pixel = predict_pixel(data, isotopes, map, 0, 0).unwrap();
    if map.provenance.settings.path == FitPath::Transmission && map.provenance.exposure.is_some() {
        assert!(
            pixel
                .low_count_warning
                .as_ref()
                .unwrap()
                .contains("not checked")
        );
        assert!(map_error_summary(map).lines[0].contains("not checked"));
    } else {
        assert!(pixel.low_count_warning.is_none());
    }
    let checks = pixel.pixel_checks.unwrap();
    assert_eq!(checks.temperature, RetryStatus::Held);
    assert!(checks.bound_effects.is_empty());
    assert_eq!(checks.interior, [0]);
    let variance = match map.provenance.settings.path {
        FitPath::Counts => 1. / 800. + 1. / 1600.,
        FitPath::Transmission => 0.001875,
    };
    assert!((checks.conditional_covariance[0] - variance).abs() < 1e-11);
    let mut saved = checks.clone();
    saved.shape = Some(vec![ShapeCheck {
        target: 0,
        lower: ShapeSide::Outside,
        upper: ShapeSide::Rise(6.),
    }]);
    let first = StartResult {
        level: 1,
        loss: 12.,
        status: "stationary".into(),
    };
    saved.temperature = RetryStatus::Attempted(TemperatureRetry {
        first: Ok(first),
        compared_losses: None,
        skipped: false,
        requested_k: 900.,
        effective_k: 700.,
        second: Err("iteration limit".into()),
        variance: Some(1.),
        replaced: false,
    });
    saved.bound_effects.push(BoundEffect {
        target: 0,
        term: "temperature".into(),
        reason: ReleaseFailure::Sensitive,
    });
    map.pixel_checks.insert(0, saved.clone());
    let name = map.names[0].clone();
    let previous = map.estimates.get_mut(&name).unwrap().standard_error[(0, 0)];
    map.estimates.get_mut(&name).unwrap().standard_error[(0, 0)] = f64::NAN;
    let summary = map_error_summary(map);
    assert_eq!(summary.counts["temperature starts"]["failed"], 1);
    assert_eq!(summary.counts[&name]["upper side (large rise)"], 1);
    assert_eq!(summary.counts[&name]["sensitive to a limit"], 1);
    assert_eq!(summary.counts[&name]["without usable error"], 1);
    assert!(
        summary
            .lines
            .iter()
            .any(|s| s.contains("1 pixel, 0 with a usable error and 1 without one"))
    );
    let words = summary.lines.join(" ");
    assert!(words.contains("upper side") && words.contains("narrower than the error suggests"));
    assert_eq!(words.matches("was withheld").count(), 1);
    assert!(!words.contains("sensitive to a limit"));
    let effect = map.pixel_checks.get_mut(&0).unwrap();
    effect.shape.as_mut().unwrap()[0].lower = ShapeSide::Rise(2.);
    effect.bound_effects.push(BoundEffect {
        target: 0,
        term: "background coefficient 1".into(),
        reason: ReleaseFailure::Sensitive,
    });
    let both = map_error_summary(map);
    let words = both.lines.join(" ");
    assert_eq!(words.matches("was withheld").count(), 1);
    assert!(words.contains("wider than the error suggests"));
    assert_eq!(both.counts[&name]["withheld for temperature"], 1);
    assert_eq!(
        both.counts[&name]["withheld for background coefficient 1"],
        1
    );
    map.pixel_checks.insert(0, saved.clone());
    map.estimates.get_mut(&name).unwrap().standard_error[(0, 0)] = previous;
    let report = predict_pixel(data, isotopes, map, 0, 0).unwrap();
    assert_eq!(report.pixel_checks.as_ref(), Some(&saved));
    assert!(saved_pixel_notes(map, (0, 0)).starts_with(&pixel_error_notes(&report)));
    let notes = pixel_error_notes(&report);
    assert!(
        notes
            .iter()
            .any(|s| s.contains("upper side") && s.contains("rise is larger than expected"))
    );
    assert!(
        notes
            .iter()
            .any(|s| s.contains("lower side") && s.contains("a limit prevents"))
    );
    assert!(pixel_error_notes(&report)[0].contains("temperature limit"));
    let RetryStatus::Attempted(retry) = &mut map.pixel_checks.get_mut(&0).unwrap().temperature
    else {
        panic!()
    };
    retry.second = retry.first.clone();
    retry.replaced = true;
    let label = map_error_summary(map).lines.join(" ");
    assert!(label.contains("was selected") && label.contains("fitted pixel"));
    let RetryStatus::Attempted(retry) = &mut map.pixel_checks.get_mut(&0).unwrap().temperature
    else {
        panic!()
    };
    retry.replaced = false;
    retry.compared_losses = Some([12., 6.]);
    retry.variance = None;
    assert!(
        saved_pixel_notes(map, (0, 0))
            .join(" ")
            .contains("no comparison was possible")
    );
    assert_eq!(
        map_error_summary(map).counts["temperature starts"]["not comparable"],
        1
    );
    for (probe, expected) in [
        (ShapeSide::Invalid, "unavailable"),
        (ShapeSide::Rise(-0.1), "did not end at the best solution"),
        (ShapeSide::Rise(2.), "wider"),
        (ShapeSide::Rise(6.), "narrower"),
    ] {
        let shape = &mut map
            .pixel_checks
            .get_mut(&0)
            .unwrap()
            .shape
            .as_mut()
            .unwrap()[0];
        shape.lower = probe.clone();
        shape.upper = probe;
        let text = saved_pixel_notes(map, (0, 0)).join(" ");
        assert!(
            text.contains(expected)
                && text.contains("both sides")
                && !text.contains("not symmetric"),
            "{text}"
        );
        let all = map_error_summary(map).lines.join(" ");
        assert!(
            all.contains(expected) && all.contains("both sides"),
            "{all}"
        );
    }
    map.pixel_checks.get_mut(&0).unwrap().temperature = RetryStatus::TooNarrow;
    assert_eq!(
        map_error_summary(map).counts["temperature starts"]["skipped"],
        1
    );
    assert!(
        saved_pixel_notes(map, (0, 0))
            .join(" ")
            .contains("too narrow")
    );
    let mut old = map.clone();
    old.pixel_checks.clear();
    old.weight_warning = None;
    let p = Arc::make_mut(&mut old.provenance);
    p.settings.path = FitPath::Transmission;
    p.exposure = Some(RecordedExposure::Override(1.));
    let weight = |a: Option<String>| a.is_some_and(|s| s.contains("not checked"));
    let skipped =
        weight(weights::replay(&old, (0, 0))) && weight(map_error_summary(&old).low_count_warning);
    let caution = |m: &MapReport| {
        map_error_summary(m)
            .lines
            .iter()
            .any(|s| s.contains("stay there"))
    };
    assert!(!caution(&old));
    old.estimates.get_mut("temperature").unwrap().bound[[0, 0]] = 2;
    let conditional = caution(&old);
    old.estimates.get_mut(&name).unwrap().standard_error[[0, 0]] = f64::NAN;
    assert!(!caution(&old));
    assert_eq!([skipped, conditional], [true, true]);
    map.pixel_checks.clear();
    map.estimates.get_mut(&name).unwrap().standard_error[(0, 0)] = f64::NAN;
    assert_eq!(map_error_summary(map).counts[&name]["unavailable"], 1);
    map.estimates.get_mut(&name).unwrap().standard_error[(0, 0)] = previous;
    assert_eq!(map_error_summary(map).counts[&name]["not evaluated"], 1);
    assert!(
        predict_pixel(data, isotopes, map, 0, 0)
            .unwrap()
            .pixel_checks
            .is_none()
    );
    map.pixel_checks.insert(0, checks);
}

pub(super) fn limits(isotopes: &Isotopes, trans: FitSettings, counts: FitSettings) {
    let cube = |v: [f64; 3]| Arc::new(ndarray::Array3::from_shape_fn((3, 1, 1), |(i, _, _)| v[i]));
    for mut cfg in [trans, counts] {
        let poisson = cfg.path == FitPath::Counts;
        let d = Dataset {
            axis: Axis {
                values: vec![100., 101., 102., 103.],
                kind: BinEdges,
                unit: TofMicroseconds,
            },
            geometry: Geometry {
                flight_path_m: Some(10.),
                time_zero_us: Some(0.),
            },
            measurement: if poisson {
                Measurement::Counts {
                    sample: cube([40., 50., 60.]),
                    open_beam: cube([100.; 3]),
                    exposure: Exposure::Override(1.),
                }
            } else {
                Measurement::Transmission {
                    values: cube([0.4, 0.5, 0.6]),
                    uncertainty: Uncertainty::Supplied(cube([0.02; 3])),
                }
            },
            ..transmission()
        };
        let free = |start, lo| Param::Free {
            bound_source: crate::BoundSource::User,
            start,
            lower: Some(lo),
            upper: Some(10.),
        };
        cfg.spectrum.reference_ev = Some(10.);
        cfg.spectrum.excluded = vec![false; 3];
        cfg.spectrum.normalization[1] = free(0., 0.);
        let (target, value, variance) = if poisson {
            cfg.spectrum.groups[0].density = Param::Fixed(0.);
            cfg.spectrum.normalization[0] = free(0.5, 0.01);
            (2, 0.5, 0.25 * (1. / 150. + 1. / 300.))
        } else {
            (0, 2_f64.ln(), 0.02_f64.powi(2) / 0.75)
        };
        let calls = std::cell::RefCell::new(Vec::new());
        let m = map(
            &d,
            &ndarray::arr2(&[[true]]),
            isotopes,
            &cfg,
            None,
            &|n, total, _| {
                calls.borrow_mut().push((n, total));
                false
            },
        )
        .unwrap();
        assert_eq!(*calls.borrow(), [(0, 1), (1, 1)]);
        let check = &m.pixel_checks[&0];
        assert_eq!(check.interior, [target]);
        assert_eq!(check.bound_effects[0].target, target);
        assert_eq!(check.bound_effects[0].term, m.names[3]);
        assert!((check.conditional_covariance[0] - variance).abs() < 1e-10);
        let e = &m.estimates[&m.names[target]];
        assert!(e.standard_error[(0, 0)].is_nan());
        assert!((e.value[(0, 0)] - value).abs() < 1e-8);
    }
}

pub(super) fn start_diagnostics() {
    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../apps/gui/tests/data/single-pixel.h5");
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("invalid.h5");
    let mut project = load_project(&fixture).unwrap();
    let iso = Isotopes::from([((26, 56), Arc::new(project.endf_cache[0].1.clone()))]);
    let d = Dataset {
        axis: Axis {
            values: project.measured_edges_us.clone().unwrap(),
            unit: TofMicroseconds,
            kind: BinEdges,
        },
        geometry: Geometry {
            time_zero_us: Some(project.delay_us),
            flight_path_m: Some(project.flight_path_m),
        },
        measurement: Measurement::Counts {
            sample: Arc::new(project.sample_data.take().unwrap()),
            open_beam: Arc::new(project.open_beam_data.take().unwrap()),
            exposure: Exposure::Override(1.),
        },
        ..transmission()
    };
    project.counts.instrument = Some(TransmissionInstrument::NoBroadening);
    project.transmission.instrument = Some(TransmissionInstrument::NoBroadening);
    project.transmission.spectrum.temperature = Some(defaults::temperature(300., true));
    project.reports.map = Some(Arc::new(
        map(
            &d,
            &ndarray::arr2(&[[true]]),
            &iso,
            &project.counts,
            None,
            &|_, _, _| false,
        )
        .unwrap(),
    ));
    invalid_bins(
        &with_path(&d, &project.transmission),
        &iso,
        &project.transmission,
        &fixture,
        &path,
    );
    retry_records(project, &path);
}

fn retry_records(mut data: nereids_io::project::ProjectSnapshot, path: &std::path::Path) {
    use nereids_io::project::{read_project_review, save_project};
    data.reports.fit = None;
    data.reports.calibration = None;
    let copy = path.with_file_name("start.h5");
    let m = Arc::make_mut(data.reports.map.as_mut().unwrap());
    Arc::make_mut(&mut m.provenance)
        .settings
        .spectrum
        .temperature = Some(Param::Free {
        start: 400.,
        lower: Some(100.),
        upper: Some(600.),
        bound_source: BoundSource::User,
    });
    let plane = m.estimates.get_mut("temperature").unwrap();
    plane.bound[[0, 0]] = 0;
    plane.value[[0, 0]] = 400.;
    let first = StartResult {
        level: 0,
        status: "Stationary".into(),
        loss: 1.,
    };
    let second = StartResult {
        loss: 1. - 3e-14,
        ..first.clone()
    };
    let retry = TemperatureRetry {
        skipped: false,
        requested_k: 100.,
        effective_k: 100.,
        variance: Some(1.),
        compared_losses: Some([first.loss, second.loss]),
        first: Ok(first),
        second: Ok(second),
        replaced: false,
    };
    m.pixel_checks.get_mut(&0).unwrap().temperature = RetryStatus::Attempted(retry.clone());
    let expected = m.statistic.clone();
    let covariance = m.pixel_checks[&0].conditional_covariance.clone();
    let mut old = serde_json::to_value(&m.pixel_checks[&0]).unwrap();
    old.as_object_mut().unwrap().remove("temperature");
    let check: PixelChecks = serde_json::from_value(old).unwrap();
    assert_eq!(check.temperature, RetryStatus::Unavailable);
    let mut rejected = vec![];
    for bad in [
        TemperatureRetry {
            effective_k: 900.,
            ..retry.clone()
        },
        TemperatureRetry {
            replaced: true,
            ..retry.clone()
        },
    ] {
        let set = |data: &mut nereids_io::project::ProjectSnapshot, r| {
            Arc::make_mut(data.reports.map.as_mut().unwrap())
                .pixel_checks
                .get_mut(&0)
                .unwrap()
                .temperature = RetryStatus::Attempted(r)
        };
        set(&mut data, bad.clone());
        rejected.push(save_project(&copy, &data).is_err());
        set(&mut data, retry.clone());
        save_project(&copy, &data).unwrap();
        let mut checks = data.reports.map.as_ref().unwrap().pixel_checks.clone();
        checks.get_mut(&0).unwrap().temperature = RetryStatus::Attempted(bad);
        {
            let file = hdf5::File::open_rw(&copy).unwrap();
            let key = "results/map_report/pixel_checks";
            file.unlink(key).unwrap();
            file.new_dataset_builder()
                .with_data(&serde_json::to_vec(&checks).unwrap())
                .create(key)
                .unwrap();
        }
        let ordinary = load_project(&copy).unwrap();
        let review = read_project_review(&copy, |p| defaults::fit(vec![], p)).unwrap();
        for (notice, reports) in [
            (ordinary.load_notice, ordinary.reports),
            (review.notice, review.reports),
        ] {
            let map = reports.map.unwrap();
            assert_eq!(map.statistic, expected);
            assert_eq!(map.pixel_checks[&0].conditional_covariance, covariance);
            rejected.push(
                notice.is_some_and(|s| s.contains("diagnostic"))
                    && !matches!(map.pixel_checks[&0].temperature, RetryStatus::Attempted(_)),
            );
        }
    }
    assert_eq!(rejected, [true; 6]);
}
fn invalid_bins(
    dataset: &Dataset,
    iso: &Isotopes,
    settings: &FitSettings,
    fixture: &std::path::Path,
    path: &std::path::Path,
) {
    use nereids_io::project::{read_project_review, save_project};
    let mut project = load_project(fixture).unwrap();
    for index in [7, 0] {
        let mut d = dataset.clone();
        let Measurement::Transmission {
            uncertainty: Uncertainty::Supplied(sigma),
            ..
        } = &mut d.measurement
        else {
            panic!()
        };
        Arc::make_mut(sigma)[[index, 0, 0]] = 0.;
        let m = map(
            &d,
            &ndarray::arr2(&[[true]]),
            iso,
            settings,
            None,
            &|_, _, _| false,
        )
        .unwrap();
        let before = project.reports.map.replace(Arc::new(m));
        save_project(path, &project).unwrap();
        let normal = load_project(path).unwrap().reports;
        let review = read_project_review(path, |p| defaults::fit(vec![], p))
            .unwrap()
            .reports;
        let fresh = std::mem::replace(&mut project.reports.map, before);
        for m in [fresh, normal.map, review.map] {
            let m = m.unwrap();
            let nereids_core::records::SolverFailure::Model(context, _) = &m.solver_failures[&0]
            else {
                panic!()
            };
            assert_eq!(context.bin, Some(index));
            let reason = &m.failure_messages[&0];
            assert_eq!(
                reason.matches(&format!("bin {}", index + 1)).count(),
                2,
                "{reason}"
            );
        }
    }
}

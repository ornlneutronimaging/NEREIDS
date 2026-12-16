use super::*;
use ndarray::Array3;
use nereids_endf::parser::parse_endf;
use nereids_io::project::{ProjectSnapshot, save_project};

pub(super) fn parsed_evaluation_reports_round_trip() {
    let e = [1., 42., 43., 44., 80., 120., 121., 122., 160.];
    let gaps = (1..e.len())
        .filter(|&i| crate::support::gap(&e, i))
        .collect::<Vec<_>>();
    assert_eq!(gaps, [1, 4, 5, 8]);
    for mut e in [vec![0., 10., 20., 21., 22.], vec![1., 2., 6., 8., 9., 10.]] {
        assert!(crate::support::gap(&e, 2));
        e.reverse();
        assert!(crate::support::gap(&e, e.len() - 2));
    }
    let tof: Vec<_> = (0..200)
        .map(|k| (100. + 2. * f64::from(k)).powi(-2))
        .collect();
    assert!(!(1..tof.len()).any(|i| crate::support::gap(&tof, i)));
    let graded = [1., 2., 3., 4., 4.1, 4.2, 4.3, 5.3, 6.3, 7.3];
    assert!(!(1..graded.len()).any(|i| crate::support::gap(&graded, i)));
    let text = include_str!("../../../../tests/data/endf/Hf-177.endf");
    for (name, row, offset, width) in [
        ("MAT", 1, 66, 4),
        ("NLIB", 1, 44, 11),
        ("NMOD", 1, 55, 11),
        ("LIS", 2, 22, 11),
        ("LISO", 2, 33, 11),
        ("NFOR", 2, 55, 11),
        ("LREL", 3, 22, 11),
        ("NVER", 3, 55, 11),
    ] {
        let start = text
            .split_inclusive('\n')
            .take(row)
            .map(str::len)
            .sum::<usize>()
            + offset;
        let mut invalid = text.to_owned();
        invalid.replace_range(start..start + width, &format!("{:width$}", -1));
        let error = parse_endf(&invalid).unwrap_err().to_string();
        assert!(error.contains(&format!("negative {name}")), "{error}");
        if matches!(name, "NLIB" | "NMOD" | "LREL" | "NVER") {
            let mut invalid: String = text.split_inclusive('\n').take(4).collect();
            let lrp = text.split_inclusive('\n').next().unwrap().len() + 22;
            invalid.replace_range(lrp..lrp + 11, "          0");
            invalid.replace_range(start..start + width, "unreadable ");
            let mut messages = Vec::new();
            let parsed =
                nereids_endf::parser::parse_endf_with_warnings(&invalid, |w| messages.push(w))
                    .unwrap();
            assert!(messages.iter().any(|s| s.contains(name)));
            let entry = parsed.evaluation;
            match name {
                "NLIB" => assert_eq!((entry.nlib, entry.nmod), (None, Some(0))),
                "NMOD" => assert_eq!((entry.nlib, entry.nmod), (Some(0), None)),
                _ => assert_eq!((entry.lrel, entry.nver), (None, None)),
            }
        }
    }
    let mut legacy = text.to_owned();
    let start = text
        .split_inclusive('\n')
        .take(3)
        .map(str::len)
        .sum::<usize>();
    legacy.replace_range(start..start + 66, &format!("{:<66}", "OLD FORMAT"));
    let mut warnings = Vec::new();
    let old =
        nereids_endf::parser::parse_endf_with_warnings(&legacy, |w| warnings.push(w)).unwrap();
    assert_eq!((old.evaluation.lrel, old.evaluation.nver), (None, None));
    for name in ["NVER", "LREL"] {
        assert!(warnings.iter().any(|w| w.contains(name)));
    }
    let hf = parse_endf(text).unwrap();
    let isotopes = Isotopes::from([((72, 177), Arc::new(hf))]);
    let mut dataset = transmission();
    dataset.geometry = Geometry {
        time_zero_us: Some(0.),
        flight_path_m: Some(10.),
    };
    dataset.axis = Axis {
        values: (0..=32).map(|i| 650. + 5. * i as f64).collect(),
        unit: TofMicroseconds,
        kind: BinEdges,
    };
    let cube = |v| Arc::new(Array3::from_elem((32, 1, 1), v));
    dataset.measurement = Measurement::Transmission {
        values: cube(1.),
        uncertainty: Uncertainty::Supplied(cube(0.01)),
    };
    let group = FitGroup {
        name: "Hf-177".into(),
        members: vec![(72, 177, 1.)],
        density: Param::Fixed(0.001),
        subset: None,
    };
    let mut settings = defaults::fit(vec![group], FitPath::Transmission);
    settings.spectrum.temperature = Some(Param::Fixed(0.));
    settings.spectrum.groups[0].density = defaults::density(0.001);
    settings.spectrum.normalization = defaults::normalization(false, false);
    settings.spectrum.calibrate_flight_path = false;
    settings.instrument = Some(TransmissionInstrument::NoBroadening);
    let pixel = Selection::Pixel(0, 0);
    let predicted = predict_bins(&dataset, &pixel, &isotopes, &settings, None, &[], 0)
        .unwrap()
        .predicted;
    if let Measurement::Transmission { values, .. } = &mut dataset.measurement {
        *values = Arc::new(Array3::from_shape_vec((32, 1, 1), predicted).unwrap());
    }
    let progress = |_: usize, _: usize, _: Option<f64>| false;
    let mut project = ProjectSnapshot::default();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("parsed.h5");
    settings.reference = Some(ReferenceValues {
        temperature_k: Some(0.),
        densities: vec![Some(0.001)],
        density_uncertainties: vec![Some(0.00001)],
        temperature_uncertainty_k: None,
        sensitivities: true,
    });
    {
        let mut counted = dataset.clone();
        if let Measurement::Transmission {
            values,
            uncertainty,
        } = &mut counted.measurement
        {
            *uncertainty =
                Uncertainty::Supplied(Arc::new(values.mapv(|t| (t * (1. + t) / 10.).sqrt())));
        }
        let mut cfg = settings.clone();
        cfg.reference = None;
        let single = fit(&counted, &pixel, &isotopes, &cfg, None, &progress).unwrap();
        let plane = map(
            &counted,
            &Array2::from_elem((1, 1), true),
            &isotopes,
            &cfg,
            None,
            &progress,
        )
        .unwrap();
        let mut snapshot = ProjectSnapshot::default();
        snapshot.reports.fit = Some(Arc::new(single));
        snapshot.reports.map = Some(Arc::new(plane));
        let stored = dir.path().join("counting-errors.h5");
        save_project(&stored, &snapshot).unwrap();
        let saved = load_project(&stored).unwrap().reports;
        let fit = saved.fit.unwrap();
        let map = saved.map.unwrap();
        let count = map.checks(0, 0).unwrap().weight_counts.unwrap();
        assert!((count - 10.).abs() < 1e-10);
        assert_eq!(fit.low_count_warning, Some(weights::warning(count)));
        assert!(
            fit.weight_warning
                .as_deref()
                .unwrap()
                .contains("cannot be checked")
        );
        assert_eq!(fit.weight_warning, map.weight_warning);
        assert_eq!(fit.low_count_warning, weights::replay(&map, (0, 0)));
        let selected = saved_pixel_notes(&map, (0, 0)).join(" ");
        assert_eq!(selected.matches("effective open").count(), 1);
        assert!(map_error_summary(&map).lines[0].contains("flagged"));
    }
    {
        let mut counts = dataset.clone();
        counts.measurement = Measurement::Counts {
            sample: Arc::new(Array3::from_shape_fn((32, 1, 1), |(i, _, _)| {
                if i < 16 { 10. } else { 90. }
            })),
            open_beam: Arc::new(Array3::from_elem((32, 1, 1), 100.)),
            exposure: Exposure::Override(1.),
        };
        let mut cfg = defaults::fit(settings.spectrum.groups.clone(), FitPath::Counts);
        cfg.spectrum.temperature = Some(Param::Fixed(0.));
        cfg.spectrum.normalization = defaults::normalization(false, false);
        cfg.instrument = Some(TransmissionInstrument::NoBroadening);
        let plane = map(
            &counts,
            &Array2::from_elem((1, 1), true),
            &isotopes,
            &cfg,
            None,
            &progress,
        )
        .unwrap();
        assert_eq!(plane.checks(0, 0).unwrap().high_deviance, Some(true));
        let mut snapshot = ProjectSnapshot::default();
        snapshot.reports.map = Some(Arc::new(plane));
        let stored = dir.path().join("deviance.h5");
        save_project(&stored, &snapshot).unwrap();
        let map = load_project(&stored).unwrap().reports.map.unwrap();
        assert!(presentation::map(&map).cautions[0].starts_with("High deviance in 1 pixel."));
    }
    let cal = calibrate(&dataset, &pixel, &isotopes, &settings, None, &progress).unwrap();
    let response = calibration::load(cal.calibration.clone()).unwrap();
    project.calibration = Some(cal.calibration.clone());
    settings.reference = None;
    settings.instrument = None;
    let fit = fit(
        &dataset,
        &pixel,
        &isotopes,
        &settings,
        Some(&response),
        &progress,
    )
    .unwrap();
    let map = map(
        &dataset,
        &Array2::from_elem((1, 1), true),
        &isotopes,
        &settings,
        Some(&response),
        &progress,
    )
    .unwrap();
    assert_eq!(map.status_counts["fitted"], 1);
    project.reports.fit = Some(Arc::new(fit));
    project.reports.map = Some(Arc::new(map));
    project.reports.calibration = Some(cal);
    save_project(&path, &project).unwrap();
    let mut saved = load_project(&path).unwrap();
    assert_eq!(saved.load_notice, None);
    let reports = &saved.reports;
    let inventory = reports
        .fit
        .as_ref()
        .unwrap()
        .provenance
        .first_collision
        .as_ref()
        .unwrap();
    assert_eq!(inventory.bins.len(), 32, "{}", inventory.scope);
    assert_eq!(inventory.energy_ev.len(), 32);
    assert!(inventory.max_incident_fraction.as_ref().unwrap().value > 0.);
    let spread = &reports.map.as_ref().unwrap().provenance.thickness;
    assert_eq!(spread.pixels, 1);
    assert_eq!(spread.density_sd.len(), 1);
    assert_eq!(spread.density_sd[0].sd, 0.);
    assert!(!spread.density_sd[0].significant);
    crate::spread::check_uniformity();
    let screen = &reports.fit.as_ref().unwrap().provenance.residual_screen;
    assert_eq!(screen.trials, 29 + 25 + 17 + 1);
    assert_eq!(screen.units, "reported standard deviations");
    let transfer = &reports
        .fit
        .as_ref()
        .unwrap()
        .provenance
        .calibration_transfer;
    assert_eq!(transfer.errors.len(), 1, "{}", transfer.status);
    let error = &transfer.errors[0];
    assert_eq!(error.sensitivity.len(), 1);
    let mut sample = reports.fit.as_deref().unwrap().clone();
    {
        let mut p = sample.provenance.as_ref().clone();
        p.axis = Axis {
            unit: TofMicroseconds,
            kind: BinEdges,
            values: vec![1., 2., 3.],
        };
        p.geometry = Geometry {
            time_zero_us: Some(0.),
            flight_path_m: Some(10.),
        };
        let cal = p.calibration.as_mut().unwrap();
        cal.time_zero_us = 1.;
        cal.flight_path_m = 12.;
        let out = result_energies(&p).unwrap();
        assert!(out[0].is_nan());
        let expected = energy_scale(
            Geometry {
                time_zero_us: Some(1.),
                flight_path_m: Some(12.),
            },
            true,
        )
        .unwrap();
        assert_eq!(out[1], expected.energy_ev(2.5));
    }
    sample
        .estimates
        .iter_mut()
        .find(|e| e.name == error.name)
        .unwrap()
        .standard_error = Some(1.);
    for (fraction, text) in [
        (0.009, "below 1 %"),
        (0.01, "about 1 %"),
        (0.022, "about 2 %"),
        (0.1, "atoms/barn"),
    ] {
        Arc::make_mut(&mut sample.provenance)
            .calibration_transfer
            .errors[0]
            .standard_error = fraction;
        let shown = presentation::fit(&sample);
        let (summary, details) = shown.details.split_at(shown.visible);
        assert!(
            summary
                .iter()
                .any(|line| line.contains("Calibration error for") && line.contains(text)),
            "{summary:?}"
        );
        assert!(
            details
                .iter()
                .any(|line| line.contains("assume independent reference counts"))
        );
    }

    assert!(error.standard_error.is_finite() && error.standard_error > 0.);
    let general = reports
        .calibration
        .as_ref()
        .unwrap()
        .weight_warning
        .as_deref()
        .unwrap();
    assert!(general.contains("Supplied transmission weights"));
    assert_eq!(
        Some(general),
        reports.map.as_ref().unwrap().weight_warning.as_deref()
    );
    assert_eq!(
        Some(general),
        reports.fit.as_ref().unwrap().weight_warning.as_deref()
    );
    let calibration = &reports.calibration.as_ref().unwrap().calibration;
    assert_eq!(saved.calibration.as_ref(), Some(calibration));
    let support = calibration.reference_support.as_ref().unwrap();
    let notes = presentation::calibration(Some(support), &calibration.roles);
    let mut pair = calibration.clone();
    pair.roles = vec!["TimeZero".into(), "TimingWidth".into()];
    pair.values = vec![0., 0.25];
    pair.bounds = vec![None, None];
    let mut example = sample.clone();
    example.estimates.truncate(2);
    for e in &mut example.estimates {
        e.bound = Bound::Free;
    }
    for (rho, warn) in [
        (0.999986, false),
        (-0.999986, false),
        (1. - f64::EPSILON, true),
        (-1. + f64::EPSILON, true),
    ] {
        pair.covariance = vec![vec![Some(1.), Some(rho)], vec![Some(rho), Some(1.)]];
        example.covariance = pair.covariance.clone();
        let a = presentation::fit(&example).cautions.join(" ");
        let b = presentation::calibration_result(&pair).cautions.join(" ");
        assert_eq!(a.contains("separate errors"), warn);
        assert_eq!(b.contains("time origin and timing width"), warn);
        if warn {
            assert!(example.estimates.iter().all(|e| a.contains(&e.name)));
        }
    }
    pair.bounds[0] = Some("Lower".into());
    pair.values[1] = 1e-7;
    pair.covariance[1][1] = Some(581_f64.powi(2));
    let warning = presentation::calibration_result(&pair).cautions.join(" ");
    assert!(warning.contains("fixing it at zero") && !warning.contains("separate errors"));
    assert!(
        notes
            .details
            .iter()
            .any(|s| s.contains("1% of reference density of Hf-177"))
    );
    assert!(
        notes
            .details
            .iter()
            .any(|s| s.contains("1 K of reference temperature"))
    );
    let notes = presentation::map(reports.map.as_ref().unwrap());
    assert!(notes.details.iter().any(|s| s.contains("0 atoms/barn")));
    assert_eq!(support.terms.len(), 2);
    assert_eq!(support.terms[0].uncertainty, Some(0.00001));
    assert_eq!(transfer.reference_terms.len(), 2);
    assert_eq!(transfer.reference_terms[0].source, support.terms[0].source);
    assert_eq!(support.window.intervals_ev.len(), 1);
    assert!(
        support
            .lines
            .iter()
            .any(|line| line.z == 72 && line.a == 177 && line.bins > 0)
    );
    for p in [
        &reports.fit.as_ref().unwrap().provenance,
        &reports.map.as_ref().unwrap().provenance,
    ] {
        assert!(
            matches!(&p.calibration_coverage, CalibrationCoverage::Compared { sample, .. } if sample.intervals_ev == support.window.intervals_ev)
        );
        assert_eq!(p.calibration.as_ref(), Some(calibration));
    }
    for provenance in [
        &reports.fit.as_ref().unwrap().provenance,
        &reports.map.as_ref().unwrap().provenance,
        reports
            .calibration
            .as_ref()
            .unwrap()
            .provenance
            .as_ref()
            .unwrap(),
    ] {
        let [member] = provenance.evaluations.as_slice() else {
            panic!("expected Hf-177")
        };
        assert_eq!((member.isotope.z(), member.isotope.a()), (72, 177));
        let evaluation = &member.evaluation;
        assert_eq!(
            (evaluation.mat, evaluation.nlib, evaluation.nmod),
            (Some(7234), Some(0), Some(0))
        );
        assert_eq!(
            (evaluation.lis, evaluation.liso, evaluation.nfor),
            (Some(0), Some(0), Some(6))
        );
        assert_eq!((evaluation.nver, evaluation.lrel), (Some(8), Some(1)));
        assert_eq!(
            evaluation.sha256.as_deref(),
            Some("8674f752c4693d099f5b3898ca7fbc5d5323d929b7befaae553b1fa6bec420f0")
        );
        assert!(provenance.scattering_limit.as_ref().unwrap().minimum_ev < 1.);
        assert_eq!(
            provenance.temperature_model,
            "free-gas effective temperature"
        );
    }
    {
        let file = hdf5::File::open_rw(&path).unwrap();
        let info = file
            .group("results/fit_report/provenance/evaluations/0/evaluation")
            .unwrap();
        info.unlink("embedded").unwrap();
        let source = info.group("source").unwrap().attr("value").unwrap();
        source
            .write_scalar(
                &"Unrecognized"
                    .parse::<hdf5::types::VarLenUnicode>()
                    .unwrap(),
            )
            .unwrap();
    }
    let partial = load_project(&path).unwrap();
    let entry = &partial.reports.fit.as_ref().unwrap().provenance.evaluations[0].evaluation;
    assert_eq!(entry.source, EvaluationSource::Unknown);
    assert!(
        partial
            .load_notice
            .as_deref()
            .is_some_and(|s| s.contains(r#""Unrecognized""#) && s.contains("Unknown")),
        "{:?}",
        partial.load_notice
    );
    assert!(!entry.embedded);
    assert_eq!(
        entry.sha256,
        reports.fit.as_ref().unwrap().provenance.evaluations[0]
            .evaluation
            .sha256
    );
    let path = path.with_extension("copy.h5");
    saved.temperature_model = "project model".into();
    Arc::make_mut(&mut Arc::make_mut(saved.reports.fit.as_mut().unwrap()).provenance)
        .temperature_model = "fit model".into();
    for _ in 0..2 {
        save_project(&path, &saved).unwrap();
        saved = load_project(&path).unwrap();
        assert_eq!(saved.temperature_model, "project model");
        assert_eq!(
            saved
                .reports
                .fit
                .as_ref()
                .unwrap()
                .provenance
                .temperature_model,
            "fit model"
        );
        let warning = saved.load_notice.as_ref().unwrap();
        for model in ["project model", "fit model", TEMPERATURE_MODEL] {
            assert!(warning.contains(model), "{warning}");
        }
    }
}

pub(super) fn diagnostic_reports(path: &std::path::Path, saved: &ProjectSnapshot) {
    let fit = saved.reports.fit.as_ref().unwrap();
    let inventory = fit.provenance.first_collision.as_ref().unwrap();
    assert!(inventory.bins.is_empty());
    assert!(
        inventory
            .scope
            .contains("no confirmed elastic contribution")
    );
    assert!(!fit.provenance.residual_screen.status.is_empty());
    let transfer = &fit.provenance.calibration_transfer;
    assert!(transfer.status.contains("not included"));
    let mut sample = load_project(path).unwrap();
    let report = Arc::make_mut(sample.reports.fit.as_mut().unwrap());
    Arc::make_mut(&mut report.provenance).first_collision = Some(FirstCollision {
        bins: vec![0, 1],
        energy_ev: vec![25., 24.],
        direct: vec![1., 0.5],
        removed: vec![0., 0.5],
        elastic_share: vec![None, Some(0.25)],
        incident_fraction: vec![0., 0.125],
        relative_to_direct: vec![Some(0.), Some(0.25)],
        ..Default::default()
    });
    let map = Arc::make_mut(sample.reports.map.as_mut().unwrap());
    Arc::make_mut(&mut map.provenance).thickness.density_sd = vec![DensitySpread {
        name: "Fe-54/57".into(),
        sd: 0.02,
        ..Default::default()
    }];
    let alternate = path.with_file_name("nonuniform.h5");
    nereids_io::project::save_project(&alternate, &sample).unwrap();
    let reports = load_project(&alternate).unwrap().reports;
    let fit = reports.fit.unwrap();
    let stored = fit.provenance.first_collision.as_ref().unwrap();
    assert_eq!(stored.elastic_share, [None, Some(0.25)]);
    assert_eq!(stored.incident_fraction, [0., 0.125]);
    let restored = reports.map.unwrap();
    let spread = &restored.provenance.thickness.density_sd[0];
    assert_eq!((spread.name.as_str(), spread.sd), ("Fe-54/57", 0.02));
}

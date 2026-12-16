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
    }
    let mut legacy = text.to_owned();
    let start = text
        .split_inclusive('\n')
        .take(3)
        .map(str::len)
        .sum::<usize>();
    for offset in [22, 55] {
        legacy.replace_range(start + offset..start + offset + 11, "OLD FORMAT ");
    }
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
    assert!(error.standard_error.is_finite() && error.standard_error > 0.);
    let calibration = &reports.calibration.as_ref().unwrap().calibration;
    assert_eq!(saved.calibration.as_ref(), Some(calibration));
    let support = calibration.reference_support.as_ref().unwrap();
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
    assert!(!entry.embedded);
    assert_eq!(
        entry.sha256,
        reports.fit.as_ref().unwrap().provenance.evaluations[0]
            .evaluation
            .sha256
    );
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

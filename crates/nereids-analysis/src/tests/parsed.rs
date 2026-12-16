use super::*;
use ndarray::Array3;
use nereids_endf::parser::parse_endf;
use nereids_io::project::{ProjectSnapshot, save_project};

pub(super) fn parsed_evaluation_reports_round_trip() {
    let hf = parse_endf(include_str!("../../../../tests/data/endf/Hf-177.endf")).unwrap();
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
    let fit = fit(&dataset, &pixel, &isotopes, &settings, None, &progress).unwrap();
    let map = map(
        &dataset,
        &Array2::from_elem((1, 1), true),
        &isotopes,
        &settings,
        None,
        &progress,
    )
    .unwrap();
    assert_eq!(map.status_counts["fitted"], 1);
    settings.reference = Some(ReferenceValues {
        temperature_k: Some(0.),
        densities: vec![Some(0.001)],
        ..Default::default()
    });
    let cal = calibrate(&dataset, &pixel, &isotopes, &settings, None, &progress).unwrap();
    project.reports.fit = Some(Arc::new(fit));
    project.reports.map = Some(Arc::new(map));
    project.reports.calibration = Some(cal);
    save_project(&path, &project).unwrap();
    let mut saved = load_project(&path).unwrap();
    assert_eq!(saved.load_notice, None);
    let reports = &saved.reports;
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
        assert!(provenance.scattering_limit.as_ref().unwrap().minimum_ev < 1.);
        assert_eq!(
            provenance.temperature_model,
            "free-gas effective temperature"
        );
    }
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

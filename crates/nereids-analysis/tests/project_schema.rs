#![cfg(feature = "hdf5")]
use nereids_analysis::{AnalysisError, load_project};
use nereids_io::error::IoError;
use nereids_io::project::{ProjectSnapshot, save_project, settings::*};

#[test]
fn settings_calibration_and_edges() {
    let mut source = ProjectSnapshot::default();
    let density = FitParameter::Free {
        bound_source: nereids_analysis::BoundSource::User,
        start: 0.2,
        lower: Some(0.),
        upper: Some(1.),
    };
    source.transmission.spectrum.groups.push(FitGroup {
        subset: None,
        name: "Fe".into(),
        members: vec![(26, 54, 0.25), (26, 56, 0.75)],
        density,
    });
    source.transmission.spectrum.reference_ev = Some(4.);
    source.transmission.instrument = Some(TransmissionInstrument::Gaussian([
        FitParameter::Fixed(1.5),
        FitParameter::Fixed(0.03),
        FitParameter::Fixed(0.),
    ]));
    source.counts.spectrum.temperature = Some(FitParameter::Fixed(315.));
    source.counts.spectrum.excluded = vec![false, true];
    source.counts.uniform_flux = true;
    source.measured_edges_us = Some(vec![1., 3., 7.]);
    source.calibration = Some(SavedCalibration {
        reference_support: Some(nereids_analysis::ReferenceSupport {
            terms: vec![nereids_analysis::ReferenceSensitivity {
                source: "temperature".into(),
                step: 1.,
                uncertainty: None,
                minus: vec![-1.],
                plus: vec![1.],
                status: String::new(),
            }],
            window: nereids_analysis::EnergySupport {
                intervals_ev: vec![[1., 2.], [4., 5.]],
                gaps_ev: vec![[2., 4.]],
                minimum_response_share: None,
                response_ev: vec![[0.8, 2.2], [3.8, 5.2]],
            },
            lines: vec![],
            weighting: "transmission / sigma".into(),
            width_reference_ev: None,
        }),
        time_zero_us: 2.,
        flight_path_m: 25.,
        resolution_path_m: 25.,
        resolution: SavedResolution::Gaussian {
            widths: [1., 0., 0.],
        },
        roles: vec!["TimeZero".into()],
        values: vec![2.],
        bounds: vec![None],
        covariance: vec![vec![Some(0.125)]],
    });
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("project.h5");
    save_project(&path, &source).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let control = dir.path().join("control");
        std::fs::File::create(&control).unwrap();
        let mode = |p: &std::path::Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode(&path), mode(&control));
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o640)).unwrap();
        save_project(&path, &source).unwrap();
        assert_eq!(mode(&path), 0o640);
    }
    let saved = load_project(&path).unwrap();
    assert_eq!(saved.transmission, source.transmission);
    assert_eq!(saved.counts, source.counts);
    assert_eq!(saved.calibration, source.calibration);
    assert_eq!(saved.measured_edges_us, source.measured_edges_us);
    assert_eq!(saved.schema_version, "2.2");
    for version in ["v1", "v2", "v2-beam", "v21"] {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join(format!("../nereids-io/tests/data/project-{version}.h5"));
        let old = load_project(&path).unwrap();
        if version == "v2" {
            assert_eq!(old.saved_metric, SavedMetric::Unknown);
            assert_eq!(old.saved_map_metric, SavedMetric::Unknown);
            assert_eq!(old.transmission.spectrum.reference_ev, Some(4.));
            assert_eq!(
                old.calibration.as_ref().unwrap().covariance,
                vec![vec![Some(0.125)]]
            );
        }
        let migrated = dir.path().join(format!("{version}.h5"));
        save_project(&migrated, &old).unwrap();
        let reloaded = load_project(&migrated).unwrap();
        assert_eq!(reloaded.schema_version, "2.2");
        assert_eq!(reloaded.transmission, old.transmission);
        assert_eq!(reloaded.counts, old.counts);
        assert_eq!(reloaded.calibration, old.calibration);
        let file = hdf5::File::open(&migrated).unwrap();
        assert_eq!(
            file.attr("temperature_model")
                .unwrap()
                .read_scalar::<hdf5::types::VarLenUnicode>()
                .unwrap()
                .as_str(),
            "free-gas effective temperature"
        );
        assert!(!file.link_exists("config/transmission") && !file.link_exists("config/counts"));
        assert!(
            !file
                .group("config/analysis")
                .unwrap()
                .attr_names()
                .unwrap()
                .iter()
                .any(|a| a == "temperature_k" || a == "max_iter")
        );
    }
    assert_eq!(saved.load_notice, None);
    source.fit_input = "normalized_transmission".into();
    for t in [293.6, 296., 315.] {
        source.transmission.spectrum.temperature = Some(FitParameter::Free {
            bound_source: nereids_analysis::BoundSource::User,
            start: t,
            lower: Some(1.),
            upper: None,
        });
        source.counts.spectrum.temperature = Some(FitParameter::Fixed(t));
        save_project(&path, &source).unwrap();
        let new = load_project(&path).unwrap();
        assert_eq!(new.transmission, source.transmission);
        assert_eq!(new.counts, source.counts);
        assert_eq!(new.temperature_k, Some(t));
        assert_eq!(new.load_notice, None);
        hdf5::File::open_rw(&path)
            .unwrap()
            .unlink("config/temperature_entered")
            .unwrap();
        let old = load_project(&path).unwrap();
        let expected = (t == 315.).then_some(t);
        assert!(old.fit_temperature);
        assert_eq!(old.temperature_k, expected);
        assert_eq!(
            old.counts.spectrum.temperature,
            expected.map(FitParameter::Fixed)
        );
        assert_eq!(
            old.transmission.spectrum.temperature,
            source
                .transmission
                .spectrum
                .temperature
                .filter(|_| t == 315.)
        );
        assert_eq!(
            old.load_notice
                .unwrap_or_default()
                .contains(&format!("{t} K")),
            t != 315.
        );
    }
}

#[test]
fn legacy_project_and_truncation() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../nereids-io/tests/data/project-v1.h5");
    let snap = load_project(&path).unwrap();
    assert_eq!(snap.saved_metric, SavedMetric::ChiSquare);
    assert_eq!(
        SavedMetric::from_solver("raw_counts", true),
        SavedMetric::Deviance
    );
    assert_eq!(SavedMetric::from_solver("", false), SavedMetric::Unknown);
    assert_eq!(snap.temperature_k, Some(321.));
    assert_eq!(
        snap.counts.spectrum.temperature,
        Some(FitParameter::Fixed(321.))
    );
    assert_eq!(snap.counts.max_iterations, 125);
    assert_eq!(
        snap.load_notice.as_deref(),
        Some(
            "Ignored retired settings: solver_method, lm_background_enabled, kl_background_enabled, kl_c_ratio, kl_enable_polish_override"
        )
    );
    assert_eq!(snap.counts_charge_ratio_override, None);
    let dir = tempfile::tempdir().unwrap();
    use hdf5::types::VarLenUnicode;
    for (beam, estimated, expected) in [
        (false, true, SavedMetric::Unscaled),
        (true, true, SavedMetric::Unscaled),
        (false, false, SavedMetric::ChiSquare),
        (true, false, SavedMetric::Deviance),
    ] {
        let copy = dir.path().join("poisson.h5");
        std::fs::copy(&path, &copy).unwrap();
        {
            let file = hdf5::File::open_rw(&copy).unwrap();
            let solver = file.group("config/solver").unwrap();
            solver
                .attr("method")
                .unwrap()
                .write_scalar(&"poisson_kl".parse::<VarLenUnicode>().unwrap())
                .unwrap();
            solver
                .new_attr::<u8>()
                .create("uncertainty_is_estimated")
                .unwrap()
                .write_scalar(&u8::from(estimated))
                .unwrap();
            if beam {
                file.group("data/links")
                    .unwrap()
                    .new_attr::<VarLenUnicode>()
                    .create("open_beam_path")
                    .unwrap()
                    .write_scalar(&"beam.tif".parse::<VarLenUnicode>().unwrap())
                    .unwrap();
            }
        }
        let old = load_project(&copy).unwrap();
        assert_eq!(old.saved_metric, expected);
        assert_eq!(old.saved_metric, old.saved_map_metric);
    }
    let preset = dir.path().join("preset.h5");
    std::fs::copy(&path, &preset).unwrap();
    hdf5::File::open_rw(&preset)
        .unwrap()
        .group("config/solver")
        .unwrap()
        .attr("temperature_k")
        .unwrap()
        .write_scalar(&296.0_f64)
        .unwrap();
    let migrated = load_project(&preset).unwrap();
    assert_eq!(migrated.temperature_k, None);
    assert!(
        migrated.counts.spectrum.temperature.is_none()
            && migrated.transmission.spectrum.temperature.is_none()
    );
    assert!(migrated.load_notice.unwrap().contains("296 K"));
    let truncated = dir.path().join("truncated.h5");
    std::fs::write(&truncated, &std::fs::read(&path).unwrap()[..64]).unwrap();
    assert!(matches!(
        load_project(&truncated),
        Err(AnalysisError::Io(_))
    ));
    let legacy = dir.path().join("legacy.h5");
    std::fs::copy(&path, &legacy).unwrap();
    let path = legacy;
    {
        let file = hdf5::File::open_rw(&path).unwrap();
        let group = file.create_group("config/isotope_groups").unwrap();
        group
            .new_dataset_builder()
            .with_data(&[26u32])
            .create("z")
            .unwrap();
        group
            .new_dataset_builder()
            .with_data(&[1u8])
            .create("enabled")
            .unwrap();
        group
            .new_dataset_builder()
            .with_data(&[0.01f64])
            .create("density")
            .unwrap();
        for (name, text) in [
            ("names", "Fe"),
            (
                "members_json",
                r#"[{"a":54,"symbol":"Fe","ratio":0.2499999},{"a":56,"symbol":"Fe","ratio":0.75}]"#,
            ),
        ] {
            group
                .new_dataset_builder()
                .with_data(&[text.parse::<hdf5::types::VarLenUnicode>().unwrap()])
                .create(name)
                .unwrap();
        }
    }
    let loaded = load_project(&path).unwrap();
    let sum: f64 = loaded.transmission.spectrum.groups[0]
        .members
        .iter()
        .map(|m| m.2)
        .sum();
    assert!((sum - 1.).abs() < 1e-14);
    {
        let file = hdf5::File::open_rw(&path).unwrap();
        file.group("config/solver")
            .unwrap()
            .attr("temperature_k")
            .unwrap()
            .write_scalar(&f64::NAN)
            .unwrap();
    }
    assert!(load_project(&path).is_err());
}

#[test]
fn invalid_archive_retains_saved_project() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("project.h5");
    let mut snap = ProjectSnapshot {
        measured_edges_us: Some(vec![10., 20.]),
        ..Default::default()
    };
    save_project(&path, &snap).unwrap();
    snap.transmission.spectrum.excluded = vec![true, false];
    assert!(save_project(&path, &snap).is_err());
    snap.transmission.spectrum.excluded.clear();
    snap.measured_edges_us = Some(vec![10., 10.]);
    assert!(matches!(
        save_project(&path, &snap),
        Err(IoError::Hdf5Error(_))
    ));
    assert_eq!(
        load_project(&path).unwrap().measured_edges_us,
        Some(vec![10., 20.])
    );
    {
        let file = hdf5::File::open_rw(&path).unwrap();
        let config = file.group("config").unwrap();
        config.unlink("fit").unwrap();
        config.new_dataset::<u32>().create("fit").unwrap();
    }
    assert!(matches!(load_project(&path), Err(AnalysisError::Io(_))));
}

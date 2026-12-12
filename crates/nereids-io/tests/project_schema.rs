#![cfg(feature = "hdf5")]
use nereids_io::error::IoError;
use nereids_io::project::{ProjectSnapshot, load_project, save_project, settings::*};

#[test]
fn settings_calibration_and_edges() {
    let mut source = ProjectSnapshot::default();
    let density = FitParameter::Free {
        start: 0.2,
        lower: Some(0.),
        upper: Some(1.),
    };
    source.transmission.spectrum.groups.push(FitGroup {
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
    source.counts.spectrum.temperature = FitParameter::Fixed(315.);
    source.counts.spectrum.excluded = vec![false, true];
    source.counts.beam_shape = Some(nereids_core::types::BeamShape {
        knots_us: vec![1., 7.],
        coefficients: vec![1., 2., 2., 1.],
    });
    source.measured_edges_us = Some(vec![1., 3., 7.]);
    source.calibration = Some(SavedCalibration {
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
    let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data");
    for (file, legacy) in [("project-v2-beam.h5", false), ("project-v2.h5", true)] {
        let actual = load_project(&fixtures.join(file)).unwrap();
        let mut expected = source.counts.clone();
        if legacy {
            expected.beam_shape = None;
            assert!(
                actual
                    .load_notice
                    .as_deref()
                    .unwrap()
                    .contains("no flight-time knots")
            );
        } else {
            assert_eq!(actual.load_notice, None);
        }
        assert_eq!(actual.counts, expected);
        assert_eq!(actual.transmission, source.transmission);
        assert_eq!(actual.calibration, source.calibration);
        assert_eq!(actual.measured_edges_us, source.measured_edges_us);
    }
    assert_eq!(saved.load_notice, None);
}

#[test]
fn legacy_project_and_truncation() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/project-v1.h5");
    let snap = load_project(&path).unwrap();
    assert_eq!(snap.temperature_k, 321.);
    assert_eq!(snap.counts.spectrum.temperature, FitParameter::Fixed(321.));
    assert_eq!(snap.counts.max_iterations, 125);
    assert_eq!(
        snap.load_notice.as_deref(),
        Some(
            "Ignored retired settings: solver_method, lm_background_enabled, kl_background_enabled, kl_c_ratio, kl_enable_polish_override"
        )
    );
    assert_eq!(snap.counts_charge_ratio_override, None);
    let dir = tempfile::tempdir().unwrap();
    let truncated = dir.path().join("truncated.h5");
    std::fs::write(&truncated, &std::fs::read(path).unwrap()[..64]).unwrap();
    assert!(matches!(
        load_project(&truncated),
        Err(IoError::Hdf5Error(_))
    ));
    let path = dir.path().join("legacy.h5");
    let mut snap = ProjectSnapshot::default();
    snap.isotope_group_z = vec![26];
    snap.isotope_group_names = vec!["Fe".into()];
    snap.isotope_group_density = vec![0.01];
    snap.isotope_group_enabled = vec![true];
    snap.isotope_group_members_json = vec![
        r#"[{"a":54,"symbol":"Fe","ratio":0.2499999},{"a":56,"symbol":"Fe","ratio":0.75}]"#.into(),
    ];
    save_project(&path, &snap).unwrap();
    {
        let file = hdf5::File::open_rw(&path).unwrap();
        file.group("config")
            .unwrap()
            .relink("analysis", "solver")
            .unwrap();
        file.group("meta")
            .unwrap()
            .attr("version")
            .unwrap()
            .write_scalar(&"1.0".parse::<hdf5::types::VarLenUnicode>().unwrap())
            .unwrap();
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
        config.unlink("counts").unwrap();
        config.new_dataset::<u32>().create("counts").unwrap();
    }
    assert!(matches!(load_project(&path), Err(IoError::Hdf5Error(_))));
}

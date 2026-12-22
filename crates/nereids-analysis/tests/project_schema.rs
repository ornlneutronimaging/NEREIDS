#![cfg(feature = "hdf5")]
use nereids_analysis::{AnalysisError, load_project};
use nereids_io::error::IoError;
use nereids_io::project::{ProjectSnapshot, save_project, settings::*};

#[test]
fn settings_calibration_and_edges() {
    let mut source = ProjectSnapshot::default();
    let density = FitParameter::Free {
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
    assert_eq!(saved.schema_version, "2.1");
    let truncated = dir.path().join("truncated.h5");
    std::fs::write(&truncated, &std::fs::read(&path).unwrap()[..64]).unwrap();
    assert!(matches!(
        load_project(&truncated),
        Err(AnalysisError::Io(_))
    ));
    {
        let file = hdf5::File::open(&path).unwrap();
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

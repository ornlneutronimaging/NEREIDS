use super::*;
#[test]
fn test_roundtrip_embedded_sample_only() {
    let snap = minimal_snapshot();
    let sample = Array3::from_shape_fn((5, 3, 4), |(t, y, x)| (t * 12 + y * 4 + x) as f64);
    let spectrum = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let emb = EmbeddedData {
        sample: Some(&sample),
        open_beam: None,
        spectrum: Some(&spectrum),
    };
    let loaded = roundtrip(&snap, Some(&emb));

    assert_eq!(loaded.data_mode, "embedded");
    let loaded_sample = loaded.sample_data.unwrap();
    assert_eq!(loaded_sample.shape(), [5, 3, 4]);
    assert_eq!(*loaded_sample, sample);
    assert!(loaded.open_beam_data.is_none());
    assert_eq!(loaded.spectrum_values.unwrap(), spectrum);
}

#[test]
fn test_roundtrip_embedded_full() {
    resave_cubes();
    let mut snap = minimal_snapshot();
    let sample = Array3::from_shape_fn((4, 2, 3), |(t, y, x)| (t * 6 + y * 3 + x) as f64 + 0.5);
    let ob = Array3::from_shape_fn((4, 2, 3), |(t, y, x)| (t * 6 + y * 3 + x) as f64 * 2.0);
    let spectrum = vec![10.0, 20.0, 30.0, 40.0, 50.0];
    snap.measured_edges_us = Some(spectrum.clone());
    let emb = EmbeddedData {
        sample: Some(&sample),
        open_beam: Some(&ob),
        spectrum: Some(&spectrum),
    };
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("counts.h5");
    save_project(&path, &snap).unwrap();
    let original = std::fs::read(&path).unwrap();
    let short = Array3::zeros((3, 2, 3));
    for (sample, beam) in [(&short, &ob), (&sample, &short)] {
        let invalid = EmbeddedData {
            sample: Some(sample),
            open_beam: Some(beam),
            spectrum: Some(&spectrum),
        };
        let error = save_project_with_data(&path, &snap, Some(&invalid)).unwrap_err();
        assert!(error.to_string().contains("bin_edges_us"));
        assert_eq!(std::fs::read(&path).unwrap(), original);
    }
    save_project_with_data(&path, &snap, Some(&emb)).unwrap();
    let loaded = read_project(&path, |_| unreachable!()).unwrap();
    assert_eq!(loaded.data_mode, "embedded");
    assert_eq!(*loaded.sample_data.unwrap(), sample);
    assert_eq!(*loaded.open_beam_data.unwrap(), ob);
    assert_eq!(loaded.measured_edges_us.unwrap(), spectrum);
    assert_eq!(loaded.spectrum_values.unwrap(), spectrum);
}

#[test]
fn test_roundtrip_embedded_preserves_links() {
    let snap = minimal_snapshot();
    let sample = Array3::from_elem((2, 2, 2), 1.0);
    let emb = EmbeddedData {
        sample: Some(&sample),
        open_beam: None,
        spectrum: None,
    };
    let loaded = roundtrip(&snap, Some(&emb));

    assert_eq!(loaded.sample_path, Some("/data/sample".into()));
    assert_eq!(loaded.open_beam_path, Some("/data/ob".into()));
    assert_eq!(loaded.spectrum_path, Some("/data/spectrum.txt".into()));
}

#[test]
fn test_embedded_file_size() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("embed_size.nrd.h5");
    let snap = minimal_snapshot();

    let sample = Array3::from_elem((100, 10, 10), 42.0);
    let emb = EmbeddedData {
        sample: Some(&sample),
        open_beam: None,
        spectrum: None,
    };
    save_project_with_data(&path, &snap, Some(&emb)).unwrap();
    let file_size = std::fs::metadata(&path).unwrap().len();
    let raw_size = 100 * 10 * 10 * 8;

    assert!(
        file_size < raw_size,
        "File size {file_size} should be < raw {raw_size}"
    );
}

#[test]
fn test_estimate_embedded_size() {
    let sample = Array3::from_elem((10, 5, 4), 1.0);
    let ob = Array3::from_elem((10, 5, 4), 2.0);
    let spectrum = vec![1.0; 11];
    let (raw, compressed) = estimate_embedded_size(Some(&sample), Some(&ob), Some(&spectrum));

    assert_eq!(raw, 411 * 8);
    assert!(compressed < raw);
    assert!(compressed > 0);
}

#[test]
fn test_linked_mode_no_embedded_group() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("linked_no_embed.nrd.h5");
    let snap = minimal_snapshot();
    save_project(&path, &snap).unwrap();

    let file = hdf5::File::open(&path).unwrap();
    let data = file.group("data").unwrap();
    assert!(
        data.group("embedded").is_err(),
        "Linked-mode file should not have /data/embedded group"
    );
}

#[test]
fn test_embedded_missing_group_errors() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("missing_embedded.nrd.h5");
    let snap = minimal_snapshot();
    save_project(&path, &snap).unwrap();

    {
        let file = hdf5::File::open_rw(&path).unwrap();
        let data = file.group("data").unwrap();

        data.delete_attr("mode").unwrap();
        let val: hdf5::types::VarLenUnicode = "embedded".parse().unwrap();
        data.new_attr::<hdf5::types::VarLenUnicode>()
            .shape(())
            .create("mode")
            .and_then(|a| a.write_scalar(&val))
            .unwrap();
    }

    let err = read_project(&path, |_| unreachable!());
    assert!(err.is_err(), "Should error when embedded group is missing");
    let msg = format!("{}", err.unwrap_err());
    assert!(
        msg.contains("embedded"),
        "Error should mention 'embedded': {msg}"
    );
}

#[test]
fn test_embedded_wrong_dimensionality_errors() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wrong_dim.nrd.h5");
    let sample = Array3::from_elem((2, 3, 4), 1.0);
    let spectrum = vec![1.0, 2.0];
    let mut snap = minimal_snapshot();
    snap.data_mode = "embedded".into();
    let emb = EmbeddedData {
        sample: Some(&sample),
        open_beam: None,
        spectrum: Some(&spectrum),
    };
    save_project_with_data(&path, &snap, Some(&emb)).unwrap();

    {
        let file = hdf5::File::open_rw(&path).unwrap();
        let embedded = file.group("data/embedded").unwrap();
        let _ = embedded.unlink("sample");
        embedded
            .new_dataset::<f64>()
            .shape([24])
            .create("sample")
            .unwrap()
            .write_raw(&[0.0_f64; 24])
            .unwrap();
    }

    let err = read_project(&path, |_| unreachable!());
    assert!(err.is_err(), "Should error on non-3D sample dataset");
    let msg = format!("{}", err.unwrap_err());
    assert!(
        msg.contains("expected 3D"),
        "Error should mention dimensionality: {msg}"
    );
}

#[test]
fn test_roundtrip_single_fit() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("single_fit.nrd.h5");
    let mut snap = minimal_snapshot();
    snap.single_fit_densities = Some(vec![0.001, 0.002]);
    snap.single_fit_uncertainties = Some(vec![1e-5, 2e-5]);
    snap.single_fit_chi_squared = Some(1.23);
    snap.single_fit_temperature = Some(296.0);
    snap.single_fit_temperature_unc = Some(5.0);
    snap.single_fit_converged = Some(true);
    snap.single_fit_iterations = Some(42);
    snap.single_fit_pixel = Some((10, 20));
    snap.single_fit_labels = Some(vec!["U-238".into(), "Fe-56".into()]);
    save_project(&path, &snap).unwrap();

    let loaded = read_project(&path, |_| unreachable!()).unwrap();
    assert_eq!(
        loaded.single_fit_densities.as_deref(),
        Some([0.001, 0.002].as_slice())
    );
    assert_eq!(
        loaded.single_fit_uncertainties.as_deref(),
        Some([1e-5, 2e-5].as_slice())
    );
    assert!((loaded.single_fit_chi_squared.unwrap() - 1.23).abs() < 1e-10);
    assert!((loaded.single_fit_temperature.unwrap() - 296.0).abs() < 1e-10);
    assert!((loaded.single_fit_temperature_unc.unwrap() - 5.0).abs() < 1e-10);
    assert_eq!(loaded.single_fit_converged, Some(true));
    assert_eq!(loaded.single_fit_iterations, Some(42));
    assert_eq!(loaded.single_fit_pixel, Some((10, 20)));
    let expected_labels: Vec<String> = vec!["U-238".into(), "Fe-56".into()];
    assert_eq!(loaded.single_fit_labels, Some(expected_labels));
}

#[test]
fn test_roundtrip_baseline_fields() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("baseline.nrd.h5");
    let mut snap = minimal_snapshot();
    snap.baseline_global = Some([1.02, -0.03, 0.01]);
    snap.baseline_e_ref_ev = Some(3.3166247903554);
    snap.baseline_maps = Some([
        Array2::from_elem((2, 2), 1.02),
        Array2::from_elem((2, 2), -0.03),
        Array2::from_elem((2, 2), 0.01),
    ]);
    snap.single_fit_densities = Some(vec![0.002]);
    snap.single_fit_baseline = Some([1.019, -0.029, 0.011]);
    snap.single_fit_baseline_e_ref_ev = Some(3.3166247903554);

    snap.baseline_enabled = Some(true);
    snap.counts.spectrum.normalization[1] = settings::FitParameter::Free {
        start: 0.,
        lower: Some(-0.05),
        upper: Some(0.05),
    };
    save_project(&path, &snap).unwrap();

    let loaded = read_project(&path, |_| unreachable!()).unwrap();
    assert_eq!(loaded.baseline_enabled, Some(true));
    assert_eq!(loaded.baseline_global, Some([1.02, -0.03, 0.01]));
    assert!((loaded.baseline_e_ref_ev.unwrap() - 3.3166247903554).abs() < 1e-12);
    let maps = loaded.baseline_maps.as_ref().expect("baseline maps");
    assert_eq!(maps[0][[0, 0]], 1.02);
    assert_eq!(maps[1][[1, 1]], -0.03);
    assert_eq!(maps[2][[0, 1]], 0.01);
    assert_eq!(loaded.single_fit_baseline, Some([1.019, -0.029, 0.011]));
    assert!((loaded.single_fit_baseline_e_ref_ev.unwrap() - 3.3166247903554).abs() < 1e-12);

    let path2 = dir.path().join("no_baseline.nrd.h5");
    let snap2 = minimal_snapshot();
    save_project(&path2, &snap2).unwrap();
    let loaded2 = read_project(&path2, |_| unreachable!()).unwrap();
    assert!(loaded2.baseline_global.is_none());
    assert!(loaded2.baseline_e_ref_ev.is_none());
    assert!(loaded2.baseline_maps.is_none());
    assert!(loaded2.single_fit_baseline.is_none());
    assert!(loaded2.single_fit_baseline_e_ref_ev.is_none());
    assert_eq!(loaded2.baseline_enabled, Some(false));
}

#[test]
fn test_malformed_baseline_fails_closed() {
    let dir = tempfile::tempdir().unwrap();

    let path = dir.path().join("partial_maps.nrd.h5");
    save_project(&path, &minimal_snapshot()).unwrap();
    {
        let f = hdf5::File::open_rw(&path).unwrap();
        let results = f.group("results").unwrap();
        let bl = results.create_group("baseline").unwrap();
        bl.new_dataset::<f64>()
            .shape([2, 2])
            .create("b0")
            .and_then(|ds| ds.write_raw(&[1.0f64; 4]))
            .unwrap();
    }
    let err = read_project(&path, |_| unreachable!())
        .expect_err("partial baseline group must fail closed");
    assert!(
        err.to_string().contains("truncated or corrupted"),
        "got: {err}"
    );

    let path = dir.path().join("bad_len.nrd.h5");
    save_project(&path, &minimal_snapshot()).unwrap();
    {
        let f = hdf5::File::open_rw(&path).unwrap();
        let results = f.group("results").unwrap();
        results
            .new_dataset::<f64>()
            .shape([2])
            .create("baseline_global")
            .and_then(|ds| ds.write_raw(&[1.0f64, 0.0]))
            .unwrap();
    }
    let err = read_project(&path, |_| unreachable!())
        .expect_err("2-element baseline_global must fail closed");
    assert!(
        err.to_string().contains("expected 3 coefficients"),
        "got: {err}"
    );

    hdf5::File::open_rw(&path)
        .unwrap()
        .create_group("results/baseline")
        .unwrap();
    let err = read_project(&path, |_| unreachable!()).unwrap_err();
    assert!(
        err.to_string()
            .contains("/results/baseline_global: expected 3 coefficients")
    );

    let path = dir.path().join("no_eref.nrd.h5");
    save_project(&path, &minimal_snapshot()).unwrap();
    {
        let f = hdf5::File::open_rw(&path).unwrap();
        let results = f.group("results").unwrap();
        results
            .new_dataset::<f64>()
            .shape([3])
            .create("baseline_global")
            .and_then(|ds| ds.write_raw(&[1.02f64, -0.03, 0.01]))
            .unwrap();
    }
    let err = read_project(&path, |_| unreachable!())
        .expect_err("baseline without E_ref must fail closed");
    assert!(err.to_string().contains("baseline_e_ref_ev"), "got: {err}");

    let path = dir.path().join("partial_bg.nrd.h5");
    save_project(&path, &minimal_snapshot()).unwrap();
    {
        let f = hdf5::File::open_rw(&path).unwrap();
        let results = f.group("results").unwrap();
        let bg = results.create_group("background").unwrap();
        bg.new_dataset::<f64>()
            .shape([2, 2])
            .create("back_a")
            .and_then(|ds| ds.write_raw(&[0.0f64; 4]))
            .unwrap();
    }
    let err = read_project(&path, |_| unreachable!())
        .expect_err("partial background group must fail closed");
    assert!(
        err.to_string().contains("truncated or corrupted"),
        "got: {err}"
    );
}

#[test]
fn test_roundtrip_no_single_fit() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("no_single_fit.nrd.h5");
    let snap = minimal_snapshot();
    save_project(&path, &snap).unwrap();

    let loaded = read_project(&path, |_| unreachable!()).unwrap();
    assert!(loaded.single_fit_densities.is_none());
    assert!(loaded.single_fit_pixel.is_none());
    assert!(loaded.single_fit_labels.is_none());
}

#[test]
fn test_roundtrip_isotope_groups() {
    let mut snap = minimal_snapshot();

    snap.isotope_group_z = vec![72, 74];
    snap.isotope_group_names = vec!["Hf (nat)".into(), "W (nat)".into()];
    snap.isotope_group_density = vec![0.001, 0.0005];
    snap.isotope_group_enabled = vec![true, false];
    snap.isotope_group_members_json = vec![
        r#"[{"a":177,"symbol":"Hf-177","ratio":0.186},{"a":178,"symbol":"Hf-178","ratio":0.273}]"#
            .into(),
        r#"[{"a":182,"symbol":"W-182","ratio":0.265}]"#.into(),
    ];

    let loaded = roundtrip(&snap, None);

    assert_eq!(loaded.isotope_group_z, vec![72, 74]);
    assert_eq!(loaded.isotope_group_names, vec!["Hf (nat)", "W (nat)"]);
    assert!((loaded.isotope_group_density[0] - 0.001).abs() < 1e-10);
    assert!((loaded.isotope_group_density[1] - 0.0005).abs() < 1e-10);
    assert_eq!(loaded.isotope_group_enabled, vec![true, false]);
    assert_eq!(loaded.isotope_group_members_json.len(), 2);

    let members: Vec<serde_json::Value> =
        serde_json::from_str(&loaded.isotope_group_members_json[0]).unwrap();
    assert_eq!(members.len(), 2);
    assert_eq!(members[0]["a"].as_u64().unwrap(), 177);
    assert_eq!(members[0]["symbol"].as_str().unwrap(), "Hf-177");
    assert!((members[0]["ratio"].as_f64().unwrap() - 0.186).abs() < 1e-10);
    assert_eq!(members[1]["a"].as_u64().unwrap(), 178);
    assert_eq!(members[1]["symbol"].as_str().unwrap(), "Hf-178");
    assert!((members[1]["ratio"].as_f64().unwrap() - 0.273).abs() < 1e-10);
}

#[test]
fn test_roundtrip_workflow_mode_and_event_params() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rt_workflow.nrd.h5");
    let mut snap = minimal_snapshot();

    snap.input_mode = "hdf5_event".into();
    snap.event_n_bins = 500;
    snap.event_tof_min_us = 10.0;
    snap.event_tof_max_us = 30000.0;
    snap.event_height = 512;
    snap.event_width = 512;

    save_project(&path, &snap).unwrap();
    {
        let file = hdf5::File::open_rw(&path).unwrap();
        let config = file.group("config").unwrap();
        for name in ["analysis_mode", "spatial_binning_factor"] {
            assert!(!config.attr_names().unwrap().iter().any(|attr| attr == name));
            config
                .new_attr::<u32>()
                .create(name)
                .unwrap()
                .write_scalar(&999)
                .unwrap();
        }
    }
    let loaded = read_project(&path, |_| unreachable!()).unwrap();

    assert_eq!(loaded.input_mode, "hdf5_event");
    assert_eq!(loaded.event_n_bins, 500);
    assert!((loaded.event_tof_min_us - 10.0).abs() < 1e-10);
    assert!((loaded.event_tof_max_us - 30000.0).abs() < 1e-10);
    assert_eq!(loaded.event_height, 512);
    assert_eq!(loaded.event_width, 512);
}

fn literal_chunk(values: &[f64]) -> Vec<u8> {
    use std::io::Write;
    let mut stream = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::none());
    stream.write_all(bytemuck::cast_slice(values)).unwrap();
    stream.finish().unwrap()
}

fn replace_chunk(ds: &hdf5::Dataset, frame: u64, mask: u32, raw: &[u8]) {
    // SAFETY: rank-three test dataset, valid chunk offset and live byte buffer.
    hdf5::sync::sync(|| unsafe {
        hdf5::h5check(hdf5_metno_sys::h5d::H5Dwrite_chunk(
            ds.id(),
            0,
            mask,
            [frame, 0, 0].as_ptr(),
            raw.len(),
            raw.as_ptr().cast(),
        ))
    })
    .unwrap();
}

fn resave_cubes() {
    let dir = tempfile::tempdir().unwrap();
    let first = dir.path().join("first.h5");
    let second = dir.path().join("second.h5");
    let mut snap = minimal_snapshot();
    snap.data_mode = "embedded".into();
    let cube = |value| {
        Arc::new(Array3::from_shape_fn((7, 2, 3), |(t, y, x)| {
            value + (6 * t + 3 * y + x) as f64
        }))
    };
    snap.sample_data = Some(cube(1.));
    snap.open_beam_data = Some(cube(2.));
    snap.normalized = Some(cube(0.5));
    snap.normalized_uncertainty = Some(cube(0.1));
    save_project(&first, &snap).unwrap();
    let beam = "data/embedded/open_beam";
    let literal = literal_chunk(snap.open_beam_data.as_ref().unwrap().as_slice().unwrap());
    {
        let f = hdf5::File::open_rw(&first).unwrap();
        f.unlink(beam).unwrap();
        let ds = f
            .new_dataset::<f64>()
            .shape((7, 2, 3))
            .chunk((7, 2, 3))
            .deflate(4)
            .create(beam)
            .unwrap();
        replace_chunk(&ds, 0, 0, &literal);
    }
    let read = |path: &Path| read_project(path, |_| unreachable!()).unwrap();
    let mut s = read(&first);
    let original = std::fs::read(&first).unwrap();
    #[derive(Debug)]
    struct Cancel;
    impl SaveProgress for Cancel {
        fn update(&self, done: usize, total: usize) -> bool {
            assert_eq!(total, 4 * 42 * 8);
            assert!(done == 0 || done == 42 * 8);
            done > 0
        }
    }
    for project in [&mut s, &mut snap] {
        project.save_progress = Some(Arc::new(Cancel));
        assert!(matches!(
            save_project(&first, project),
            Err(IoError::WriteError(_))
        ));
        project.save_progress = None;
        assert_eq!(std::fs::read(&first).unwrap(), original);
        project.density_maps = Some(vec![Array2::zeros((2, 3))]);
        project.result_isotope_labels = Some(vec!["bad/label".into()]);
        assert!(matches!(
            save_project(&first, project),
            Err(IoError::MapLabel(_))
        ));
        project.density_maps = None;
        project.result_isotope_labels = None;
        assert_eq!(std::fs::read(&first).unwrap(), original);
    }
    let check = |path: &Path, expected: &ProjectSnapshot| {
        let loaded = read(path);
        assert_eq!(loaded.sample_data, expected.sample_data);
        let bits = |a: &Option<Arc<Array3<f64>>>| a.as_ref().map(|v| v.mapv(f64::to_bits));
        assert_eq!(bits(&loaded.open_beam_data), bits(&expected.open_beam_data));
        assert_eq!(loaded.normalized, expected.normalized);
        assert_eq!(
            loaded.normalized_uncertainty,
            expected.normalized_uncertainty
        );
    };
    let copied = || {
        hdf5::File::open(&second)
            .unwrap()
            .dataset(beam)
            .unwrap()
            .chunk_info(0)
            .unwrap()
            .size
            == literal.len() as u64
    };
    let other = dir.path().join("elsewhere");
    std::fs::create_dir(&other).unwrap();
    let remote = other.join("remote.h5");
    std::fs::write(&remote, &original).unwrap();
    save_project(&second, &read(&remote)).unwrap();
    assert!(!copied());
    #[cfg(unix)]
    {
        let link = dir.path().join("link.h5");
        std::os::unix::fs::symlink(&remote, &link).unwrap();
        save_project(&second, &read(&link)).unwrap();
        assert!(!copied());
    }
    snap.open_beam_data = Some(cube(18.));
    save_project(&second, &snap).unwrap();
    Arc::make_mut(s.sample_data.as_mut().unwrap())[[1, 0, 0]] = 4.;
    save_project(&second, &s).unwrap();
    check(&second, &s);
    assert_eq!(std::fs::read(&first).unwrap(), original);
    s.project_path = Some(second.clone());
    assert!(copied());
    s.normalized = Some(cube(0.75));
    s.normalized_uncertainty = Some(cube(0.2));
    save_project(&second, &s).unwrap();
    check(&second, &s);
    assert!(copied());
    save_project(&second, &snap).unwrap();
    save_project(&second, &s).unwrap();
    check(&second, &s);
    assert!(!copied());
    std::fs::remove_file(&second).unwrap();
    save_project(&second, &s).unwrap();
    check(&second, &s);
    let resave = |project: &ProjectSnapshot| {
        save_project(&second, project).unwrap();
        check(&second, project);
        save_project(&second, &read(&second)).unwrap();
        check(&second, project);
    };
    let source = read(&first);
    let meta = first.metadata().unwrap();
    hdf5::File::open_rw(&first)
        .unwrap()
        .dataset(beam)
        .unwrap()
        .write_raw(&[0.; 42])
        .unwrap();
    let file = std::fs::File::options().write(true).open(&first).unwrap();
    assert!(file.metadata().unwrap().len() <= meta.len());
    file.set_len(meta.len()).unwrap();
    file.set_modified(meta.modified().unwrap()).unwrap();
    drop(file);
    assert_eq!(first.metadata().unwrap().len(), meta.len());
    assert_eq!(
        first.metadata().unwrap().modified().unwrap(),
        meta.modified().unwrap()
    );
    assert_ne!(read(&first).open_beam_data, source.open_beam_data);
    resave(&source);

    let beam_values = Array3::from_shape_fn((257, 2, 3), |(t, y, x)| (6 * t + 3 * y + x) as f64);
    for unlimited in [true, false] {
        {
            let f = hdf5::File::open_rw(&first).unwrap();
            f.unlink(beam).unwrap();
            let builder = f.new_dataset::<f64>().chunk((256, 2, 3)).deflate(4);
            let ds = if unlimited {
                builder.shape((257.., 2, 3))
            } else {
                builder
                    .chunk_opts(hdf5::dataset::ChunkOpts::DONT_FILTER_PARTIAL_CHUNKS)
                    .shape(beam_values.dim())
            }
            .create(beam)
            .unwrap();
            ds.write(&beam_values).unwrap();
        }
        let project = read(&first);
        assert_eq!(project.open_beam_data.as_deref(), Some(&beam_values));
        resave(&project);
    }

    std::fs::write(&first, &original).unwrap();
    {
        let f = hdf5::File::open_rw(&first).unwrap();
        let ds = f.dataset(beam).unwrap();
        let values = cube(9.);
        let raw: &[u8] = bytemuck::cast_slice(values.as_slice().unwrap());
        replace_chunk(&ds, 0, 1, raw);
    }
    let masked = read(&first);
    assert_eq!(masked.open_beam_data, Some(cube(9.)));
    resave(&masked);

    let external = dir.path().join("linked.h5");
    save_project(&external, &snap).unwrap();
    {
        let f = hdf5::File::open_rw(&first).unwrap();
        f.unlink(beam).unwrap();
        f.link_external("linked.h5", "/data/embedded/open_beam", beam)
            .unwrap();
    }
    let linked = read(&first);
    assert_eq!(linked.open_beam_data, snap.open_beam_data);
    snap.open_beam_data = Some(cube(25.));
    save_project(&external, &snap).unwrap();
    assert_ne!(read(&first).open_beam_data, linked.open_beam_data);
    resave(&linked);

    let mut values = beam_values;
    values[[0, 0, 0]] = f64::from_bits(0x7ff8_0000_0000_0042);
    values[[256, 1, 2]] = -0.0;
    let prefix = literal_chunk(&values.as_slice().unwrap()[..256 * 6]);
    snap.open_beam_data = Some(Arc::new(values));
    save_project(&first, &snap).unwrap();
    {
        let ds = hdf5::File::open_rw(&first).unwrap().dataset(beam).unwrap();
        replace_chunk(&ds, 0, 0, &prefix);
    }
    let original_values = read(&first);
    let mut last = vec![0.; 256 * 6];
    last[..6]
        .copy_from_slice(&snap.open_beam_data.as_ref().unwrap().as_slice().unwrap()[256 * 6..]);
    last[5] = 0.;
    {
        let ds = hdf5::File::open_rw(&first).unwrap().dataset(beam).unwrap();
        replace_chunk(&ds, 256, 0, &literal_chunk(&last));
    }
    assert_eq!(
        read(&first).open_beam_data.unwrap()[[256, 1, 2]].to_bits(),
        0
    );
    resave(&original_values);
    let stored = || {
        hdf5::File::open(&second)
            .unwrap()
            .dataset(beam)
            .unwrap()
            .chunk_info(0)
            .unwrap()
            .size
    };
    assert_eq!(stored(), prefix.len() as u64);

    let intact = read(&first);
    let mut changed_nan =
        intact.open_beam_data.as_ref().unwrap().as_slice().unwrap()[..256 * 6].to_vec();
    changed_nan[0] = f64::from_bits(0x7ff8_0000_0000_0043);
    let different_bits = literal_chunk(&changed_nan);
    changed_nan[0] = f64::from_bits(0x7ff8_0000_0000_0042);
    changed_nan.push(0.);
    let oversized = literal_chunk(&changed_nan);
    let mut damaged = prefix;
    *damaged.last_mut().unwrap() ^= 1;
    for invalid in [different_bits, oversized, damaged] {
        {
            let ds = hdf5::File::open_rw(&first).unwrap().dataset(beam).unwrap();
            replace_chunk(&ds, 0, 0, &invalid);
        }
        resave(&intact);
        assert_ne!(stored(), invalid.len() as u64);
    }

    {
        let f = hdf5::File::open_rw(&first).unwrap();
        f.unlink(beam).unwrap();
        let ds = f
            .new_dataset::<f64>()
            .shape((257, 2, 3))
            .chunk((256, 2, 3))
            .deflate(3)
            .create(beam)
            .unwrap();
        replace_chunk(&ds, 256, 0, &literal_chunk(&last));
    }
    resave(&intact);
    let ds = hdf5::File::open(&second).unwrap().dataset(beam).unwrap();
    assert_eq!(
        ds.chunk_info(1).unwrap().size,
        literal_chunk(&last).len() as u64
    );
    drop(ds);

    let values = Array3::from_shape_fn((257, 33, 32), |(t, y, x)| (t + y + x) as f64);
    let prefix = literal_chunk(&values.as_slice().unwrap()[..256 * 33 * 32]);
    snap.open_beam_data = Some(Arc::new(values));
    save_project(&first, &snap).unwrap();
    let large = read(&first);
    {
        let f = hdf5::File::open_rw(&first).unwrap();
        f.unlink(beam).unwrap();
        let ds = f
            .new_dataset::<f64>()
            .shape((257, 33, 32))
            .chunk((256, 33, 32))
            .deflate(4)
            .create(beam)
            .unwrap();
        // The first chunk spans two decode blocks. The final chunk is missing.
        replace_chunk(&ds, 0, 0, &prefix);
    }
    resave(&large);
    assert_eq!(stored(), prefix.len() as u64);

    #[derive(Debug)]
    struct MoveSource(std::path::PathBuf);
    impl SaveProgress for MoveSource {
        fn update(&self, done: usize, total: usize) -> bool {
            assert!(done <= total);
            if (done > 0 || cfg!(windows)) && self.0.exists() {
                std::fs::rename(&self.0, self.0.with_extension("moved")).unwrap();
            }
            false
        }
    }
    std::fs::write(&first, &original).unwrap();
    let mut moved = read(&first);
    moved.sample_data = None;
    moved.save_progress = Some(Arc::new(MoveSource(first.clone())));
    resave(&moved);
    assert!(!first.exists());
    s = read(&second);
    s.save_progress = Some(Arc::new(MoveSource(second.clone())));
    let rebinned = Array3::from_shape_fn((257, 2, 3), |(t, y, x)| (t + 3 * y + x) as f64);
    s.sample_data = Some(Arc::new(rebinned.permuted_axes([0, 2, 1])));
    s.open_beam_data = None;
    s.normalized = None;
    s.normalized_uncertainty = None;
    s.rebin_applied = true;
    s.rebin_factor = 7;
    save_project(&first, &s).unwrap();
    s.project_path = Some(first.clone());
    check(&first, &s);
    assert!(!second.exists());
    save_project(&first, &s).unwrap();
    check(&first, &s);
}

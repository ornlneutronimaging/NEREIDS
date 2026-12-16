use super::*;
use hdf5::types::VarLenUnicode;
use ndarray::{Array2, Array3};

pub(super) fn load_project(path: &std::path::Path) -> Result<ProjectSnapshot, IoError> {
    read_project(path, FitSettings::empty)
}

fn minimal_snapshot() -> ProjectSnapshot {
    ProjectSnapshot {
        reports: Default::default(),
        unweighted: false,
        transmission: FitSettings::empty(FitPath::Transmission),
        counts: FitSettings {
            max_iterations: 20,
            spectrum: settings::SpectrumSettings {
                temperature: Some(settings::FitParameter::Fixed(300.)),
                ..Default::default()
            },
            ..FitSettings::empty(FitPath::Counts)
        },
        calibration: None,
        measured_edges_us: None,
        temperature_model: nereids_core::records::TEMPERATURE_MODEL.into(),
        load_notice: None,
        schema_version: PROJECT_SCHEMA_VERSION.to_string(),
        created_utc: "2026-03-07T12:00:00Z".into(),
        software_version: "0.1.0".into(),
        fitting_type: "spatial".into(),
        data_type: "transmission".into(),
        flight_path_m: 15.3,
        delay_us: 0.0,
        proton_charge_sample: 1.0,
        proton_charge_ob: 1.0,
        exposure_entered: None,
        isotope_z: vec![],
        isotope_a: vec![],
        isotope_symbol: vec![],
        isotope_density: vec![],
        isotope_enabled: vec![],
        isotope_group_z: vec![],
        isotope_group_names: vec![],
        isotope_group_members_json: vec![],
        isotope_group_density: vec![],
        isotope_group_enabled: vec![],
        input_mode: String::new(),
        offset_subtracted: None,
        supplied_units: Default::default(),
        event_window_entered: false,
        event_n_bins: 0,
        event_tof_min_us: 0.0,
        event_tof_max_us: 0.0,
        event_height: 0,
        event_width: 0,
        fit_input: "raw_counts".into(),
        max_iter: 20,
        temperature_k: Some(300.0),
        fit_temperature: false,
        temperature_bounds: [None; 2],
        unconfirmed: Default::default(),
        fit_energy_scale: None,
        fit_energy_range: None,
        resolution_enabled: false,
        resolution_kind: "gaussian".into(),
        delta_t_us: Some(1.5),
        delta_l_m: Some(0.003),
        tabulated_path: None,
        rois: vec![],
        endf_library: "ENDF/B-VIII.0".into(),
        data_mode: "linked".into(),
        sample_path: Some("/data/sample".into()),
        open_beam_path: Some("/data/ob".into()),
        spectrum_path: Some("/data/spectrum.txt".into()),
        hdf5_path: None,
        hdf5_ob_path: None,
        spectrum_unit: "tof_us".into(),
        spectrum_kind: "bin_edges".into(),
        rebin_factor: 1,
        rebin_applied: false,
        sample_data: None,
        open_beam_data: None,
        spectrum_values: None,
        normalized: None,
        normalized_uncertainty: None,
        energies: None,
        dead_pixels: None,
        detected_dead_pixels: None,
        density_maps: None,
        uncertainty_maps: None,
        chi_squared_map: None,
        converged_map: None,
        temperature_map: None,
        temperature_uncertainty_map: None,
        n_converged: None,
        n_total: None,
        n_failed: None,
        result_isotope_labels: None,
        anorm_map: None,
        background_maps: None,
        baseline_global: None,
        baseline_e_ref_ev: None,
        baseline_maps: None,
        single_fit_densities: None,
        single_fit_uncertainties: None,
        single_fit_chi_squared: None,
        single_fit_temperature: None,
        single_fit_temperature_unc: None,
        single_fit_converged: None,
        single_fit_iterations: None,
        single_fit_pixel: None,
        single_fit_labels: None,
        single_fit_anorm: None,
        single_fit_background: None,
        single_fit_baseline: None,
        single_fit_baseline_e_ref_ev: None,
        uncertainty_is_estimated: Some(false),

        baseline_enabled: None,
        counts_charge_ratio_override: None,
        endf_cache: vec![],
        endf_cache_notices: vec![],
        sources: Default::default(),
        provenance: vec![],
    }
}

#[test]
fn test_save_minimal() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("test.nrd.h5");
    let snap = minimal_snapshot();
    save_project(&path, &snap).unwrap();

    let file = hdf5::File::open(&path).unwrap();

    assert!(file.group("meta").is_ok());
    assert!(file.group("config").is_ok());
    assert!(file.group("data").is_ok());
    assert!(file.group("intermediate").is_ok());
    assert!(file.group("results").is_ok());
    assert!(file.group("endf_cache").is_ok());
    assert!(file.group("provenance").is_ok());

    let meta = file.group("meta").unwrap();
    let ver: VarLenUnicode = meta.attr("version").unwrap().read_scalar().unwrap();
    assert_eq!(ver.as_str(), PROJECT_SCHEMA_VERSION);
    let ft: VarLenUnicode = meta.attr("fitting_type").unwrap().read_scalar().unwrap();
    assert_eq!(ft.as_str(), "spatial");
}

#[test]
fn test_save_with_results() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("results.nrd.h5");
    let mut snap = minimal_snapshot();
    snap.density_maps = Some(vec![Array2::from_elem((3, 4), 0.001)]);
    snap.uncertainty_maps = Some(vec![Array2::from_elem((3, 4), 0.0001)]);
    snap.chi_squared_map = Some(Array2::from_elem((3, 4), 1.5));
    snap.converged_map = Some(Array2::from_elem((3, 4), true));
    snap.n_converged = Some(12);
    snap.n_total = Some(12);
    snap.n_failed = Some(0);
    snap.result_isotope_labels = Some(vec!["W-182".into()]);
    save_project(&path, &snap).unwrap();

    let file = hdf5::File::open(&path).unwrap();
    let results = file.group("results").unwrap();

    let density = results.group("density").unwrap();
    let ds = density.dataset("W-182").unwrap();
    assert_eq!(ds.shape(), vec![3, 4]);
    let data: Vec<f64> = ds.read_raw().unwrap();
    assert!((data[0] - 0.001).abs() < 1e-10);

    let conv_ds = results.dataset("converged").unwrap();
    let conv: Vec<u8> = conv_ds.read_raw().unwrap();
    assert_eq!(conv[0], 1);

    let nc: u64 = results.attr("n_converged").unwrap().read_scalar().unwrap();
    assert_eq!(nc, 12);
    let nf: u64 = results.attr("n_failed").unwrap().read_scalar().unwrap();
    assert_eq!(nf, 0);
}

#[test]
fn test_save_with_intermediate() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("inter.nrd.h5");
    let mut snap = minimal_snapshot();
    snap.normalized = Some(Array3::from_elem((10, 3, 4), 0.5));
    snap.energies = Some(vec![1.0, 2.0, 3.0, 4.0, 5.0]);
    save_project(&path, &snap).unwrap();

    let file = hdf5::File::open(&path).unwrap();
    let inter = file.group("intermediate").unwrap();
    let norm_ds = inter.dataset("normalized").unwrap();
    assert_eq!(norm_ds.shape(), vec![10, 3, 4]);

    let e_ds = inter.dataset("energies").unwrap();
    let e: Vec<f64> = e_ds.read_raw().unwrap();
    assert_eq!(e.len(), 5);
    assert!((e[2] - 3.0).abs() < 1e-10);
}

#[test]
fn test_save_endf_cache() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("endf.nrd.h5");
    let mut snap = minimal_snapshot();

    let rd = ResonanceData {
        evaluation: Default::default(),
        smooth: Default::default(),
        isotope: nereids_core::types::Isotope::new(74, 182).unwrap(),
        za: 74182,
        awr: 180.948,
        ranges: vec![],
    };
    snap.endf_cache = vec![("W-182".into(), rd)];
    save_project(&path, &snap).unwrap();

    let file = hdf5::File::open(&path).unwrap();
    let cache = file.group("endf_cache").unwrap();
    let w182 = cache.group("W-182").unwrap();
    let ds = w182.dataset("resonance_data").unwrap();
    let json: VarLenUnicode = ds.read_scalar().unwrap();

    let rd2: ResonanceData = serde_json::from_str(json.as_str()).unwrap();
    assert_eq!(rd2.za, 74182);
    assert!((rd2.awr - 180.948).abs() < 1e-6);
}

#[test]
fn test_save_provenance() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("prov.nrd.h5");
    let mut snap = minimal_snapshot();
    snap.provenance = vec![
        (
            "2026-03-07T12:00:00Z".into(),
            "DataLoaded".into(),
            "Loaded sample".into(),
        ),
        (
            "2026-03-07T12:01:00Z".into(),
            "AnalysisRun".into(),
            "Spatial map done".into(),
        ),
    ];
    save_project(&path, &snap).unwrap();

    let file = hdf5::File::open(&path).unwrap();
    let prov = file.group("provenance").unwrap();
    let ts: Vec<VarLenUnicode> = prov.dataset("timestamps").unwrap().read_raw().unwrap();
    assert_eq!(ts.len(), 2);
    assert_eq!(ts[0].as_str(), "2026-03-07T12:00:00Z");

    let kinds: Vec<VarLenUnicode> = prov.dataset("kinds").unwrap().read_raw().unwrap();
    assert_eq!(kinds[1].as_str(), "AnalysisRun");
}

#[test]
fn test_save_isotope_config() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("iso.nrd.h5");
    let mut snap = minimal_snapshot();
    snap.isotope_z = vec![74, 26];
    snap.isotope_a = vec![182, 56];
    snap.isotope_symbol = vec!["W-182".into(), "Fe-56".into()];
    snap.isotope_density = vec![0.001, 0.002];
    snap.isotope_enabled = vec![true, false];
    save_project(&path, &snap).unwrap();

    let file = hdf5::File::open(&path).unwrap();
    let iso = file.group("config/isotopes").unwrap();
    let z: Vec<u32> = iso.dataset("z").unwrap().read_raw().unwrap();
    assert_eq!(z, vec![74, 26]);
    let en: Vec<u8> = iso.dataset("enabled").unwrap().read_raw().unwrap();
    assert_eq!(en, vec![1, 0]);
}

#[test]
fn test_save_rois() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("roi.nrd.h5");
    let mut snap = minimal_snapshot();
    snap.rois = vec![[10, 20, 30, 40], [50, 60, 70, 80]];
    save_project(&path, &snap).unwrap();

    let file = hdf5::File::open(&path).unwrap();
    let config = file.group("config").unwrap();
    let ds = config.dataset("rois").unwrap();
    assert_eq!(ds.shape(), vec![2, 4]);
    let data: Vec<u64> = ds.read_raw().unwrap();
    assert_eq!(data, vec![10, 20, 30, 40, 50, 60, 70, 80]);
}

#[test]
fn test_save_temperature_map_present() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("temp.nrd.h5");
    let mut snap = minimal_snapshot();
    snap.temperature_map = Some(Array2::from_elem((3, 4), 295.0));
    snap.density_maps = Some(vec![Array2::from_elem((3, 4), 0.001)]);
    snap.converged_map = Some(Array2::from_elem((3, 4), true));
    snap.n_converged = Some(12);
    snap.n_total = Some(12);
    save_project(&path, &snap).unwrap();

    let file = hdf5::File::open(&path).unwrap();
    let results = file.group("results").unwrap();
    let t_ds = results.dataset("temperature").unwrap();
    assert_eq!(t_ds.shape(), vec![3, 4]);
    let data: Vec<f64> = t_ds.read_raw().unwrap();
    assert!((data[0] - 295.0).abs() < 1e-10);
}

#[test]
fn test_save_temperature_map_absent() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("no_temp.nrd.h5");
    let mut snap = minimal_snapshot();
    snap.density_maps = Some(vec![Array2::from_elem((3, 4), 0.001)]);
    snap.converged_map = Some(Array2::from_elem((3, 4), true));
    snap.n_converged = Some(12);
    snap.n_total = Some(12);
    save_project(&path, &snap).unwrap();

    let file = hdf5::File::open(&path).unwrap();
    let results = file.group("results").unwrap();
    assert!(results.dataset("temperature").is_err());
}

#[test]
fn test_roundtrip_temperature_uncertainty_map() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("t_unc.nrd.h5");
    let mut snap = minimal_snapshot();
    snap.temperature_map = Some(Array2::from_elem((3, 4), 300.0));
    snap.temperature_uncertainty_map = Some(Array2::from_elem((3, 4), 5.2));
    snap.density_maps = Some(vec![Array2::from_elem((3, 4), 0.001)]);
    snap.converged_map = Some(Array2::from_elem((3, 4), true));
    snap.n_converged = Some(12);
    snap.n_total = Some(12);
    save_project(&path, &snap).unwrap();

    let loaded = load_project(&path).unwrap();
    let tu = loaded
        .temperature_uncertainty_map
        .expect("temperature_uncertainty_map should survive round-trip");
    assert_eq!(tu.shape(), [3, 4]);
    assert!((tu[[0, 0]] - 5.2).abs() < 1e-10);
}

#[test]
fn test_load_old_project_without_temperature_uncertainty() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("old.nrd.h5");
    let mut snap = minimal_snapshot();
    snap.temperature_map = Some(Array2::from_elem((3, 4), 300.0));

    snap.density_maps = Some(vec![Array2::from_elem((3, 4), 0.001)]);
    snap.converged_map = Some(Array2::from_elem((3, 4), true));
    snap.n_converged = Some(12);
    snap.n_total = Some(12);
    save_project(&path, &snap).unwrap();

    let loaded = load_project(&path).unwrap();
    assert!(loaded.temperature_map.is_some());

    assert!(
        loaded.temperature_uncertainty_map.is_none(),
        "old project without temperature_uncertainty should load as None"
    );
}

#[test]
fn test_save_beamline_config() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bl.nrd.h5");
    let mut snap = minimal_snapshot();
    snap.flight_path_m = 15.3;
    snap.delay_us = 42.5;
    save_project(&path, &snap).unwrap();

    let file = hdf5::File::open(&path).unwrap();
    assert!(!file.link_exists("config/beamline"));
    let g = file.group("config/acquisition/geometry").unwrap();
    let value = |field| {
        g.group(field)
            .unwrap()
            .attr("value")
            .unwrap()
            .read_scalar::<f64>()
            .unwrap()
    };
    let fp = value("flight_path_m");
    let delay = value("time_zero_us");
    assert!((fp - 15.3).abs() < 1e-10);
    assert!((delay - 42.5).abs() < 1e-10);
}

#[test]
fn test_roundtrip_minimal() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rt.nrd.h5");
    let snap = minimal_snapshot();
    save_project(&path, &snap).unwrap();
    let loaded = load_project(&path).unwrap();

    assert_eq!(loaded.schema_version, snap.schema_version);
    assert_eq!(loaded.created_utc, snap.created_utc);
    assert_eq!(loaded.software_version, env!("CARGO_PKG_VERSION"));
    assert_eq!(loaded.fitting_type, snap.fitting_type);
    assert_eq!(loaded.data_type, snap.data_type);
    assert!((loaded.flight_path_m - snap.flight_path_m).abs() < 1e-10);
    assert!((loaded.delay_us - snap.delay_us).abs() < 1e-10);
    assert!((loaded.proton_charge_sample - snap.proton_charge_sample).abs() < 1e-10);
    assert!((loaded.proton_charge_ob - snap.proton_charge_ob).abs() < 1e-10);
    assert_eq!(loaded.max_iter, snap.max_iter);
    assert_eq!(loaded.temperature_k, snap.temperature_k);
    assert_eq!(loaded.fit_temperature, snap.fit_temperature);
    assert_eq!(loaded.resolution_enabled, snap.resolution_enabled);
    assert_eq!(loaded.resolution_kind, snap.resolution_kind);
    assert_eq!(loaded.endf_library, snap.endf_library);
    assert_eq!(loaded.data_mode, snap.data_mode);
    assert_eq!(loaded.sample_path, snap.sample_path);
    assert_eq!(loaded.open_beam_path, snap.open_beam_path);
    assert_eq!(loaded.spectrum_path, snap.spectrum_path);
    assert_eq!(loaded.hdf5_path, snap.hdf5_path);
    assert_eq!(loaded.spectrum_unit, snap.spectrum_unit);
    assert_eq!(loaded.spectrum_kind, snap.spectrum_kind);
    assert_eq!(loaded.rebin_factor, snap.rebin_factor);
    assert_eq!(loaded.rebin_applied, snap.rebin_applied);
}

#[test]
fn test_roundtrip_with_results() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rt_results.nrd.h5");
    let mut snap = minimal_snapshot();
    snap.density_maps = Some(vec![
        Array2::from_elem((3, 4), 0.001),
        Array2::from_elem((3, 4), 0.002),
    ]);
    snap.uncertainty_maps = Some(vec![
        Array2::from_elem((3, 4), 0.0001),
        Array2::from_elem((3, 4), 0.0002),
    ]);
    snap.chi_squared_map = Some(Array2::from_elem((3, 4), 1.5));
    snap.converged_map = Some(Array2::from_elem((3, 4), true));
    snap.temperature_map = Some(Array2::from_elem((3, 4), 295.0));
    snap.n_converged = Some(12);
    snap.n_total = Some(12);
    snap.n_failed = Some(1);
    snap.result_isotope_labels = Some(vec!["W-182".into(), "Fe-56".into()]);
    save_project(&path, &snap).unwrap();
    let loaded = load_project(&path).unwrap();

    let dm = loaded.density_maps.unwrap();
    assert_eq!(dm.len(), 2);
    assert!((dm[0][[0, 0]] - 0.001).abs() < 1e-10);
    assert!((dm[1][[0, 0]] - 0.002).abs() < 1e-10);

    let um = loaded.uncertainty_maps.unwrap();
    assert_eq!(um.len(), 2);

    let chi2 = loaded.chi_squared_map.unwrap();
    assert!((chi2[[0, 0]] - 1.5).abs() < 1e-10);

    let conv = loaded.converged_map.unwrap();
    assert!(conv[[0, 0]]);

    let temp = loaded.temperature_map.unwrap();
    assert!((temp[[0, 0]] - 295.0).abs() < 1e-10);

    assert_eq!(loaded.n_converged, Some(12));
    assert_eq!(loaded.n_total, Some(12));
    assert_eq!(loaded.n_failed, Some(1));
    assert_eq!(
        loaded.result_isotope_labels,
        Some(vec!["W-182".into(), "Fe-56".into()])
    );
}

#[test]
fn test_roundtrip_with_intermediate() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rt_inter.nrd.h5");
    let mut snap = minimal_snapshot();
    snap.normalized = Some(Array3::from_elem((10, 3, 4), 0.5));
    snap.energies = Some(vec![1.0, 2.0, 3.0, 4.0, 5.0]);
    save_project(&path, &snap).unwrap();
    let loaded = load_project(&path).unwrap();

    let norm = loaded.normalized.unwrap();
    assert_eq!(norm.shape(), &[10, 3, 4]);
    assert!((norm[[0, 0, 0]] - 0.5).abs() < 1e-10);

    let en = loaded.energies.unwrap();
    assert_eq!(en.len(), 5);
    assert!((en[2] - 3.0).abs() < 1e-10);
}

#[test]
fn test_roundtrip_detected_dead_pixels_independent_of_declared() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rt_detected.nrd.h5");
    let mut snap = minimal_snapshot();
    let mut declared = Array2::from_elem((3, 4), false);
    declared[[0, 0]] = true;
    let mut detected = Array2::from_elem((3, 4), false);
    detected[[2, 3]] = true;
    snap.dead_pixels = Some(declared.clone());
    snap.detected_dead_pixels = Some(detected.clone());
    save_project(&path, &snap).unwrap();
    let loaded = load_project(&path).unwrap();

    assert_eq!(loaded.dead_pixels.unwrap(), declared);
    assert_eq!(loaded.detected_dead_pixels.unwrap(), detected);
}

#[test]
fn test_load_without_detected_dataset_is_declared_only() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("no_detected.nrd.h5");
    let mut snap = minimal_snapshot();
    let mut declared = Array2::from_elem((2, 2), false);
    declared[[1, 1]] = true;
    snap.dead_pixels = Some(declared.clone());
    save_project(&path, &snap).unwrap();
    let loaded = load_project(&path).unwrap();

    assert_eq!(loaded.dead_pixels.unwrap(), declared);
    assert!(loaded.detected_dead_pixels.is_none());
}

#[test]
fn test_detected_dead_pixels_future_format_version_ignored() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("future_detected.nrd.h5");
    let mut snap = minimal_snapshot();
    let mut detected = Array2::from_elem((2, 2), false);
    detected[[0, 1]] = true;
    snap.detected_dead_pixels = Some(detected);
    save_project(&path, &snap).unwrap();

    {
        let file = hdf5::File::open_rw(&path).unwrap();
        let ds = file.dataset("intermediate/detected_dead_pixels").unwrap();
        ds.attr("format_version")
            .unwrap()
            .write_scalar(&(DETECTED_DEAD_PIXELS_FORMAT_VERSION + 1))
            .unwrap();
    }

    let loaded = load_project(&path).unwrap();
    assert!(loaded.detected_dead_pixels.is_none());
}

#[test]
fn test_roundtrip_endf_cache() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rt_endf.nrd.h5");
    let mut snap = minimal_snapshot();
    let rd = ResonanceData {
        evaluation: Default::default(),
        smooth: Default::default(),
        isotope: nereids_core::types::Isotope::new(74, 182).unwrap(),
        za: 74182,
        awr: 180.948,
        ranges: vec![],
    };
    snap.endf_cache = vec![("W-182".into(), rd)];
    save_project(&path, &snap).unwrap();
    let loaded = load_project(&path).unwrap();

    assert_eq!(loaded.endf_cache.len(), 1);
    assert_eq!(loaded.endf_cache[0].0, "W-182");
    assert_eq!(loaded.endf_cache[0].1.za, 74182);
    assert!((loaded.endf_cache[0].1.awr - 180.948).abs() < 1e-6);

    let file = include_str!("../../../../tests/data/endf/Ta-181.endf");
    let mut ta = nereids_endf::parser::parse_endf(file).unwrap();
    let mut identity = ta.evaluation.clone();
    assert_eq!(
        (identity.mat, identity.nver, identity.lrel),
        (Some(7328), Some(8), Some(0))
    );
    assert_eq!(
        (identity.lis, identity.liso, identity.nfor),
        (Some(0), Some(0), Some(6))
    );
    assert!(!identity.embedded);
    identity.embedded = true;
    let urr = ta.ranges.iter_mut().find_map(|r| r.urr.as_mut()).unwrap();
    urr.self_shielding_only = true;
    let groups = &mut urr.l_groups[0].j_groups;
    groups[0].amux = Some(1.);
    groups[1].amux = None;
    groups[1].amug = None;
    groups.push(groups[0].clone());
    groups[2].amux = Some(0.);
    snap.endf_cache = vec![("Ta-181".into(), ta)];
    for _ in 0..2 {
        save_project(&path, &snap).unwrap();
        snap = load_project(&path).unwrap();
        assert!(snap.endf_cache_notices.is_empty());
        assert_eq!(snap.endf_cache[0].0, "Ta-181");
        let data = &snap.endf_cache[0].1;
        assert_eq!(data.evaluation, identity);
        let u = data.ranges.iter().find_map(|r| r.urr.as_ref()).unwrap();
        let groups = &u.l_groups[0].j_groups;
        assert_eq!((groups[0].amux, groups[0].amug), (Some(1.), Some(0.)));
        assert_eq!((groups[1].amux, groups[1].amug), (None, None));
        assert_eq!(groups[2].amux, Some(0.));
        let record = serde_json::to_value(&groups[1]).unwrap();
        assert!(record.get("amug").is_none() && record.get("amux").is_none());
    }

    let parse = nereids_endf::parser::parse_endf;
    let file = include_str!("../../../../tests/data/synthetic/lrf1_urr_roundtrip.endf");
    snap.endf_cache.push(("U-233".into(), parse(file).unwrap()));
    let file = include_str!("../../../../tests/data/endf/Eu-151-urr.endf");
    for missing in ["amux", "amug", "neither"] {
        let mut eu = parse(file).unwrap();
        let groups = &mut eu.ranges[0].urr.as_mut().unwrap().l_groups[0].j_groups;
        let mut later = groups[0].clone();
        later.j = 2.;
        match missing {
            "amux" => later.amux = None,
            "amug" => later.amug = None,
            _ => (),
        }
        groups.push(later);
        snap.endf_cache.push(("Eu-151".into(), eu));
        save_project(&path, &snap).unwrap();
        snap.endf_cache.pop();
        let loaded = load_project(&path).unwrap();
        let has = |name| loaded.endf_cache.iter().any(|(n, _)| n == name);
        assert!(has("Ta-181"));
        assert!(has("U-233"));
        assert_eq!(has("Eu-151"), missing == "neither");
        if missing == "neither" {
            assert!(loaded.endf_cache_notices.is_empty());
        } else {
            assert_eq!(loaded.endf_cache_notices.len(), 1);
            assert!(loaded.endf_cache_notices[0].contains("Eu-151"));
        }
    }
}

#[test]
fn test_roundtrip_provenance() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rt_prov.nrd.h5");
    let mut snap = minimal_snapshot();
    let folder = dir.path().join("frames");
    std::fs::create_dir(&folder).unwrap();
    let frame = folder.join("frame.tif");
    std::fs::write(&frame, b"abc").unwrap();
    snap.sample_path = Some(folder.to_string_lossy().into_owned());
    snap.provenance = vec![
        (
            "2026-03-07 12:00:00 UTC".into(),
            "DataLoaded".into(),
            "Loaded sample".into(),
        ),
        (
            "2026-03-07 12:01:00 UTC".into(),
            "AnalysisRun".into(),
            "Spatial map done".into(),
        ),
    ];
    save_project(&path, &snap).unwrap();
    let loaded = load_project(&path).unwrap();

    assert_eq!(loaded.provenance.len(), 2);
    assert_eq!(loaded.provenance[0].0, "2026-03-07 12:00:00 UTC");
    assert_eq!(loaded.provenance[0].1, "DataLoaded");
    assert_eq!(loaded.provenance[0].2, "Loaded sample");
    assert_eq!(loaded.provenance[1].1, "AnalysisRun");
    let archive = hdf5::File::open(&path).unwrap();
    let hashes = read_str_attr(&archive.group("provenance").unwrap(), "sources").unwrap();
    assert!(hashes.contains("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"));
    drop(archive);
    assert!(loaded.load_notice.is_none());
    std::fs::write(&frame, b"abd").unwrap();
    let changed = load_project(&path).unwrap();
    assert!(
        changed
            .load_notice
            .as_deref()
            .is_some_and(|m| m.contains("frame.tif"))
    );
    assert_eq!(changed.provenance, loaded.provenance);
    assert_eq!(changed.sample_path, loaded.sample_path);
    let copy = dir.path().join("copy.h5");
    save_project(&copy, &changed).unwrap();
    assert_eq!(
        load_project(&copy).unwrap().load_notice,
        changed.load_notice
    );
    std::fs::write(&frame, b"abc").unwrap();
    assert!(load_project(&copy).unwrap().load_notice.is_none());
    std::fs::remove_file(&frame).unwrap();
    std::fs::write(folder.join("added.tiff"), b"abc").unwrap();
    let warning = load_project(&copy).unwrap().load_notice.unwrap();
    assert!(warning.contains("frame.tif") && warning.contains("added.tiff"));
}

#[test]
fn test_roundtrip_isotope_config() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rt_iso.nrd.h5");
    let mut snap = minimal_snapshot();
    snap.isotope_z = vec![74, 26];
    snap.isotope_a = vec![182, 56];
    snap.isotope_symbol = vec!["W-182".into(), "Fe-56".into()];
    snap.isotope_density = vec![0.001, 0.002];
    snap.isotope_enabled = vec![true, false];
    save_project(&path, &snap).unwrap();
    let loaded = load_project(&path).unwrap();

    assert_eq!(loaded.isotope_z, vec![74, 26]);
    assert_eq!(loaded.isotope_a, vec![182, 56]);
    assert_eq!(loaded.isotope_symbol, vec!["W-182", "Fe-56"]);
    assert!((loaded.isotope_density[0] - 0.001).abs() < 1e-10);
    assert_eq!(loaded.isotope_enabled, vec![true, false]);
}

#[test]
fn test_roundtrip_rois() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rt_rois.nrd.h5");
    let mut snap = minimal_snapshot();
    snap.rois = vec![[10, 20, 30, 40], [50, 60, 70, 80]];
    save_project(&path, &snap).unwrap();
    let loaded = load_project(&path).unwrap();

    assert_eq!(loaded.rois.len(), 2);
    assert_eq!(loaded.rois[0], [10, 20, 30, 40]);
    assert_eq!(loaded.rois[1], [50, 60, 70, 80]);
}

#[test]
fn test_load_missing_version() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bad.h5");

    hdf5::File::create(&path).unwrap();
    let result = load_project(&path);
    assert!(result.is_err());
    let err = result.unwrap_err();
    assert!(matches!(err, IoError::Hdf5Error(_)));
    let err = err.to_string();
    assert!(
        err.contains("schema") || err.contains("meta") || err.contains("version"),
        "Error should mention missing schema: {err}"
    );
}

#[test]
fn test_load_future_version() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("future.nrd.h5");
    save_project(&path, &minimal_snapshot()).unwrap();
    {
        let file = hdf5::File::open_rw(&path).unwrap();
        fields::write(&file, "config/fit/0/spectrum/subset", &true).unwrap();
        write_str_attr(&file, "extra", "x").unwrap();
    }
    let bytes = std::fs::read(&path).unwrap();
    let error = save_project(&path, &minimal_snapshot()).unwrap_err();
    assert!(error.summary().contains("subset") && error.summary().contains("extra"));
    assert_eq!(std::fs::read(&path).unwrap(), bytes);
    for v in ["2.10", "99.0", "broken"] {
        let file = hdf5::File::open_rw(&path).unwrap();
        let version = file.group("meta").unwrap().attr("version").unwrap();
        version
            .write_scalar(&v.parse::<VarLenUnicode>().unwrap())
            .unwrap();
        let error = load_project(&path).unwrap_err();
        if v == "broken" {
            assert!(matches!(error, IoError::Hdf5Error(_)));
        } else {
            for part in [v, "2.2", "Open it", "newer NEREIDS"] {
                assert!(error.summary().contains(part), "{}", error.summary());
            }
        }
    }
}

#[test]
fn test_roundtrip_empty_isotopes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rt_empty_iso.nrd.h5");
    let snap = minimal_snapshot();
    save_project(&path, &snap).unwrap();
    let loaded = load_project(&path).unwrap();
    assert!(loaded.isotope_z.is_empty());
    assert!(loaded.isotope_a.is_empty());
    assert!(loaded.isotope_symbol.is_empty());
    assert!(loaded.isotope_density.is_empty());
    assert!(loaded.isotope_enabled.is_empty());
}

mod data;

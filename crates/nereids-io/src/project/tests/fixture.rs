use super::*;

pub(super) fn minimal_snapshot() -> ProjectSnapshot {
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
        beam_dead_pixels: None,
        detect_pixels: None,
        detected_dead_pixels: None,
        density_maps: None,
        uncertainty_maps: None,
        saved_metric: Default::default(),
        saved_map_metric: Default::default(),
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

pub(super) fn nested_text(dir: &Path) {
    let old = dir.join("nested.h5");
    let new = dir.join("rewrite.h5");
    for path in [&old, &new] {
        save_project(path, &minimal_snapshot()).unwrap();
        let file = hdf5::File::open_rw(path).unwrap();
        let group = file.create_group("extension/nested").unwrap();
        let text = if path == &old {
            r#"{"items":[{"extra":[1],"version":3}]}"#
        } else {
            r#"{"items":[{"version":2}]}"#
        };
        write_str_attr(&group, "record", text).unwrap();
        let field = group
            .new_dataset_builder()
            .with_data(text.as_bytes())
            .create("bytes")
            .unwrap();
        field
            .new_attr::<VarLenUnicode>()
            .shape(())
            .create("record")
            .unwrap()
            .write_scalar(&text.parse::<VarLenUnicode>().unwrap())
            .unwrap();
        group
            .new_dataset_builder()
            .with_data(&[
                "same".parse::<VarLenUnicode>().unwrap(),
                text.parse().unwrap(),
            ])
            .create("texts")
            .unwrap();
        write_str_attr(
            &group,
            "opaque",
            if path == &old {
                "unfinished {"
            } else {
                "empty"
            },
        )
        .unwrap();
    }
    check_replacement(&old, &old).unwrap();
    let err = check_replacement(&old, &new)
        .unwrap_err()
        .summary()
        .to_string();
    for name in [
        "nested@record/items/0/extra",
        "bytes/items/0/extra",
        "bytes@record/items/0/version",
        "texts/1/items/0/extra",
        "nested@opaque",
    ] {
        assert!(err.contains(name), "{err}");
    }
}

pub(super) fn flat_mask(path: &std::path::Path) {
    let group = hdf5::File::open_rw(path)
        .unwrap()
        .group("intermediate")
        .unwrap();
    group.unlink("dead_pixels").unwrap();
    group
        .new_dataset_builder()
        .with_data(&[0u8; 12])
        .create("dead_pixels")
        .unwrap();
    drop(group);
    let message = load_project(path).err().unwrap().to_string();
    assert!(
        message.contains("dead_pixels") && message.contains("2-D"),
        "{message}"
    );
}

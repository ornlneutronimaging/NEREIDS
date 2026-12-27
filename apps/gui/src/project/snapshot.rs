use super::*;
/// Build a [`ProjectSnapshot`] from the current [`AppState`].
pub(crate) fn snapshot_from_state(state: &AppState) -> ProjectSnapshot {
    let fitting_type = match state.fitting_type {
        Some(FittingType::Spatial) => "spatial",
        Some(FittingType::Single) => "single",
        None => "unknown",
    };
    let data_type = match state.data_type {
        Some(DataType::Events) => "events",
        Some(DataType::PreNormalized) => "pre_normalized",
        Some(DataType::Transmission) => "transmission",
        None => "unknown",
    };
    let (resolution_kind, delta_t_us, delta_l_m, tabulated_path) =
        state.resolution_mode.project_fields();
    let regions = |rois: &[RoiSelection]| {
        rois.iter()
            .map(|r| {
                [
                    r.y_start as u64,
                    r.y_end as u64,
                    r.x_start as u64,
                    r.x_end as u64,
                ]
            })
            .collect()
    };

    let normalized = state
        .normalized
        .as_ref()
        .map(|nd| nd.transmission.as_ref().clone());
    let normalized_uncertainty = state
        .normalized
        .as_ref()
        .map(|nd| nd.uncertainty.as_ref().clone())
        .or_else(|| state.uncertainties.as_deref().cloned());

    let path =
        |p: &Option<std::path::PathBuf>| p.as_ref().map(|p| p.to_string_lossy().into_owned());
    let provenance: Vec<(String, String, String)> = state
        .provenance_log
        .iter()
        .map(|ev| {
            (
                ev.formatted_timestamp(),
                format!("{:?}", ev.kind),
                ev.message.clone(),
            )
        })
        .collect();

    let spectrum_unit = match state.axis.unit {
        SpectrumUnit::TofMicroseconds => "tof_us",
        SpectrumUnit::EnergyEv => "energy_ev",
    };
    let spectrum_kind = match state.axis.kind {
        SpectrumValueKind::BinEdges => "bin_edges",
        SpectrumValueKind::BinCenters => "bin_centers",
    };

    let geometry = state.acquisition_geometry();
    let binning = state.active_binning();
    let [transmission, counts] = crate::panel_settings::saved(state);
    let mut snapshot = ProjectSnapshot {
        reports: nereids_io::project::ProjectReports {
            inputs: Some(crate::edits::saved(state)),
            fit: state
                .pixel_fit_result
                .as_ref()
                .and_then(|f| f.report.clone()),
            map: state.spatial_result.as_ref().and_then(|m| m.report.clone()),
            map_rois: state.spatial_result.as_ref().map(|m| regions(&m.rois)),
            calibration: state.calibration_report.as_deref().cloned(),
        },
        unweighted: state.unweighted,
        transmission,
        counts,
        calibration: state
            .calibration
            .as_ref()
            .map(crate::project_calibration::save),
        spectrum_values: (spectrum_unit == "energy_ev" || spectrum_kind == "bin_centers")
            .then(|| state.spectrum_values().cloned())
            .flatten(),
        measured_edges_us: (spectrum_kind == "bin_edges" && spectrum_unit == "tof_us")
            .then(|| state.spectrum_values().cloned())
            .flatten(),
        temperature_model: state.temperature_model.clone(),
        schema_version: PROJECT_SCHEMA_VERSION.to_string(),
        created_utc: chrono_utc_now(),
        software_version: env!("CARGO_PKG_VERSION").to_string(),
        fitting_type: fitting_type.into(),
        data_type: data_type.into(),
        flight_path_m: geometry.flight_path_m.unwrap_or_default(),
        delay_us: geometry.time_zero_us.unwrap_or(f64::NAN),
        proton_charge_sample: state.proton_charge_sample.unwrap_or_default(),
        proton_charge_ob: state.proton_charge_ob.unwrap_or_default(),
        exposure_entered: Some(state.exposure_entered()),
        input_mode: match state.input_mode {
            InputMode::TiffPair => "tiff_pair",
            InputMode::TransmissionTiff => "transmission_tiff",
            InputMode::Hdf5Histogram => "hdf5_histogram",
            InputMode::Hdf5Event => "hdf5_event",
        }
        .into(),
        event_n_bins: binning.n_bins as u32,
        event_tof_min_us: binning.tof_min_us,
        event_tof_max_us: binning.tof_max_us,
        event_height: binning.height as u32,
        event_width: binning.width as u32,
        fit_input: match state.fit_input {
            FitInput::NormalizedTransmission => "normalized_transmission",
            FitInput::RawCounts => "raw_counts",
        }
        .into(),
        max_iter: state.counts_max_iterations.min(u32::MAX as usize) as u32,
        temperature_k: state.temperature_k,
        fit_temperature: state.fit_temperature,
        temperature_bounds: crate::panel_settings::temperature_bounds(state),
        fit_energy_scale: Some(state.fit_energy_scale),
        fit_energy_range: state.fit_energy_range,
        uncertainty_is_estimated: Some(state.uncertainty_is_estimated),

        baseline_enabled: Some(state.baseline_enabled),

        counts_charge_ratio_override: state.counts_charge_ratio_override,
        resolution_enabled: state.resolution_enabled,
        resolution_kind: resolution_kind.into(),
        delta_t_us,
        delta_l_m,
        tabulated_path,
        rois: regions(&state.rois),
        endf_library: library_name(state.endf_library).into(),
        data_mode: "linked".into(),
        sample_path: path(&state.sample_path),
        calibration_source: path(&state.calibration_source.path),
        open_beam_path: path(&state.open_beam_path),
        spectrum_path: path(&state.spectrum_path),
        hdf5_path: path(&state.hdf5_path),
        hdf5_ob_path: path(&state.hdf5_ob_path),
        spectrum_unit: spectrum_unit.into(),
        spectrum_kind: spectrum_kind.into(),
        rebin_factor: state.rebin_factor.min(u32::MAX as usize) as u32,
        rebin_applied: state.rebin_applied,
        normalized,
        normalized_uncertainty,
        energies: state.energies.clone(),

        dead_pixels: state.declared_pixels().0,
        sample_dead_pixels: state
            .beam_dead_pixels
            .as_ref()
            .and(state.file_dead_pixels.as_ref())
            .cloned(),
        beam_dead_pixels: state.beam_dead_pixels.clone(),

        detected_dead_pixels: state.detected_dead_pixels.clone(),
        provenance,
        ..Default::default()
    };
    let mut cache = |symbol: &String, data: &Option<Arc<ResonanceData>>| {
        if let Some(data) = data {
            snapshot
                .endf_cache
                .push((symbol.clone(), data.as_ref().clone()));
        }
    };
    for e in &state.isotope_entries {
        snapshot.isotope_z.push(e.z);
        snapshot.isotope_a.push(e.a);
        snapshot.isotope_symbol.push(e.symbol.clone());
        snapshot.isotope_density.push(e.initial_density);
        snapshot.isotope_enabled.push(e.enabled);
        cache(&e.symbol, &e.resonance_data);
    }
    for g in &state.isotope_groups {
        snapshot.isotope_group_z.push(g.z);
        snapshot.isotope_group_names.push(g.name.clone());
        snapshot.isotope_group_density.push(g.initial_density);
        snapshot.isotope_group_enabled.push(g.enabled);
        let mut members = Vec::new();
        for m in &g.members {
            cache(&m.symbol, &m.resonance_data);
            if m.ratio.is_finite() {
                members.push(
                    serde_json::json!({"z": m.z, "a": m.a, "symbol": m.symbol, "ratio": m.ratio}),
                );
            }
        }
        if let (Some(first), Some(subset)) = (members.first_mut(), &g.subset) {
            first["subset"] = serde_json::json!(subset);
        }
        snapshot
            .isotope_group_members_json
            .push(serde_json::to_string(&members).unwrap_or_else(|_| "[]".into()));
    }

    if let Some(sr) = state.spatial_result.as_ref().filter(|s| s.report.is_none()) {
        snapshot.density_maps = Some(sr.density_maps.clone());
        snapshot.uncertainty_maps = Some(sr.uncertainty_maps.clone());
        snapshot.chi_squared_map = state
            .counts_spatial
            .is_none()
            .then(|| sr.chi_squared_map.clone());
        snapshot.converged_map = Some(sr.converged_map.clone());
        snapshot.temperature_map = sr.temperature_map.clone();
        snapshot.temperature_uncertainty_map = sr.temperature_uncertainty_map.clone();
        snapshot.n_converged = Some(sr.n_converged);
        snapshot.n_total = Some(sr.n_total);
        snapshot.n_failed = Some(sr.n_failed);
        snapshot.result_isotope_labels = Some(sr.isotope_labels.clone());
        snapshot.anorm_map = sr.anorm_map.clone();
        snapshot.background_maps = sr.background_maps.clone();
        snapshot.baseline_global = sr.baseline_global;
        snapshot.baseline_e_ref_ev = sr.baseline_e_ref_ev;
        snapshot.baseline_maps = sr.baseline_maps.clone();
    }
    if let Some(pfr) = state
        .pixel_fit_result
        .as_ref()
        .filter(|s| s.report.is_none())
    {
        let labels: Vec<String> = match state.last_fit_feedback.as_ref() {
            Some(fb) if fb.densities.len() == pfr.densities.len() && !fb.densities.is_empty() => {
                fb.densities.iter().map(|(s, _)| s.clone()).collect()
            }
            _ => Vec::new(),
        };
        snapshot.single_fit_densities = Some(pfr.densities.clone());
        snapshot.single_fit_uncertainties = pfr.uncertainties.clone();
        snapshot.single_fit_chi_squared = state
            .counts_pixel
            .is_none()
            .then_some(pfr.reduced_chi_squared);
        snapshot.single_fit_temperature = pfr.temperature_k;
        snapshot.single_fit_temperature_unc = pfr.temperature_k_unc;
        snapshot.single_fit_converged = Some(pfr.converged);
        snapshot.single_fit_iterations = Some(pfr.iterations);
        snapshot.single_fit_pixel = state.selected_pixel;
        snapshot.single_fit_labels = (!labels.is_empty()).then_some(labels);
        snapshot.single_fit_anorm = Some(pfr.anorm);
        snapshot.single_fit_background = Some(pfr.background);
        snapshot.single_fit_baseline = pfr.baseline;
        snapshot.single_fit_baseline_e_ref_ev = pfr.baseline_e_ref_ev;
    }

    snapshot
}

/// Editable project values apart from data and results published by jobs.
#[derive(PartialEq)]
pub(crate) struct Settings {
    panels: [nereids_analysis::FitSettings; 2],
    fit_input: FitInput,
    fit_temperature: bool,
    bounds: nereids_io::project::settings::TemperatureBounds,
    fit_energy_scale: bool,
    baseline: bool,
    iterations: usize,
    geometry: nereids_analysis::Geometry,
    calibration: Option<crate::project_calibration::Input>,
    pulse: (bool, ResolutionMode),
    library: nereids_io::endf::EndfLibrary,
    isotopes: Vec<u8>,
    exposure: (Option<f64>, Option<f64>, Option<f64>),
    rebin: (usize, bool),
    binning: nereids_io::nexus::EventBinningParams,
    unit: SpectrumUnit,
    unweighted: bool,
    regions: Vec<RoiSelection>,
    pixel: Option<(usize, usize)>,
}

pub(crate) fn settings(s: &AppState) -> Settings {
    let mut panels = crate::panel_settings::saved(s);
    // Opening the reference panel creates empty density fields.
    for r in panels.iter_mut().filter_map(|p| p.reference.as_mut()) {
        if r.densities.iter().all(Option::is_none) {
            r.densities.clear();
        }
    }
    Settings {
        panels,
        fit_input: s.fit_input,
        fit_temperature: s.fit_temperature,
        bounds: crate::panel_settings::temperature_bounds(s),
        fit_energy_scale: s.fit_energy_scale,
        baseline: s.baseline_enabled,
        iterations: s.counts_max_iterations,
        geometry: s.acquisition_geometry(),
        calibration: s
            .calibration
            .clone()
            .map(crate::project_calibration::Input::Live),
        pulse: (s.resolution_enabled, s.resolution_mode.clone()),
        library: s.endf_library,
        // Session serialization includes disabled rows and skips cached evaluations.
        isotopes: serde_json::to_vec(&(&s.isotope_entries, &s.isotope_groups)).unwrap(),
        exposure: (
            s.proton_charge_sample,
            s.proton_charge_ob,
            s.counts_charge_ratio_override,
        ),
        rebin: (s.rebin_factor, s.rebin_applied),
        binning: s.active_binning(),
        unit: s.axis.unit,
        unweighted: s.unweighted,
        regions: s.rois.clone(),
        pixel: s.selected_pixel.or_else(|| {
            let (_, h, w) = s
                .sample_data
                .as_ref()
                .map(|a| a.dim())
                .or_else(|| s.normalized.as_ref().map(|n| n.transmission.dim()))?;
            Some((h / 2, w / 2))
        }),
    }
}

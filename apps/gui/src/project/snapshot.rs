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
    let (resolution_kind, delta_t_us, delta_l_m, tabulated_path) = match &state.resolution_mode {
        ResolutionMode::Moderator { .. } => ("moderator", None, None, None),
        ResolutionMode::Gaussian {
            delta_t_us: dt,
            delta_l_m: dl,
        } => ("gaussian", *dt, *dl, None),
        ResolutionMode::Tabulated { path, .. } => (
            "tabulated",
            None,
            None,
            Some(path.to_string_lossy().into_owned()),
        ),
    };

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

    let n_iso = state.isotope_entries.len();
    let mut isotope_z = Vec::with_capacity(n_iso);
    let mut isotope_a = Vec::with_capacity(n_iso);
    let mut isotope_symbol = Vec::with_capacity(n_iso);
    let mut isotope_density = Vec::with_capacity(n_iso);
    let mut isotope_enabled = Vec::with_capacity(n_iso);
    for entry in &state.isotope_entries {
        isotope_z.push(entry.z);
        isotope_a.push(entry.a);
        isotope_symbol.push(entry.symbol.clone());
        isotope_density.push(entry.initial_density);
        isotope_enabled.push(entry.enabled);
    }

    let isotope_group_z: Vec<u32> = state.isotope_groups.iter().map(|g| g.z).collect();
    let isotope_group_names: Vec<String> = state
        .isotope_groups
        .iter()
        .map(|g| g.name.clone())
        .collect();
    let isotope_group_members_json: Vec<String> = state
        .isotope_groups
        .iter()
        .map(|g| {
            let mut members: Vec<serde_json::Value> = g
                .members
                .iter()
                .filter(|m| m.ratio.is_finite())
                .map(|m| serde_json::json!({"z": m.z,"a": m.a, "symbol": m.symbol, "ratio": m.ratio}))
                .collect();
            if let (Some(first), Some(subset)) = (members.first_mut(), &g.subset) {
                first["subset"] = serde_json::json!(subset);
            }
            serde_json::to_string(&members).unwrap_or_else(|_| "[]".to_string())
        })
        .collect();
    let isotope_group_density: Vec<f64> = state
        .isotope_groups
        .iter()
        .map(|g| g.initial_density)
        .collect();
    let isotope_group_enabled: Vec<bool> = state.isotope_groups.iter().map(|g| g.enabled).collect();

    let mut endf_cache: Vec<(String, nereids_endf::resonance::ResonanceData)> = state
        .isotope_entries
        .iter()
        .filter_map(|e| {
            e.resonance_data
                .as_ref()
                .map(|rd| (e.symbol.clone(), rd.as_ref().clone()))
        })
        .collect();

    for group in &state.isotope_groups {
        for member in &group.members {
            if let Some(ref rd) = member.resonance_data {
                endf_cache.push((member.symbol.clone(), rd.as_ref().clone()));
            }
        }
    }

    let normalized = state
        .normalized
        .as_ref()
        .map(|nd| nd.transmission.as_ref().clone());
    let normalized_uncertainty = state
        .normalized
        .as_ref()
        .map(|nd| nd.uncertainty.as_ref().clone())
        .or_else(|| state.uncertainties.as_deref().cloned());

    let (
        density_maps,
        uncertainty_maps,
        chi_squared_map,
        converged_map,
        temperature_map,
        temperature_uncertainty_map,
        n_converged,
        n_total,
        n_failed,
        result_isotope_labels,
        anorm_map,
        background_maps,
        baseline_global,
        baseline_e_ref_ev,
        baseline_maps,
    ) = if let Some(sr) = state.spatial_result.as_ref().filter(|s| s.report.is_none()) {
        (
            Some(sr.density_maps.clone()),
            Some(sr.uncertainty_maps.clone()),
            state
                .counts_spatial
                .is_none()
                .then(|| sr.chi_squared_map.clone()),
            (!sr.converged_map.is_empty()).then(|| sr.converged_map.clone()),
            sr.temperature_map.clone(),
            sr.temperature_uncertainty_map.clone(),
            sr.n_converged,
            sr.n_total,
            sr.n_failed,
            Some(sr.isotope_labels.clone()),
            sr.anorm_map.clone(),
            sr.background_maps.clone(),
            sr.baseline_global,
            sr.baseline_e_ref_ev,
            sr.baseline_maps.clone(),
        )
    } else {
        (
            None, None, None, None, None, None, None, None, None, None, None, None, None, None,
            None,
        )
    };

    let (
        single_fit_densities,
        single_fit_uncertainties,
        single_fit_chi_squared,
        single_fit_temperature,
        single_fit_temperature_unc,
        single_fit_converged,
        single_fit_iterations,
        single_fit_pixel,
        single_fit_labels,
        single_fit_anorm,
        single_fit_background,
        single_fit_baseline,
        single_fit_baseline_e_ref_ev,
    ) = if let Some(pfr) = state
        .pixel_fit_result
        .as_ref()
        .filter(|s| s.report.is_none())
    {
        let labels: Vec<String> = match state.last_fit_feedback.as_ref() {
            Some(fb) if fb.densities.len() == pfr.densities.len() && !fb.densities.is_empty() => {
                fb.densities.iter().map(|(s, _)| s.clone()).collect()
            }
            _ => state
                .isotope_entries
                .iter()
                .filter(|e| e.enabled && e.resonance_data.is_some())
                .map(|e| e.symbol.clone())
                .collect(),
        };
        (
            Some(pfr.densities.clone()),
            pfr.uncertainties.clone(),
            state
                .counts_pixel
                .is_none()
                .then_some(pfr.reduced_chi_squared),
            pfr.temperature_k,
            pfr.temperature_k_unc,
            Some(pfr.converged),
            Some(pfr.iterations),
            state.selected_pixel,
            Some(labels),
            Some(pfr.anorm),
            Some(pfr.background),
            pfr.baseline,
            pfr.baseline_e_ref_ev,
        )
    } else {
        (
            None, None, None, None, None, None, None, None, None, None, None, None, None,
        )
    };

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

    let endf_library_name = library_name(state.endf_library).to_string();

    let spectrum_unit = match state.axis.unit {
        SpectrumUnit::TofMicroseconds => "tof_us",
        SpectrumUnit::EnergyEv => "energy_ev",
    };
    let spectrum_kind = match state.axis.kind {
        SpectrumValueKind::BinEdges => "bin_edges",
        SpectrumValueKind::BinCenters => "bin_centers",
    };

    let binning = state.active_binning();
    let binning = binning.as_ref();
    let mut snapshot = ProjectSnapshot {
        reports: nereids_io::project::ProjectReports {
            inputs: Some(crate::edits::saved(state)),
            fit: state
                .pixel_fit_result
                .as_ref()
                .and_then(|f| f.report.clone()),
            map: state.spatial_result.as_ref().and_then(|m| m.report.clone()),
            map_rois: state.spatial_result.as_ref().map(|m| regions(&m.rois)),
            calibration: state.calibration_report.clone(),
        },
        saved_metric: state
            .pixel_fit_result
            .as_ref()
            .filter(|f| f.report.is_none())
            .map(|f| f.metric)
            .unwrap_or_default(),
        saved_map_metric: state
            .spatial_result
            .as_ref()
            .filter(|m| m.report.is_none())
            .map(|m| m.metric)
            .unwrap_or_default(),
        unweighted: state.unweighted,
        transmission: crate::panel_settings::transmission(state),
        counts: if !state.panels_initialized || state.fit_input == FitInput::RawCounts {
            crate::panel_settings::counts(state)
        } else {
            state.counts_settings.clone()
        },
        calibration: state
            .calibration
            .as_ref()
            .map(crate::project_calibration::save),
        measured_edges_us: (spectrum_kind == "bin_edges" && spectrum_unit == "tof_us")
            .then(|| state.spectrum_values().cloned())
            .flatten(),
        temperature_model: state.temperature_model.clone(),
        load_notice: None,
        schema_version: PROJECT_SCHEMA_VERSION.to_string(),
        created_utc: chrono_utc_now(),
        software_version: env!("CARGO_PKG_VERSION").to_string(),
        fitting_type: fitting_type.into(),
        data_type: data_type.into(),
        flight_path_m: state.geometry.flight_path_m.unwrap_or_default(),
        delay_us: state.geometry.time_zero_us.unwrap_or(f64::NAN),
        offset_subtracted: state.offset_subtracted,
        supplied_units: crate::guided::load::units::Choices::linked(state),
        proton_charge_sample: state.proton_charge_sample.unwrap_or_default(),
        proton_charge_ob: state.proton_charge_ob.unwrap_or_default(),
        exposure_entered: Some(state.exposure_entered()),
        isotope_z,
        isotope_a,
        isotope_symbol,
        isotope_density,
        isotope_enabled,
        isotope_group_z,
        isotope_group_names,
        isotope_group_members_json,
        isotope_group_density,
        isotope_group_enabled,
        input_mode: match state.input_mode {
            InputMode::TiffPair => "tiff_pair",
            InputMode::TransmissionTiff => "transmission_tiff",
            InputMode::Hdf5Histogram => "hdf5_histogram",
            InputMode::Hdf5Event => "hdf5_event",
        }
        .into(),
        event_window_entered: if state.applied_event_params.is_some() {
            state.applied_window_entered
        } else {
            binning.is_some()
        },
        event_n_bins: binning.map_or(0, |b| b.n_bins as u32),
        event_tof_min_us: binning.map_or(0., |b| b.tof_min_us),
        event_tof_max_us: binning.map_or(0., |b| b.tof_max_us),
        event_height: binning.map_or(state.event_height, |b| b.height) as u32,
        event_width: binning.map_or(state.event_width, |b| b.width) as u32,
        fit_input: match state.fit_input {
            FitInput::NormalizedTransmission => "normalized_transmission",
            FitInput::RawCounts => "raw_counts",
        }
        .into(),
        max_iter: state.counts_max_iterations.min(u32::MAX as usize) as u32,
        temperature_k: state.temperature_k,
        fit_temperature: state.fit_temperature,
        temperature_bounds: crate::panel_settings::temperature_bounds(state),
        unconfirmed: state.unconfirmed_inputs(),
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
        endf_library: endf_library_name,
        data_mode: "linked".into(),
        sample_path: state
            .sample_path
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned()),
        open_beam_path: state
            .open_beam_path
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned()),
        spectrum_path: state
            .spectrum_path
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned()),
        hdf5_path: state
            .hdf5_path
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned()),
        hdf5_ob_path: state
            .hdf5_ob_path
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned()),
        spectrum_unit: spectrum_unit.into(),
        spectrum_kind: spectrum_kind.into(),
        rebin_factor: state.rebin_factor.min(u32::MAX as usize) as u32,
        rebin_applied: state.rebin_applied,
        sample_data: None,
        open_beam_data: None,
        spectrum_values: None,
        normalized,
        normalized_uncertainty,
        energies: state.energies.clone(),

        dead_pixels: state.file_dead_pixels.clone(),
        beam_dead_pixels: state.beam_dead_pixels.clone(),
        detect_pixels: Some(state.detect_pixels),

        detected_dead_pixels: state.detected_dead_pixels.clone(),
        density_maps,
        uncertainty_maps,
        chi_squared_map,
        converged_map,
        temperature_map,
        temperature_uncertainty_map,
        n_converged,
        n_total,
        n_failed,
        result_isotope_labels,
        anorm_map,
        background_maps,
        baseline_global,
        baseline_e_ref_ev,
        baseline_maps,
        single_fit_densities,
        single_fit_uncertainties,
        single_fit_chi_squared,
        single_fit_temperature,
        single_fit_temperature_unc,
        single_fit_converged,
        single_fit_iterations,
        single_fit_pixel,
        single_fit_labels,
        single_fit_anorm,
        single_fit_background,
        single_fit_baseline,
        single_fit_baseline_e_ref_ev,
        endf_cache,
        endf_cache_notices: Vec::new(),
        sources: state.linked_sources(),
        provenance,
    };
    let panel = match state.fit_input {
        FitInput::RawCounts => &mut snapshot.counts,
        FitInput::NormalizedTransmission => &mut snapshot.transmission,
    };
    let mut reference = state.reference.clone();
    if !state.reference_matches(&panel.spectrum.groups) {
        reference.densities.clear();
        reference.density_uncertainties.clear();
    }
    panel.reference = Some(reference);
    snapshot
}

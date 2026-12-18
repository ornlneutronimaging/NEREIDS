use super::*;
use crate::quantity as q;
/// Apply a [`ProjectSnapshot`] to [`AppState`], restoring the full session.
pub(super) fn state_from_snapshot(
    mut snap: ProjectSnapshot,
    state: &mut AppState,
    path: &Path,
) -> Result<(), nereids_io::error::IoError> {
    use nereids_io::project::settings::FitParameter;
    let recorded_ratio = super::recorded_ratio_fit(&snap);
    let compositions = snap.isotope_compositions()?;
    let calibration = snap
        .calibration
        .map(crate::project_calibration::load)
        .transpose()
        .map_err(|e| nereids_io::error::IoError::Hdf5Error(format!("calibration: {e}")))?;
    state.temperature_model = snap.temperature_model;
    state.before_calibration = None;
    state.kind_override = None;
    state.units = Default::default();
    state.units.answers = snap.supplied_units;
    state.map_changed = Ok(false);
    state.pixel_changed = Ok(false);
    state.calibration = calibration;
    state.calibration_report = snap.reports.calibration;
    state.unweighted = snap.unweighted;
    state.is_saving = false;
    state.counts_spatial = None;
    state.counts_pixel = None;
    state.spatial_result = None;
    state.pixel_fit_result = None;
    state.last_fit_feedback = None;
    state.preparation_error = None;
    state.normalized = None;
    state.energies = None;
    state.preview_image = None;
    state.tile_display.clear();
    state.sample_data = None;
    state.open_beam_data = None;
    state.open_beam_tof_axis = None;
    state.axis.values.clear();
    state.dead_pixels = None;
    state.file_dead_pixels = None;
    state.beam_dead_pixels = None;
    state.detected_dead_pixels = None;
    state.detected_total = None;
    state.fm_spectrum = None;
    state.fm_provenance = None;
    state.fm_per_isotope_spectra.clear();
    state.detect_results.clear();
    state.load_error = false;
    state.show_save_modal = false;
    state.save_data_mode = SaveDataMode::default();

    state.fitting_type = match snap.fitting_type.as_str() {
        "spatial" => Some(FittingType::Spatial),
        "single" => Some(FittingType::Single),
        _ => None,
    };
    state.data_type = match snap.data_type.as_str() {
        "events" => Some(DataType::Events),
        "pre_normalized" => Some(DataType::PreNormalized),
        "transmission" => Some(DataType::Transmission),
        _ => None,
    };

    state.uncertainties = None;
    state.results_tab = 0;
    state.map_cursor = None;
    state.selected_pixel = None;
    state.target = crate::guided::analyze::Selection::Pixel;
    state.nexus_metadata = None;
    state.nexus_probe_error = None;
    state.hdf5_tree = None;
    state.fm_isotope_entries.clear();
    state.fm_groups.clear();
    state.detect_trace_entries.clear();
    state.detect_matrix_entries.clear();
    state.detect_groups.clear();

    state.input_mode = if snap.input_mode.is_empty() {
        match (snap.data_type.as_str(), snap.hdf5_path.is_some()) {
            ("events", true) => InputMode::Hdf5Event,
            ("events", false) => InputMode::TiffPair,
            ("pre_normalized", _) => InputMode::TiffPair,
            ("transmission", _) => InputMode::TransmissionTiff,
            _ => InputMode::TiffPair,
        }
    } else {
        match snap.input_mode.as_str() {
            "transmission_tiff" => InputMode::TransmissionTiff,
            "hdf5_histogram" => InputMode::Hdf5Histogram,
            "hdf5_event" => InputMode::Hdf5Event,
            _ => InputMode::TiffPair,
        }
    };

    let mut geometry_notices = Vec::new();
    state.clear_event_window();
    if state.input_mode == InputMode::Hdf5Event && snap.event_height > 0 && snap.event_width > 0 {
        state.event_height = snap.event_height as usize;
        state.event_width = snap.event_width as usize;
    }
    if state.input_mode == InputMode::Hdf5Event && snap.event_n_bins > 0 {
        let params = nereids_io::nexus::EventBinningParams {
            n_bins: snap.event_n_bins as usize,
            tof_min_us: snap.event_tof_min_us,
            tof_max_us: snap.event_tof_max_us,
            height: state.event_height,
            width: state.event_width,
        };
        let entered = snap.event_window_entered
            || (params.n_bins, params.tof_min_us, params.tof_max_us) != (500, 1000., 20000.);
        if entered {
            state.event_n_bins = Some(params.n_bins as f64);
            state.event_tof_min_us = Some(params.tof_min_us);
            state.event_tof_max_us = Some(params.tof_max_us);
        } else {
            geometry_notices.push("The saved event window matches the old default. Enter the bins and times before binning again.".into());
        }
        if snap.sample_data.is_some()
            || snap.normalized.is_some()
            || snap.measured_edges_us.is_some()
        {
            state.applied_event_params = Some(params);
            state.applied_window_entered = entered;
        }
    }

    let saved_time = snap.transmission.time_zero_us;
    let saved_path = snap.transmission.flight_path_m;
    let length = saved_path.map_or(snap.flight_path_m, FitParameter::start);
    let time = saved_time.map_or(snap.delay_us, FitParameter::start);
    state.geometry = nereids_analysis::Geometry {
        flight_path_m: (length.is_finite() && length > 0.).then_some(length),
        time_zero_us: time.is_finite().then_some(time),
    };
    let geometry_changed =
        length != snap.flight_path_m || time.to_bits() != snap.delay_us.to_bits();

    state.endf_library =
        nereids_io::endf::EndfLibrary::from_name(&snap.endf_library).unwrap_or_default();

    let endf_cache: HashMap<String, ResonanceData> = snap.endf_cache.into_iter().collect();

    let n_iso = snap
        .isotope_z
        .len()
        .min(snap.isotope_a.len())
        .min(snap.isotope_symbol.len());
    state.isotope_entries = (0..n_iso)
        .map(|i| {
            let symbol = snap.isotope_symbol[i].clone();
            let rd = endf_cache.get(&symbol).cloned();
            let status = if rd.is_some() {
                EndfStatus::Loaded
            } else {
                EndfStatus::Pending
            };
            IsotopeEntry {
                z: snap.isotope_z[i],
                a: snap.isotope_a[i],
                symbol,
                initial_density: snap.isotope_density.get(i).copied().unwrap_or(0.0),
                resonance_data: rd.map(Arc::new),
                enabled: snap.isotope_enabled.get(i).copied().unwrap_or(true),
                endf_status: status,
            }
        })
        .collect();

    state.isotope_groups.clear();
    for (i, composition) in compositions.into_iter().enumerate() {
        let subset = composition.first().and_then(|m| m.subset.clone());
        let members = composition
            .into_iter()
            .map(|m: nereids_io::project::ProjectMember| {
                let rd = endf_cache.get(&m.symbol).cloned();
                GroupMemberState {
                    z: m.z.unwrap_or(snap.isotope_group_z[i]),
                    a: m.a,
                    symbol: m.symbol,
                    ratio: m.ratio,
                    endf_status: if rd.is_some() {
                        EndfStatus::Loaded
                    } else {
                        EndfStatus::Pending
                    },
                    resonance_data: rd.map(Arc::new),
                }
            })
            .collect();
        state.isotope_groups.push(IsotopeGroupEntry {
            subset,
            z: snap.isotope_group_z[i],
            name: snap.isotope_group_names[i].clone(),
            members,
            initial_density: snap.isotope_group_density[i],
            enabled: snap.isotope_group_enabled.get(i).copied().unwrap_or(true),
        });
    }

    for (symbol, data) in &endf_cache {
        let (z, a) = (data.isotope.z(), data.isotope.a());
        if crate::panel_settings::member(state, z, a).is_err() {
            state.isotope_entries.push(IsotopeEntry {
                z,
                a,
                symbol: symbol.clone(),
                initial_density: 0.,
                enabled: false,
                endf_status: EndfStatus::Loaded,
                resonance_data: Some(Arc::new(data.clone())),
            });
        }
    }

    state.fit_input = FitInput::from_source(state.input_mode);
    if recorded_ratio {
        geometry_notices.push(super::RATIO_REFIT.into());
    }
    state.counts_max_iterations = snap.max_iter as usize;
    state.temperature_k = snap.temperature_k;
    state.fit_temperature = snap.fit_temperature;
    state.temperature_bounds = snap.temperature_bounds;
    state.unconfirmed = snap.unconfirmed;
    state.fit_energy_scale = if saved_time.is_some() || saved_path.is_some() {
        [saved_time, saved_path]
            .iter()
            .any(|p| matches!(p, Some(FitParameter::Free { .. })))
    } else {
        snap.fit_energy_scale.unwrap_or(false)
    };
    state.fit_energy_range = snap.fit_energy_range;
    state.uncertainty_is_estimated = snap.uncertainty_is_estimated.unwrap_or(false);
    state.panels_initialized = true;
    let panel = match state.fit_input {
        FitInput::RawCounts => &mut snap.counts,
        FitInput::NormalizedTransmission => &mut snap.transmission,
    };
    state.unconfirmed.missing_reference |=
        panel.reference.is_none() && !panel.spectrum.groups.is_empty();
    state.reference = panel.reference.take().unwrap_or_default();
    state.reference_groups = panel.spectrum.groups.clone();
    state.transmission_settings = snap.transmission;
    crate::panel_settings::sync_geometry(
        &mut state.transmission_settings,
        state.fit_energy_scale,
        state.geometry,
    );
    for (name, unit, saved, current) in [
        (
            q::ORIGIN.name.to_lowercase(),
            q::ORIGIN.unit,
            saved_time,
            state.transmission_settings.time_zero_us,
        ),
        (
            q::PATH.name.to_lowercase(),
            q::PATH.unit,
            saved_path,
            state.transmission_settings.flight_path_m,
        ),
    ] {
        if matches!(saved, Some(FitParameter::Free { .. })) && saved != current {
            let message = match current {
                Some(FitParameter::Free {
                    lower: Some(lo),
                    upper: Some(hi),
                    ..
                }) => format!(
                    "Replaced custom {name} fit bounds with {} to {} {unit}.",
                    q::for_unit(unit).value(lo),
                    q::for_unit(unit).value(hi)
                ),
                _ => format!(
                    "Cleared {name} fit bounds because the {} is unset.",
                    q::PATH.name.to_lowercase()
                ),
            };
            geometry_notices.push(message);
        }
    }
    state.counts_settings = snap.counts;
    state.unconfirmed.missing_reference = state.unconfirmed_inputs().missing_reference;
    if state.unconfirmed.missing_reference {
        geometry_notices.push(AppState::REFERENCE_REQUIRED.into());
    }
    crate::panel_settings::apply(state);
    let exposure_notice = state.restore_exposure(
        snap.proton_charge_sample,
        snap.proton_charge_ob,
        snap.counts_charge_ratio_override,
        snap.exposure_entered,
    );
    if let Some(message) = exposure_notice {
        geometry_notices.push(message.into());
    }
    state.resolution_enabled = snap.resolution_enabled;
    let response_notice = state
        .response_missing()
        .then_some(AppState::RESPONSE_REQUIRED);
    if let Some(message) = response_notice {
        geometry_notices.push(message.into());
    }
    state.resolution_mode = match (snap.resolution_kind.as_str(), snap.tabulated_path) {
        ("moderator", _) => match &state.transmission_settings.instrument {
            Some(nereids_analysis::TransmissionInstrument::Moderator {
                shape,
                energy_bounds: [lo, hi],
                grid_shape: [ne, nt],
            }) => ResolutionMode::Moderator {
                shape: shape.map(|p| Some(p.start())),
                grid: (*lo, *hi, *ne, *nt),
                automatic: state.transmission_settings.automatic_moderator_grid,
                nearest: state.transmission_settings.extend_response_nearest,
            },
            _ => ResolutionMode::moderator(),
        },
        ("none", _) => ResolutionMode::default(),
        ("tabulated", Some(path)) => ResolutionMode::restore_table(state, path.into()),
        _ if (snap.delta_t_us, snap.delta_l_m) == (Some(0.), Some(0.)) => ResolutionMode::default(),
        _ => ResolutionMode::Gaussian {
            delta_t_us: snap.delta_t_us,
            delta_l_m: snap.delta_l_m,
        },
    };
    let regions = |rois: &[[u64; 4]]| {
        rois.iter()
            .map(|r| RoiSelection {
                y_start: r[0] as usize,
                y_end: r[1] as usize,
                x_start: r[2] as usize,
                x_end: r[3] as usize,
            })
            .collect()
    };
    state.rois = regions(&snap.rois);
    state.selected_roi = None;
    state.axis.unit = match snap.spectrum_unit.as_str() {
        "energy_ev" => SpectrumUnit::EnergyEv,
        _ => SpectrumUnit::TofMicroseconds,
    };
    state.axis.kind = match snap.spectrum_kind.as_str() {
        "bin_centers" => SpectrumValueKind::BinCenters,
        _ => SpectrumValueKind::BinEdges,
    };
    if let Some(edges) = snap.measured_edges_us {
        state.axis.values = edges;
    }

    state.rebin_factor = snap.rebin_factor as usize;
    state.rebin_applied = snap.rebin_applied;

    let mut missing = Vec::new();
    state.sample_path = snap.sample_path.map(|s| {
        let p = PathBuf::from(&s);
        if !p.exists() {
            missing.push(s);
        }
        p
    });
    state.open_beam_path = snap.open_beam_path.map(|s| {
        let p = PathBuf::from(&s);
        if !p.exists() {
            missing.push(s);
        }
        p
    });
    state.spectrum_path = snap.spectrum_path.map(|s| {
        let p = PathBuf::from(&s);
        if !p.exists() {
            missing.push(s);
        }
        p
    });
    state.hdf5_path = snap.hdf5_path.map(|s| {
        let p = PathBuf::from(&s);
        if !p.exists() {
            missing.push(s);
        }
        p
    });
    state.hdf5_ob_path = snap.hdf5_ob_path.map(|s| {
        let p = PathBuf::from(&s);
        if !p.exists() {
            missing.push(s);
        }
        p
    });

    if snap.data_mode == "embedded" {
        if let Some(data) = snap.sample_data {
            state.sample_data = Some(Arc::new(data));
        }
        if let Some(data) = snap.open_beam_data {
            state.open_beam_data = Some(Arc::new(data));
        }
        if let Some(data) = snap.spectrum_values {
            state.axis.values = data;
            if state.open_beam_data.is_some() && state.axis.unit == SpectrumUnit::TofMicroseconds {
                state.open_beam_tof_axis = state.spectrum_values().cloned().map(Arc::new);
            }
        }
        state.last_save_mode = SaveDataMode::Embedded;
    } else {
        state.last_save_mode = SaveDataMode::Linked;
    }

    if snap.normalized.is_none() && state.input_mode == InputMode::TransmissionTiff {
        state.uncertainties = snap.normalized_uncertainty.take().map(Arc::new);
    }
    if let Some(transmission) = snap.normalized {
        let shape = transmission.raw_dim();

        let uncertainty = snap
            .normalized_uncertainty
            .unwrap_or_else(|| ndarray::Array3::zeros(shape));
        state.normalized = Some(Arc::new(NormalizedData {
            transmission: transmission.into(),
            uncertainty: uncertainty.into(),
        }));
    }
    state.energies = snap.energies;
    if state.axis.unit == SpectrumUnit::TofMicroseconds
        && let Some(energies) = &mut state.energies
        && energies.first() < energies.last()
    {
        energies.reverse();
    }

    if geometry_changed
        && state.axis.unit == SpectrumUnit::TofMicroseconds
        && state.spectrum_values().is_some()
        && let Some(norm) = &state.normalized
    {
        match crate::guided::normalize::compute_energies(state, norm.transmission.dim().0) {
            Ok(energies) => state.energies = Some(energies),
            Err(message) => {
                state.energies = None;
                geometry_notices.push(message.to_string());
            }
        }
    }

    let mut mask_notices: Vec<String> = Vec::new();
    let expected_dims = state
        .normalized
        .as_ref()
        .map(|n| n.transmission.dim())
        .or_else(|| state.sample_data.as_ref().map(|s| s.dim()));
    let mut detected = snap.detected_dead_pixels;
    if let Some((_, h, w)) = expected_dims {
        let dims = (h, w);
        if let Some(ref m) = detected
            && m.dim() != dims
        {
            mask_notices.push(format!(
                "restored detected pixel mask {} does not match the \
                 restored detector geometry {}; detected mask \
                 dropped",
                q::dimensions(m.shape()),
                q::dimensions(&[dims.0, dims.1])
            ));
            detected = None;
        }
    }
    (state.file_dead_pixels, state.beam_dead_pixels) = (snap.dead_pixels, snap.beam_dead_pixels);
    state.detect_pixels = snap.detect_pixels.unwrap_or(state.detect_pixels);
    state.set_detected_dead_pixels(detected)?;

    let mut detected_count = None;
    let detected_drift: Option<String> = match (&state.detected_dead_pixels, &state.sample_data) {
        (Some(persisted), Some(sample)) => {
            let ob = state.open_beam_data.as_deref();
            let stacks = match state.input_mode {
                InputMode::TransmissionTiff => None,
                InputMode::TiffPair => ob.map(|o| (sample.as_ref(), Some(o))),
                InputMode::Hdf5Histogram | InputMode::Hdf5Event => Some((sample.as_ref(), ob)),
            };
            stacks.and_then(|(s, o)| {
                match nereids_analysis::detected_mask(s, o, state.detect_pixels) {
                    Ok(fresh) if fresh.dim() == persisted.dim() => {
                        detected_count = Some(state.detected_count());
                        let n_diff = fresh
                            .iter()
                            .zip(persisted.iter())
                            .filter(|(f, p)| f != p)
                            .count();
                        (n_diff > 0).then(|| {
                            format!(
                                "recomputed dead/hot detection on the restored raw stacks \
                                 differs from the saved detected mask at {n_diff} pixel(s); \
                                 saved mask kept active — re-run normalization to adopt \
                                 the fresh detection"
                            )
                        })
                    }
                    Ok(fresh) => Some(format!(
                        "recomputed dead/hot detection is {} but the saved detected \
                         mask is {}; saved mask kept active",
                        q::dimensions(fresh.shape()),
                        q::dimensions(persisted.shape())
                    )),
                    Err(e) => Some(format!(
                        "dead/hot detection drift check failed ({e}); saved detected \
                         mask kept active"
                    )),
                }
            })
        }
        _ => None,
    };

    if let Some(density_maps) = snap.density_maps {
        let n_maps = density_maps.len();
        let uncertainty_maps = snap.uncertainty_maps.unwrap_or_else(|| {
            density_maps
                .iter()
                .map(|m| ndarray::Array2::zeros(m.raw_dim()))
                .collect()
        });
        let chi_squared_map = snap.chi_squared_map.unwrap_or_else(|| {
            ndarray::Array2::from_elem(density_maps.first().map_or((0, 0), |m| m.dim()), f64::NAN)
        });
        let (converged_map, n_converged, n_total) = crate::fit_display::legacy_counts(
            density_maps.first(),
            snap.converged_map,
            snap.n_converged,
            snap.n_failed,
            snap.n_total,
        );
        let result = MapDisplay {
            rois: regions(snap.reports.map_rois.as_deref().unwrap_or(&snap.rois)),
            metric: snap.saved_map_metric,
            report: None,
            notes: Default::default(),
            error_summary: nereids_analysis::ErrorSummary {
                lines: vec!["Pixel error checks not evaluated.".into()],
                ..Default::default()
            },
            pixel_counts: None,
            density_maps,
            uncertainty_maps,
            chi_squared_map,
            n_converged,
            converged_map,
            grid: Default::default(),
            termination_map: Default::default(),
            temperature_map: snap.temperature_map,
            temperature_uncertainty_map: snap.temperature_uncertainty_map,
            isotope_labels: snap.result_isotope_labels.unwrap_or_else(|| {
                state
                    .isotope_entries
                    .iter()
                    .filter(|e| e.enabled && e.resonance_data.is_some())
                    .map(|e| e.symbol.clone())
                    .collect()
            }),
            anorm_map: snap.anorm_map,
            background_maps: snap.background_maps,
            energy_scale_flight_path_m: None,
            baseline_global: snap.baseline_global,
            baseline_e_ref_ev: snap.baseline_e_ref_ev,
            baseline_maps: snap.baseline_maps.clone(),
            warnings: Vec::new(),
            n_total,
            n_failed: snap.n_failed,
        };
        state.init_tile_display(n_maps);
        state.spatial_result = Some(Arc::new(result));
    }

    if let Some(densities) = snap.single_fit_densities {
        let uncertainties = snap.single_fit_uncertainties;
        let result = crate::fit_display::SpectrumDisplay {
            metric: snap.saved_metric,
            report: None,
            densities,
            uncertainties,
            reduced_chi_squared: snap.single_fit_chi_squared.unwrap_or(f64::NAN),
            converged: snap.single_fit_converged.unwrap_or(false),
            iterations: snap.single_fit_iterations.unwrap_or(0),
            grid: None,
            termination: None,
            temperature_k: snap.single_fit_temperature,
            temperature_k_unc: snap.single_fit_temperature_unc,
            anorm: snap.single_fit_anorm.unwrap_or(1.0),
            background: snap.single_fit_background.unwrap_or([0.0, 0.0, 0.0]),

            energy_scale_flight_path_m: None,

            baseline: snap.single_fit_baseline,
            baseline_e_ref_ev: snap.single_fit_baseline_e_ref_ev,
            warnings: Vec::new(),
        };

        if let Some(ref labels) = snap.single_fit_labels {
            let fb_densities: Vec<(String, f64)> = labels
                .iter()
                .zip(result.densities.iter())
                .map(|(s, &d)| (s.clone(), d))
                .collect();
            let summary = crate::guided::result_widgets::saved_summary(
                result.metric,
                result.converged,
                snap.single_fit_chi_squared,
            );
            state.last_fit_feedback = Some(FitFeedback {
                success: result.converged,
                summary,
                densities: fb_densities,
                temperature_k: result.temperature_k,

                warnings: result.warnings.clone(),
            });
        }
        state.selected_pixel = snap.single_fit_pixel;
        state.pixel_fit_result = Some(result);
    }

    let fit_path = match state.fit_input {
        FitInput::RawCounts => nereids_analysis::FitPath::Counts,
        FitInput::NormalizedTransmission => nereids_analysis::FitPath::Transmission,
    };
    let settings = crate::panel_settings::settings(state, fit_path);
    let exposure = state
        .exposure()
        .map(nereids_analysis::RecordedExposure::from);
    let geometry = state.geometry;
    let library = library_name(state.endf_library);
    let changed = |source: &nereids_analysis::Provenance| -> Result<bool, String> {
        let settings = settings.as_ref().map_err(ToString::to_string)?;
        let exposure_changed = match source.exposure {
            Some(e) => e != *exposure.as_ref().map_err(|e| e.to_string())?,
            None => false,
        };
        Ok(!crate::edits::same_fit_settings(&source.settings, settings)
            || geometry != source.geometry
            || source.endf_library.as_deref().is_some_and(|s| s != library)
            || detected_count.is_some_and(|count| count != source.detected_count)
            || exposure_changed)
    };
    if let Some(map) = snap.reports.map {
        state.map_changed = changed(&map.provenance);
        let (mut view, counts) = MapDisplay::from_report(map);
        view.rois = regions(snap.reports.map_rois.as_deref().unwrap_or(&snap.rois));
        state.init_tile_display(view.density_count());
        state.spatial_result = Some(Arc::new(view));
        state.counts_spatial = counts;
    }
    if let Some(fit) = snap.reports.fit {
        state.pixel_changed = changed(&fit.provenance);
        match &fit.selection {
            nereids_analysis::Selection::Pixel(y, x) => {
                state.selected_pixel = Some((*y, *x));
                state.selected_roi = None;
            }
            nereids_analysis::Selection::Region(rects) => {
                state.selected_roi = rects.first().and_then(|r| {
                    state.rois.iter().position(|live| {
                        (live.y_start, live.y_end, live.x_start, live.x_end)
                            == (r.y_start, r.y_end, r.x_start, r.x_end)
                    })
                });
                state.target = crate::guided::analyze::Selection::Region;
            }
            nereids_analysis::Selection::Map(_) => {}
        }
        state.counts_pixel = fit.counts.clone();
        state.pixel_fit_result = Some(crate::fit_display::SpectrumDisplay::from_report(fit));
    }
    if let Some(saved) = snap.reports.inputs.as_ref() {
        state.selected_pixel = saved.selected_pixel;
        state.uncertainty_revision = saved.uncertainty_revision;
    }
    crate::edits::restored(state, snap.reports.inputs.as_ref(), settings.as_ref().ok());
    state.sources = snap.sources;
    state.restore_pulse_links();
    state.provenance_log = snap
        .provenance
        .iter()
        .map(|(ts, kind_str, msg)| {
            let kind = match kind_str.as_str() {
                "DataLoaded" => ProvenanceEventKind::DataLoaded,
                "Normalized" => ProvenanceEventKind::Normalized,
                "AnalysisRun" => ProvenanceEventKind::AnalysisRun,
                "Exported" => ProvenanceEventKind::Exported,
                "ProjectSaved" => ProvenanceEventKind::ProjectSaved,
                "ProjectLoaded" => ProvenanceEventKind::ProjectLoaded,
                _ => ProvenanceEventKind::ConfigChanged,
            };
            let timestamp = parse_timestamp(ts);
            ProvenanceEvent {
                timestamp,
                kind,
                message: msg.clone(),
            }
        })
        .collect();

    state.project_file_path = Some(path.to_path_buf());
    state.reference_source = state.measurement();

    let unnormalized_counts = matches!(
        state.input_mode,
        InputMode::Hdf5Event | InputMode::Hdf5Histogram
    ) && state.normalized.is_some()
        && state.open_beam_data.is_none()
        && (state.sample_data.is_some()
            || state.uncertainty_is_estimated && state.hdf5_ob_path.is_none());
    if unnormalized_counts {
        state.normalized = None;
        state.clear_analyze_downstream();
        state.uncertainty_is_estimated = false;
    }

    state.guided_step = if state.has_results() {
        GuidedStep::Results
    } else if state.normalized.is_some() && state.energies.is_some() {
        GuidedStep::Analyze
    } else if crate::guided::load::has_required_data(state) {
        GuidedStep::Configure
    } else {
        GuidedStep::Load
    };
    if state.guided_step == GuidedStep::Load
        && let Some(source) = &state.hdf5_path
    {
        match nereids_io::nexus::probe_nexus(source) {
            Ok(metadata) => state.nexus_metadata = Some(metadata),
            Err(error) => state.nexus_probe_error = Some(format!("Probe failed: {error}")),
        }
    }
    state.file_geometry = state.geometry;
    let offset = state.restore_offset(snap.offset_subtracted);
    state.project_upgrade = snap.schema_version != nereids_io::project::PROJECT_SCHEMA_VERSION;
    geometry_notices.extend(offset.map(String::from));
    let mut status = geometry_notices.join(" ");
    if !status.is_empty() {
        status.push(' ');
    }
    status.push_str(&format!("Project loaded from {}", path.display()));
    if unnormalized_counts {
        status.push_str(q::OPEN_BEAM_REQUIRED);
    }
    if !missing.is_empty() {
        status.push_str(&format!(" (missing files: {})", missing.join(", ")));
    }
    for msg in mask_notices
        .iter()
        .chain(&snap.endf_cache_notices)
        .chain(&snap.load_notice)
    {
        status.push_str(&format!(" — WARNING: {msg}"));
    }
    if let Some(ref msg) = detected_drift {
        status.push_str(&format!(" — WARNING: {msg}"));
    }
    let warning = unnormalized_counts
        || !geometry_notices.is_empty()
        || !missing.is_empty()
        || !mask_notices.is_empty()
        || !snap.endf_cache_notices.is_empty()
        || snap.load_notice.is_some()
        || detected_drift.is_some();
    if warning {
        state.notices.warn(
            response_notice
                .or(exposure_notice)
                .unwrap_or(crate::notice::operation::PROJECT_WARNING),
            status,
            crate::notice::Action::Review,
        );
    } else {
        state.notices.info(status);
    }

    state.archived_checks = None;
    state.cached_session = None;
    state.clear_dirty();

    state.log_provenance(
        ProvenanceEventKind::ProjectLoaded,
        format!("Loaded from {}", path.display()),
    );
    for msg in &mask_notices {
        state.log_provenance(
            ProvenanceEventKind::ConfigChanged,
            format!("Pixel-mask restore: {msg}"),
        );
    }
    if let Some(ref msg) = detected_drift {
        state.log_provenance(
            ProvenanceEventKind::ProjectLoaded,
            format!("Detected-mask drift: {msg}"),
        );
    }
    Ok(())
}

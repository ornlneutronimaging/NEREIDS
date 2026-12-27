use super::*;
use ndarray::{Array2, Array3};
use nereids_analysis::load_project;
use nereids_io::project::{save_project, save_project_with_data};

fn pixel(y: usize, x: usize) -> Array2<bool> {
    Array2::from_shape_fn((3, 3), |coord| coord == (y, x))
}

fn sample() -> Array3<f64> {
    let mut data = Array3::from_elem((1, 3, 3), 100.);
    data[[0, 1, 1]] = 65535.;
    data
}

fn saved_masks(input_mode: InputMode, detected: Array2<bool>) -> AppState {
    let mut state = AppState {
        input_mode,
        file_dead_pixels: Some(pixel(0, 0)),
        ..Default::default()
    };
    assert!(state.set_detected_dead_pixels(Some(detected)).is_none());
    state
}

fn reopen(snap: &ProjectSnapshot, sample: Option<&Array3<f64>>) -> AppState {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("mask.nrd.h5");
    if let Some(sample) = sample {
        let data = EmbeddedData {
            sample: Some(sample),
            open_beam: None,
            spectrum: None,
        };
        save_project_with_data(&path, snap, Some(&data)).unwrap();
    } else {
        save_project(&path, snap).unwrap();
    }
    let mut restored = AppState::default();
    state_from_snapshot(load_project(&path).unwrap(), &mut restored, &path).unwrap();
    restored
}

fn recorded(state: &AppState, words: &[&str]) -> bool {
    state
        .provenance_log
        .iter()
        .any(|event| words.iter().all(|w| event.message.contains(w)))
}

#[test]
fn test_snapshot_persists_split_mask_components_no_growth_across_cycles() {
    let declared = pixel(0, 0);
    let detected = pixel(1, 1);
    let state = saved_masks(InputMode::TiffPair, detected.clone());
    let combined = &declared | &detected;
    assert_eq!(state.dead_pixels.as_ref().unwrap(), &combined);
    let snap = snapshot_from_state(&state);
    assert_eq!(snap.dead_pixels.as_ref().unwrap(), &declared);
    assert_eq!(snap.detected_dead_pixels.as_ref().unwrap(), &detected);
    let mut restored = AppState::default();
    state_from_snapshot(snap, &mut restored, Path::new("/nonexistent/p.nrd.h5")).unwrap();
    assert_eq!(restored.file_dead_pixels.as_ref().unwrap(), &declared);
    assert_eq!(restored.detected_dead_pixels.as_ref().unwrap(), &detected);
    assert_eq!(restored.dead_pixels.as_ref().unwrap(), &combined);
    assert!(
        restored
            .set_detected_dead_pixels(Some(detected.clone()))
            .is_none()
    );
    let snap2 = snapshot_from_state(&restored);
    assert_eq!(snap2.dead_pixels.unwrap(), declared);
    assert_eq!(snap2.detected_dead_pixels.unwrap(), detected);
}

fn check_active_mask(state: &AppState) {
    let restored = reopen(&snapshot_from_state(state), state.sample_data.as_deref());
    assert_eq!(restored.sample_data.is_some(), state.sample_data.is_some());
    assert!(state.rois.is_empty() && restored.rois.is_empty());
    assert_eq!(
        restored.dead_pixels.as_ref().unwrap(),
        state.dead_pixels.as_ref().unwrap()
    );
    assert!(!restored.notices.latest.detail.contains("WARNING"));
    assert!(!recorded(&restored, &["drift"]));
}

#[test]
fn test_save_restore_refit_active_mask_without_raw_stacks() {
    check_active_mask(&saved_masks(InputMode::Hdf5Histogram, pixel(1, 1)));
}

#[test]
fn test_save_restore_refit_active_mask_with_raw_stacks() {
    let data = sample();
    let detected = nereids_io::reduce::detect_bad_pixels(
        &data,
        None,
        Some(nereids_io::reduce::HOT_PIXEL_K_MAD),
    )
    .unwrap();
    assert!(detected[[1, 1]], "fixture must detect the railed pixel");
    let mut state = saved_masks(InputMode::Hdf5Histogram, detected);
    state.sample_data = Some(Arc::new(data));
    check_active_mask(&state);
}

#[test]
fn test_restore_with_raw_stacks_warns_on_detection_drift_keeps_saved_mask() {
    let sample = sample();
    let stale_detected = pixel(0, 2);
    let mut state = AppState {
        input_mode: InputMode::Hdf5Histogram,
        sample_data: Some(Arc::new(sample.clone())),
        ..AppState::default()
    };
    assert!(
        state
            .set_detected_dead_pixels(Some(stale_detected.clone()))
            .is_none()
    );
    state.normalized = Some(Arc::new(NormalizedData {
        transmission: sample.clone().into(),
        uncertainty: Array3::ones(sample.dim()).into(),
    }));
    state.uncertainty_is_estimated = true;
    assert!(state.rois.is_empty());
    let restored = reopen(&snapshot_from_state(&state), Some(&sample));
    assert!(restored.normalized.is_none());
    assert!(restored.rois.is_empty());
    assert_eq!(
        restored.dead_pixels.as_ref().unwrap(),
        state.dead_pixels.as_ref().unwrap()
    );
    assert_eq!(restored.detected_dead_pixels.unwrap(), stale_detected);
    let detail = &restored.notices.latest.detail;
    assert!(detail.contains("open beam is required"));
    assert!(
        detail.contains("WARNING") && detail.contains("2 pixel(s)"),
        "status must surface the drift: {detail}"
    );
    assert!(
        restored
            .provenance_log
            .iter()
            .any(|e| e.message.contains("Detected-mask drift")),
        "provenance must record the drift"
    );
}

#[test]
fn test_restore_mismatched_mask_pair_drop_notice_survives_provenance_replacement() {
    let mut snap = snapshot_from_state(&AppState::default());

    snap.dead_pixels = Some(Array2::from_elem((4, 4), true));
    let mut detected = Array2::from_elem((2, 2), false);
    detected[[0, 0]] = true;
    snap.detected_dead_pixels = Some(detected.clone());

    snap.provenance = vec![(
        "2026-07-04 00:00:00 UTC".into(),
        "ProjectSaved".into(),
        "saved in an earlier session".into(),
    )];

    let restored = reopen(&snap, None);
    assert!(restored.rois.is_empty());
    assert_eq!(restored.dead_pixels.as_ref().unwrap(), &detected);
    assert!(
        recorded(&restored, &["4 × 4", "2 × 2"]),
        "final provenance log must carry the declared-mask drop"
    );
    assert!(
        recorded(&restored, &["saved in an earlier session"]),
        "snapshot provenance must have replaced the session log"
    );
    let detail = &restored.notices.latest.detail;
    assert!(
        detail.contains("WARNING") && detail.contains("4 × 4") && detail.contains("2 × 2"),
        "status must surface the drop: {detail}"
    );
}

#[test]
fn test_restore_drops_wrong_geometry_detected_component_with_notice() {
    let declared = pixel(0, 0);
    let mut snap = snapshot_from_state(&AppState::default());
    snap.normalized = Some(Array3::from_elem((1, 3, 3), 0.5));
    snap.dead_pixels = Some(declared.clone());

    snap.detected_dead_pixels = Some(Array2::from_elem((2, 2), true));

    let restored = reopen(&snap, None);
    assert!(restored.detected_dead_pixels.is_none());
    assert_eq!(restored.file_dead_pixels.as_ref().unwrap(), &declared);
    assert!(restored.rois.is_empty());
    let mask = restored.dead_pixels.as_ref().unwrap();
    assert_eq!(mask, &declared);
    let shape = restored.normalized.as_ref().unwrap().transmission.shape();
    assert_eq!(mask.shape(), &shape[1..]);
    let detail = &restored.notices.latest.detail;
    assert!(
        detail.contains("WARNING") && detail.contains("detected mask"),
        "status must surface the drop: {detail}"
    );
    assert!(
        recorded(&restored, &["detected mask", "dropped"]),
        "provenance must record the drop"
    );
}

#[test]
fn test_restore_drops_both_wrong_geometry_mask_components() {
    let mut snap = snapshot_from_state(&AppState::default());
    snap.normalized = Some(Array3::from_elem((1, 3, 3), 0.5));
    snap.dead_pixels = Some(Array2::from_elem((4, 4), true));
    snap.detected_dead_pixels = Some(Array2::from_elem((2, 2), true));

    let restored = reopen(&snap, None);
    assert!(restored.file_dead_pixels.is_none());
    assert!(restored.detected_dead_pixels.is_none());
    assert!(restored.dead_pixels.is_none());

    assert!(
        restored.notices.latest.detail.contains("declared mask")
            && restored.notices.latest.detail.contains("detected mask"),
        "status must surface both drops: {}",
        restored.notices.latest.detail
    );
    assert_eq!(
        restored
            .provenance_log
            .iter()
            .filter(|e| e.message.contains("Pixel-mask restore:"))
            .count(),
        2,
        "one provenance entry per dropped component"
    );
}

#[test]
fn independent_panel_settings_and_session_calibration() {
    use nereids_core::units::EnergyScale;
    use nereids_io::project::settings::FitParameter;
    use nereids_physics::calibration::{Calibration, CalibrationRole};
    use nereids_physics::resolution::{GaussianParams, Resolution};
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("session.h5");
    let mut state = AppState::default();
    state.set_fit_input(FitInput::NormalizedTransmission);
    state.transmission_settings.spectrum.groups = vec![nereids_io::project::settings::FitGroup {
        subset: None,
        name: "Reference".into(),
        members: vec![(26, 56, 0.25), (74, 182, 0.75)],
        density: FitParameter::Fixed(0.2),
    }];
    crate::panel_settings::apply(&mut state);
    state.temperature_k = Some(318.);
    state.normalization_reference_ev = Some(3.);
    state.set_fit_input(FitInput::RawCounts);
    state.temperature_k = Some(357.);
    state.normalization_reference_ev = Some(12.);
    state.axis.unit = SpectrumUnit::TofMicroseconds;
    state.axis.kind = SpectrumValueKind::BinEdges;
    state.axis.values = vec![10., 14., 21.];
    let mut cal = Calibration::new(
        EnergyScale {
            t0_us: 2.,
            flight_path_m: 24.,
        },
        Resolution::Gaussian(GaussianParams::new(24., 3., 0.01, 0.).unwrap()),
    );
    cal.covariance_roles.push(CalibrationRole::TimeZero);
    cal.values.push(2.);
    cal.active_bounds.push(None);
    cal.covariance.push(vec![Some(0.25)]);
    state.calibration = Some(cal);
    state.proton_charge_sample = Some(1.);
    state.proton_charge_ob = Some(1.);
    save_project(&path, &snapshot_from_state(&state)).unwrap();
    let external = dir.path().join("external.h5");
    let fixture = crate::walkthrough::copy_fixture(dir.path(), "single-pixel.h5");
    let mut snapshot = load_project(&fixture).unwrap();
    use nereids_core::types::{IsotopeGroup, SubsetMode};
    let natural = IsotopeGroup::subset(26, &[56], SubsetMode::Natural).unwrap();
    let rescaled = IsotopeGroup::subset(26, &[56], SubsetMode::Renormalized).unwrap();
    snapshot.counts.spectrum.groups[0].subset = natural.subset_info().cloned();
    snapshot.transmission.spectrum.groups[0].subset = rescaled.subset_info().cloned();
    let mut direct = load_project(&fixture).unwrap();
    direct.input_mode = "transmission_tiff".into();
    direct.fit_input = "raw_counts".into();
    for mode in ["linked", "embedded"] {
        direct.data_mode = mode.into();
        assert_eq!(
            reopen(&direct, None).fit_input,
            FitInput::NormalizedTransmission
        );
    }
    snapshot.resolution_kind = "gaussian".into();
    snapshot.resolution_enabled = true;
    snapshot.delta_t_us = Some(0.);
    snapshot.delta_l_m = Some(0.);
    snapshot.flight_path_m = 0.;
    snapshot.delay_us = 0.;
    snapshot.transmission.time_zero_us = Some(FitParameter::Fixed(4.));
    for (path_setting, fit) in [
        (FitParameter::Fixed(20.), false),
        (
            FitParameter::Free {
                start: 20.,
                lower: Some(5.),
                upper: Some(90.),
            },
            true,
        ),
    ] {
        let (t, density) = if fit { (293.6, 1e-3) } else { (312., 0.08) };
        snapshot.counts.spectrum.temperature = Some(FitParameter::Fixed(t));
        snapshot.counts.spectrum.groups[0].density = FitParameter::Fixed(density);
        snapshot.transmission.flight_path_m = Some(path_setting);
        snapshot.fit_input = "raw_counts".into();
        snapshot.single_fit_densities = Some(vec![0.001]);
        snapshot.single_fit_labels = Some(vec!["Reference".into()]);
        snapshot.single_fit_chi_squared = Some(1.);
        snapshot.single_fit_converged = Some(true);
        snapshot.uncertainty_is_estimated = Some(true);
        nereids_io::project::save_project_with_data(
            &external,
            &snapshot,
            Some(&EmbeddedData {
                sample: snapshot.sample_data.as_ref(),
                open_beam: snapshot.open_beam_data.as_ref(),
                spectrum: snapshot.spectrum_values.as_deref(),
            }),
        )
        .unwrap();
        hdf5::File::open_rw(&external)
            .unwrap()
            .unlink("config/temperature_entered")
            .unwrap();
        let mut loaded = AppState::default();
        state_from_snapshot(load_project(&external).unwrap(), &mut loaded, &external).unwrap();
        assert!(loaded.exposure().is_err());
        assert_eq!(loaded.temperature_k, (!fit).then_some(t));
        assert_eq!(
            loaded.counts_settings.spectrum.groups[0].density.start(),
            density
        );
        assert_eq!(loaded.reference, Default::default());
        assert!(
            loaded
                .notices
                .latest
                .detail
                .contains(AppState::REFERENCE_REQUIRED)
        );
        let summary = &loaded.last_fit_feedback.as_ref().unwrap().summary;
        assert!(
            summary == "Fit quality · χ² per degree of freedom 1",
            "{summary}"
        );
        assert_eq!(
            (
                loaded.geometry.time_zero_us.unwrap_or(f64::NAN),
                loaded.geometry.flight_path_m.unwrap_or_default()
            ),
            (4., 20.)
        );
        assert_eq!(loaded.fit_energy_scale, fit);
        assert_eq!(loaded.resolution_mode, ResolutionMode::default());
        for (panel, info, density) in [
            (
                FitInput::NormalizedTransmission,
                rescaled.subset_info(),
                0.4,
            ),
            (
                FitInput::RawCounts,
                natural.subset_info(),
                density * 0.91754,
            ),
        ] {
            loaded.set_fit_input(panel);
            crate::guided::forward_model::copy_config_to_fm(&mut loaded);
            crate::guided::tool_groups::copy_config_to_detect_matrix(&mut loaded);
            for groups in [&loaded.fm_groups, &loaded.detect_groups] {
                assert_eq!(groups[0].subset.as_ref(), info);
                let total: f64 = crate::guided::tool_groups::materials(groups)
                    .map(|m| m.2)
                    .sum();
                assert!((total - density).abs() < 1e-14);
            }
        }
        crate::guided::forward_model::push_fm_to_config(&mut loaded);
        let saved = snapshot_from_state(&loaded);
        assert_eq!(
            saved.counts.spectrum.groups[0].subset.as_ref(),
            natural.subset_info()
        );
        assert_eq!(
            saved.transmission.spectrum.groups[0].subset.as_ref(),
            rescaled.subset_info()
        );
        let mut counts_only = load_project(&external).unwrap();
        counts_only.transmission.spectrum.groups.clear();
        counts_only.counts.spectrum.groups[0].density = FitParameter::Fixed(0.4);
        let mut disabled = AppState::default();
        state_from_snapshot(counts_only, &mut disabled, &external).unwrap();
        disabled.input_mode = InputMode::TransmissionTiff;
        disabled.set_fit_input(FitInput::NormalizedTransmission);
        assert!(!disabled.isotope_groups[0].enabled);
        let path = dir.path().join("disabled.h5");
        save_project(&path, &snapshot_from_state(&disabled)).unwrap();
        let mut enabled = AppState::default();
        let mut restored = load_project(&path).unwrap();
        let valid = restored.isotope_group_members_json[0].clone();
        let members: serde_json::Value = serde_json::from_str(&valid).unwrap();
        for fraction in [-2., 0., 5., 0.9] {
            let mut invalid = members.clone();
            invalid[0]["subset"]["retained_fraction"] = fraction.into();
            restored.isotope_group_members_json[0] = invalid.to_string();
            assert!(
                restored
                    .isotope_compositions()
                    .err()
                    .unwrap()
                    .to_string()
                    .contains("subset")
            );
        }
        let pair = IsotopeGroup::subset(26, &[54, 57], SubsetMode::Natural).unwrap();
        let mut swapped = serde_json::json!([
            {"symbol":"Fe", "a":54, "ratio":0.05845/0.07964, "subset":pair.subset_info()},
            {"symbol":"Fe", "a":57, "ratio":0.02119/0.07964}
        ]);
        restored.isotope_group_members_json[0] = swapped.to_string();
        restored.isotope_compositions().unwrap();
        swapped[0]["ratio"] = (0.02119 / 0.07964).into();
        swapped[1]["ratio"] = (0.05845 / 0.07964).into();
        restored.isotope_group_members_json[0] = swapped.to_string();
        let err = restored.isotope_compositions().err().unwrap();
        assert!(err.to_string().contains("subset"), "{err}");
        let mut misplaced = members.clone();
        misplaced.as_array_mut().unwrap().push(members[0].clone());
        misplaced[0].as_object_mut().unwrap().remove("subset");
        restored.isotope_group_members_json[0] = misplaced.to_string();
        assert!(
            restored
                .isotope_compositions()
                .err()
                .unwrap()
                .to_string()
                .contains("first member")
        );
        restored.isotope_group_members_json[0] = valid;
        state_from_snapshot(restored, &mut enabled, &path).unwrap();
        assert!(!enabled.isotope_groups[0].enabled);
        enabled.isotope_groups[0].enabled = true;
        crate::guided::forward_model::copy_config_to_fm(&mut enabled);
        let total: f64 = crate::guided::tool_groups::materials(&enabled.fm_groups)
            .map(|m| m.2)
            .sum();
        assert!((total - 0.367016).abs() < 1e-14, "{total}");
        loaded.reference_groups = crate::panel_settings::counts(&loaded).spectrum.groups;
        loaded.reference.temperature_k = Some(t);
        loaded.reference.densities = vec![Some(density)];
        let reference_file = dir.path().join("reference.h5");
        save_project(&reference_file, &snapshot_from_state(&loaded)).unwrap();
        let mut reopened = AppState::default();
        state_from_snapshot(
            load_project(&reference_file).unwrap(),
            &mut reopened,
            &reference_file,
        )
        .unwrap();
        assert_eq!(reopened.reference, loaded.reference);
        assert!(reopened.reference_matches(&loaded.reference_groups));
        let cache = crate::state::SessionCache::from_state(&loaded).unwrap();
        assert_eq!(
            cache.isotope_groups[0].subset.as_ref(),
            natural.subset_info()
        );
        let saved = serde_json::to_value(&cache).unwrap();
        for pointer in [
            "/isotope_groups/0/members/0/ratio",
            "/isotope_groups/0/subset/retained_fraction",
            "/panels/0/spectrum/groups/0/subset/retained_fraction",
            "/panels/1/spectrum/groups/0/subset/retained_fraction",
        ] {
            let mut invalid = saved.clone();
            *invalid.pointer_mut(pointer).unwrap() = (-2.).into();
            let err = serde_json::from_value::<crate::state::SessionCache>(invalid).unwrap_err();
            assert!(err.to_string().contains("subset"), "{err}");
        }
        let mut incomplete = saved.clone();
        incomplete["isotope_groups"][0]["subset"]["omitted"]
            .as_array_mut()
            .unwrap()
            .pop()
            .unwrap();
        let err = serde_json::from_value::<crate::state::SessionCache>(incomplete).unwrap_err();
        assert!(err.to_string().contains("subset"), "{err}");
        let mut current = crate::state::resume_session(&cache);
        assert_eq!(current.reference, loaded.reference);
        assert!(current.reference_matches(&loaded.reference_groups));
        current.set_fit_input(FitInput::NormalizedTransmission);
        assert_eq!(current.reference, Default::default());
        let snapshot = snapshot_from_state(&current);
        assert_eq!(snapshot.counts.reference.as_ref(), Some(&loaded.reference));
        assert_eq!(snapshot.transmission.reference, Some(Default::default()));
        assert_eq!(
            current.reference_groups,
            current.transmission_settings.spectrum.groups
        );
        assert_eq!(
            current.isotope_groups[0].subset.as_ref(),
            rescaled.subset_info()
        );
        current.set_fit_input(FitInput::RawCounts);
        assert_eq!(current.reference, loaded.reference);
        assert_eq!(current.reference_groups, loaded.reference_groups);
        assert_eq!(
            current.isotope_groups[0].subset.as_ref(),
            natural.subset_info()
        );
        loaded.set_fit_input(FitInput::NormalizedTransmission);
        crate::guided::forward_model::push_fm_to_config(&mut loaded);
        let copied = crate::panel_settings::transmission(&loaded);
        assert_eq!(
            copied.spectrum.groups[0].subset.as_ref(),
            natural.subset_info()
        );
        loaded.set_fit_input(FitInput::RawCounts);
        assert_eq!(
            loaded
                .notices
                .latest
                .detail
                .contains("Replaced custom flight path fit bounds with 19 to 21 m"),
            fit
        );
        let energy = |t: f64| crate::walkthrough::fixture::reference_energy(20., t - 4.);
        assert!((loaded.energies.as_ref().unwrap()[0] / energy(405.) - 1.).abs() < 1e-8);
        loaded.geometry.time_zero_us = Some(7.);
        loaded.geometry.flight_path_m = Some(40.);
        let panel = snapshot_from_state(&loaded).transmission;
        assert_eq!(panel.time_zero_us, Some(FitParameter::Fixed(7.)));
        assert_eq!(
            panel.flight_path_m,
            Some(if fit {
                FitParameter::Free {
                    start: 40.,
                    lower: Some(38.),
                    upper: Some(42.),
                }
            } else {
                FitParameter::Fixed(40.)
            })
        );
    }
    let mut restored = AppState::default();
    state_from_snapshot(load_project(&path).unwrap(), &mut restored, &path).unwrap();
    assert_eq!(
        restored.proton_charge_sample.zip(restored.proton_charge_ob),
        Some((1., 1.))
    );
    assert_eq!(restored.temperature_k, Some(357.));
    assert_eq!(restored.normalization_reference_ev, Some(12.));
    assert_eq!(restored.spectrum_values().unwrap(), &[10., 14., 21.]);
    restored.set_fit_input(FitInput::NormalizedTransmission);
    assert_eq!(restored.temperature_k, Some(318.));
    let panel = crate::panel_settings::transmission(&restored);
    assert_eq!(
        panel.spectrum.groups[0].members,
        [(26, 56, 0.25), (74, 182, 0.75)]
    );
    assert_eq!(panel.spectrum.groups[0].density, FitParameter::Fixed(0.2));
    assert_eq!(restored.normalization_reference_ev, Some(3.));
    assert_eq!(
        restored.counts_settings.spectrum.temperature,
        Some(FitParameter::Fixed(357.))
    );
    resume_and_reopen(&mut restored);
    let mut cal = restored.calibration.unwrap();
    assert_eq!(
        cal.energy_scale,
        EnergyScale {
            t0_us: 2.,
            flight_path_m: 24.
        }
    );
    assert_eq!(cal.covariance_roles, [CalibrationRole::TimeZero]);
    assert_eq!(cal.covariance, [[Some(0.25)]]);
    let Resolution::Gaussian(g) = cal.resolution else {
        panic!()
    };
    assert_eq!((g.delta_t_us(), g.delta_l_m()), (3., 0.01));

    use nereids_physics::resolution::TabulatedResolution;
    let table = Arc::new(TabulatedResolution::from_text("pulse\n---\n1 0\n0 1", 24.).unwrap());
    cal.resolution = Resolution::Tabulated(table.clone());
    restored.calibration = Some(cal);
    let saved = settings(&restored);
    assert!(Arc::strong_count(&table) > 2);
    assert!(saved == settings(&restored));
    let c = restored.calibration.as_mut().unwrap();
    c.covariance[0][0] = Some(0.5);
    assert!(saved != settings(&restored));
    let c = restored.calibration.as_mut().unwrap();
    c.covariance[0][0] = Some(0.25);
    *c = crate::project_calibration::load(crate::project_calibration::save(c)).unwrap();
    assert!(saved == settings(&restored));
}

fn resume_and_reopen(state: &mut AppState) {
    state.fitting_type = Some(FittingType::Single);
    state.data_type = Some(DataType::PreNormalized);
    state.fit_temperature = true;
    state.fit_energy_range = Some((1., 4.));
    state.reference.temperature_k = Some(289.);
    state.reference_groups = crate::panel_settings::transmission(state).spectrum.groups;
    state.reference.densities = vec![Some(0.4)];
    state.set_fit_input(FitInput::RawCounts);
    state.fit_energy_range = Some((2., 5.));
    state.counts_max_iterations = 173;
    let mut worker = crate::jobs::snapshot(state)();
    worker.resolution_mode = ResolutionMode::Moderator {
        shape: [
            Some(1.),
            Some(0.1),
            Some(0.2),
            Some(0.1),
            Some(0.1),
            Some(0.1),
        ],
        grid: (1., 100., 32, 128),
    };
    worker.set_response(Some(true));
    worker.counts_fit_anorm = false;
    worker.baseline_enabled = true;
    for panel in [
        &mut worker.transmission_settings,
        &mut worker.counts_settings,
    ] {
        panel.spectrum.excluded = vec![true];
        panel.background_shapes[0] = Some(vec![0.25]);
        panel.region_nuisance = Some(nereids_core::records::RegionNuisance {
            included: ndarray::arr2(&[[true]]),
            normalization: true,
            background: false,
            temperature: false,
        });
    }
    let saved = crate::state::SessionCache::from_state(&worker).unwrap();
    let mut resumed = crate::state::resume_session(&saved);
    for panel in [&resumed.transmission_settings, &resumed.counts_settings] {
        assert!(panel.spectrum.excluded.is_empty());
        assert_eq!(panel.background_shapes, [None, None]);
        assert!(panel.region_nuisance.is_none());
    }
    assert!(resumed.baseline_enabled);
    resumed.baseline_enabled = false;
    assert_eq!(
        crate::panel_settings::counts(&resumed)
            .spectrum
            .normalization[0],
        nereids_analysis::Param::Fixed(1.)
    );
    let mut other = crate::jobs::snapshot(&worker)();
    other.set_fit_input(FitInput::NormalizedTransmission);
    let inactive = crate::state::SessionCache::from_state(&other).unwrap();
    let mut switched = crate::state::resume_session(&inactive);
    switched.set_fit_input(FitInput::RawCounts);
    assert!(switched.baseline_enabled && !switched.counts_fit_anorm);
    let mut project = snapshot_from_state(&resumed);
    project.counts.spectrum.normalization[1] =
        nereids_analysis::defaults::normalization(true, true)[1];
    let mut reopened = reopen(&project, None);
    assert!(reopened.baseline_enabled && !reopened.counts_fit_anorm);
    reopened.baseline_enabled = false;
    assert_eq!(
        crate::panel_settings::counts(&reopened)
            .spectrum
            .normalization[0],
        nereids_analysis::Param::Fixed(1.)
    );
    for mut s in [resumed, reopened] {
        assert_eq!(s.resolution_mode, worker.resolution_mode);
        assert_eq!(
            (
                s.counts_max_iterations,
                s.normalization_reference_ev,
                &s.transmission_settings.reference
            ),
            (173, Some(12.), &worker.transmission_settings.reference)
        );
        assert_eq!(
            (s.temperature_k, s.fit_temperature, s.fit_energy_range),
            (Some(357.), false, Some((2., 5.)))
        );
        s.set_fit_input(FitInput::NormalizedTransmission);
        assert_eq!(s.normalization_reference_ev, Some(3.));
        assert_eq!(s.reference.temperature_k, Some(289.));
        assert_eq!(s.reference.densities, [Some(0.4)]);
        assert_eq!(
            (s.temperature_k, s.fit_temperature, s.fit_energy_range),
            (Some(318.), true, Some((1., 4.)))
        );
    }
}

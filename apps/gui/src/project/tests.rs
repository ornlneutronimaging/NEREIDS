use super::*;
use ndarray::{Array2, Array3};
use nereids_analysis::load_project;
use nereids_io::project::{save_project, save_project_with_data};

fn refit_active_mask(state: &AppState) -> Option<Array2<bool>> {
    assert!(state.rois.is_empty());
    state.dead_pixels.clone()
}

#[test]
fn test_snapshot_persists_split_mask_components_no_growth_across_cycles() {
    let mut declared = Array2::from_elem((3, 3), false);
    declared[[0, 0]] = true;
    let mut detected = Array2::from_elem((3, 3), false);
    detected[[1, 1]] = true;

    let mut state = AppState {
        file_dead_pixels: Some(declared.clone()),
        ..AppState::default()
    };
    assert!(
        state
            .set_detected_dead_pixels(Some(detected.clone()))
            .is_ok()
    );

    assert_eq!(
        state
            .dead_pixels
            .as_ref()
            .unwrap()
            .iter()
            .filter(|&&m| m)
            .count(),
        2
    );

    let snap = snapshot_from_state(&state);
    assert_eq!(snap.dead_pixels.as_ref().unwrap(), &declared);
    assert_eq!(snap.detected_dead_pixels.as_ref().unwrap(), &detected);

    let mut restored = AppState::default();
    state_from_snapshot(snap, &mut restored, Path::new("/nonexistent/p.nrd.h5")).unwrap();
    assert_eq!(restored.file_dead_pixels.as_ref().unwrap(), &declared);
    assert_eq!(restored.detected_dead_pixels.as_ref().unwrap(), &detected);
    assert_eq!(
        restored
            .dead_pixels
            .as_ref()
            .unwrap()
            .iter()
            .filter(|&&m| m)
            .count(),
        2
    );

    assert!(
        restored
            .set_detected_dead_pixels(Some(detected.clone()))
            .is_ok()
    );
    let snap2 = snapshot_from_state(&restored);
    assert_eq!(snap2.dead_pixels.as_ref().unwrap(), &declared);
    assert_eq!(snap2.detected_dead_pixels.as_ref().unwrap(), &detected);
}

#[test]
fn test_save_restore_refit_active_mask_without_raw_stacks() {
    let mut declared = Array2::from_elem((3, 3), false);
    declared[[0, 0]] = true;
    let mut detected = Array2::from_elem((3, 3), false);
    detected[[1, 1]] = true;

    let mut state = AppState {
        input_mode: InputMode::Hdf5Histogram,
        file_dead_pixels: Some(declared.clone()),
        ..AppState::default()
    };
    assert!(
        state
            .set_detected_dead_pixels(Some(detected.clone()))
            .is_ok()
    );
    let at_save_mask = refit_active_mask(&state).unwrap();

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("no_raw.nrd.h5");
    save_project(&path, &snapshot_from_state(&state)).unwrap();

    let mut restored = AppState::default();
    state_from_snapshot(load_project(&path).unwrap(), &mut restored, &path).unwrap();

    assert!(restored.sample_data.is_none());

    assert_eq!(refit_active_mask(&restored).unwrap(), at_save_mask);

    assert!(!restored.notices.latest.detail.contains("WARNING"));
    assert!(
        !restored
            .provenance_log
            .iter()
            .any(|e| e.message.contains("drift"))
    );
}

#[test]
fn test_save_restore_refit_active_mask_with_raw_stacks() {
    let mut sample = Array3::from_elem((1, 3, 3), 100.0);
    sample[[0, 1, 1]] = 65535.0;
    let detected = nereids_io::reduce::detect_bad_pixels(
        &sample,
        None,
        Some(nereids_io::reduce::HOT_PIXEL_K_MAD),
    )
    .unwrap();
    assert!(detected[[1, 1]], "fixture must detect the railed pixel");

    let mut declared = Array2::from_elem((3, 3), false);
    declared[[0, 0]] = true;

    let mut state = AppState {
        input_mode: InputMode::Hdf5Histogram,
        sample_data: Some(Arc::new(sample.clone())),
        file_dead_pixels: Some(declared),
        ..AppState::default()
    };
    assert!(state.set_detected_dead_pixels(Some(detected)).is_ok());
    let at_save_mask = refit_active_mask(&state).unwrap();

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("with_raw.nrd.h5");
    let embedded = EmbeddedData {
        sample: Some(&sample),
        open_beam: None,
        spectrum: None,
    };
    save_project_with_data(&path, &snapshot_from_state(&state), Some(&embedded)).unwrap();

    let mut restored = AppState::default();
    state_from_snapshot(load_project(&path).unwrap(), &mut restored, &path).unwrap();

    assert!(restored.sample_data.is_some());
    assert_eq!(refit_active_mask(&restored).unwrap(), at_save_mask);

    assert!(!restored.notices.latest.detail.contains("WARNING"));
    assert!(
        !restored
            .provenance_log
            .iter()
            .any(|e| e.message.contains("drift"))
    );
}

#[test]
fn test_restore_with_raw_stacks_warns_on_detection_drift_keeps_saved_mask() {
    let mut sample = Array3::from_elem((1, 3, 3), 100.0);
    sample[[0, 1, 1]] = 65535.0;

    let mut stale_detected = Array2::from_elem((3, 3), false);
    stale_detected[[0, 2]] = true;

    let mut state = AppState {
        input_mode: InputMode::Hdf5Histogram,
        sample_data: Some(Arc::new(sample.clone())),
        ..AppState::default()
    };
    assert!(
        state
            .set_detected_dead_pixels(Some(stale_detected.clone()))
            .is_ok()
    );
    state.normalized = Some(Arc::new(NormalizedData {
        transmission: sample.clone().into(),
        uncertainty: Array3::ones(sample.dim()).into(),
    }));
    state.uncertainty_is_estimated = true;
    let at_save_mask = refit_active_mask(&state).unwrap();

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("drift.nrd.h5");
    let embedded = EmbeddedData {
        sample: Some(&sample),
        open_beam: None,
        spectrum: None,
    };
    save_project_with_data(&path, &snapshot_from_state(&state), Some(&embedded)).unwrap();

    let mut restored = AppState::default();
    state_from_snapshot(load_project(&path).unwrap(), &mut restored, &path).unwrap();

    assert!(restored.normalized.is_none());
    assert!(
        restored
            .notices
            .latest
            .detail
            .contains("open beam is required")
    );
    assert_eq!(refit_active_mask(&restored).unwrap(), at_save_mask);
    assert_eq!(
        restored.detected_dead_pixels.as_ref().unwrap(),
        &stale_detected
    );

    assert!(
        restored.notices.latest.detail.contains("WARNING"),
        "status must surface the drift: {}",
        restored.notices.latest.detail
    );
    assert!(restored.notices.latest.detail.contains("2 pixel(s)"));
    assert!(
        restored
            .provenance_log
            .iter()
            .any(|e| e.message.contains("Detected-mask drift")),
        "provenance must record the drift"
    );
}

#[test]
fn test_restore_rejects_conflicting_mask_shapes() {
    let mut snap = snapshot_from_state(&AppState::default());
    snap.dead_pixels = Some(Array2::from_elem((4, 4), true));
    snap.detected_dead_pixels = Some(Array2::from_elem((2, 2), false));
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("mismatched_pair.nrd.h5");
    save_project(&path, &snap).unwrap();
    let error = load_project(&path).unwrap_err().to_string();
    assert!(
        error.contains("declared")
            && error.contains("detected")
            && error.contains("4 × 4")
            && error.contains("2 × 2")
            && error.contains("Reload"),
        "{error}"
    );
}

#[test]
fn test_restore_drops_wrong_geometry_detected_component_with_notice() {
    let mut declared = Array2::from_elem((3, 3), false);
    declared[[0, 0]] = true;

    let mut snap = snapshot_from_state(&AppState::default());
    snap.normalized = Some(Array3::from_elem((1, 3, 3), 0.5));
    snap.dead_pixels = Some(declared.clone());

    snap.detected_dead_pixels = Some(Array2::from_elem((2, 2), true));

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wrong_geom_detected.nrd.h5");
    save_project(&path, &snap).unwrap();

    let mut restored = AppState::default();
    state_from_snapshot(load_project(&path).unwrap(), &mut restored, &path).unwrap();

    assert!(restored.detected_dead_pixels.is_none());
    assert_eq!(restored.file_dead_pixels.as_ref().unwrap(), &declared);
    assert_eq!(refit_active_mask(&restored).unwrap(), declared);

    let t = &restored.normalized.as_ref().unwrap().transmission;
    let dims = (t.shape()[1], t.shape()[2]);
    assert_eq!(restored.dead_pixels.as_ref().unwrap().dim(), dims);

    let mut roi_mask = Array2::from_elem(dims, true);
    if let Some(ref dp) = restored.dead_pixels {
        ndarray::Zip::from(&mut roi_mask)
            .and(dp)
            .for_each(|m, &d| *m = *m || d);
    }

    assert!(
        restored.notices.latest.detail.contains("WARNING")
            && restored.notices.latest.detail.contains("detected mask"),
        "status must surface the drop: {}",
        restored.notices.latest.detail
    );
    assert!(
        restored
            .provenance_log
            .iter()
            .any(|e| e.message.contains("detected mask") && e.message.contains("dropped")),
        "provenance must record the drop"
    );
}

#[test]
fn test_declared_mask_must_match_data() {
    let mut snap = snapshot_from_state(&AppState::default());
    snap.normalized = Some(Array3::from_elem((1, 3, 3), 0.5));
    snap.dead_pixels = Some(Array2::from_elem((4, 4), true));
    snap.detected_dead_pixels = Some(Array2::from_elem((2, 2), true));
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("both_wrong_geom.nrd.h5");
    save_project(&path, &snap).unwrap();
    let mut notices = crate::notice::Notices::default();
    notices.analysis(
        crate::notice::Operation::Open,
        load_project(&path).unwrap_err(),
    );
    assert!(notices.latest.summary.contains("declared pixel mask"));
    assert!(notices.latest.summary.contains("Reload"));
    let error = load_project(&path).unwrap_err().to_string();
    assert!(
        error.contains("declared")
            && error.contains("3 × 3")
            && error.contains("4 × 4")
            && error.contains("Reload"),
        "{error}"
    );

    let mut state = AppState {
        file_dead_pixels: snap.dead_pixels,
        sample_data: Some(Arc::new(Array3::ones((1, 3, 3)))),
        open_beam_data: Some(Arc::new(Array3::ones((1, 3, 3)))),
        ..Default::default()
    };
    state.set_counts_charge_ratio_override(Some(1.));
    crate::guided::normalize::normalize_data(&mut state);
    assert!(
        state.notices.latest.detail.contains("declared"),
        "{}",
        state.notices.latest.detail
    );
    assert!(state.normalized.is_none() && state.detected_dead_pixels.is_none());
    use egui_kittest::{Harness, kittest::Queryable};
    let source = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../crates/nereids-io/tests/data/project-v21.h5");
    let future = dir.path().join("newer.h5");
    std::fs::copy(&source, &future).unwrap();
    let v = "2.3".parse::<hdf5::types::VarLenUnicode>().unwrap();
    let file = hdf5::File::open_rw(&future).unwrap();
    let meta = file.group("meta").unwrap();
    meta.attr("version").unwrap().write_scalar(&v).unwrap();
    drop(meta);
    drop(file);
    load_project_from_path(&mut state, &future);
    crate::jobs::wait(&mut state);
    let summary = &state.notices.latest.summary;
    for word in ["2.3", "2.2", "Open it"] {
        assert!(summary.contains(word), "{summary}");
    }
    let mut project = load_project(&source).unwrap();
    project.dead_pixels = Some(Array2::from_elem((2, 3), true));
    let path = dir.path().join("review.nrd.h5");
    save_project(&path, &project).unwrap();
    assert!(load_project(&path).is_err());
    let bytes = std::fs::read(&path).unwrap();
    let mut gui = Harness::builder()
        .with_size([1024., 700.])
        .build_eframe(|cc| crate::app::NereidsApp::new(&cc.egui_ctx, None));
    let s = &mut gui.state_mut().state;
    s.temperature_k = Some(342.);
    load_project_from_path(s, &path);
    crate::jobs::wait(s);
    gui.run_steps(2);
    gui.get_by_label("Read-only project");
    gui.get_by_label_contains("No mask was applied");
    gui.get_by_label_contains("2 × 3");
    gui.get_by_label_contains("1 × 1");
    gui.get_by_label("Fit settings");
    gui.get_by_label("Fit report");
    gui.get_by_label("Map report");
    gui.get_by_label("Calibration report");
    let s = &mut gui.state_mut().state;
    assert!(s.project_file_path.is_none() && s.file_dead_pixels.is_none());
    assert!(!s.has_results() && s.sample_data.is_none() && s.normalized.is_none());
    assert!(crate::jobs::busy(s));
    on_save_project_picked(s, path.clone(), SaveDataMode::Embedded);
    crate::jobs::wait(s);
    assert_eq!(std::fs::read(&path).unwrap(), bytes);
    gui.get_by_label("Close read-only project")
        .click_accesskit();
    gui.run_steps(2);
    assert_eq!(gui.state().state.temperature_k, Some(342.));
    assert!(!crate::jobs::busy(&mut gui.state_mut().state));
}

#[test]
fn independent_panel_settings_and_session_calibration() {
    use nereids_core::units::EnergyScale;
    use nereids_io::project::settings::FitParameter;
    use nereids_physics::calibration::{Calibration, CalibrationRole};
    use nereids_physics::resolution::{GaussianParams, Resolution};
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("session.h5");
    let detector = AppState {
        input_mode: InputMode::Hdf5Event,
        event_height: 200,
        event_width: 300,
        ..Default::default()
    };
    save_project(&path, &snapshot_from_state(&detector)).unwrap();
    let mut restored = AppState::default();
    state_from_snapshot(load_project(&path).unwrap(), &mut restored, &path).unwrap();
    assert_eq!((restored.event_height, restored.event_width), (200, 300));
    assert!(restored.draft_binning().is_none());
    for saved in [Some(false), Some(true), None] {
        let mut snap = snapshot_from_state(&AppState::default());
        snap.input_mode = "hdf5_event".into();
        snap.delay_us = 0.;
        snap.offset_subtracted = saved;
        save_project(&path, &snap).unwrap();
        let mut s = AppState::default();
        state_from_snapshot(load_project(&path).unwrap(), &mut s, &path).unwrap();
        assert_eq!(s.geometry.time_zero_us, Some(0.));
        assert_eq!(s.offset_subtracted, saved);
        assert_eq!(
            s.notices.latest.detail.contains("file offset"),
            saved.is_none()
        );
    }
    for (kind, value, saved) in [
        ("tiff_pair", 0., None),
        ("transmission_tiff", 0., None),
        ("hdf5_histogram", -5., Some(true)),
        ("hdf5_event", 5., None),
    ] {
        let mut snap = snapshot_from_state(&AppState::default());
        snap.input_mode = kind.into();
        snap.delay_us = value;
        snap.offset_subtracted = saved;
        let mut s = AppState::default();
        save_project(&path, &snap).unwrap();
        state_from_snapshot(load_project(&path).unwrap(), &mut s, &path).unwrap();
        assert_eq!(s.geometry.time_zero_us, Some(value));
        assert_ne!(s.offset_subtracted, Some(true));
        assert!(!s.notices.latest.detail.contains("file offset"));
    }
    let mut tiff = AppState::default();
    tiff.geometry.time_zero_us = Some(0.);
    assert!(tiff.restore_offset(None).is_none());
    for (entered, bins, expected) in [
        (false, 500, None),
        (false, 501, Some(501.)),
        (true, 500, Some(500.)),
    ] {
        let mut snap = snapshot_from_state(&AppState::default());
        snap.input_mode = "hdf5_event".into();
        snap.event_n_bins = bins;
        snap.event_tof_min_us = 1000.;
        snap.event_tof_max_us = 20000.;
        snap.event_height = 1;
        snap.event_width = 1;
        snap.event_window_entered = entered;
        save_project(&path, &snap).unwrap();
        let mut s = AppState::default();
        state_from_snapshot(load_project(&path).unwrap(), &mut s, &path).unwrap();
        assert_eq!(s.event_n_bins, expected);
        assert_eq!(s.event_tof_min_us, expected.map(|_| 1000.));
        assert_eq!(s.event_tof_max_us, expected.map(|_| 20000.));
        assert_eq!(
            s.notices.latest.detail.contains("saved event window"),
            expected.is_none()
        );
    }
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
                bound_source: nereids_analysis::BoundSource::User,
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
        if fit {
            confirm_presets(&external, dir.path());
        }
        let summary = &loaded.last_fit_feedback.as_ref().unwrap().summary;
        assert!(
            summary.contains("deviance per degree of freedom 1")
                && summary.contains("degrees of freedom unknown")
                && !summary.contains("Unweighted"),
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
        assert_eq!(enabled.fit_input, FitInput::RawCounts);
        assert!(enabled.isotope_groups[0].enabled);
        enabled.set_fit_input(FitInput::NormalizedTransmission);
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
        let mut legacy = serde_json::to_value(&cache).unwrap();
        for pointer in [
            "/isotope_groups/0/members/0/ratio",
            "/isotope_groups/0/subset/retained_fraction",
            "/panel_groups/0/0/subset/retained_fraction",
            "/panel_groups/1/0/subset/retained_fraction",
        ] {
            let mut invalid = legacy.clone();
            *invalid.pointer_mut(pointer).unwrap() = (-2.).into();
            let err = serde_json::from_value::<crate::state::SessionCache>(invalid).unwrap_err();
            assert!(err.to_string().contains("subset"), "{err}");
        }
        let mut incomplete = legacy.clone();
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
        assert_eq!(
            current.isotope_groups[0].subset.as_ref(),
            rescaled.subset_info()
        );
        current.set_fit_input(FitInput::RawCounts);
        assert_eq!(
            current.isotope_groups[0].subset.as_ref(),
            natural.subset_info()
        );
        legacy.as_object_mut().unwrap().remove("panel_groups");
        legacy.as_object_mut().unwrap().remove("reference");
        legacy.as_object_mut().unwrap().remove("widths_unset");
        let mut resumed = AppState::default();
        serde_json::from_value::<crate::state::SessionCache>(legacy)
            .unwrap()
            .apply_to(&mut resumed);
        assert_eq!(resumed.resolution_mode, ResolutionMode::default());
        assert_eq!(resumed.reference, Default::default());
        assert!(
            resumed
                .notices
                .latest
                .detail
                .contains(AppState::REFERENCE_REQUIRED)
        );
        assert_eq!(
            resumed.isotope_groups[0].subset.as_ref(),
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
                    bound_source: nereids_analysis::BoundSource::Policy,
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
    let cal = restored.calibration.unwrap();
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
}

fn confirm_presets(source: &std::path::Path, dir: &std::path::Path) {
    let open = |path: &Path| {
        let mut s = AppState::default();
        load_project_from_path(&mut s, path);
        crate::jobs::wait(&mut s);
        s
    };
    let path = dir.join("confirm.nrd.h5");
    let save = |s: &mut AppState| {
        on_save_project_picked(s, path.clone(), SaveDataMode::Linked);
        crate::jobs::wait(s);
        open(&path)
    };
    let legacy = dir.join("solver.nrd.h5");
    std::fs::copy(
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../crates/nereids-io/tests/data/project-v1.h5"
        ),
        &legacy,
    )
    .unwrap();
    {
        let file = hdf5::File::open_rw(&legacy).unwrap();
        file.group("config/solver")
            .unwrap()
            .attr("temperature_k")
            .unwrap()
            .write_scalar(&296.)
            .unwrap();
    }
    let mut shared = open(&legacy);
    for _ in 0..2 {
        shared = save(&mut shared);
        assert_eq!(shared.unconfirmed.temperatures, [Some(296.); 2]);
        let detail = &shared.notices.latest.detail;
        assert!(detail.contains("Transmission held 296 K") && detail.contains("Counts held 296 K"));
    }
    hdf5::File::open_rw(&path)
        .unwrap()
        .unlink("config/unconfirmed_inputs/unit_charges")
        .unwrap();
    let damaged = open(&path);
    let detail = &damaged.notices.latest.detail;
    assert!(detail.contains("config/unconfirmed_inputs"), "{detail}");
    assert!(detail.contains("Confirm missing"));
    assert_eq!(damaged.counts_max_iterations, 125);
    assert!(damaged.temperature_k.is_none());
    assert!(damaged.unconfirmed.temperatures.iter().all(Option::is_none));
    let mut state = open(source);
    let resume = |s: &AppState| {
        crate::state::resume_session(&crate::state::SessionCache::from_state(s).unwrap())
    };
    let cache = crate::state::SessionCache::from_state(&state).unwrap();
    let mut saved = serde_json::to_value(cache).unwrap();
    for field in [
        "unconfirmed",
        "temperature_entered",
        "exposure_entered",
        "reference",
    ] {
        saved.as_object_mut().unwrap().remove(field);
    }
    saved["temperature_k"] = 293.6.into();
    saved["proton_charge_sample"] = 1.0.into();
    saved["proton_charge_ob"] = 1.0.into();
    let mut session = crate::state::resume_session(&serde_json::from_value(saved).unwrap());
    for _ in 0..2 {
        state = save(&mut state);
        session = resume(&session);
        for s in [&state, &session] {
            assert_eq!(s.temperature_k, None);
            assert!(s.exposure().is_err());
            assert_eq!(s.reference, Default::default());
            let detail = &s.notices.latest.detail;
            assert!(
                detail.contains("Counts") && detail.contains("293.6 K"),
                "{detail}"
            );
            assert!(detail.contains("1 and 1"), "{detail}");
            assert!(detail.contains(AppState::REFERENCE_REQUIRED), "{detail}");
        }
    }
    for s in [&mut state, &mut session] {
        s.reference.temperature_k = Some(311.);
    }
    assert!(
        save(&mut state)
            .notices
            .latest
            .detail
            .contains(AppState::REFERENCE_REQUIRED)
    );
    assert!(
        resume(&session)
            .notices
            .latest
            .detail
            .contains(AppState::REFERENCE_REQUIRED)
    );
    state.reference.densities = vec![Some(0.05)];
    state.reference_groups.clear();
    let mismatched = save(&mut state);
    assert!(mismatched.reference.densities.is_empty());
    assert!(
        mismatched
            .notices
            .latest
            .detail
            .contains(AppState::REFERENCE_REQUIRED)
    );
    for s in [&mut state, &mut session] {
        s.temperature_k = Some(293.6);
        s.set_counts_charge_ratio_override(Some(1.));
        s.reference_groups = crate::panel_settings::counts(s).spectrum.groups;
        s.reference.temperature_k = Some(293.6);
        s.reference.densities = vec![Some(1e-3)];
    }
    for s in [save(&mut state), resume(&session)] {
        assert_eq!(s.temperature_k, Some(293.6));
        assert_eq!(s.exposure().unwrap().ratio(), 1.);
        assert_eq!(s.reference, state.reference);
        let detail = &s.notices.latest.detail;
        assert!(
            !detail.contains("Counts held")
                && !detail.contains("1 and 1")
                && !detail.contains(AppState::REFERENCE_REQUIRED),
            "{detail}"
        );
    }
}

use super::*;
use crate::state::ResolutionMode;

#[test]
fn native_dialog_lifecycle() {
    let mut dialogs = FileDialogs::default();
    #[cfg(target_os = "linux")]
    {
        dialogs.update(&egui::Context::default());
        assert!(dialogs.linux.canary_rx.is_none());
        assert!(dialogs.linux.tier == Some(LinuxTier::InApp));
    }
    dialogs.inject(DialogIntent::ExportDirectory, PathBuf::from("/tmp/x"));
    assert!(dialogs.take_any().is_some());
    assert!(dialogs.take_any().is_none());
    assert!(!dialogs.dialog_in_flight());
    #[cfg(target_os = "linux")]
    {
        canary_rescues_probe_false_negative();
        broken_canary_with_zenity_keeps_native_tier();
        broken_canary_without_zenity_downgrades_and_reopens_in_app();
        inconclusive_canary_surfaces_stashed_probe_warning();
        native_pick_discards_portal_leg_latch();
        zenity_leg_failure_downgrades_and_reopens_in_app();
        portal_only_latch_on_cancel_keeps_native_tier();
        second_request_while_native_pending_does_not_supersede();
        latched_downgrade_is_never_overturned_by_canary();
        native_chain_viability_matrix();
    }
}

#[test]
fn dispatch_export_directory_sets_state() {
    use nereids_io::project::settings::SavedMetric::*;
    for (metric, key) in [
        (Deviance, "reduced_deviance"),
        (Unknown, "reduced_statistic"),
        (ChiSquare, "chi_squared"),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let mut map = spatial_result_with(&["Fe"], false);
        map.metric = metric;
        crate::guided::result_widgets::export_hdf5(
            dir.path(),
            &map,
            None,
            &map.isotope_labels,
            &map.density_maps,
            &map.uncertainty_maps,
            nereids_analysis::TEMPERATURE_MODEL,
        )
        .unwrap();
        let file = hdf5::File::open(dir.path().join("nereids_results.hdf5")).unwrap();
        assert_eq!(file.link_exists("chi_squared"), metric == ChiSquare);
        assert_eq!(
            file.dataset(key).unwrap().read_raw::<f64>().unwrap(),
            [0., 1., 2., 3.]
        );
    }
    let mut state = AppState::default();
    state
        .file_dialogs
        .inject(DialogIntent::ExportDirectory, PathBuf::from("/tmp/exports"));
    dispatch_results(&mut state);
    crate::jobs::wait(&mut state);
    assert_eq!(state.export_directory, Some(PathBuf::from("/tmp/exports")));
    use crate::guided::result_widgets::publish_files;
    let out = tempfile::tempdir().unwrap();
    let stage = tempfile::tempdir_in(out.path()).unwrap();
    let files = ["a", "b"].map(|name| stage.path().join(name));
    std::fs::write(&files[0], b"first").unwrap();
    let refused = |_: &std::path::Path, _: &std::path::Path| {
        Err(std::io::Error::from(std::io::ErrorKind::PermissionDenied))
    };
    assert!(publish_files(out.path(), &files, refused).is_err());
    assert!(!out.path().join("a").exists() && !out.path().join("b").exists());
    std::fs::write(&files[1], b"second").unwrap();
    std::fs::write(out.path().join("b"), b"existing").unwrap();
    assert!(publish_files(out.path(), &files, |a, b| std::fs::rename(a, b)).is_err());
    assert!(!out.path().join("a").exists());
    assert_eq!(std::fs::read(out.path().join("b")).unwrap(), b"existing");
    use crate::notice::{Action, Operation, operation::FileError};
    std::fs::write(&files[0], b"first").unwrap();
    let first = out.path().join("a");
    let blocked = out.path().join("b");
    let _log = crate::logging::capture();
    let reserve = |path: &std::path::Path| {
        if path == blocked {
            assert_eq!(std::fs::read(path).unwrap(), b"existing");
            std::fs::remove_file(&first).unwrap();
            std::fs::create_dir(&first).unwrap();
            return Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "write denied",
            ));
        }
        std::fs::File::create_new(path)
    };
    let failure = crate::guided::result_widgets::publish_with(out.path(), &files, reserve, refused)
        .unwrap_err();
    assert_eq!(failure.kind(), std::io::ErrorKind::PermissionDenied);
    assert!(crate::logging::tail().contains("Could not remove partial export"));
    state
        .notices
        .io(Operation::Export, FileError::Destination(failure));
    let report = &state.notices.latest;
    assert_eq!(
        report.summary,
        "You cannot write to this folder. Choose a writable folder."
    );
    assert_eq!(
        report.detail,
        format!("Cannot create output: {}: write denied", blocked.display())
    );
    assert!(report.action == Some(Action::Folder));
    assert!(first.is_dir());
    assert_eq!(std::fs::read(&blocked).unwrap(), b"existing");
    std::fs::remove_file(out.path().join("b")).unwrap();
    publish_files(out.path(), &files[1..], refused).unwrap();
    assert_eq!(std::fs::read(out.path().join("b")).unwrap(), b"second");
}

#[test]
fn dispatch_without_pending_is_noop() {
    let mut state = AppState::default();
    dispatch_results(&mut state);
    crate::jobs::wait(&mut state);
    assert!(state.export_directory.is_none());
}

#[test]
fn dispatch_tiff_sample_sets_path_and_invalidates() {
    let mut state = AppState {
        kind_override: Some(InputMode::TiffPair),
        load_error: true,
        ..Default::default()
    };
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("sample.tif");
    tiff::encoder::TiffEncoder::new(std::fs::File::create(&path).unwrap())
        .unwrap()
        .write_image::<tiff::encoder::colortype::Gray32>(2, 2, &[1, 2, 3, 4])
        .unwrap();
    state
        .file_dialogs
        .inject(DialogIntent::OpenData, path.clone());
    dispatch_results(&mut state);
    crate::jobs::wait(&mut state);
    assert_eq!(state.sample_path, Some(path));
    assert!(!state.load_error);
    assert_eq!(state.sample_data.unwrap().dim(), (1, 2, 2));
    assert!(state.normalized.is_none());
    assert!(state.spatial_result.is_none());
}

#[test]
fn dispatch_spectrum_clears_derived_data() {
    let mut state = AppState {
        load_error: true,
        ..Default::default()
    };
    state
        .file_dialogs
        .inject(DialogIntent::SpectrumFile, PathBuf::from("/data/spec.csv"));
    dispatch_results(&mut state);
    crate::jobs::wait(&mut state);
    assert!(state.spectrum_path.is_none());
    crate::jobs::start(&mut state, crate::notice::Operation::Export, |_| {});
    crate::guided::load::tiff::confirm_format(
        &mut state,
        nereids_io::spectrum::SpectrumFormat::AxisValues,
    );
    assert!(state.tiff.axis.is_some());
    crate::jobs::wait(&mut state);
    crate::guided::load::tiff::confirm_format(
        &mut state,
        nereids_io::spectrum::SpectrumFormat::AxisValues,
    );
    crate::jobs::wait(&mut state);
    assert_eq!(state.spectrum_path, Some(PathBuf::from("/data/spec.csv")));
    assert!(state.spectrum_values().is_none());
    assert!(state.energies.is_none());
    assert!(!state.load_error);
}

#[test]
fn dispatch_resolution_file_bad_file_sets_error() {
    replaced_table();
    let mut state = AppState::default();
    let tmp = tempfile::NamedTempFile::new().expect("tempfile");
    for target in [
        ResolutionTarget::Configure,
        ResolutionTarget::ForwardModel,
        ResolutionTarget::Detectability,
    ] {
        state
            .file_dialogs
            .inject(DialogIntent::ResolutionFile(target), tmp.path().to_owned());
        dispatch_results(&mut state);
        crate::jobs::wait(&mut state);
        assert_eq!(
            state.notices.latest.detail,
            crate::state::BROADENING_PATH_REQUIRED
        );
        assert!(matches!(
            state.resolution_mode,
            ResolutionMode::Gaussian { .. }
        ));
        assert!(matches!(
            state.fm_resolution_mode,
            ResolutionMode::Gaussian { .. }
        ));
        assert!(matches!(
            state.detect_resolution_mode,
            ResolutionMode::Gaussian { .. }
        ));
    }
    state.geometry.flight_path_m = Some(20.);
    state.file_dialogs.inject(
        DialogIntent::ResolutionFile(ResolutionTarget::Configure),
        tmp.path().to_path_buf(),
    );
    dispatch_results(&mut state);
    crate::jobs::wait(&mut state);
    assert!(matches!(
        state.resolution_mode,
        ResolutionMode::Gaussian { .. }
    ));
    assert!(state.notices.latest.severity == crate::notice::Severity::Error);
}

fn replaced_table() {
    use crate::guided::analyze::{Selection, run};
    use crate::{jobs, project, walkthrough::fixture};
    use nereids_physics::resolution::KernelCoverage;
    use std::path::Path;
    use std::sync::Arc;
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let open = |path: &Path| {
        let mut state = AppState::default();
        project::load_project_from_path(&mut state, path);
        jobs::wait(&mut state);
        assert!(state.recovery.is_none(), "{}", state.notices.latest.detail);
        state
    };
    let s = &mut open(&crate::walkthrough::copy_fixture(dir, "single-pixel.h5"));
    s.set_counts_charge_ratio_override(Some(1.));
    s.selected_pixel = Some((0, 0));
    let a = dir.join("a.dat");
    let b = dir.join("b.dat");
    std::fs::write(&a, "header\n---\n1 0\n-1 0\n0 1\n1 0\n").unwrap();
    std::fs::write(&b, "header\n---\n1 0\n-20 0\n0 1\n20 0\n").unwrap();
    let mut iron = fixture::material(26, 56);
    iron.ranges[0].l_groups[0].resonances[0].energy = 2.3;
    s.isotope_entries[0].resonance_data = Some(Arc::new(iron));
    s.isotope_entries[0].initial_density = 0.00001;
    s.resolution_enabled = true;
    let select = |s: &mut AppState, path: &Path| {
        s.file_dialogs.inject(
            DialogIntent::ResolutionFile(ResolutionTarget::Configure),
            path.into(),
        );
        dispatch_results(s);
    };
    let opt_in = |s: &mut AppState| {
        let ResolutionMode::Tabulated { data: Some(t), .. } = &mut s.resolution_mode else {
            panic!()
        };
        Arc::make_mut(t).coverage = KernelCoverage::nearest();
    };
    let report = |s: &AppState| {
        let result = s
            .pixel_fit_result
            .as_ref()
            .unwrap_or_else(|| panic!("{}", s.notices.latest.detail));
        result.report.as_ref().unwrap().clone()
    };
    let fit = |s: &mut AppState| {
        s.pixel_fit_result = None;
        run(s, Selection::Pixel);
        jobs::wait(s);
        report(s)
    };
    on_resolution_file_picked(s, ResolutionTarget::Configure, a);
    opt_in(s);
    let settings = crate::panel_settings::settings(s, nereids_analysis::FitPath::Counts).unwrap();
    s.reference.temperature_k = Some(0.);
    s.reference_groups = settings.spectrum.groups;
    s.reference.densities = vec![Some(0.000005)];
    s.counts_settings.spectrum.calibrate_time_zero = true;
    s.counts_settings.instrument = settings.instrument;
    crate::panel_settings::sync_geometry(&mut s.counts_settings, true, s.geometry);
    crate::guided::analyze::calibrate_reference(s);
    jobs::wait(s);
    assert!(
        s.calibration_report.is_some(),
        "{}",
        s.notices.latest.detail
    );
    s.counts_settings.time_zero_us = None;
    s.counts_settings.flight_path_m = None;
    let original = fit(s);
    assert_eq!(s.pixel_changed, Ok(false));
    let mut fresh = jobs::snapshot(s)();
    fresh.clear_calibration("the pulse");
    on_resolution_file_picked(&mut fresh, ResolutionTarget::Configure, b.clone());
    opt_in(&mut fresh);
    let expected = fit(&mut fresh);

    for cancel in [true, false] {
        let mut branch = jobs::snapshot(s)();
        let missing = dir.join("missing.dat");
        select(&mut branch, if cancel { &b } else { &missing });
        if cancel {
            assert!(branch.job.is_some() && jobs::cancel(&mut branch));
        } else {
            jobs::wait(&mut branch);
            assert!(branch.notices.latest.severity == crate::notice::Severity::Error);
        }
        assert_eq!(branch.resolution_mode, s.resolution_mode);
        assert!(
            branch.calibration.is_some()
                && branch.before_calibration.is_some()
                && branch.calibration_report.is_some()
        );
        assert_eq!(branch.counts_settings, s.counts_settings);
        assert_eq!(branch.transmission_settings, s.transmission_settings);
        assert_eq!(branch.pixel_changed, s.pixel_changed);
        assert!(Arc::ptr_eq(&report(&branch), &original));
        assert_eq!(branch.before_calibration, s.before_calibration);
        assert_eq!(branch.linked_sources().warning(false), None);
    }
    select(s, &b);
    jobs::wait(s);
    assert!(
        s.notices
            .latest
            .summary
            .contains("Reference calibration removed")
    );
    let changed = s.pixel_changed.clone();
    assert!(matches!(&s.resolution_mode,ResolutionMode::Tabulated {path,..} if path == &b));
    opt_in(s);
    let actual = fit(s);
    let path = dir.join("replaced.nrd.h5");
    project::on_save_project_picked(s, path.clone(), SaveDataMode::Embedded);
    jobs::wait(s);
    assert!(path.exists(), "{}", s.notices.latest.detail);
    let restored = open(&path);
    let saved = report(&restored);
    let density = |r: &nereids_analysis::FitReport| r.estimates[0].value;
    assert_ne!(density(&original), density(&expected));
    assert_ne!(original.predicted, expected.predicted);
    assert_eq!(actual.predicted, expected.predicted);
    assert_eq!(changed, Ok(true));
    assert_eq!(density(&actual), density(&expected));
    assert_eq!(density(&saved), density(&expected));
    assert!(
        s.calibration.is_none() && s.before_calibration.is_none() && s.calibration_report.is_none()
    );
    assert!(restored.calibration.is_none() && restored.calibration_report.is_none());
    assert!(actual.provenance.calibration.is_none() && saved.provenance.calibration.is_none());
    assert!(s.counts_settings.instrument.is_none() && s.transmission_settings.instrument.is_none());
    assert!(
        restored
            .sources
            .fit_pulse
            .as_ref()
            .unwrap()
            .same_files(&nereids_io::project::sources::Source::baseline(&b).unwrap())
    );
    assert!(restored.sources.warning(false).is_none());
    assert_eq!(restored.pixel_changed, Ok(false));
    assert_eq!(
        actual.provenance.settings.instrument,
        expected.provenance.settings.instrument
    );
    assert_eq!(
        saved.provenance.settings.instrument,
        expected.provenance.settings.instrument
    );
}

/// Minimal fitted result for SaveTilePng dispatch tests: one 2x2
/// density map per label, plus an optional temperature map.
fn spatial_result_with(labels: &[&str], with_temperature: bool) -> crate::fit_display::MapDisplay {
    let map = || ndarray::Array2::from_shape_fn((2, 2), |(y, x)| (y * 2 + x) as f64);
    crate::fit_display::MapDisplay {
        rois: Vec::new(),
        metric: Default::default(),
        report: None,
        density_maps: labels.iter().map(|_| map()).collect(),
        uncertainty_maps: labels.iter().map(|_| map()).collect(),
        chi_squared_map: map(),

        converged_map: ndarray::Array2::from_elem((2, 2), true),
        grid: Default::default(),
        termination_map: Default::default(),
        temperature_map: with_temperature.then(map),
        temperature_uncertainty_map: None,
        isotope_labels: labels.iter().map(|s| s.to_string()).collect(),
        anorm_map: None,
        background_maps: None,

        energy_scale_flight_path_m: None,
        baseline_global: None,
        baseline_e_ref_ev: None,
        baseline_maps: None,
        warnings: Vec::new(),
        n_converged: Some(4),
        notes: Default::default(),
        error_summary: Default::default(),
        pixel_counts: None,
        n_total: Some(4),
        n_failed: Some(0),
    }
}

fn dispatch_save_tile_png(state: &mut AppState, tile_idx: usize, label: &str, path: PathBuf) {
    state.file_dialogs.inject(
        DialogIntent::SaveTilePng {
            tile_idx,
            label: label.to_string(),
        },
        path,
    );
    dispatch_results(state);
    crate::jobs::wait(state);
}

#[test]
fn dispatch_save_tile_png_without_result_errors() {
    let mut state = AppState::default();
    dispatch_save_tile_png(
        &mut state,
        0,
        "Fe56",
        PathBuf::from("/tmp/never-written.png"),
    );
    assert_eq!(
        state.notices.latest.detail,
        "PNG save error: no results available"
    );
}

#[test]
fn dispatch_save_tile_png_refuses_stale_label() {
    let mut state = AppState {
        spatial_result: Some(std::sync::Arc::new(spatial_result_with(&["Fe56"], false))),
        ..Default::default()
    };
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("stale.png");
    dispatch_save_tile_png(&mut state, 0, "Gd157", path.clone());
    assert!(
        state.notices.latest.detail.starts_with("PNG not saved:"),
        "expected refusal, got {:?}",
        state.notices.latest.detail
    );
    assert!(!path.exists(), "stale-label save must not write a file");
}

#[test]
fn dispatch_save_tile_png_saves_matching_density_tile() {
    let mut state = AppState {
        spatial_result: Some(std::sync::Arc::new(spatial_result_with(&["Fe56"], false))),
        ..Default::default()
    };
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("Fe56.png");
    dispatch_save_tile_png(&mut state, 0, "Fe56", path.clone());
    assert!(
        state.notices.latest.detail.starts_with("Saved PNG:"),
        "expected success, got {:?}",
        state.notices.latest.detail
    );
    assert!(path.exists());
}

#[test]
fn dispatch_save_tile_png_temperature_and_invalid_index() {
    let mut state = AppState {
        spatial_result: Some(std::sync::Arc::new(spatial_result_with(&["Fe56"], true))),
        ..Default::default()
    };
    let dir = tempfile::tempdir().expect("tempdir");

    let temp_path = dir.path().join("temperature.png");
    dispatch_save_tile_png(&mut state, 1, "temperature", temp_path.clone());
    assert!(
        state.notices.latest.detail.starts_with("Saved PNG:"),
        "expected temperature tile at n_density to save, got {:?}",
        state.notices.latest.detail
    );
    assert!(temp_path.exists());

    let ghost_path = dir.path().join("ghost.png");
    dispatch_save_tile_png(&mut state, 2, "temperature", ghost_path.clone());
    assert_eq!(
        state.notices.latest.detail,
        "PNG save error: tile 2 no longer exists"
    );
    assert!(!ghost_path.exists());
}

#[cfg(target_os = "linux")]
fn canary_rescues_probe_false_negative() {
    let mut dialogs = FileDialogs::default();
    dialogs.linux.tier = Some(LinuxTier::InApp);
    dialogs.linux.canary_may_upgrade = true;
    dialogs.linux.pending_probe_warning = Some("probe failed".into());
    dialogs.apply_canary_verdict(CanaryVerdict::Working, false);
    assert!(dialogs.linux.tier == Some(LinuxTier::Native));
    assert!(dialogs.warning.is_none(), "rescued probe must not warn");
    assert!(dialogs.linux.pending_probe_warning.is_none());
}

#[cfg(target_os = "linux")]
fn broken_canary_with_zenity_keeps_native_tier() {
    let mut dialogs = FileDialogs::default();
    dialogs.linux.tier = Some(LinuxTier::Native);
    dialogs.linux.active_native = Some(native_request(DialogIntent::ExportDirectory));
    dialogs.apply_canary_verdict(CanaryVerdict::Broken("no backend".into()), true);
    assert!(dialogs.linux.tier == Some(LinuxTier::Native));
    assert!(dialogs.warning.is_none());
    assert!(dialogs.linux.active_native.is_some());
    assert!(dialogs.linux.active_in_app.is_none());
}

#[cfg(target_os = "linux")]
fn broken_canary_without_zenity_downgrades_and_reopens_in_app() {
    let mut dialogs = FileDialogs::default();
    dialogs.linux.tier = Some(LinuxTier::Native);
    dialogs.linux.active_native = Some(native_request(DialogIntent::ExportDirectory));
    dialogs.apply_canary_verdict(CanaryVerdict::Broken("no backend".into()), false);
    assert!(dialogs.linux.tier == Some(LinuxTier::InApp));
    assert!(
        dialogs
            .warning
            .as_deref()
            .is_some_and(|w| w.contains("zenity")),
        "warning must name the fix"
    );
    assert!(dialogs.linux.active_native.is_none());
    assert!(
        dialogs.linux.active_in_app.is_some(),
        "pending request must reopen in-app"
    );
}

#[cfg(target_os = "linux")]
fn inconclusive_canary_surfaces_stashed_probe_warning() {
    let mut dialogs = FileDialogs::default();
    dialogs.linux.tier = Some(LinuxTier::InApp);
    dialogs.linux.canary_may_upgrade = true;
    dialogs.linux.pending_probe_warning = Some("probe failed".into());
    dialogs.apply_canary_verdict(CanaryVerdict::Inconclusive, false);
    assert!(dialogs.linux.tier == Some(LinuxTier::InApp));
    assert_eq!(dialogs.warning.as_deref(), Some("probe failed"));
    assert!(!dialogs.linux.canary_may_upgrade);
}

/// Build a pending request with a disconnected receiver.
#[cfg(target_os = "linux")]
fn native_request(intent: DialogIntent) -> NativeRequest {
    let (_tx, rx) = std::sync::mpsc::channel();
    NativeRequest {
        mode: Mode::PickFile,
        intent,
        opts: DialogOptions::default(),
        rx,
        started: std::time::Instant::now(),
        overlay_forced: false,
    }
}

#[cfg(target_os = "linux")]
fn native_pick_discards_portal_leg_latch() {
    let mut dialogs = FileDialogs::default();
    dialogs.linux.tier = Some(LinuxTier::Native);
    dialogs.apply_native_outcome(
        native_request(DialogIntent::ExportDirectory),
        Some(PathBuf::from("/tmp/picked")),
        Some("Failed to connect to session bus: org.freedesktop.DBus.Error.NoServer".into()),
    );
    assert_eq!(
        dialogs.take_any(),
        Some((DialogIntent::ExportDirectory, PathBuf::from("/tmp/picked")))
    );
    assert!(dialogs.linux.tier == Some(LinuxTier::Native));
    assert!(dialogs.take_warning().is_none());
}

#[cfg(target_os = "linux")]
fn zenity_leg_failure_downgrades_and_reopens_in_app() {
    let mut dialogs = FileDialogs::default();
    dialogs.linux.tier = Some(LinuxTier::Native);
    dialogs.linux.canary_may_upgrade = true;
    dialogs.apply_native_outcome(
        native_request(DialogIntent::OpenProject),
        None,
        Some("Failed to pick file with zenity: not found".into()),
    );
    assert!(dialogs.linux.tier == Some(LinuxTier::InApp));
    assert!(!dialogs.linux.canary_may_upgrade);
    let warning = dialogs.take_warning().expect("warning must be set");
    assert!(warning.contains("zenity"), "got {warning:?}");
    assert!(
        warning.contains("switched to the built-in file browser"),
        "got {warning:?}"
    );
    assert!(
        matches!(
            &dialogs.linux.active_in_app,
            Some((DialogIntent::OpenProject, _))
        ),
        "the pending request must reopen in-app"
    );
    assert!(dialogs.take_any().is_none());
}

#[cfg(target_os = "linux")]
fn portal_only_latch_on_cancel_keeps_native_tier() {
    let mut dialogs = FileDialogs::default();
    dialogs.linux.tier = Some(LinuxTier::Native);
    dialogs.apply_native_outcome(
        native_request(DialogIntent::OpenProject),
        None,
        Some("OpenFile failed: org.freedesktop.DBus.Error.ServiceUnknown".into()),
    );
    assert!(dialogs.linux.tier == Some(LinuxTier::Native));
    assert!(dialogs.take_warning().is_none());
    assert!(dialogs.linux.active_in_app.is_none());
    assert!(dialogs.take_any().is_none());
}

#[cfg(target_os = "linux")]
fn second_request_while_native_pending_does_not_supersede() {
    let mut dialogs = FileDialogs::default();
    dialogs.linux.tier = Some(LinuxTier::Native);
    dialogs.linux.active_native = Some(native_request(DialogIntent::OpenProject));
    dialogs.pending = Some((DialogIntent::ExportDirectory, PathBuf::from("/tmp/x")));
    dialogs.pick_file(DialogIntent::OpenData, DialogOptions::default());
    let req = dialogs
        .linux
        .active_native
        .as_ref()
        .expect("request must stay in flight");
    assert_eq!(req.intent, DialogIntent::OpenProject);
    assert!(req.overlay_forced, "refusal must force the overlay");
    assert_eq!(
        dialogs.take_any(),
        Some((DialogIntent::ExportDirectory, PathBuf::from("/tmp/x")))
    );
}

#[cfg(target_os = "linux")]
fn latched_downgrade_is_never_overturned_by_canary() {
    let mut dialogs = FileDialogs::default();
    dialogs.linux.tier = Some(LinuxTier::Native);
    dialogs.apply_native_outcome(
        native_request(DialogIntent::OpenProject),
        None,
        Some("Failed to pick file with zenity: exit status 1".into()),
    );
    assert!(dialogs.linux.tier == Some(LinuxTier::InApp));
    dialogs.apply_canary_verdict(CanaryVerdict::Working, true);
    assert!(dialogs.linux.tier == Some(LinuxTier::InApp));
}

#[cfg(target_os = "linux")]
fn native_chain_viability_matrix() {
    assert!(native_chain_viable(true, false, false).is_ok());
    assert!(native_chain_viable(false, true, true).is_ok());
    assert!(native_chain_viable(false, true, false).is_err());
    assert!(native_chain_viable(false, false, true).is_err());
    let err = native_chain_viable(false, false, false).unwrap_err();
    assert!(err.contains("zenity"), "message must name the fix: {err}");
}

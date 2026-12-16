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

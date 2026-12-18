//! Project file save and load — AppState ↔ ProjectSnapshot conversion and dialogs.

pub(crate) mod recovery;
mod restore;
mod snapshot;
use restore::state_from_snapshot;
pub(crate) use snapshot::snapshot_from_state;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::fit_display::MapDisplay;
use crate::state::NormalizedData;
use nereids_endf::resonance::ResonanceData;
use nereids_io::project::{EmbeddedData, PROJECT_SCHEMA_VERSION, ProjectSnapshot};
use nereids_io::spectrum::{SpectrumUnit, SpectrumValueKind};

use crate::state::{
    AppState, DataType, EndfStatus, FitFeedback, FitInput, FittingType, GroupMemberState,
    GuidedStep, InputMode, IsotopeEntry, IsotopeGroupEntry, ProvenanceEvent, ProvenanceEventKind,
    ResolutionMode, RoiSelection, SaveDataMode,
};
use crate::widgets::design::library_name;

/// Internal action for the save modal.
enum SaveModalAction {
    None,
    Save,
    Cancel,
}

/// Open the save-mode chooser modal.
pub(crate) fn save_project_dialog(state: &mut AppState) {
    state.show_save_modal = true;
}

/// Save to the current project path.
pub(crate) fn save_project_quick(state: &mut AppState) {
    if let Some(ref path) = state.project_file_path.clone()
        && !state.project_upgrade
    {
        let mode = if state.last_save_mode == SaveDataMode::Embedded && state.sample_data.is_none()
        {
            state
                .notices
                .info("Raw data no longer in memory — saving in linked mode.".into());
            SaveDataMode::Linked
        } else {
            state.last_save_mode
        };
        execute_save(state, path, mode, true);
    } else {
        save_project_dialog(state);
    }
}

/// Ensure the path ends with `.nrd.h5`.
fn ensure_extension(path: PathBuf) -> PathBuf {
    let s = path.to_string_lossy();
    if s.ends_with(".nrd.h5") {
        path
    } else if s.ends_with(".hdf5") {
        let stripped = s.strip_suffix(".hdf5").unwrap();
        PathBuf::from(format!("{stripped}.nrd.h5"))
    } else if s.ends_with(".h5") {
        let stripped = s.strip_suffix(".h5").unwrap();
        PathBuf::from(format!("{stripped}.nrd.h5"))
    } else {
        PathBuf::from(format!("{s}.nrd.h5"))
    }
}

/// Render the save-mode chooser modal window.
pub(crate) fn save_modal(ctx: &egui::Context, state: &mut AppState) {
    if !state.show_save_modal {
        return;
    }

    let can_embed = state.sample_data.is_some();
    let (raw_bytes, compressed_bytes) = if can_embed {
        nereids_io::project::estimate_embedded_size(
            state.sample_data.as_deref(),
            state.open_beam_data.as_deref(),
            state.spectrum_values().map(|v| v.as_slice()),
        )
    } else {
        (0, 0)
    };

    let mut action = SaveModalAction::None;

    egui::Window::new("Save Project")
        .collapsible(false)
        .resizable(false)
        .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
        .show(ctx, |ui| {
            let layer = ui.layer_id();
            ctx.memory_mut(|m| m.set_modal_layer(layer));
            if state.project_upgrade {
                ui.label("Saving upgrades this project to schema 2.2. Older NEREIDS versions cannot open it. Retired settings are lost on upgrade. These can include analysis mode, spatial binning, solver choice, background switches, count ratio, polishing overrides, beam shape and its knot settings. Choose a new name to keep the original.");
            }
            ui.label("Choose how to store raw data:");
            ui.add_space(8.0);

            ui.radio_value(
                &mut state.save_data_mode,
                SaveDataMode::Linked,
                "Link to source files (recommended)",
            );
            ui.add_space(4.0);

            if can_embed {
                ui.radio_value(
                    &mut state.save_data_mode,
                    SaveDataMode::Embedded,
                    "Embed all data (for sharing)",
                );
            } else {
                crate::theme::control(
                    ui,
                    false,
                    egui::RadioButton::new(false, "Embed all data (for sharing)"),
                );
                ui.label("Reload raw data in Load to enable embedding.");
            }

            if state.save_data_mode == SaveDataMode::Embedded && can_embed {
                let ratio = nereids_io::project::EMBED_COMPRESSION_RATIO;
                ui.add_space(8.0);
                crate::widgets::design::card(ui, |ui| {
                    if let Some(ref sample) = state.sample_data {
                        let s = (sample.len() as u64) * 8;
                        ui.label(format!(
                            "Sample: {} \u{2192} ~{}",
                            crate::telemetry::format_bytes(s),
                            crate::telemetry::format_bytes((s as f64 / ratio) as u64),
                        ));
                    }
                    if let Some(ref ob) = state.open_beam_data {
                        let s = (ob.len() as u64) * 8;
                        ui.label(format!(
                            "Open beam: {} \u{2192} ~{}",
                            crate::telemetry::format_bytes(s),
                            crate::telemetry::format_bytes((s as f64 / ratio) as u64),
                        ));
                    }
                    if let Some(sp) = state.spectrum_values() {
                        let s = (sp.len() as u64) * 8;
                        ui.label(format!(
                            "Spectrum: {} \u{2192} ~{}",
                            crate::telemetry::format_bytes(s),
                            crate::telemetry::format_bytes((s as f64 / ratio) as u64),
                        ));
                    }
                    ui.separator();
                    ui.label(format!(
                        "Total: {} \u{2192} ~{}",
                        crate::telemetry::format_bytes(raw_bytes),
                        crate::telemetry::format_bytes(compressed_bytes),
                    ));
                });

                if state.data_type == Some(DataType::Events) {
                    ui.add_space(4.0);
                    ui.colored_label(
                        crate::theme::ThemeColors::from_ctx(ui.ctx()).warning,
                        "\u{26A0} Raw event data is very large. Consider linked mode.",
                    );
                }
            }

            ui.add_space(12.0);

            ui.horizontal(|ui| {
                if crate::widgets::design::btn_primary(ui, "Save project").clicked() {
                    action = SaveModalAction::Save;
                }
                if ui.button("Cancel").clicked() {
                    action = SaveModalAction::Cancel;
                }
            });
        });

    if ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape)) {
        action = SaveModalAction::Cancel;
    }
    match action {
        SaveModalAction::Save => {
            state.show_save_modal = false;
            execute_save_with_dialog(state);
        }
        SaveModalAction::Cancel => {
            state.show_save_modal = false;
        }
        SaveModalAction::None => {}
    }
}

/// Open the project destination picker.
fn execute_save_with_dialog(state: &mut AppState) {
    let mut opts = crate::file_dialog::DialogOptions {
        title: Some("Save NEREIDS Project"),
        filters: vec![("NEREIDS Project", &["nrd.h5"])],
        ..Default::default()
    };

    if let Some(ref existing) = state.project_file_path {
        if let Some(parent) = existing.parent() {
            opts.directory = Some(parent.to_path_buf());
        }
        if let Some(name) = existing.file_name() {
            opts.file_name = Some(name.to_string_lossy().into_owned());
        }
    }

    state.file_dialogs.save_file(
        crate::file_dialog::DialogIntent::SaveProjectAs {
            mode: state.save_data_mode,
        },
        opts,
    );
}

/// Save the selected project with the requested embedding mode.
pub(crate) fn on_save_project_picked(state: &mut AppState, path: PathBuf, mode: SaveDataMode) {
    let target = ensure_extension(path.clone());
    if target == path {
        execute_save(state, &target, mode, true);
    } else if target.symlink_metadata().is_ok() {
        crate::edits::request(
            state,
            true,
            format!(
                "{} already exists. Replace it or cancel and choose another name.",
                target.display()
            ),
            move |s| execute_save(s, &target, mode, true),
        );
    } else {
        execute_save(state, &target, mode, false);
    }
}

fn saved_observations(state: &AppState, snap: &mut ProjectSnapshot) -> Option<String> {
    let report = snap.reports.fit.as_mut()?;
    let arms = report.counts.as_ref()?;
    // An excluded zero pair can be a placeholder in a saved report.
    let incomplete = arms.sample.is_empty()
        || report
            .residuals
            .values
            .iter()
            .zip(&arms.sample)
            .zip(&arms.open)
            .any(|((r, &s), &o)| r.is_none() && s == 0 && o == 0);
    if !incomplete {
        return None;
    }
    let fit = Arc::make_mut(report);
    let error = crate::guided::analyze::run::export_observations(state, fit).err()?;
    Arc::make_mut(fit.counts.as_mut()?).clear_observations();
    Some(format!(
        "Project saved. Measured counts for the saved fit are unavailable. {error}"
    ))
}

/// Write the project on a background thread.
fn execute_save(state: &mut AppState, path: &Path, mode: SaveDataMode, replace: bool) {
    if state.is_saving {
        state.notices.refuse(
            state.guided_step,
            Some(crate::notice::Operation::Save),
            "Save already in progress. Choose Save as again when it finishes.".into(),
        );
        return;
    }

    let mode = if mode == SaveDataMode::Embedded && state.sample_data.is_none() {
        state
            .notices
            .info("Sample data required for embed — saving in linked mode.".into());
        SaveDataMode::Linked
    } else {
        mode
    };

    tracing::info!(path = %path.display(), mode = ?mode, "saving project");

    let path = path.to_path_buf();
    crate::jobs::start(state, crate::notice::Operation::Save, move |state| {
        use crate::notice::operation::FileError;
        use nereids_io::error::IoError;
        let mut snap = snapshot_from_state(state);
        let notice = saved_observations(state, &mut snap);
        let save = || -> Result<(), FileError> {
            let dir = path.parent().unwrap_or_else(|| Path::new("."));
            let stage = tempfile::tempdir_in(dir).map_err(FileError::Destination)?;
            let file = stage.path().join("project.nrd.h5");
            let data = EmbeddedData {
                sample: state.sample_data.as_deref(),
                open_beam: state.open_beam_data.as_deref(),
                spectrum: state.spectrum_values().map(|v| v.as_slice()),
            };
            if mode == SaveDataMode::Embedded {
                nereids_io::project::save_project_with_data(&file, &snap, Some(&data))
            } else {
                nereids_io::project::save_project(&file, &snap)
            }?;
            if !replace {
                // Another writer can claim the normalized name while the project is staged.
                state.progress.publish().map_err(IoError::WriteError)?;
                return tempfile::TempPath::try_from_path(file)
                    .and_then(|p| p.persist_noclobber(&path).map_err(|e| e.error))
                    .map_err(|e| {
                        FileError::Destination(std::io::Error::new(
                            e.kind(),
                            format!("{}: {e}", path.display()),
                        ))
                    });
            }
            #[cfg(unix)]
            match std::fs::metadata(&path) {
                Ok(meta) => std::fs::set_permissions(&file, meta.permissions())
                    .map_err(FileError::Destination)?,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(FileError::Destination(e)),
            }
            nereids_io::project::check_replacement(&path, &file)?;
            state.progress.publish().map_err(IoError::WriteError)?;
            std::fs::rename(file, &path).map_err(FileError::Destination)
        };
        match save() {
            Ok(()) => {
                state.project_file_path = Some(path);
                state.project_upgrade = false;
                state.last_save_mode = mode;
                state
                    .notices
                    .info(notice.unwrap_or_else(|| "Project saved".into()));
                state.log_provenance(ProvenanceEventKind::ProjectSaved, "Project saved");
            }
            Err(e) => state.notices.io(crate::notice::Operation::Save, e),
        }
    });
}

/// ISO 8601 UTC timestamp (no chrono dependency — use SystemTime).
fn chrono_utc_now() -> String {
    let now = std::time::SystemTime::now();
    let d = now
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    let secs = d.as_secs();

    let days = secs / 86400;
    let time_of_day = secs % 86400;
    let hours = time_of_day / 3600;
    let minutes = (time_of_day % 3600) / 60;
    let seconds = time_of_day % 60;

    let (year, month, day) = days_to_ymd(days);
    format!("{year:04}-{month:02}-{day:02}T{hours:02}:{minutes:02}:{seconds:02}Z")
}

/// Convert days since Unix epoch to (year, month, day).
fn days_to_ymd(days: u64) -> (u64, u64, u64) {
    let z = days + 719468;
    let era = z / 146097;
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    (y, m, d)
}

/// Open the project file picker.
pub(crate) fn load_project_dialog(state: &mut AppState) {
    state.file_dialogs.pick_file(
        crate::file_dialog::DialogIntent::OpenProject,
        crate::file_dialog::DialogOptions {
            title: Some("Open NEREIDS Project"),
            filters: vec![("NEREIDS Project", &["nrd.h5", "h5"])],
            ..Default::default()
        },
    );
}

/// Restore a saved desktop project.
pub(crate) fn load_project_from_path(state: &mut AppState, path: &Path) {
    let path = path.to_path_buf();
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    crate::edits::request(
        state,
        state.unsaved,
        format!("Open {name} and discard the unsaved project and results?"),
        move |state| {
            crate::jobs::start(state, crate::notice::Operation::Open, move |state| {
                let path = path.as_path();
                match nereids_analysis::load_project(path)
                    .and_then(|snap| state_from_snapshot(snap, state, path).map_err(Into::into))
                {
                    Ok(()) => {
                        state.remember(path.to_owned());
                        tracing::info!(path = %path.display(), "project loaded");
                    }
                    Err(e) => {
                        if let nereids_analysis::AnalysisError::Io(failure) = &e
                            && let Some(error @ nereids_io::error::IoError::PixelMask(_)) =
                                failure.source.as_deref()
                            && let Ok(review) = recovery::Recovery::read(path, error.to_string())
                        {
                            state.recovery = Some(Box::new(review));
                            return;
                        }
                        tracing::error!(path = %path.display(), error = %e, "project load failed");
                        state.notices.analysis(crate::notice::Operation::Open, e);
                    }
                }
            });
        },
    );
}

/// Parse a timestamp string ("YYYY-MM-DD HH:MM:SS UTC" or ISO 8601) into SystemTime.
fn parse_timestamp(s: &str) -> std::time::SystemTime {
    let s = s
        .trim()
        .trim_end_matches("UTC")
        .trim_end_matches('Z')
        .trim();
    let parts: Vec<&str> = s.splitn(2, ['T', ' ']).collect();
    if parts.len() != 2 {
        return std::time::UNIX_EPOCH;
    }
    let date_parts: Vec<u64> = parts[0].split('-').filter_map(|p| p.parse().ok()).collect();
    let time_parts: Vec<u64> = parts[1].split(':').filter_map(|p| p.parse().ok()).collect();
    if date_parts.len() != 3 || time_parts.len() != 3 {
        return std::time::UNIX_EPOCH;
    }
    let (y, m, d) = (date_parts[0], date_parts[1], date_parts[2]);
    let (h, mi, sec) = (time_parts[0], time_parts[1], time_parts[2]);
    let days = ymd_to_days(y, m, d);
    let total_secs = days
        .checked_mul(86400)
        .and_then(|v| v.checked_add(h * 3600 + mi * 60 + sec));
    match total_secs {
        Some(secs) => std::time::UNIX_EPOCH + std::time::Duration::from_secs(secs),
        None => std::time::UNIX_EPOCH,
    }
}

/// Convert (year, month, day) to days since Unix epoch.
fn ymd_to_days(y: u64, m: u64, d: u64) -> u64 {
    if m <= 2 && y == 0 {
        return 0;
    }
    let y = if m <= 2 { y - 1 } else { y };
    let era = y / 400;
    let yoe = y - era * 400;
    let m_adj = if m > 2 { m - 3 } else { m + 9 };
    let doy = (153 * m_adj + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let base = era * 146097 + doe;
    base.saturating_sub(719468)
}

#[cfg(test)]
mod tests;

const RATIO_REFIT: &str = "Saved fit used transmission ratios. Refit uses the counts likelihood.";

fn recorded_ratio_fit(snap: &ProjectSnapshot) -> bool {
    use nereids_io::project::settings::SavedMetric::{ChiSquare, Unscaled, Unweighted};
    let reports = &snap.reports;
    let paired = if snap.input_mode.is_empty() {
        snap.data_type != "transmission"
    } else {
        snap.input_mode != "transmission_tiff"
    };
    if paired
        && ((reports.fit.is_none()
            && snap.single_fit_densities.is_some()
            && matches!(snap.saved_metric, ChiSquare | Unweighted | Unscaled))
            || (reports.map.is_none()
                && snap.density_maps.is_some()
                && matches!(snap.saved_map_metric, ChiSquare | Unweighted | Unscaled)))
    {
        return true;
    }
    [
        reports.fit.as_ref().map(|f| &f.provenance),
        reports.map.as_ref().map(|m| &m.provenance),
        reports
            .calibration
            .as_ref()
            .and_then(|c| c.provenance.as_ref()),
    ]
    .into_iter()
    .flatten()
    .any(|p| p.exposure.is_some() && p.settings.path == nereids_analysis::FitPath::Transmission)
}

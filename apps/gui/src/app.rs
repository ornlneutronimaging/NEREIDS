//! Main application structure and egui App implementation.

use crate::guided;
use crate::state::{
    AppState, EndfStatus, FetchTarget, GuidedStep, ProvenanceEventKind, SaveDataMode, SessionCache,
};
use crate::theme;
use crate::widgets;

/// NEREIDS desktop application.
pub(crate) struct NereidsApp {
    pub(crate) state: AppState,
    pub(crate) memory: crate::telemetry::MemoryTelemetry,
    preferences: Preferences,
}

#[derive(Default, serde::Serialize, serde::Deserialize)]
#[serde(default)]
struct Preferences {
    expert: bool,
    theme: crate::state::ThemePreference,
    recent: Vec<std::path::PathBuf>,
}

impl Preferences {
    fn read(state: &AppState) -> Self {
        Self {
            expert: state.expert,
            theme: state.theme_preference,
            recent: state.recent.clone(),
        }
    }
    fn changed(&self, state: &AppState) -> bool {
        self.expert != state.expert
            || self.theme != state.theme_preference
            || self.recent != state.recent
    }
}

const SESSION_CACHE_KEY: &str = "nereids_session_cache";

impl NereidsApp {
    pub(crate) fn new(ctx: &egui::Context, storage: Option<&dyn eframe::Storage>) -> Self {
        let mut fonts = egui::FontDefinitions::default();
        fonts.font_data.insert(
            "dejavu".to_owned(),
            std::sync::Arc::new(egui::FontData::from_static(include_bytes!(
                "../assets/DejaVuSans.ttf"
            ))),
        );
        fonts
            .families
            .entry(egui::FontFamily::Proportional)
            .or_default()
            .push("dejavu".to_owned());
        ctx.set_fonts(fonts);

        let mut state = AppState::default();

        if let Some(storage) = storage
            && let Some(cache) = eframe::get_value::<SessionCache>(storage, SESSION_CACHE_KEY)
        {
            state.cached_session = Some(cache);
        }

        let preferences = storage
            .and_then(|s| {
                eframe::get_value::<Preferences>(s, "preferences").or_else(|| {
                    let (expert, theme, recent) = eframe::get_value(s, "preferences")?;
                    Some(Preferences {
                        expert,
                        theme,
                        recent,
                    })
                })
            })
            .unwrap_or_default();
        state.expert = preferences.expert;
        state.theme_preference = preferences.theme;
        state.recent = preferences.recent.clone();
        Self {
            preferences,
            state,
            memory: crate::telemetry::MemoryTelemetry::new(),
        }
    }

    fn save_session_cache(&self, storage: &mut dyn eframe::Storage) {
        eframe::set_value(storage, "preferences", &Preferences::read(&self.state));
        if let Some(cache) =
            SessionCache::from_state(&self.state).or_else(|| self.state.cached_session.clone())
        {
            eframe::set_value(storage, SESSION_CACHE_KEY, &cache);
        } else {
            storage.set_string(SESSION_CACHE_KEY, String::new());
        }
        storage.flush();
    }

    fn wait_for_background_save(&mut self) {
        if let Some(handle) = self.state.save_join_handle.take() {
            handle.join().ok();
        }
    }
}

impl eframe::App for NereidsApp {
    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.wait_for_background_save();

        crate::logging::shutdown();
    }

    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        self.save_session_cache(storage);
    }

    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();

        let resolved = theme::resolve_dark_mode(&ctx, self.state.theme_preference);
        if self.state.last_applied_dark_mode != Some(resolved) {
            theme::apply_theme(&ctx, self.state.theme_preference);
            self.state.last_applied_dark_mode = Some(resolved);
        }

        self.state.egui_ctx = Some(ctx.clone());

        poll_pending_tasks(&mut self.state);

        self.memory.refresh(ctx.input(|i| i.time));

        if self.state.pending_spatial.is_some()
            || self.state.is_fetching_endf
            || self.state.is_fetching_fm_endf
            || self.state.is_fetching_detect_endf
            || self.state.is_saving
        {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        }

        guided::shortcuts(&ctx, &mut self.state);
        widgets::toolbar::toolbar(ui, &mut self.state);

        if let Some(msg) = self.state.file_dialogs.take_warning() {
            self.state.native_dialog_warning = Some(msg);
        }
        if let Some(msg) = &self.state.native_dialog_warning {
            let mut dismissed = false;
            egui::Panel::top("native_dialog_warning").show_inside(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(egui::RichText::new("\u{26A0}").color(ui.visuals().warn_fg_color));
                    ui.label(msg.as_str());
                    if ui.small_button("Dismiss").clicked() {
                        dismissed = true;
                    }
                });
            });
            if dismissed {
                self.state.native_dialog_warning = None;
            }
        }

        widgets::statusbar::status_bar(ui, &self.state, self.memory.rss_bytes);

        guided::history_window(&ctx, &mut self.state);
        egui::CentralPanel::default().show_inside(ui, |ui| {
            egui::ScrollArea::vertical()
                .id_salt(self.state.guided_step as usize)
                .auto_shrink([false, true])
                .show(ui, |ui| {
                    ui.add_space(12.);
                    guided::guided_content(ui, &mut self.state);
                });
        });

        crate::project::save_modal(&ctx, &mut self.state);

        crate::widgets::periodic_table::periodic_table_modal(&ctx, &mut self.state);

        self.state.file_dialogs.update(&ctx);
        crate::file_dialog::dispatch_results(&mut self.state);
        if self.preferences.changed(&self.state)
            && let Some(storage) = frame.storage_mut()
        {
            self.preferences = Preferences::read(&self.state);
            eframe::set_value(storage, "preferences", &self.preferences);
            storage.flush();
        }
    }
}

/// Poll background task channels and apply results to state.
fn poll_pending_tasks(state: &mut AppState) {
    if let Some(ref rx) = state.pending_spatial {
        match rx.try_recv() {
            Ok(Ok((result, counts))) => {
                state.counts_spatial = counts;
                tracing::info!(
                    converged = result.n_converged,
                    total = result.n_total,
                    warnings = result.warnings.len(),
                    complete = !result.partial(),
                    "spatial map returned"
                );
                state.status_message = if result.partial() {
                    crate::state::MAP_CANCELLED.into()
                } else if result.warnings.is_empty() {
                    format!(
                        "Spatial map: {}/{} converged",
                        result.n_converged, result.n_total
                    )
                } else {
                    format!(
                        "Spatial map: {}/{} converged — \u{26A0} {} configuration warning(s), see Results",
                        result.n_converged,
                        result.n_total,
                        result.warnings.len()
                    )
                };
                state.log_provenance(
                    ProvenanceEventKind::AnalysisRun,
                    if result.partial() {
                        format!(
                            "Spatial mapping cancelled. Kept {} fitted pixels.",
                            result.n_converged
                        )
                    } else {
                        format!(
                            "Spatial mapping: {}/{} converged",
                            result.n_converged, result.n_total
                        )
                    },
                );
                let count = result.density_count();
                state.selected_roi = None;
                state.clear_spectrum_fit();
                state.map_changed = state.pending_changed;
                state.spatial_result = Some(result);
                state.init_tile_display(count);
                state.results_tab = 0;
                if state.guided_step == GuidedStep::Analyze {
                    state.guided_step = GuidedStep::Results;
                }
                state.is_fitting = false;
                state.fitting_progress = None;
                state.pending_spatial = None;
                state.clear_dirty();
            }
            Ok(Err(err_msg)) => {
                state.status_message = if !state.is_fitting
                    || matches!(err_msg, nereids_analysis::AnalysisError::Cancelled)
                {
                    crate::state::MAP_CANCELLED.into()
                } else {
                    tracing::error!(error = %err_msg, "spatial map failed");
                    format!("Spatial map error: {err_msg}")
                };
                state.is_fitting = false;
                state.fitting_progress = None;
                state.pending_spatial = None;
            }
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                state.status_message = if state.is_fitting {
                    tracing::error!("spatial map task disconnected without result");
                    "Spatial map task failed".into()
                } else {
                    crate::state::MAP_CANCELLED.into()
                };
                state.is_fitting = false;
                state.fitting_progress = None;
                state.pending_spatial = None;
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => {}
        }
    }

    if let Some(ref rx) = state.pending_endf {
        let mut disconnected = false;
        loop {
            match rx.try_recv() {
                Ok(fetch) => {
                    if let Some(entry) = state
                        .isotope_entries
                        .iter_mut()
                        .find(|e| e.z == fetch.z && e.a == fetch.a)
                    {
                        match &fetch.result {
                            Ok(data) => {
                                entry.resonance_data = Some(data.clone());
                                entry.endf_status = EndfStatus::Loaded;
                                state.status_message = format!("Loaded {}", fetch.symbol);
                                state.spatial_result = None;
                                state.pixel_fit_result = None;
                                state.counts_pixel = None;
                                state.counts_spatial = None;
                            }
                            Err(msg) => {
                                tracing::debug!(symbol = %fetch.symbol, error = %msg, "ENDF fetch failed");
                                entry.endf_status = EndfStatus::Failed;
                                state.status_message = msg.clone();
                            }
                        }
                    }
                    for group in &mut state.isotope_groups {
                        if let Some(member) = group
                            .members
                            .iter_mut()
                            .find(|m| (m.z, m.a) == (fetch.z, fetch.a))
                        {
                            match &fetch.result {
                                Ok(data) => {
                                    member.resonance_data = Some(data.clone());
                                    member.endf_status = EndfStatus::Loaded;
                                    state.status_message = format!("Loaded {}", fetch.symbol);
                                    state.spatial_result = None;
                                    state.pixel_fit_result = None;
                                    state.counts_pixel = None;
                                    state.counts_spatial = None;
                                }
                                Err(msg) => {
                                    tracing::debug!(symbol = %fetch.symbol, error = %msg, "ENDF group-member fetch failed");
                                    member.endf_status = EndfStatus::Failed;
                                    state.status_message = msg.clone();
                                }
                            }
                            break;
                        }
                    }
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    disconnected = true;
                    break;
                }
            }
        }
        if disconnected {
            let loaded_count = state
                .isotope_entries
                .iter()
                .filter(|e| e.enabled && e.resonance_data.is_some())
                .count();
            let group_loaded_count: usize = state
                .isotope_groups
                .iter()
                .filter(|g| g.enabled)
                .map(|g| {
                    g.members
                        .iter()
                        .filter(|m| m.resonance_data.is_some())
                        .count()
                })
                .sum();
            let any_missing_iso = state
                .isotope_entries
                .iter()
                .any(|e| e.enabled && e.resonance_data.is_none());
            let any_missing_grp = state
                .isotope_groups
                .iter()
                .any(|g| g.enabled && g.members.iter().any(|m| m.resonance_data.is_none()));
            if !any_missing_iso && !any_missing_grp {
                state.status_message = "All ENDF data loaded".into();
            }
            let total = loaded_count + group_loaded_count;
            let failed_iso = state
                .isotope_entries
                .iter()
                .filter(|e| e.enabled && e.endf_status == EndfStatus::Failed)
                .count();
            let failed_grp: usize = state
                .isotope_groups
                .iter()
                .filter(|g| g.enabled)
                .map(|g| {
                    g.members
                        .iter()
                        .filter(|m| m.endf_status == EndfStatus::Failed)
                        .count()
                })
                .sum();
            let failed = failed_iso + failed_grp;
            if failed > 0 {
                tracing::warn!(
                    failed,
                    loaded = total,
                    "ENDF batch (configure) had failures"
                );
            }
            tracing::info!(loaded = total, "ENDF batch fetch finished (configure)");
            state.log_provenance(
                ProvenanceEventKind::ConfigChanged,
                format!("Fetched ENDF data for {total} isotopes"),
            );
            state.is_fetching_endf = false;
            state.pending_endf = None;
        }
    }

    if let Some(ref rx) = state.pending_fm_endf {
        let mut disconnected = false;
        loop {
            match rx.try_recv() {
                Ok(fetch) => {
                    crate::guided::tool_groups::receive(&mut state.fm_groups, &fetch);
                    state.fm_spectrum = None;
                    if let Some(entry) = state
                        .fm_isotope_entries
                        .iter_mut()
                        .find(|e| e.z == fetch.z && e.a == fetch.a)
                    {
                        match fetch.result {
                            Ok(data) => {
                                entry.resonance_data = Some(data);
                                entry.endf_status = EndfStatus::Loaded;
                                state.status_message = format!("FM: loaded {}", fetch.symbol);
                                state.fm_spectrum = None;
                                state.fm_per_isotope_spectra.clear();
                            }
                            Err(msg) => {
                                tracing::debug!(symbol = %fetch.symbol, error = %msg, "FM ENDF fetch failed");
                                entry.endf_status = EndfStatus::Failed;
                                state.status_message = msg;
                            }
                        }
                    }
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    disconnected = true;
                    break;
                }
            }
        }
        if disconnected {
            if !state
                .fm_isotope_entries
                .iter()
                .any(|e| e.enabled && e.resonance_data.is_none())
                && state
                    .fm_groups
                    .iter()
                    .all(|g| !g.enabled || g.overall_status() == EndfStatus::Loaded)
            {
                state.status_message = "FM: all ENDF data loaded".into();
            }
            let failed_fm = state
                .fm_isotope_entries
                .iter()
                .filter(|e| e.enabled && e.endf_status == EndfStatus::Failed)
                .count();
            if failed_fm > 0 {
                tracing::warn!(
                    failed = failed_fm,
                    "ENDF batch (forward model) had failures"
                );
            }
            tracing::info!("ENDF batch fetch finished (forward model)");
            state.is_fetching_fm_endf = false;
            state.pending_fm_endf = None;
        }
    }

    if let Some(ref rx) = state.pending_detect_endf {
        let mut disconnected = false;
        loop {
            match rx.try_recv() {
                Ok(fetch) => match fetch.target {
                    FetchTarget::DetectMatrix => {
                        crate::guided::tool_groups::receive(&mut state.detect_groups, &fetch);
                        state.detect_results.clear();
                        if let Some(entry) = state
                            .detect_matrix_entries
                            .iter_mut()
                            .find(|e| e.z == fetch.z && e.a == fetch.a)
                        {
                            match fetch.result {
                                Ok(data) => {
                                    entry.resonance_data = Some(data);
                                    entry.endf_status = EndfStatus::Loaded;
                                    state.status_message =
                                        format!("Detect: loaded matrix {}", fetch.symbol);
                                }
                                Err(msg) => {
                                    tracing::debug!(symbol = %fetch.symbol, error = %msg, "Detect matrix ENDF fetch failed");
                                    entry.endf_status = EndfStatus::Failed;
                                    state.status_message = msg;
                                }
                            }
                        }
                    }
                    FetchTarget::DetectTrace => {
                        if let Some(entry) = state
                            .detect_trace_entries
                            .iter_mut()
                            .find(|e| e.z == fetch.z && e.a == fetch.a)
                        {
                            match fetch.result {
                                Ok(data) => {
                                    entry.resonance_data = Some(data);
                                    entry.endf_status = EndfStatus::Loaded;
                                    state.status_message =
                                        format!("Detect: loaded trace {}", fetch.symbol);
                                }
                                Err(msg) => {
                                    tracing::debug!(symbol = %fetch.symbol, error = %msg, "Detect trace ENDF fetch failed");
                                    entry.endf_status = EndfStatus::Failed;
                                    state.status_message = msg;
                                }
                            }
                        }
                    }
                    _ => {}
                },
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    disconnected = true;
                    break;
                }
            }
        }
        if disconnected {
            let total_traces = state.detect_trace_entries.len();
            let loaded_traces = state
                .detect_trace_entries
                .iter()
                .filter(|t| t.resonance_data.is_some())
                .count();
            let group_members = state
                .detect_groups
                .iter()
                .filter(|g| g.enabled)
                .flat_map(|g| &g.members);
            let total_matrix = state.detect_matrix_entries.len() + group_members.clone().count();
            let loaded_matrix = state
                .detect_matrix_entries
                .iter()
                .filter(|m| m.resonance_data.is_some())
                .count()
                + group_members.filter(|m| m.resonance_data.is_some()).count();

            if loaded_matrix == total_matrix && loaded_traces == total_traces {
                state.status_message = "Detect: all ENDF data loaded".into();
            } else {
                let mut parts = Vec::new();
                if loaded_matrix < total_matrix {
                    let unsupported = total_matrix - loaded_matrix;
                    parts.push(format!(
                        "{} of {} matrix isotopes loaded ({} not supported)",
                        loaded_matrix, total_matrix, unsupported
                    ));
                }
                if loaded_traces < total_traces {
                    let unsupported = total_traces - loaded_traces;
                    parts.push(format!(
                        "{} of {} trace isotopes loaded ({} not supported)",
                        loaded_traces, total_traces, unsupported
                    ));
                }
                if !parts.is_empty() {
                    state.status_message = format!("Detect: {}", parts.join("; "));
                }
            }
            let failed_matrix = total_matrix.saturating_sub(loaded_matrix);
            let failed_traces = total_traces.saturating_sub(loaded_traces);
            if failed_matrix > 0 || failed_traces > 0 {
                tracing::warn!(
                    failed_matrix,
                    failed_traces,
                    "ENDF batch (detectability) had failures"
                );
            }
            tracing::info!(
                matrix_loaded = loaded_matrix,
                matrix_total = total_matrix,
                trace_loaded = loaded_traces,
                trace_total = total_traces,
                "ENDF batch fetch finished (detectability)"
            );
            state.is_fetching_detect_endf = false;
            state.pending_detect_endf = None;
        }
    }

    if let Some(ref rx) = state.pending_save {
        match rx.try_recv() {
            Ok(Ok((path, mode))) => {
                let mode_label = match mode {
                    SaveDataMode::Linked => "linked",
                    SaveDataMode::Embedded => "embedded",
                };
                tracing::info!(path = %path.display(), mode = %mode_label, "project saved");
                state.project_file_path = Some(path.clone());
                state.remember(path.clone());
                state.last_save_mode = mode;
                state.status_message =
                    format!("Project saved ({mode_label}) to {}", path.display());
                state.log_provenance(
                    ProvenanceEventKind::ProjectSaved,
                    format!("Saved ({mode_label}) to {}", path.display()),
                );
                state.is_saving = false;
                state.pending_save = None;
                state.save_join_handle = None;
            }
            Ok(Err(msg)) => {
                tracing::error!(error = %msg, "project save failed");
                state.status_message = format!("Save failed: {msg}");
                state.is_saving = false;
                state.pending_save = None;
                state.save_join_handle = None;
            }
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                tracing::error!("save task disconnected without result");
                state.status_message = "Save task failed unexpectedly".into();
                state.is_saving = false;
                state.pending_save = None;
                state.save_join_handle = None;
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => {}
        }
    }
}

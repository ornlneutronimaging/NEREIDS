//! Main application structure and egui App implementation.

use crate::guided;
use crate::state::{AppState, SessionCache};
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
}

impl eframe::App for NereidsApp {
    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        if let Some(handle) = self.state.save_join_handle.take() {
            let _ = handle.join();
        }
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

        crate::jobs::poll(&mut self.state);
        self.state.notices.source = self.state.guided_step;
        self.memory.refresh(ctx.input(|i| i.time));
        if self.state.job.is_some() {
            ctx.request_repaint_after(std::time::Duration::from_millis(60));
        }
        guided::shortcuts(&ctx, &mut self.state);
        widgets::toolbar::toolbar(ui, &mut self.state);

        if let Some(msg) = self.state.file_dialogs.take_warning() {
            self.state.notices.warn(
                "The system file picker is unavailable. Use the built-in picker.",
                msg,
                crate::notice::Action::Log,
            );
        }
        widgets::statusbar::status_bar(ui, &mut self.state, self.memory.rss_bytes);
        let before = ctx
            .input(|i| !i.events.is_empty() || i.pointer.any_down())
            .then(|| crate::edits::before(&self.state))
            .flatten();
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
        crate::edits::after(
            &mut self.state,
            before,
            ctx.input(|i| i.pointer.primary_down()),
        );
        crate::edits::prompts(&ctx, &mut self.state);
        crate::notice::log_view(&ctx, &mut self.state);
        self.state.text_was_focused = ctx.text_edit_focused();
        if self.preferences.changed(&self.state)
            && let Some(storage) = frame.storage_mut()
        {
            self.preferences = Preferences::read(&self.state);
            eframe::set_value(storage, "preferences", &self.preferences);
            storage.flush();
        }
    }
}

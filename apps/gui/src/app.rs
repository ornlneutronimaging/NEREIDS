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
    dialog_focus: Option<Option<egui::Id>>,
}

#[derive(Default, serde::Serialize, serde::Deserialize)]
#[serde(default)]
struct Preferences {
    expert: bool,
    theme: crate::state::ThemePreference,
    display: theme::Display,
    recent: Vec<std::path::PathBuf>,
}

impl Preferences {
    fn read(state: &AppState) -> Self {
        Self {
            expert: state.expert,
            theme: state.theme_preference,
            display: state.display,
            recent: state.recent.clone(),
        }
    }
    fn changed(&self, state: &AppState) -> bool {
        self.expert != state.expert
            || self.theme != state.theme_preference
            || self.display != state.display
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
                        display: Default::default(),
                    })
                })
            })
            .unwrap_or_default();
        state.expert = preferences.expert;
        state.display = preferences.display;
        state.theme_preference = preferences.theme;
        state.recent = preferences.recent.clone();
        Self {
            preferences,
            dialog_focus: None,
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
    fn logic(&mut self, ctx: &egui::Context, _: &mut eframe::Frame) {
        // eframe can skip ui while the window is minimized or covered.
        crate::edits::close_requested(ctx, &mut self.state);
    }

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
        if self.state.last_applied_dark_mode != Some(resolved)
            || theme::settings(&ctx) != self.state.display
        {
            theme::apply_theme(&ctx, resolved, self.state.display);
            self.state.last_applied_dark_mode = Some(resolved);
        }

        self.state.egui_ctx = Some(ctx.clone());

        crate::jobs::poll(&mut self.state);
        theme::register_isotopes(&ctx, &self.state);
        self.state.notices.source = self.state.guided_step;
        self.memory.refresh(ctx.input(|i| i.time));
        let focus = ctx.memory(|m| m.focused());
        if self.dialog_focus.is_some()
            && !matches!(self.state.confirm, Some(crate::edits::Confirm::Close))
            && focus.is_none()
            && ctx.memory(|m| m.top_modal_layer().is_some())
        {
            ctx.memory_mut(|m| m.move_focus(egui::FocusDirection::Next));
        }
        guided::shortcuts(&ctx, &mut self.state);
        let help = widgets::toolbar::toolbar(ui, &mut self.state);

        if let Some(msg) = self.state.file_dialogs.take_warning() {
            self.state.notices.warn(
                "The system file picker is unavailable. Enter the path instead.",
                msg,
                crate::notice::Action::Log,
            );
        }

        if self.state.guided_step == crate::state::GuidedStep::Analyze {
            guided::analyze::ensure_selected_pixel(&mut self.state);
        }
        let input = ctx.input(|i| {
            i.pointer.any_down()
                || i.events.iter().any(|e| {
                    !matches!(e, egui::Event::PointerMoved(_) | egui::Event::MouseMoved(_))
                })
        });
        let before = input.then(|| crate::edits::before(&self.state)).flatten();
        let s = &self.state;
        let input_mode = s.input_mode;
        let settings = (input
            && (!s.unsaved || s.is_saving)
            && (s.guided_step != crate::state::GuidedStep::Landing || s.periodic_table_open))
            .then(|| crate::project::settings(s));
        guided::history_window(&ctx, &mut self.state);
        let mut content = ui.available_rect_before_wrap();
        content.max.y -= widgets::statusbar::height(ui);
        let mut page = ui.new_child(egui::UiBuilder::new().max_rect(content));
        egui::CentralPanel::default().show_inside(&mut page, |ui| {
            let _page = egui::ScrollArea::vertical()
                .id_salt(self.state.guided_step as usize)
                .auto_shrink([false, true])
                .show(ui, |ui| {
                    if self.state.guided_step != crate::state::GuidedStep::Analyze
                        || ui.available_width() >= 1100.
                    {
                        ui.add_space(12.);
                    }
                    #[cfg(test)]
                    ctx.data_mut(|d| d.insert_temp(egui::Id::new("page clip"), ui.clip_rect()));
                    guided::guided_content(ui, &mut self.state);
                });
            #[cfg(test)]
            ctx.data_mut(|d| {
                d.insert_temp(
                    egui::Id::new("page viewport"),
                    (_page.inner_rect, _page.content_size),
                )
            });
        });

        widgets::statusbar::status_bar(ui, &mut self.state, self.memory.rss_bytes);
        widgets::toolbar::about(&ctx, &mut self.state);
        crate::project::save_modal(&ctx, &mut self.state);

        crate::widgets::periodic_table::periodic_table_modal(&ctx, &mut self.state);

        self.state.file_dialogs.update(&ctx);
        crate::file_dialog::dispatch_results(&mut self.state);
        let editing = ctx
            .interaction_snapshot(|i| i.dragged.or(i.drag_stopped).or(i.clicked))
            .or_else(|| {
                ctx.memory(|m| m.focused())
                    .filter(|_| ctx.text_edit_focused())
            });
        crate::edits::after(&mut self.state, before, editing);
        // Switching input kind starts a new project.
        if self.state.input_mode == input_mode
            && settings.is_some_and(|v| v != crate::project::settings(&self.state))
        {
            self.state.unsaved = true;
            self.state.history.edited_during_save |= self.state.is_saving;
        }
        crate::edits::close_requested(&ctx, &mut self.state);
        crate::edits::prompts(&ctx, &mut self.state);
        #[cfg(any(target_os = "macos", windows))]
        crate::quit::GUARDED.set(crate::edits::needs_confirmation(&self.state));
        crate::notice::log_view(&ctx, &mut self.state);
        let s = &self.state;
        let dialog = help.is_some()
            || s.about
            || s.show_history_window
            || s.show_analyze_fit_info
            || s.show_isotope_track_picker
            || s.notices.details.is_some()
            || s.file_dialogs.dialog_in_flight()
            || s.periodic_table_open
            || s.show_save_modal
            || s.confirm.is_some()
            || s.notices.log.is_some();
        if dialog && self.dialog_focus.is_none() {
            self.dialog_focus = Some(help.or(focus));
            ctx.memory_mut(|m| {
                if let Some(id) = m.focused()
                    && Some(id) == focus
                {
                    m.surrender_focus(id);
                }
            });
            ctx.request_repaint();
        } else if !dialog && self.dialog_focus.is_some() {
            if ctx.memory(|m| m.top_modal_layer().is_none())
                && let Some(Some(id)) = self.dialog_focus.take()
            {
                ctx.memory_mut(|m| m.request_focus(id));
            }
            ctx.request_repaint();
        }
        if self.state.job.is_some() || !self.state.retiring.is_empty() {
            ctx.request_repaint_after(std::time::Duration::from_millis(60));
        }
        theme::focus_ring(&ctx);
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

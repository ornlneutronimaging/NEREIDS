//! Main application structure and egui App implementation.

use crate::guided;
use crate::state::{AppState, SessionCache};
use crate::theme;
use crate::widgets;

/// NEREIDS desktop application.
pub(crate) struct NereidsApp {
    pub(crate) state: AppState,
    pub(crate) memory: crate::telemetry::MemoryTelemetry,
    preserve_session: bool,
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

const LEGACY: &str = "nereids_session_cache";
const SESSION: &str = "nereids_session";

fn read_session(storage: &dyn eframe::Storage, state: &mut AppState) -> Result<(), String> {
    let damaged = || "The saved session is damaged. Its contents will be preserved.".to_string();
    if let Some(raw) = storage.get_string(SESSION) {
        if raw.is_empty() {
            return Ok(());
        }
        let doc: serde_json::Value = serde_json::from_str(&raw).map_err(|_| damaged())?;
        nereids_io::project::check_version(doc["schema_version"].as_str().ok_or_else(damaged)?)
            .map_err(|e| e.to_string())?;
        if doc["payload"]
            .get("temperature_k")
            .is_some_and(|v| !v.is_number() && !v.is_null())
        {
            return Err(damaged());
        }
        let cache: SessionCache =
            serde_json::from_value(doc["payload"].clone()).map_err(|_| damaged())?;
        let mut unknown = Vec::new();
        nereids_io::project::unknown_keys("", &doc, &session_document(&cache), &mut unknown);
        if !unknown.is_empty() {
            return Err(format!(
                "Session keys {} are unsupported. Use the NEREIDS version that saved them. This session will not be overwritten.",
                unknown.join(", ")
            ));
        }
        state.cached_session = Some(cache);
    } else if storage.get_string(LEGACY).is_some_and(|s| !s.is_empty()) {
        let mut cache: SessionCache = eframe::get_value(storage, LEGACY).ok_or_else(damaged)?;
        cache.upgrade_choices();
        state.cached_session = Some(cache);
        state.notices.refuse(
            state.guided_step,
            None,
            "Saving creates a schema 2.2 session. Older NEREIDS versions keep the original session, including any settings this version cannot read."
                .into(),
        );
    }
    Ok(())
}

fn session_document(cache: &SessionCache) -> serde_json::Value {
    serde_json::json!({
        "schema_version": nereids_io::export::SCHEMA_VERSION,
        "writer_version": env!("CARGO_PKG_VERSION"),
        "payload": cache
    })
}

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

        let preserve_session = storage.is_some_and(|s| {
            if let Err(message) = read_session(s, &mut state) {
                state.notices.refuse(state.guided_step, None, message);
                return true;
            }
            false
        });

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
            preserve_session,
            preferences,
            dialog_focus: None,
            state,
            memory: crate::telemetry::MemoryTelemetry::new(),
        }
    }

    fn save_session_cache(&self, storage: &mut dyn eframe::Storage) {
        eframe::set_value(storage, "preferences", &Preferences::read(&self.state));
        if !self.preserve_session {
            let cache =
                SessionCache::from_state(&self.state).or_else(|| self.state.cached_session.clone());
            let value = cache
                .map(|c| session_document(&c).to_string())
                .unwrap_or_default();
            storage.set_string(SESSION, value);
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
        if self.state.recovery.is_none() {
            self.save_session_cache(storage);
        }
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
        if crate::project::recovery::show(ui, &mut self.state) {
            return;
        }
        theme::register_isotopes(&ctx, &self.state);
        self.state.notices.source = self.state.guided_step;
        self.memory.refresh(ctx.input(|i| i.time));
        let focus = ctx.memory(|m| m.focused());
        if self.dialog_focus.is_some()
            && focus.is_none()
            && ctx.memory(|m| m.top_modal_layer().is_some())
        {
            ctx.memory_mut(|m| m.move_focus(egui::FocusDirection::Next));
        }
        guided::shortcuts(&ctx, &mut self.state);
        let help = widgets::toolbar::toolbar(ui, &mut self.state);

        if let Some(msg) = self.state.file_dialogs.take_warning() {
            self.state.notices.warn(
                "The system file picker is unavailable. Use the built-in picker.",
                msg,
                crate::notice::Action::Log,
            );
        }

        let before = ctx
            .input(|i| !i.events.is_empty() || i.pointer.any_down())
            .then(|| crate::edits::before(&self.state))
            .flatten();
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
        crate::edits::after(
            &mut self.state,
            before,
            ctx.input(|i| i.pointer.primary_down()),
        );
        crate::edits::prompts(&ctx, &mut self.state, self.dialog_focus.is_none());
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

#[cfg(test)]
pub(crate) fn session_versions(cache: &SessionCache) {
    #[derive(Default)]
    struct Store(std::collections::HashMap<String, String>);
    impl eframe::Storage for Store {
        fn get_string(&self, k: &str) -> Option<String> {
            self.0.get(k).cloned()
        }
        fn set_string(&mut self, k: &str, v: String) {
            self.0.insert(k.into(), v);
        }
        fn flush(&mut self) {}
    }
    let mut store = Store::default();
    eframe::set_value(&mut store, LEGACY, cache);
    let open = |s: &Store| NereidsApp::new(&egui::Context::default(), Some(s));
    let app = open(&store);
    assert!(app.state.notices.latest.summary.contains("Older NEREIDS"));
    assert!(!store.0.contains_key(SESSION));
    app.save_session_cache(&mut store);
    assert!(!store.0[LEGACY].is_empty());
    let valid: serde_json::Value = serde_json::from_str(&store.0[SESSION]).unwrap();
    assert_eq!(valid["schema_version"], "2.2");
    assert_eq!(
        valid["payload"],
        serde_json::to_value(open(&store).state.cached_session.unwrap()).unwrap()
    );
    let mut old = cache.clone();
    old.counts_charge_ratio_override = Some(2.);
    for resume in [false, true] {
        let mut earlier = Store::default();
        eframe::set_value(&mut earlier, LEGACY, &old);
        let raw = earlier.0[LEGACY].replace(
            "counts_charge_ratio_override:",
            "other_choice:77,kl_c_ratio:",
        );
        assert!(raw.contains("kl_c_ratio:Some(2.0)"));
        earlier.0.insert(LEGACY.into(), raw.clone());
        let mut app = open(&earlier);
        if resume {
            app.state
                .cached_session
                .take()
                .unwrap()
                .apply_to(&mut app.state);
        }
        app.save_session_cache(&mut earlier);
        assert_eq!(earlier.0[LEGACY], raw);
        let mut reopened = open(&earlier);
        reopened
            .state
            .cached_session
            .take()
            .unwrap()
            .apply_to(&mut reopened.state);
        assert_eq!(reopened.state.counts_charge_ratio_override, Some(2.));
    }
    let mut invalid = valid.clone();
    invalid["payload"]["temperature_k"] = "bad".into();
    let mut extra = valid.clone();
    extra["payload"]["unknown_key"] = true.into();
    for (raw, word) in [
        (invalid.to_string(), "damaged"),
        (extra.to_string(), "unknown_key"),
        (r#"{"schema_version":"3.0"}"#.into(), "3.0"),
        ("invalid".into(), "damaged"),
    ] {
        store.0.insert(SESSION.into(), raw.clone());
        let app = open(&store);
        assert!(app.state.cached_session.is_none());
        assert!(app.state.notices.latest.summary.contains(word));
        app.save_session_cache(&mut store);
        assert_eq!(store.0[SESSION], raw);
    }
}

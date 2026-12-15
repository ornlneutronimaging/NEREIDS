use crate::state::{AppState, GuidedStep, PeriodicTableTarget};

pub(crate) fn landing_step(ui: &mut egui::Ui, state: &mut AppState) {
    ui.add_space(48.);
    if super::title(ui, state, "Open data", None) {
        super::load::open_data(state);
    }
    ui.add_space(8.);
    ui.horizontal(|ui| {
        ui.label("Start with sample data or return to a saved analysis.");
        if ui
            .add(egui::Button::new("Open project").frame(false))
            .clicked()
        {
            crate::project::load_project_dialog(state);
        }
    });
    ui.add_space(28.);
    ui.strong("Recent projects");
    ui.separator();
    if state.recent.is_empty() {
        ui.label("Saved projects will appear here.");
    }
    for path in state.recent.clone() {
        if !path.is_file() {
            ui.horizontal(|ui| {
                ui.label(format!(
                    "{} · File missing",
                    path.file_name().unwrap_or_default().to_string_lossy()
                ))
                .on_hover_text(path.display().to_string());
                if ui.button("Remove").clicked() {
                    state.recent.retain(|p| p != &path);
                }
            });
            continue;
        }
        if ui
            .add(
                egui::Button::new(path.file_name().unwrap_or_default().to_string_lossy())
                    .frame(false),
            )
            .on_hover_text(path.display().to_string())
            .clicked()
        {
            crate::project::load_project_from_path(state, &path);
        }
    }
    if state.sample_data.is_none()
        && state.normalized.is_none()
        && !state.has_results()
        && !state.is_fitting
        && state.project_file_path.is_none()
        && let Some(cache) = &state.cached_session
        && ui
            .link(format!("Resume settings · {}", cache.summary()))
            .clicked()
    {
        let cache = cache.clone();
        crate::jobs::start(state, crate::notice::Operation::Open, move |s| {
            s.notices.source = GuidedStep::Load;
            cache.apply_to(s);
            s.guided_step = GuidedStep::Load;
        });
    }
    ui.add_space(28.);
    ui.strong("Tools");
    ui.separator();
    ui.horizontal(|ui| {
        tools(ui, state);
        if ui
            .add(egui::Button::new("Periodic table").frame(false))
            .clicked()
        {
            state.periodic_table_target = PeriodicTableTarget::Configure;
            state.periodic_table_open = true;
        }
    });
}

pub(super) fn tools(ui: &mut egui::Ui, state: &mut AppState) {
    for step in [GuidedStep::ForwardModel, GuidedStep::Detectability] {
        if ui
            .add(egui::Button::new(step.label()).frame(false))
            .clicked()
        {
            state.tool_origin = state.guided_step;
            state.guided_step = step;
        }
    }
}

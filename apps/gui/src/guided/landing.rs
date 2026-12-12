use crate::state::{AppState, GuidedStep, PeriodicTableTarget};
use crate::widgets::design;

pub(crate) fn landing_step(ui: &mut egui::Ui, state: &mut AppState) {
    let left = (ui.available_width() - 640.).max(0.) / 2.;
    ui.add_space(48.);
    ui.horizontal(|ui| {
        ui.add_space(left);
        ui.vertical(|ui| {
            ui.set_width(640.);
            ui.heading(
                egui::RichText::new("Neutron resonance imaging")
                    .size(28.)
                    .strong(),
            );
            ui.add_space(8.);
            ui.label("Start with sample data or return to a saved analysis.");
            ui.add_space(20.);
            ui.horizontal(|ui| {
                if design::btn_primary(ui, "Open data").clicked() {
                    super::load::open_data(state);
                }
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
            if let Some(cache) = &state.cached_session
                && ui
                    .link(format!("Resume settings · {}", cache.summary()))
                    .clicked()
            {
                let cache = state.cached_session.take().unwrap();
                cache.apply_to(state);
                state.guided_step = GuidedStep::Load;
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
        });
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

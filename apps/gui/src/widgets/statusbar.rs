use crate::state::AppState;
use crate::theme::ThemeColors;

pub(crate) fn height(ui: &egui::Ui) -> f32 {
    ui.spacing().interact_size.y + 6.
}

/// Render the bottom status bar.
pub(crate) fn status_bar(ui: &mut egui::Ui, state: &mut AppState, rss_bytes: u64) {
    let colors = ThemeColors::from_ctx(ui.ctx());
    let panel = egui::Panel::bottom("status_bar")
        .exact_size(height(ui))
        .frame(
            egui::Frame::NONE
                .fill(colors.bg2)
                .inner_margin(egui::Margin::symmetric(12, 3)),
        )
        .show_inside(ui, |ui| {
            ui.horizontal(|ui| {
                use crate::notice::Severity;
                let n = state
                    .notices
                    .active
                    .iter()
                    .rev()
                    .find(|n| n.severity == Severity::Error)
                    .or_else(|| state.notices.active.last())
                    .unwrap_or(&state.notices.latest);
                let word = if state.job.is_some() {
                    "Running"
                } else if !state.retiring.is_empty() {
                    "Stopping"
                } else {
                    n.severity.label()
                };
                let job = state
                    .job
                    .as_ref()
                    .or_else(|| state.retiring.first())
                    .map(|j| format!("{word}: {}", crate::notice::operation_name(j.op)));
                if ui
                    .add(egui::Label::new(word).sense(egui::Sense::click()))
                    .on_hover_text(job.as_ref().unwrap_or(&n.summary))
                    .clicked()
                {
                    state.notices.details = state.notices.details.is_none().then(|| n.clone());
                }
                if n.severity == Severity::Warning
                    && state.job.is_none()
                    && state.retiring.is_empty()
                {
                    ui.add(
                        egui::Label::new(format!("{} · {}", n.step.label(), n.summary)).truncate(),
                    );
                }
                if let Some(job) = &state.job {
                    job.indicator(ui);
                }
                if state.job.is_some() && !state.retiring.is_empty() {
                    ui.label("Stopping");
                }
                for job in &state.retiring {
                    ui.label(crate::notice::operation_name(job.op));
                }
                if let Some(mut n) = state.notices.details.clone() {
                    if let Some(text) = job {
                        n.severity = Severity::Info;
                        n.summary = text;
                        n.detail.clone_from(&n.summary);
                    }
                    let mut open = true;
                    egui::Window::new("Status")
                        .collapsible(false)
                        .show(ui.ctx(), |ui| {
                            open = !super::design::dialog_close(ui);
                            ui.strong(&n.summary);
                            if n.severity != Severity::Info {
                                if ui.button("View log entry").clicked() {
                                    open = false;
                                    state.notices.log = Some(n.clone());
                                }
                            } else if n.detail != n.summary {
                                ui.label(&n.detail);
                            }
                            if state.guided_step != n.step
                                && n.severity != Severity::Info
                                && ui.button(n.step.label()).clicked()
                            {
                                open = false;
                                state.guided_step = n.step;
                            }
                            for (label, bytes) in crate::telemetry::memory_breakdown(state) {
                                ui.label(format!(
                                    "{label} · {}",
                                    crate::telemetry::format_bytes(bytes)
                                ));
                            }
                            ui.label(format!(
                                "Memory {} · NEREIDS {}",
                                crate::telemetry::format_bytes(rss_bytes),
                                env!("CARGO_PKG_VERSION")
                            ));
                        });
                    if !open {
                        state.notices.details = None;
                    }
                }
            });
        });
    ui.painter().hline(
        panel.response.rect.x_range(),
        panel.response.rect.top(),
        egui::Stroke::new(1.0_f32, colors.border),
    );
    #[cfg(test)]
    ui.data_mut(|d| d.insert_temp(egui::Id::new("status bounds"), panel.response.rect));
}

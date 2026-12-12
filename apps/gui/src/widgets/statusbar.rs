use crate::state::AppState;
use crate::theme::ThemeColors;

/// Render the bottom status bar.
pub(crate) fn status_bar(ui: &mut egui::Ui, state: &mut AppState, rss_bytes: u64) {
    let colors = ThemeColors::from_ctx(ui.ctx());
    egui::Panel::bottom("status_bar")
        .exact_size(28.0)
        .frame(
            egui::Frame::NONE
                .fill(colors.bg2)
                .inner_margin(egui::Margin::symmetric(12, 4))
                .stroke(egui::Stroke::new(1.0_f32, colors.border)),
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
                let word = match n.severity {
                    Severity::Error => "⚠ Error",
                    Severity::Warning => "⚠ Check",
                    Severity::Info => "✓ Ready",
                };
                if ui
                    .add(egui::Label::new(word).sense(egui::Sense::click()))
                    .on_hover_text(&n.summary)
                    .clicked()
                {
                    state.notices.details = !state.notices.details;
                }
                if let Some(job) = &state.job {
                    job.indicator(ui);
                }
                if state.notices.details {
                    let n = n.clone();
                    let mut open = true;
                    egui::Window::new("Status")
                        .open(&mut open)
                        .show(ui.ctx(), |ui| {
                            ui.strong(&n.summary);
                            if n.severity != Severity::Info {
                                if ui.button("View log entry").clicked() {
                                    state.notices.log = Some(n.clone());
                                }
                            } else if n.detail != n.summary {
                                ui.label(&n.detail);
                            }
                            if state.guided_step != n.step
                                && n.severity != Severity::Info
                                && ui.button(n.step.label()).clicked()
                            {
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
                    state.notices.details = open;
                }
            });
        });
}

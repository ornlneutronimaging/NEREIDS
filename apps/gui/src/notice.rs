use crate::state::{AppState, GuidedStep};
use nereids_analysis::{AnalysisError, Operation};
use nereids_io::error::IoError;

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Severity {
    Info,
    Warning,
    Error,
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Action {
    Fit,
    Review,
    Log,
}

#[derive(Clone)]
pub(crate) struct Notice {
    pub(crate) severity: Severity,
    pub(crate) summary: String,
    pub(crate) detail: String,
    pub(crate) action: Option<Action>,
    pub(crate) step: GuidedStep,
    pub(crate) operation: Option<Operation>,
    pub(crate) lines: String,
}

impl Notice {
    fn name(&self) -> &'static str {
        self.operation.map_or("Session", Operation::label)
    }

    pub(crate) fn copy_report(&self) -> String {
        let text = format!(
            "NEREIDS {} · {} {}\nStep: {}\nAction: {}\n{}\n{}\nLog\n{}",
            env!("CARGO_PKG_VERSION"),
            std::env::consts::OS,
            std::env::consts::ARCH,
            self.step.label(),
            self.name(),
            self.summary,
            self.detail,
            self.lines
        );
        redact(&text)
    }
}

fn redact(text: &str) -> String {
    let mut safe = text
        .lines()
        .map(|line| {
            let mut out = String::new();
            for word in line.split_whitespace() {
                if !out.is_empty() {
                    out.push(' ');
                }
                if let Some((_, name)) = word.rsplit_once(['/', '\\']) {
                    if word.starts_with(['/', '\\', '~'])
                        || word.contains(":/")
                        || word.contains(":\\")
                        || word.contains("=/")
                    {
                        out.truncate(out.rfind(char::is_whitespace).map_or(0, |i| i + 1));
                    } else if !word.starts_with("http") {
                        out.clear();
                    }
                    out.push_str(name);
                } else {
                    out.push_str(word);
                }
            }
            out
        })
        .collect::<Vec<_>>()
        .join("\n");
    let home =
        dirs::home_dir().and_then(|p| p.file_name().map(|s| s.to_string_lossy().into_owned()));
    for name in ["USER", "LOGNAME", "USERNAME"]
        .into_iter()
        .filter_map(|key| std::env::var(key).ok())
        .chain(home)
    {
        if !name.is_empty() {
            safe = safe.replace(&name, "[user]");
        }
    }
    safe
}

pub(crate) struct Notices {
    pub(crate) latest: Notice,
    pub(crate) active: Vec<Notice>,
    pub(crate) source: GuidedStep,
    pub(crate) log: Option<Notice>,
    pub(crate) details: bool,
}

impl Default for Notices {
    fn default() -> Self {
        Self {
            latest: Notice {
                severity: Severity::Info,
                summary: "Ready".into(),
                detail: String::new(),
                step: GuidedStep::Landing,
                operation: None,
                action: None,
                lines: String::new(),
            },
            source: GuidedStep::Landing,
            active: vec![],
            log: None,
            details: false,
        }
    }
}

impl Notices {
    pub(crate) fn route(&mut self, mut n: Notice) {
        if n.lines.is_empty() {
            let step = n.step.label();
            let action = n.name();
            match n.severity {
                Severity::Error => tracing::error!(step,action,detail=%n.detail,"{}",n.summary),
                Severity::Warning => tracing::warn!(step,action,detail=%n.detail,"{}",n.summary),
                Severity::Info => tracing::info!(step, action, "{}", n.summary),
            }
            n.lines = crate::logging::tail();
            if n.lines.is_empty() {
                n.lines = format!("{step} · {action} · {} · {}", n.summary, n.detail);
            }
        }
        if n.severity != Severity::Info {
            self.active
                .retain(|v| v.step != n.step || v.operation != n.operation || v.action != n.action);
            self.active.push(n.clone());
        }
        self.latest = n;
    }

    pub(crate) fn info(&mut self, message: String) {
        self.route(Notice {
            step: self.source,
            summary: message.clone(),
            detail: message,
            severity: Severity::Info,
            operation: None,
            action: None,
            lines: String::new(),
        });
    }

    pub(crate) fn warn(&mut self, summary: &str, detail: String, action: Action) {
        self.route(Notice {
            step: self.source,
            summary: summary.into(),
            detail,
            severity: Severity::Warning,
            operation: None,
            action: Some(action),
            lines: String::new(),
        });
    }

    pub(crate) fn fail(&mut self, op: Operation, detail: impl ToString) {
        self.error(op, op.failure().into(), detail.to_string());
    }

    pub(crate) fn analysis(&mut self, op: Operation, error: AnalysisError) {
        let fields = serde_json::to_value(&error)
            .ok()
            .and_then(|v| {
                let obj = v.as_object()?.values().next()?.as_object()?;
                Some(
                    obj.iter()
                        .filter(|(k, v)| k.as_str() != "message" && !v.is_null())
                        .map(|(k, v)| format!("{k}: {v}"))
                        .collect::<Vec<_>>()
                        .join("\n"),
                )
            })
            .unwrap_or_default();
        self.error(
            op,
            error.summary(op).into(),
            format!("{error}\n{fields}").trim_end().into(),
        );
    }

    pub(crate) fn io(&mut self, op: Operation, error: IoError) {
        self.error(op, error.summary().into(), error.to_string());
    }

    pub(crate) fn error(&mut self, op: Operation, summary: String, detail: String) {
        self.route(Notice {
            step: self.source,
            summary,
            detail,
            severity: Severity::Error,
            operation: Some(op),
            action: None,
            lines: String::new(),
        });
    }
}

pub(crate) fn present(ui: &mut egui::Ui, state: &mut AppState) {
    let step = state.guided_step;
    let notice = state
        .notices
        .active
        .iter()
        .rev()
        .find(|v| v.step == step && v.severity == Severity::Error)
        .or_else(|| state.notices.active.iter().rev().find(|v| v.step == step))
        .cloned();
    if let Some(n) = notice {
        let mut dismiss = false;
        if n.severity == Severity::Error {
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.vertical_centered(|ui| {
                    ui.heading(n.name());
                    ui.label(&n.summary);
                    ui.horizontal(|ui| {
                        ui.add_space(((ui.available_width() - 268.) / 2.).max(0.));
                        if ui.button("Show log").clicked() {
                            state.notices.log = Some(n.clone());
                        }
                        if ui.button("Copy report").clicked() {
                            ui.ctx().copy_text(n.copy_report());
                        }
                        dismiss = ui.button("Dismiss").clicked();
                    });
                });
            });
        } else {
            ui.horizontal_wrapped(|ui| {
                ui.strong(&n.summary).on_hover_text(&n.detail);
                let label = match n.action {
                    Some(Action::Fit)
                        if matches!(step, GuidedStep::ForwardModel | GuidedStep::Detectability) =>
                    {
                        "Recalculate"
                    }
                    Some(Action::Fit) => "Fit again",
                    Some(Action::Review) => "Review settings",
                    _ => "Show log",
                };
                if ui
                    .add_enabled(state.job.is_none(), egui::Button::new(label))
                    .clicked()
                {
                    match n.action {
                        Some(Action::Fit) => crate::edits::refit(state),
                        Some(Action::Review) => state.guided_step = GuidedStep::Configure,
                        _ => state.notices.log = Some(n.clone()),
                    }
                }
                dismiss = ui.small_button("Dismiss").clicked();
            });
        }
        if dismiss {
            if n.action == Some(Action::Fit) {
                crate::edits::dismiss(state, n.summary.clone());
            }
            state
                .notices
                .active
                .retain(|v| v.step != step || v.summary != n.summary);
            if state.notices.latest.summary == n.summary {
                state.notices.latest = Notices::default().latest;
            }
        }
    }
}

pub(crate) fn log_view(ctx: &egui::Context, state: &mut AppState) {
    if let Some(n) = &state.notices.log {
        let mut open = true;
        egui::Window::new("Log")
            .open(&mut open)
            .default_width(640.)
            .vscroll(true)
            .show(ctx, |ui| {
                ui.strong(format!("{} · {}", n.step.label(), n.name()));
                ui.label(&n.summary);
                ui.monospace(&n.detail);
                ui.separator();
                ui.monospace(&n.lines);
            });
        if !open {
            state.notices.log = None;
        }
    }
}

use crate::state::{AppState, GuidedStep};
use nereids_analysis::AnalysisError;
pub(crate) mod operation;
pub(crate) use operation::Operation;

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Severity {
    Info,
    Warning,
    Error,
}

impl Severity {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Error => "⚠ Error",
            Self::Warning => "⚠ Check",
            Self::Info => "✓ Ready",
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Action {
    Fit(Option<crate::guided::analyze::Selection>),
    Repeat,
    Calibration,
    Cleared,
    Folder,
    Project,
    SaveAs,
    Pulse,
    Sample,
    Spectrum,
    Beam,
    FullRange,
    Settings,
    Inputs,
    InspectMap,
    Refit,
    Review,
    ReviewFit,
    Log,
    LocalData,
    ExportAs(Option<crate::state::ExportFormat>, usize),
    Uncertainties,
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

pub(crate) fn operation_name(operation: Operation) -> &'static str {
    match operation {
        Operation::Tiff => "Load TIFF",
        Operation::Nexus => "Load NeXus",
        Operation::Events => "Bin events",
        Operation::Beam => "Load open beam",
        Operation::Axis => "Load spectrum",
        Operation::Uncertainty => "Load uncertainties",
        Operation::Rebin => "Rebin",
        Operation::Normalize => "Normalize",
        Operation::Pixel => "Fit pixel",
        Operation::Region => "Fit region",
        Operation::Map => "Fit map",
        Operation::Calibrate => "Calibrate reference",
        Operation::Forward => "Forward model",
        Operation::Detect => "Detectability",
        Operation::Fetch => "Load nuclear data",
        Operation::Pulse => "Load pulse",
        Operation::Export => "Export",
        Operation::Open => "Open project",
        Operation::Save => "Save project",
        Operation::Crash => "Unexpected shutdown",
        Operation::Inspect => "Inspect pixel",
        Operation::Correlate => "Count correlations",
    }
}

impl Notice {
    fn name(&self) -> &'static str {
        self.operation.map_or("Session", operation_name)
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

pub(crate) fn redact_user(text: &str, name: &str) -> String {
    let boundary = |c: char| !c.is_alphanumeric() && c != '_';
    let mut safe = String::new();
    let mut start = 0;
    for (at, word) in text.match_indices(name) {
        let end = at + word.len();
        if text[..at].chars().next_back().is_none_or(boundary)
            && text[end..].chars().next().is_none_or(boundary)
        {
            safe.push_str(&text[start..at]);
            safe.push_str("[user]");
            start = end;
        }
    }
    safe.push_str(&text[start..]);
    safe
}

fn redact(text: &str) -> String {
    let mut safe = text
        .lines()
        .map(|line| {
            let mut words = line.split_whitespace().peekable();
            let mut out = Vec::new();
            while let Some(word) = words.next() {
                let Some((dir, mut file)) = word.rsplit_once(['/', '\\']) else {
                    out.push(word);
                    continue;
                };
                if !dir.contains(['/', '\\', ':', '='])
                    && !dir.is_empty()
                    && !dir.starts_with(['.', '~', '"', '\''])
                    && !file.contains('.')
                {
                    out.push(word);
                    continue;
                }
                if !file.contains('.')
                    && let Some(next) = words.peek()
                    && !next.starts_with(['/', '\\'])
                    && !next.contains(':')
                    && let Some((_, last)) = next.rsplit_once(['/', '\\'])
                {
                    file = last;
                    words.next();
                }
                out.push(file);
            }
            out.join(" ")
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
            safe = redact_user(&safe, &name);
        }
    }
    safe
}

pub(crate) struct Notices {
    pub(crate) latest: Notice,
    pub(crate) active: Vec<Notice>,
    pub(crate) source: GuidedStep,
    pub(crate) log: Option<Notice>,
    pub(crate) details: Option<Notice>,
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
            details: None,
        }
    }
}

impl Notices {
    pub(crate) fn previous_crash(&mut self, dir: &std::path::Path) {
        if let Some(report) = crate::logging::take_crash(dir) {
            self.error(
                Operation::Crash,
                Operation::Crash.failure().into(),
                report,
                Some(Action::Project),
            );
        }
    }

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
            self.active.retain(|v| {
                v.step != n.step
                    || v.operation != n.operation
                    || v.severity != n.severity
                    || (n.severity != Severity::Error && v.action != n.action)
            });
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

    pub(crate) fn clear_refusals(&mut self, op: Operation) {
        self.clear_where(|n| n.action == Some(Action::Repeat) && n.operation == Some(op));
    }

    pub(crate) fn clear_where(&mut self, expired: impl Fn(&Notice) -> bool) {
        self.active.retain(|n| !expired(n));
        if expired(&self.latest) {
            self.latest = Self::default().latest;
        }
        if self.details.as_ref().is_some_and(expired) {
            self.details = None;
        }
    }

    pub(crate) fn refuse(
        &mut self,
        step: GuidedStep,
        operation: Option<Operation>,
        message: String,
    ) {
        self.active
            .retain(|n| n.step != step || n.action != Some(Action::Repeat));
        self.route(Notice {
            severity: Severity::Warning,
            summary: message.clone(),
            detail: message,
            step,
            action: Some(Action::Repeat),
            operation,
            lines: String::new(),
        });
    }

    pub(crate) fn warn(&mut self, summary: &str, detail: String, action: Action) {
        self.route(Notice {
            step: self.source,
            summary: summary.into(),
            detail,
            severity: Severity::Warning,
            operation: match action {
                Action::Uncertainties => Some(Operation::Uncertainty),
                Action::ExportAs(..) => Some(Operation::Export),
                Action::LocalData => Some(Operation::Fetch),
                _ => None,
            },
            action: Some(action),
            lines: String::new(),
        });
    }

    pub(crate) fn endf_warnings(&mut self, warnings: &[String]) {
        let summary = match warnings {
            [] => return,
            [warning] => warning.clone(),
            _ => format!("Loaded nuclear data with {} warnings.", warnings.len()),
        };
        self.route(Notice {
            step: self.source,
            summary,
            detail: warnings.join("\n"),
            severity: Severity::Warning,
            operation: Some(Operation::Fetch),
            action: None,
            lines: String::new(),
        });
    }

    pub(crate) fn unavailable(&mut self, symbols: &str, partial: bool, detail: Option<String>) {
        let (summary, detail) = match detail {
            Some(detail) => (
                crate::notice::operation::fetch_failed(symbols).summary(),
                format!("{symbols}\n{detail}"),
            ),
            None => (symbols.to_owned(), symbols.to_owned()),
        };
        if partial {
            let action = if self.source == GuidedStep::Configure {
                Action::LocalData
            } else {
                Action::Log
            };
            self.warn(&summary, detail, action);
        } else {
            self.error(Operation::Fetch, summary, detail, Some(Action::LocalData));
        }
    }

    pub(crate) fn analysis(&mut self, op: Operation, error: AnalysisError) {
        self.analysis_with_advice(op, error, None);
    }

    pub(crate) fn analysis_with_advice(
        &mut self,
        op: Operation,
        error: AnalysisError,
        advice: Option<&str>,
    ) {
        if matches!(error, AnalysisError::Cancelled) {
            return self.info(error.summary());
        }
        if let AnalysisError::Io(nereids_analysis::IoFailure { source, .. }) = &error {
            return match source {
                Some(source) => self.error(
                    op,
                    op.io_summary(source).into(),
                    source.to_string(),
                    op.file_action(),
                ),
                None => self.error(op, op.failure().into(), error.to_string(), None),
            };
        }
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
        let action = match error.remedy() {
            Some(nereids_analysis::Remedy::WidenFitRange) => Some(Action::FullRange),
            Some(nereids_analysis::Remedy::AdjustParameters) => Some(Action::Settings),
            Some(nereids_analysis::Remedy::SupplySpectrum) => Some(Action::Spectrum),
            Some(nereids_analysis::Remedy::SupplyPulse) => Some(Action::Pulse),
            Some(nereids_analysis::Remedy::ReviewInputs) => Some(Action::Inputs),
            None => None,
        };
        let mut summary = error.summary();
        if let AnalysisError::Model { context, .. } = &error
            && context.pre_origin_limit.is_some()
            && let Some(energy) = context.energy_ev
        {
            summary = format!(
                "Pre-origin limit at {energy:.6} eV. Narrow the pulse or change Analyze → Limit fit window."
            );
        }
        if let Some(text) = advice
            && matches!(
                error,
                AnalysisError::Model { .. } | AnalysisError::Convergence { .. }
            )
        {
            summary.push(' ');
            summary.push_str(text);
        }
        self.error(
            op,
            summary,
            format!("{}\n{fields}", error.detail()).trim_end().into(),
            action,
        );
    }

    pub(crate) fn io(&mut self, op: Operation, error: impl Into<operation::FileError>) {
        let (summary, detail, action) = error.into().report(op);
        self.error(op, summary.into(), detail, action);
    }

    pub(crate) fn beam_error(
        &mut self,
        error: nereids_io::error::IoError,
        notes: &[Option<String>],
    ) {
        let op = Operation::Beam;
        let mut summary = op.io_summary(&error).to_owned();
        if matches!(error, nereids_io::error::IoError::EdgeMismatch { .. }) {
            for note in notes.iter().flatten() {
                summary.push(' ');
                summary.push_str(note);
            }
        }
        self.error(op, summary, error.to_string(), op.file_action());
    }

    pub(crate) fn error(
        &mut self,
        op: Operation,
        summary: String,
        detail: String,
        action: Option<Action>,
    ) {
        self.route(Notice {
            step: self.source,
            summary,
            detail,
            severity: Severity::Error,
            operation: Some(op),
            action,
            lines: String::new(),
        });
    }
}

fn recovery(ui: &mut egui::Ui, state: &mut AppState, action: Action) {
    use crate::file_dialog::DialogIntent;
    use Action::*;
    match action {
        LocalData
            if state.guided_step == GuidedStep::Configure
                && Operation::Fetch
                    .button(ui, state, "Load local data")
                    .clicked() =>
        {
            crate::guided::configure::install_local_endf_dialog(state)
        }
        Folder if state.results_tab == 3 && ui.button("Choose another folder").clicked() => state
            .file_dialogs
            .pick_folder(DialogIntent::ExportDirectory, Default::default()),
        Project if ui.button("Choose project").clicked() => {
            crate::project::load_project_dialog(state)
        }
        Pulse
            if Operation::Pulse
                .button(ui, state, "Choose another pulse file")
                .clicked() =>
        {
            let target = match state.guided_step {
                GuidedStep::ForwardModel => crate::file_dialog::ResolutionTarget::ForwardModel,
                GuidedStep::Detectability => crate::file_dialog::ResolutionTarget::Detectability,
                _ => crate::file_dialog::ResolutionTarget::Configure,
            };
            state
                .file_dialogs
                .pick_file(DialogIntent::ResolutionFile(target), Default::default());
        }
        SaveAs
            if crate::guided::can_save(state)
                && Operation::Save.button(ui, state, "Save as").clicked() =>
        {
            crate::project::save_project_dialog(state)
        }
        Sample if ui.button("Choose another sample").clicked() => {
            crate::guided::load::choose_sample(state)
        }
        Spectrum if ui.button("Choose another spectrum").clicked() => state
            .file_dialogs
            .pick_file(DialogIntent::SpectrumFile, Default::default()),
        Beam if ui.button("Choose another beam").clicked() => {
            crate::guided::load::choose_beam(state)
        }
        Uncertainties
            if Operation::Uncertainty
                .button(ui, state, "Choose uncertainties")
                .clicked() =>
        {
            state
                .file_dialogs
                .pick_file(DialogIntent::Uncertainties, Default::default())
        }
        FullRange if state.fit_energy_range.is_some() && ui.button("Use full range").clicked() => {
            state.fit_energy_range = None
        }
        Settings if !state.expert && ui.button("Show fit settings").clicked() => {
            state.expert = true
        }
        Inputs if ui.button("Review input files").clicked() => state.guided_step = GuidedStep::Load,
        InspectMap if ui.button("View fitted map").clicked() => {
            state.map_cursor = state.selected_pixel.or(Some((0, 0)));
            state.results_tab = 0;
            state
                .notices
                .active
                .retain(|n| n.action != Some(InspectMap));
            if state.notices.latest.action == Some(InspectMap) {
                state.notices.latest = Notices::default().latest;
            }
        }
        Refit
            if crate::jobs::button(
                ui,
                crate::edits::refit_label(state),
                crate::edits::refit_blocked(state),
            )
            .clicked() =>
        {
            state.notices.active.retain(|n| n.action != Some(Refit));
            crate::edits::refit(state);
        }
        _ => {}
    }
}

pub(crate) fn geometry(g: nereids_analysis::Geometry) -> String {
    let value = |v: Option<f64>, q: crate::quantity::Quantity| {
        v.map_or_else(|| "unset".into(), |x| q.with_unit(x))
    };
    format!(
        "flight path {}, time origin {}",
        value(g.flight_path_m, crate::quantity::PATH),
        value(g.time_zero_us, crate::quantity::ORIGIN)
    )
}

pub(crate) fn present(ui: &mut egui::Ui, state: &mut AppState) {
    let step = state.guided_step;
    if state.calibration.is_some() {
        state
            .notices
            .clear_where(|n| n.action == Some(Action::Cleared));
    }
    for action in [Action::Repeat, Action::Calibration, Action::Cleared] {
        let matches =
            |n: &Notice| (n.step == step || action == Action::Cleared) && n.action == Some(action);
        let Some(n) = state.notices.active.iter().find(|n| matches(n)) else {
            continue;
        };
        let dismiss = ui
            .horizontal_wrapped(|ui| {
                ui.strong(n.severity.label()).on_hover_text(&n.summary);
                ui.label(&n.summary);
                if action == Action::Cleared {
                    ui.label(format!(
                        "{} Now: {}. Calibrate again to use a reference.",
                        n.detail,
                        geometry(state.geometry)
                    ));
                }
                ui.small_button("Dismiss message").clicked()
            })
            .inner;
        if dismiss {
            state.notices.clear_where(matches);
        }
    }
    let notice = state
        .notices
        .active
        .iter()
        .rev()
        .find(|v| v.step == step && v.severity == Severity::Error)
        .or_else(|| {
            state.notices.active.iter().rev().find(|v| {
                v.step == step
                    && !matches!(
                        v.action,
                        Some(Action::Repeat | Action::Calibration | Action::Cleared)
                    )
            })
        })
        .cloned();
    if let Some(n) = notice {
        let id = ui.id().with(("notice", &n.summary));
        let frame = ui.ctx().cumulative_frame_nr();
        let now = ui.input(|i| i.time);
        let start = ui.data_mut(|data| {
            let (last, first) = data.get_temp::<(u64, f64)>(id).unwrap_or((frame, now));
            let first = if frame > last + 1 { now } else { first };
            data.insert_temp(id, (frame, first));
            first
        });
        let alpha = if state.display.reduced_motion {
            1.
        } else {
            ((now - start) / 0.15).clamp(0., 1.) as f32
        };
        if alpha < 1. {
            ui.ctx().request_repaint();
        }
        let mut dismiss = false;
        egui::Frame::NONE
            .fill(
                crate::theme::ThemeColors::from_ctx(ui.ctx())
                    .bg3
                    .gamma_multiply(alpha),
            )
            .show(ui, |ui| {
                if n.severity == Severity::Error {
                    ui.vertical(|ui| {
                        ui.strong(format!("{} · {}", n.severity.label(), n.name()));
                        ui.label(&n.summary);
                        ui.horizontal_wrapped(|ui| {
                            crate::theme::enabled_ui(ui, state.job.is_none(), |ui| {
                                if let Some(action) = n.action {
                                    recovery(ui, state, action);
                                }
                            });
                            if n.action.is_some() && state.job.is_some() {
                                ui.label("Wait for the current job.");
                            }
                            if ui.button("Show log").clicked() {
                                state.notices.log = Some(n.clone());
                            }
                            if ui.button("Copy report").clicked() {
                                ui.ctx().copy_text(n.copy_report());
                            }
                            dismiss = ui.button("Dismiss").clicked();
                        });
                    });
                    ui.separator();
                } else {
                    ui.horizontal_wrapped(|ui| {
                        ui.strong(&n.summary).on_hover_text(&n.detail);
                        let export_label;
                        let label = match n.action {
                            Some(Action::Uncertainties) => "Choose uncertainties",
                            Some(Action::ExportAs(format, number)) => {
                                export_label = if format.is_some() {
                                    format!("Export to maps-{number}/")
                                } else {
                                    format!("Export as fit-{number}.json")
                                };
                                &export_label
                            }
                            Some(Action::Fit(None)) => "Recalculate",
                            Some(Action::Fit(Some(_))) => crate::edits::refit_label(state),
                            Some(Action::LocalData) => "Load local data",
                            Some(Action::Review | Action::ReviewFit) => "Review settings",
                            _ => "Show log",
                        };
                        let reason = match n.action {
                            Some(Action::Fit(_)) => crate::edits::refit_blocked(state),
                            Some(Action::ExportAs(..)) => {
                                crate::jobs::blocked(state, Operation::Export)
                            }
                            Some(Action::LocalData) => {
                                crate::jobs::blocked(state, Operation::Fetch)
                            }
                            Some(Action::Uncertainties) => {
                                crate::jobs::blocked(state, Operation::Uncertainty)
                            }
                            _ => state.job.is_some().then_some("Wait for the job to finish."),
                        };
                        if crate::jobs::button(ui, label, reason).clicked() {
                            match n.action {
                                Some(Action::Uncertainties) => state.file_dialogs.pick_file(
                                    crate::file_dialog::DialogIntent::Uncertainties,
                                    Default::default(),
                                ),
                                Some(Action::ExportAs(_, number)) => {
                                    crate::jobs::start(state, Operation::Export, move |s| {
                                        crate::guided::result_widgets::run_export_as(s, number)
                                    })
                                }
                                Some(Action::LocalData) => {
                                    crate::guided::configure::install_local_endf_dialog(state)
                                }
                                Some(Action::Fit(_)) => crate::edits::refit(state),
                                Some(Action::Review | Action::ReviewFit) => {
                                    state.guided_step = GuidedStep::Configure
                                }
                                _ => state.notices.log = Some(n.clone()),
                            }
                        }
                        if state.job.is_some() {
                            ui.label("Wait for the current job.");
                        }
                        dismiss = ui.small_button("Dismiss").clicked();
                    });
                }
            });
        if dismiss {
            if matches!(n.action, Some(Action::Fit(_))) {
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
            .collapsible(false)
            .default_width(640.)
            .vscroll(true)
            .show(ctx, |ui| {
                open = !crate::widgets::design::dialog_close(ui);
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

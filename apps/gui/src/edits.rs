use crate::guided::analyze::Selection;
use crate::notice::Action;
use crate::notice::Operation;
use crate::project_calibration::Input;
use crate::quantity as q;
use crate::state::{AppState, FitInput, GuidedStep, ResolutionMode, RoiSelection};
use nereids_analysis::{FitSettings, Geometry};
use nereids_io::project::{FitContext, PulseInput, ResultInputs};

type Change = Box<dyn FnOnce(&mut AppState)>;

pub(crate) enum Confirm {
    Replace(String, Change),
    Close,
}

pub(crate) fn request(
    s: &mut AppState,
    ask: bool,
    text: String,
    run: impl FnOnce(&mut AppState) + 'static,
) {
    if crate::jobs::busy(s) {
        return;
    }
    if ask {
        s.confirm = Some(Confirm::Replace(text, Box::new(run)));
    } else {
        run(s);
    }
}

pub(crate) fn replace(s: &mut AppState, action: String, run: impl FnOnce(&mut AppState) + 'static) {
    let current = s
        .sample_path
        .as_ref()
        .or(s.hdf5_path.as_ref())
        .or(s.project_file_path.as_ref())
        .and_then(|p| p.file_name())
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "the loaded data".into());
    let ask = s.sample_data.is_some() || s.normalized.is_some() || s.has_results();
    request(
        s,
        ask,
        format!("Discard {current}, its regions and results to {action}?"),
        run,
    );
}

pub(crate) fn needs_confirmation(s: &AppState) -> bool {
    !s.allow_close && (s.unsaved || s.job.is_some() || matches!(s.confirm, Some(Confirm::Close)))
}

pub(crate) fn close_requested(ctx: &egui::Context, s: &mut AppState) {
    if ctx.input(|i| i.viewport().close_requested()) && needs_confirmation(s) {
        ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
        ctx.send_viewport_cmd(egui::ViewportCommand::Minimized(false));
        ctx.send_viewport_cmd(egui::ViewportCommand::Focus);
        if !s.close_after_save {
            s.confirm = Some(Confirm::Close);
        }
    }
}

pub(crate) fn prompts(ctx: &egui::Context, s: &mut AppState) {
    if s.allow_close && s.close_after_save && s.unsaved {
        s.allow_close = false;
        s.close_after_save = false;
        s.confirm = Some(Confirm::Close);
    }
    if s.allow_close {
        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        return;
    }
    if s.close_after_save
        && !s.is_saving
        && s.confirm.is_none()
        && !s.show_save_modal
        && !s.file_dialogs.dialog_in_flight()
    {
        s.close_after_save = false;
    }
    let Some(prompt) = s.confirm.take() else {
        return;
    };
    let mut choice = 0;
    let id = egui::Id::new((
        "confirm",
        match &prompt {
            Confirm::Replace(text, _) => Some(text),
            Confirm::Close => None,
        },
    ));
    let opening = ctx.memory(|m| m.top_modal_layer().is_none_or(|layer| layer.id != id));
    let response = egui::Modal::new(id).show(ctx, |ui| {
        ui.set_max_width(420.);
        match &prompt {
            Confirm::Replace(text, _) => {
                ui.label(text);
                ui.horizontal(|ui| {
                    if ui.button("Replace").clicked() {
                        choice = 1;
                    }
                    let cancel = crate::widgets::design::btn_primary(ui, "Cancel");
                    if opening {
                        cancel.request_focus();
                    }
                    if cancel.clicked() {
                        choice = 4;
                    }
                });
            }
            Confirm::Close => {
                ui.heading("Close project?");
                let reason = crate::jobs::blocked(s, Operation::Save);
                if s.unsaved {
                    ui.label("Unsaved settings, regions and results will be lost.");
                }
                if let Some(job) = &s.job {
                    if job.op == Operation::Save {
                        job.indicator(ui);
                    }
                    ui.label(if job.can_cancel() {
                        "Wait for the job to finish or cancel it first."
                    } else {
                        "Wait for the file to finish writing."
                    });
                } else if reason.is_some() {
                    ui.label("Waiting for the cancelled save to finish.");
                } else if !crate::guided::can_save(s) {
                    ui.label("Load data before saving a project.");
                }
                // Don't transfer a pending Tab or activation to a newly available action.
                let save = reason.is_none() && crate::guided::can_save(s);
                let discard = s.job.as_ref().is_none_or(|j| j.can_cancel());
                let [save_ready, discard_ready] = ui.data_mut(|d| {
                    let passes = d.get_temp_mut_or_default::<[u8; 2]>(id);
                    if opening {
                        *passes = [0; 2];
                    }
                    for (n, enabled) in passes.iter_mut().zip([save, discard]) {
                        *n = if enabled { n.saturating_add(1) } else { 0 };
                    }
                    passes.map(|n| n > 3)
                });
                let settling = (save && !save_ready) || (discard && !discard_ready);
                if settling {
                    ui.ctx().request_repaint();
                }
                if !discard || settling {
                    ui.memory_mut(|m| m.move_focus(egui::FocusDirection::None));
                }
                let actions = |ui: &mut egui::Ui| {
                    if crate::theme::enabled_ui(ui, save, |ui| {
                        crate::widgets::design::btn_primary(ui, "Save")
                    })
                    .inner
                    .clicked()
                        && save_ready
                    {
                        choice = 2;
                    }
                    if crate::theme::control(
                        ui,
                        discard,
                        egui::Button::new("Discard").frame(discard),
                    )
                    .clicked()
                        && discard_ready
                    {
                        choice = 3;
                    }
                    let cancel = ui.button("Cancel");
                    if opening || settling || ui.memory(|m| m.focused().is_none()) {
                        cancel.request_focus();
                    }
                    if cancel.clicked() {
                        choice = 4;
                    }
                };
                let row = egui::UiBuilder::new().id(id.with("actions"));
                ui.scope_builder(row, |ui| ui.horizontal(actions));
            }
        }
    });
    match choice {
        1 => {
            if let Confirm::Replace(_, run) = prompt {
                run(s);
                s.close_after_save &= s.is_saving;
            }
        }
        2 => {
            s.close_after_save = true;
            crate::project::save_project_quick(s);
        }
        3 => {
            if !crate::jobs::cancel(s) {
                s.confirm = Some(Confirm::Close);
                return;
            }
            s.allow_close = true;
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
        0 if !response.should_close() => s.confirm = Some(prompt),
        _ => s.close_after_save = false,
    }
}

#[derive(Clone, PartialEq)]
pub(crate) struct Inputs {
    geometry: Geometry,
    calibration: Option<Input>,
    library: String,
    detected_count: usize,
    pulse: Option<PulseInput>,
    path: FitInput,
    settings: FitSettings,
    exposure: Option<nereids_analysis::Exposure>,
    unweighted: bool,
    rois: Vec<RoiSelection>,
    pixel: Option<(usize, usize)>,
    axis: nereids_analysis::Axis,
    uncertainty: u64,
}

pub(crate) fn same_fit_settings(a: &FitSettings, b: &FitSettings) -> bool {
    if a.threads == b.threads {
        return a == b;
    }
    let mut saved = a.clone();
    saved.threads = b.threads;
    saved == *b
}

impl Inputs {
    pub(crate) fn read(s: &AppState) -> Self {
        let settings = match s.fit_input {
            FitInput::RawCounts => crate::panel_settings::counts(s),
            FitInput::NormalizedTransmission => crate::panel_settings::transmission(s),
        };
        Self {
            geometry: s.fit_geometry(),
            calibration: s.calibration.clone().map(Input::Live),
            library: crate::widgets::design::library_name(s.endf_library).into(),
            detected_count: s.detected_count(),
            pulse: s.resolution_enabled.then(|| match &s.resolution_mode {
                ResolutionMode::Moderator { shape, grid } => PulseInput::Moderator(*shape, *grid),
                ResolutionMode::Gaussian {
                    delta_t_us,
                    delta_l_m,
                } => PulseInput::Gaussian(*delta_t_us, *delta_l_m),
                ResolutionMode::Tabulated { path, .. } => {
                    PulseInput::Tabulated(path.to_string_lossy().into_owned())
                }
            }),
            path: s.fit_input,
            settings,
            exposure: s.exposure().ok(),
            unweighted: s.unweighted,
            rois: s.rois.clone(),
            pixel: s.selected_pixel,
            axis: s.axis.clone(),
            uncertainty: s.uncertainty_revision,
        }
    }
    fn difference(&self, b: &Self, target: Option<Selection>) -> Option<&'static str> {
        let a = &self.settings.spectrum;
        let c = &b.settings.spectrum;
        Some(if self.geometry.flight_path_m != b.geometry.flight_path_m {
            q::PATH.name
        } else if self.geometry.time_zero_us != b.geometry.time_zero_us {
            q::ORIGIN.name
        } else if self.calibration != b.calibration {
            "Reference calibration"
        } else if self.library != b.library {
            "Nuclear data library"
        } else if self.detected_count != b.detected_count {
            "Detected pixels"
        } else if self.path != b.path {
            "Fit path"
        } else if self.pulse != b.pulse {
            "Pulse settings"
        } else if self.unweighted != b.unweighted {
            "Weighting"
        } else if self.uncertainty != b.uncertainty {
            "Uncertainty data"
        } else if self.axis.unit != b.axis.unit {
            "Spectrum units"
        } else if self.axis != b.axis {
            "Binning"
        } else if a.temperature != c.temperature {
            q::TEMPERATURE.name
        } else if a.energy_range_ev != c.energy_range_ev {
            "Fit window"
        } else if !a
            .groups
            .iter()
            .map(|g| (&g.name, &g.members))
            .eq(c.groups.iter().map(|g| (&g.name, &g.members)))
        {
            "Isotopes"
        } else if a.groups != c.groups {
            q::DENSITY.name
        } else if !same_fit_settings(&self.settings, &b.settings) {
            "Fit settings"
        } else if target != Some(Selection::Pixel) && self.rois != b.rois {
            "Regions"
        } else if target == Some(Selection::Pixel) && self.pixel != b.pixel {
            "Selected pixel"
        } else if self.exposure != b.exposure {
            "Exposure"
        } else {
            return None;
        })
    }
}

#[derive(Default)]
pub(crate) struct History {
    pub(crate) edited_during_save: bool,
    undo: Vec<Change>,
    redo: Vec<Change>,
    editing: Option<egui::Id>,

    running: Option<Inputs>,
    dismissed: Option<(GuidedStep, String)>,
}

fn capture(s: &AppState) -> Change {
    macro_rules! save {
        ($($field:ident),*)=>{{
            $(let $field=s.$field.clone();)*
            Box::new(move|s:&mut AppState|{$(s.$field=$field;)*})
        }}
    }
    save!(
        geometry,
        file_geometry,
        before_calibration,
        calibration_source,
        calibration,
        calibration_report,
        fit_input,
        transmission_settings,
        counts_settings,
        panels_initialized,
        fit_energy_scale,
        temperature_k,
        fit_temperature,
        counts_fit_anorm,
        counts_max_iterations,
        fit_energy_range,
        normalization_reference_ev,
        baseline_enabled,
        counts_charge_ratio_override,
        isotope_entries,
        isotope_groups,
        endf_library,
        resolution_enabled,
        resolution_mode,
        rois,
        selected_roi
    )
}

pub(crate) fn checkpoint(s: &mut AppState) {
    push(s, capture(s));
}

fn push(s: &mut AppState, c: Change) {
    if s.history.undo.len() == 64 {
        drop(s.history.undo.remove(0));
    }
    s.history.undo.push(c);
    s.history.redo.clear();
}

pub(crate) fn before(s: &AppState) -> Option<(Inputs, Change)> {
    (matches!(s.guided_step, GuidedStep::Configure | GuidedStep::Analyze) || s.periodic_table_open)
        .then(|| (Inputs::read(s), capture(s)))
}

pub(crate) fn after(
    s: &mut AppState,
    previous: Option<(Inputs, Change)>,
    editing: Option<egui::Id>,
) {
    if s.history.editing != editing {
        s.history.editing = None;
    }
    if let Some((old, restore)) = previous {
        let current = Inputs::read(s);
        if old.difference(&current, None).is_some() {
            if s.history.editing.is_none() {
                push(s, restore);
            }
            s.history.editing = editing;
            s.unsaved = true;
            s.history.dismissed = None;
            s.settings_changed();
        }
    }
}

pub(crate) fn undo(s: &mut AppState, redo: bool) {
    if !s.is_fitting && crate::jobs::busy(s) {
        return;
    }
    let item = if redo {
        s.history.redo.pop()
    } else {
        s.history.undo.pop()
    };
    if let Some(restore) = item {
        let reverse = capture(s);
        if redo {
            s.history.undo.push(reverse);
        } else {
            s.history.redo.push(reverse);
        }
        let exposure = s.exposure().ok();
        let calibrated = s.calibration.as_ref().map(|_| s.geometry);
        restore(s);
        s.check_calibration_axis();
        if exposure != s.exposure().ok() {
            s.normalized = None;
        }
        crate::guided::normalize::beamline_changed(s);
        s.history.dismissed = None;
        s.unsaved = true;
        if let Some(old) = calibrated.filter(|_| s.calibration.is_none()) {
            s.calibration_cleared(old);
        } else {
            s.notices
                .info(if redo { "Edit redone" } else { "Edit undone" }.into());
        }
    }
}

pub(crate) fn started(s: &mut AppState) {
    s.history.running = Some(Inputs::read(s));
}

pub(crate) fn finished(s: &mut AppState, op: Operation) {
    let Some(input) = s.history.running.take() else {
        return;
    };
    if op == Operation::Map {
        s.map_changed = Ok(input
            .difference(&Inputs::read(s), Some(Selection::Map))
            .is_some());
        s.computed.map = Some(input);
    } else {
        s.computed.single = Some((
            input,
            if op == Operation::Region {
                Selection::Region
            } else {
                Selection::Pixel
            },
        ));
        s.pixel_changed = Ok(false);
    }
    s.history.dismissed = None;
}

fn target(s: &AppState) -> Selection {
    if s.inspecting_map()
        || (s.guided_step == GuidedStep::Results
            && s.results_tab == 4
            && s.spatial_result.is_some())
        || s.pixel_fit_result.is_none()
        || (s.guided_step == GuidedStep::Analyze
            && s.target == Selection::Map
            && s.spatial_result.is_some())
    {
        Selection::Map
    } else {
        s.computed.single.as_ref().map_or(Selection::Pixel, |v| v.1)
    }
}

pub(crate) fn map_uncertainty_changed(s: &AppState) -> bool {
    s.computed
        .map
        .as_ref()
        .is_some_and(|i| i.uncertainty != s.uncertainty_revision)
}

fn fitted_inputs(s: &AppState, t: Selection) -> (Option<&Inputs>, &Result<bool, String>) {
    if t == Selection::Map {
        (s.computed.map.as_ref(), &s.map_changed)
    } else {
        (s.computed.single.as_ref().map(|v| &v.0), &s.pixel_changed)
    }
}

pub(crate) fn stale(s: &AppState) -> Option<&'static str> {
    let t = target(s);
    if !has_fit(s, t) {
        return None;
    }
    stale_for(s, t, &Inputs::read(s))
}

fn has_fit(s: &AppState, t: Selection) -> bool {
    if t == Selection::Map {
        s.spatial_result.is_some()
    } else {
        s.pixel_fit_result.is_some() && s.computed.single.as_ref().is_none_or(|v| v.1 == t)
    }
}

fn stale_for(s: &AppState, t: Selection, current: &Inputs) -> Option<&'static str> {
    let (old, fallback) = fitted_inputs(s, t);
    if let Some(old) = old {
        old.difference(current, Some(t))
    } else {
        matches!(fallback, Ok(true)).then_some("Settings")
    }
}

pub(crate) fn banner(s: &mut AppState) {
    let mut inputs = None;
    for step in [GuidedStep::Analyze, GuidedStep::Results] {
        let t = if step == s.guided_step {
            target(s)
        } else if let Some(t) = s.notices.active.iter().find_map(|n| match n.action {
            Some(Action::Fit(t)) if n.step == step => t,
            _ => None,
        }) {
            t
        } else {
            continue;
        };
        let (fitted, comparison) = fitted_inputs(s, t);
        let text = if !has_fit(s, t) {
            None
        } else if comparison.is_err() {
            Some(
                "Could not check this result against the current settings. Review the fit inputs."
                    .into(),
            )
        } else {
            let current = inputs.get_or_insert_with(|| Inputs::read(s));
            stale_for(s, t, current)
                .filter(|reason| {
                    *reason != "Exposure" || crate::guided::normalize::exposure_hint(s).is_none()
                })
                .map(|reason| {
                    let mut text = format!("{reason} changed since this fit.");
                    if t != Selection::Pixel
                        && reason != "Regions"
                        && fitted.is_some_and(|old| old.rois != s.rois)
                    {
                        text.push_str(" Regions changed since this fit.");
                    }
                    text
                })
        };
        set_banner(s, step, Some(t), text);
    }
    let text = match s.guided_step {
        GuidedStep::ForwardModel => (s.fm_stale && s.fm_spectrum.is_some())
            .then(|| "Inputs changed since this prediction.".to_owned()),
        GuidedStep::Detectability => (s.detect_stale && !s.detect_results.is_empty())
            .then(|| "Inputs changed since this analysis.".to_owned()),
        _ => return,
    };
    set_banner(s, s.guided_step, None, text);
}

fn set_banner(s: &mut AppState, step: GuidedStep, fit: Option<Selection>, text: Option<String>) {
    let here =
        |n: &crate::notice::Notice| n.step == step && matches!(n.action, Some(Action::Fit(_)));
    if s.notices.active.iter().any(|n| {
        n.step == step && n.action == Some(Action::Fit(fit)) && Some(&n.summary) == text.as_ref()
    }) {
        return;
    }
    s.notices.clear_where(here);
    if let Some(text) = text
        && s.history.dismissed.as_ref() != Some(&(step, text.clone()))
    {
        s.notices.source = step;
        s.notices.warn(
            &text,
            "The stored result retains its original settings.".into(),
            Action::Fit(fit),
        );
        s.notices.source = s.guided_step;
    }
}

pub(crate) fn dismiss(s: &mut AppState, text: String) {
    // The same warning may also have been shown on the other fit page.
    s.notices
        .clear_where(|n| matches!(n.action, Some(Action::Fit(_))) && n.summary == text);
    s.history.dismissed = Some((s.guided_step, text));
}

pub(crate) fn refit_label(s: &AppState) -> &'static str {
    match target(s) {
        Selection::Pixel => "Refit pixel",
        Selection::Region => "Refit region",
        Selection::Map => "Refit map",
    }
}

pub(crate) fn refit_blocked(s: &AppState) -> Option<&'static str> {
    match s.guided_step {
        GuidedStep::ForwardModel => crate::jobs::blocked(s, Operation::Forward),
        GuidedStep::Detectability => crate::jobs::blocked(s, Operation::Detect),
        _ => crate::guided::analyze::fit_blocked(s, target(s)),
    }
}

pub(crate) fn refit(s: &mut AppState) {
    if s.guided_step == GuidedStep::ForwardModel {
        s.paused.remove(&Operation::Forward);
        return;
    }
    if s.guided_step == GuidedStep::Detectability {
        if !crate::guided::tool_groups::detect_ready(s) {
            s.notices.refuse(
                s.guided_step,
                None,
                "Load the matrix and trace isotopes before recalculating.".into(),
            );
            return;
        }
        crate::jobs::start(
            s,
            Operation::Detect,
            crate::guided::detectability::run_detectability,
        );
        return;
    }
    s.target = target(s);
    for step in [
        GuidedStep::Configure,
        GuidedStep::Normalize,
        GuidedStep::Analyze,
    ] {
        if let Some(reason) = crate::guided::blocked(s, step) {
            s.guided_step = match step {
                GuidedStep::Configure => GuidedStep::Load,
                GuidedStep::Normalize => GuidedStep::Configure,
                _ => GuidedStep::Normalize,
            };
            s.notices.refuse(s.guided_step, None, reason.into());
            return;
        }
    }
    s.guided_step = GuidedStep::Analyze;
    crate::guided::analyze::run_selected(s);
}

#[derive(Clone, Default)]
pub(crate) struct Computed {
    single: Option<(Inputs, Selection)>,
    map: Option<Inputs>,
}

pub(crate) fn saved(s: &AppState) -> ResultInputs {
    let context = |i: &Inputs| FitContext {
        unweighted: i.unweighted,
        uncertainty_revision: i.uncertainty,
        pulse: i.pulse.clone(),
    };
    ResultInputs {
        selected_pixel: s.selected_pixel,
        uncertainty_revision: s.uncertainty_revision,
        single: s.computed.single.as_ref().map(|v| context(&v.0)),
        map: s.computed.map.as_ref().map(context),
    }
}

pub(crate) fn restored(
    s: &mut AppState,
    saved: Option<&ResultInputs>,
    settings: Option<&FitSettings>,
) {
    let from_report =
        |p: &nereids_analysis::Provenance, changed: bool, context: Option<&FitContext>| {
            let mut inputs = Inputs::read(s);
            if let Some(context) = context {
                inputs.pulse = context.pulse.clone();
                inputs.uncertainty = context.uncertainty_revision;
                inputs.unweighted = context.unweighted;
            }
            if let Some(library) = &p.endf_library {
                inputs.library.clone_from(library);
            }
            inputs.detected_count = p.detected_count;
            inputs.axis = p.axis.clone();
            if p.calibration != s.calibration.as_ref().map(crate::project_calibration::save) {
                inputs.calibration = p.calibration.clone().map(Input::Recorded);
            }
            if changed {
                inputs.geometry = p.geometry;
                if settings.is_none_or(|s| !same_fit_settings(&p.settings, s)) {
                    inputs.settings = p.settings.clone();
                }
                inputs.path = match p.settings.path {
                    nereids_analysis::FitPath::Counts => FitInput::RawCounts,
                    nereids_analysis::FitPath::Transmission => FitInput::NormalizedTransmission,
                };
                if let Some(exposure) = p.exposure {
                    inputs.exposure = Some(exposure);
                }
            }
            inputs
        };
    let map = s.spatial_result.as_ref().and_then(|m| {
        let mut old = from_report(
            &m.report.as_ref()?.provenance,
            s.map_changed.as_ref() != Ok(&false),
            saved.and_then(|v| v.map.as_ref()),
        );
        old.rois = m.rois.clone();
        Some(old)
    });
    let single = s.pixel_fit_result.as_ref().and_then(|r| {
        let f = r.report.as_ref()?;
        let mut old = from_report(
            &f.provenance,
            s.pixel_changed.as_ref() != Ok(&false),
            saved.and_then(|v| v.single.as_ref()),
        );
        let target = match &f.selection {
            nereids_analysis::Selection::Region(rects) => {
                old.rois = rects
                    .iter()
                    .map(|r| RoiSelection {
                        y_start: r.y_start,
                        y_end: r.y_end,
                        x_start: r.x_start,
                        x_end: r.x_end,
                    })
                    .collect();
                Selection::Region
            }
            nereids_analysis::Selection::Pixel(y, x) => {
                old.pixel = Some((*y, *x));
                Selection::Pixel
            }
            _ => Selection::Pixel,
        };
        Some((old, target))
    });
    s.computed.map = map;
    s.computed.single = single;
}

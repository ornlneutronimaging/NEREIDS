use crate::guided::analyze::Selection;
use crate::notice::Action;
use crate::notice::Operation;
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

pub(crate) fn prompts(ctx: &egui::Context, s: &mut AppState, opening: bool) {
    if s.allow_close {
        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        return;
    }
    if ctx.input(|i| i.viewport().close_requested()) && (s.unsaved || s.job.is_some()) {
        ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
        s.confirm = Some(Confirm::Close);
    }
    if s.close_after_save
        && s.confirm.is_none()
        && !s.is_saving
        && !s.show_save_modal
        && !s.file_dialogs.dialog_in_flight()
    {
        s.close_after_save = false;
    }
    let Some(prompt) = s.confirm.take() else {
        return;
    };
    let mut choice = 0;
    let response = egui::Modal::new(egui::Id::new("confirm")).show(ctx, |ui| {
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
                ui.label("Unsaved settings, regions and results will be lost.");
                if s.job.is_some() {
                    ui.label("Wait for the job to finish or cancel it first.");
                } else if !crate::guided::can_save(s) {
                    ui.label("Load data before saving a project.");
                }
                ui.horizontal(|ui| {
                    if crate::theme::enabled_ui(
                        ui,
                        s.job.is_none() && crate::guided::can_save(s),
                        |ui| crate::widgets::design::btn_primary(ui, "Save"),
                    )
                    .inner
                    .clicked()
                    {
                        choice = 2;
                    }
                    if crate::theme::control(
                        ui,
                        s.job.as_ref().is_none_or(|j| j.can_cancel()),
                        egui::Button::new("Discard")
                            .frame(s.job.as_ref().is_none_or(|j| j.can_cancel())),
                    )
                    .clicked()
                    {
                        choice = 3;
                    }
                    if ui.button("Cancel").clicked() {
                        choice = 4;
                    }
                });
            }
        }
    });
    match choice {
        1 => {
            if let Confirm::Replace(_, run) = prompt {
                run(s);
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
        _ => {}
    }
}

#[derive(Clone, PartialEq)]
pub(crate) struct Inputs {
    geometry: Geometry,
    calibration: Option<nereids_core::records::SavedCalibration>,
    library: String,
    detected_count: usize,
    context: Option<FitContext>,
    path: FitInput,
    settings: FitSettings,
    exposure: Option<nereids_analysis::RecordedExposure>,
    rois: Vec<RoiSelection>,
    pixel: Option<(usize, usize)>,
    axis: nereids_analysis::Axis,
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
            geometry: s.geometry,
            calibration: s.calibration.as_ref().map(crate::project_calibration::save),
            library: crate::widgets::design::library_name(s.endf_library).into(),
            detected_count: s.detected_count(),
            context: Some(FitContext {
                unweighted: s.unweighted,
                uncertainty_revision: s.uncertainty_revision,
                pulse: s.resolution_enabled.then(|| match &s.resolution_mode {
                    ResolutionMode::Moderator { shape, grid, .. } => {
                        PulseInput::Moderator(*shape, *grid)
                    }
                    ResolutionMode::Gaussian {
                        delta_t_us,
                        delta_l_m,
                    } => PulseInput::Gaussian(*delta_t_us, *delta_l_m),
                    ResolutionMode::Tabulated { path, .. } => {
                        PulseInput::Tabulated(path.to_string_lossy().into_owned())
                    }
                }),
            }),
            path: s.fit_input,
            settings,
            exposure: s.exposure().ok().map(Into::into),
            rois: s.rois.clone(),
            pixel: s.selected_pixel,
            axis: s.axis.clone(),
        }
    }
    fn difference(&self, b: &Self, target: Option<Selection>) -> Option<&'static str> {
        let exposure_changed = if target.is_none() {
            self.exposure != b.exposure
        } else {
            self.exposure
                .zip(b.exposure)
                .is_some_and(|(a, b)| a.for_replay().ratio() != b.for_replay().ratio())
        };
        let known = self.context.as_ref().zip(b.context.as_ref());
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
        } else if known.is_some_and(|(x, y)| x.pulse != y.pulse)
            || self.settings.automatic_moderator_grid != b.settings.automatic_moderator_grid
            || self.settings.extend_response_nearest != b.settings.extend_response_nearest
        {
            "Pulse settings"
        } else if exposure_changed {
            "Exposure"
        } else if known.is_some_and(|(x, y)| x.unweighted != y.unweighted) {
            "Weighting"
        } else if known.is_some_and(|(x, y)| x.uncertainty_revision != y.uncertainty_revision) {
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
        } else {
            return None;
        })
    }
}

#[derive(Default)]
pub(crate) struct History {
    undo: Vec<Change>,
    redo: Vec<Change>,
    dragging: bool,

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
        offset_subtracted,
        before_calibration,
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

pub(crate) fn after(s: &mut AppState, previous: Option<(Inputs, Change)>, drag: bool) {
    if let Some((old, restore)) = previous {
        let current = Inputs::read(s);
        if old.difference(&current, None).is_some() {
            if !s.history.dragging {
                push(s, restore);
            }
            s.history.dragging = drag;
            s.unsaved = true;
            s.paused = None;
            s.history.dismissed = None;
            s.settings_changed();
        }
    }
    if !drag {
        s.history.dragging = false;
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
        restore(s);
        if exposure != s.exposure().ok() {
            s.normalized = None;
        }
        crate::guided::normalize::beamline_changed(s);
        s.history.dismissed = None;
        s.unsaved = true;
        s.notices
            .info(if redo { "Edit redone" } else { "Edit undone" }.into());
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
        || s.pixel_fit_result.is_none()
        || (s.guided_step == GuidedStep::Analyze
            && s.target == Selection::Map
            && s.spatial_result.is_some())
    {
        Selection::Map
    } else if let Some((_, target)) = &s.computed.single {
        *target
    } else if s
        .pixel_fit_result
        .as_ref()
        .and_then(|r| r.report.as_ref())
        .is_some_and(|r| matches!(r.selection, nereids_analysis::Selection::Region(_)))
    {
        Selection::Region
    } else {
        Selection::Pixel
    }
}

pub(crate) fn unknown_inputs(s: &AppState) -> bool {
    if target(s) == Selection::Map {
        s.computed.map.as_ref().is_none_or(|i| i.context.is_none())
            && s.spatial_result
                .as_ref()
                .is_some_and(|m| m.report.is_some())
    } else {
        s.computed
            .single
            .as_ref()
            .is_none_or(|(i, _)| i.context.is_none())
            && s.pixel_fit_result
                .as_ref()
                .is_some_and(|r| r.report.is_some())
    }
}

pub(crate) fn map_uncertainty_changed(s: &AppState) -> bool {
    s.computed
        .map
        .as_ref()
        .and_then(|i| i.context.as_ref())
        .is_none_or(|c| c.uncertainty_revision != s.uncertainty_revision)
}

pub(crate) fn stale(s: &AppState) -> Option<&'static str> {
    if !s.has_results() {
        return None;
    }
    let t = target(s);
    let (old, fallback) = if t == Selection::Map {
        (s.computed.map.as_ref(), &s.map_changed)
    } else {
        (s.computed.single.as_ref().map(|v| &v.0), &s.pixel_changed)
    };
    if let Some(old) = old {
        old.difference(&Inputs::read(s), Some(t))
    } else {
        matches!(fallback, Ok(true)).then_some("Settings")
    }
}

pub(crate) fn banner(s: &mut AppState) {
    let step = s.guided_step;
    let unknown = matches!(step, GuidedStep::Analyze | GuidedStep::Results) && unknown_inputs(s);
    let text = match step {
        _ if unknown => Some(match stale(s) {
            Some(reason) => {
                format!("{reason} changed since this fit. Some saved inputs are unknown.")
            }
            None => "Saved fit inputs are unknown.".into(),
        }),
        GuidedStep::Analyze | GuidedStep::Results => {
            let comparison = if target(s) == Selection::Map {
                &s.map_changed
            } else {
                &s.pixel_changed
            };
            if comparison.is_err() {
                Some("Could not check this result against the current settings. Review the fit inputs.".into())
            } else {
                stale(s).map(|reason| format!("{reason} changed since this fit."))
            }
        }
        GuidedStep::ForwardModel => (s.fm_stale && s.fm_spectrum.is_some())
            .then(|| "Inputs changed since this prediction.".to_owned()),
        GuidedStep::Detectability => (s.detect_stale && !s.detect_results.is_empty())
            .then(|| "Inputs changed since this analysis.".to_owned()),
        _ => return,
    };
    if let Some(n) = s
        .notices
        .active
        .iter()
        .find(|v| v.step == step && v.action == Some(Action::Fit))
    {
        if Some(&n.summary) == text.as_ref() {
            return;
        }
        if s.notices.latest.summary == n.summary {
            s.notices.latest = crate::notice::Notices::default().latest;
        }
        s.notices
            .active
            .retain(|v| v.step != step || v.action != Some(Action::Fit));
    }
    if let Some(text) = text
        && s.history.dismissed.as_ref() != Some(&(step, text.clone()))
    {
        s.notices.source = step;
        s.notices.warn(
            &text,
            if unknown {
                "Review the pulse, weighting and uncertainty settings before fitting again.".into()
            } else {
                "The displayed result retains its original settings.".into()
            },
            Action::Fit,
        );
    }
}

pub(crate) fn dismiss(s: &mut AppState, text: String) {
    s.history.dismissed = Some((s.guided_step, text));
}

pub(crate) fn refit(s: &mut AppState) {
    if s.guided_step == GuidedStep::ForwardModel {
        s.paused = None;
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
    ResultInputs {
        selected_pixel: s.selected_pixel,
        uncertainty_revision: s.uncertainty_revision,
        single: s.computed.single.as_ref().and_then(|v| v.0.context.clone()),
        map: s.computed.map.as_ref().and_then(|i| i.context.clone()),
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
            inputs.context = context.cloned();
            if let Some(library) = &p.endf_library {
                inputs.library.clone_from(library);
            }
            inputs.detected_count = p.detected_count;
            inputs.axis = p.axis.clone();
            inputs.calibration = p.calibration.clone();
            if changed {
                inputs.geometry = p.geometry;
                if settings.is_none_or(|s| !same_fit_settings(&p.settings, s)) {
                    inputs.settings = p.settings.clone();
                }
                inputs.path = match p.settings.path {
                    nereids_analysis::FitPath::Counts => FitInput::RawCounts,
                    nereids_analysis::FitPath::Transmission => FitInput::NormalizedTransmission,
                };
            }
            inputs.exposure = p.exposure;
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

use crate::notice::Operation::{self, *};
use crate::notice::Severity;
use crate::state::{AppState, EndfFetchResult, EndfStatus, FetchTarget, GuidedStep};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering::Relaxed},
    mpsc,
};
use std::time::Instant;
const RUNNING: usize = 0;
const PUBLISHING: usize = 1;
const CANCELLED: usize = 2;

#[derive(Clone, Default)]
pub(crate) struct Progress {
    done: Arc<AtomicUsize>,
    total: Arc<AtomicUsize>,
    phase: Arc<AtomicUsize>,
    #[cfg(test)]
    pub(crate) paused: Option<Arc<std::sync::atomic::AtomicBool>>,
}

impl Progress {
    pub(crate) fn update(&self, done: usize, total: usize) -> bool {
        self.total.store(total, Relaxed);
        self.done.store(done, Relaxed);
        #[cfg(test)]
        if done > 0 && done < total {
            self.rendezvous();
        }
        self.stopped()
    }
    pub(crate) fn stopped(&self) -> bool {
        self.phase.load(Relaxed) == CANCELLED
    }
    #[cfg(test)]
    fn rendezvous(&self) {
        if let Some(paused) = &self.paused {
            paused.store(true, Relaxed);
            while !self.stopped() && Arc::strong_count(paused) > 1 {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
    }
    pub(crate) fn publish(&self) -> Result<(), String> {
        #[cfg(test)]
        self.rendezvous();
        if self
            .phase
            .compare_exchange(RUNNING, PUBLISHING, Relaxed, Relaxed)
            .is_err()
        {
            Err("Cancelled".into())
        } else {
            Ok(())
        }
    }
    pub(crate) fn done(&self) -> usize {
        self.done.load(Relaxed)
    }
}

type Apply = Box<dyn FnOnce(&mut AppState) + Send>;

pub(crate) struct Job {
    pub(crate) op: Operation,
    pub(crate) source: GuidedStep,
    started: Instant,
    elapsed: std::time::Duration,
    rx: mpsc::Receiver<Apply>,
    progress: Progress,
}

impl Job {
    pub(crate) fn can_cancel(&self) -> bool {
        self.progress.phase.load(Relaxed) == RUNNING
    }
    pub(crate) fn text(&self) -> String {
        let total = self.progress.total.load(Relaxed);
        let n = self.progress.done();
        let name = crate::notice::operation_name(self.op);
        if n > 0 && total > 0 {
            format!("{name} · {n} of {total}")
        } else {
            format!("{name} · {:.1} s", self.elapsed.as_secs_f32())
        }
    }
    pub(crate) fn indicator(&self, ui: &mut egui::Ui) {
        let total = self.progress.total.load(Relaxed);
        let n = self.progress.done();
        if crate::theme::settings(ui.ctx()).reduced_motion {
            ui.label(self.text());
            return;
        }
        if total > 0 && n > 0 {
            ui.add(
                egui::ProgressBar::new(n as f32 / total as f32)
                    .fill(crate::theme::ThemeColors::from_ctx(ui.ctx()).accent)
                    .desired_width(140.),
            );
        } else {
            ui.spinner();
        }
        ui.label(self.text());
    }
}

macro_rules! session {
    ($m:ident, $s:ident) => {
        $m!(
            $s,
            [
                transmission_settings,
                counts_settings,
                pixel_changed,
                map_changed,
                panels_initialized,
                computed,
                uncertainty_revision,
                input_mode,
                kind_override,
                before_calibration,
                sample_path,
                open_beam_path,
                sample_data,
                open_beam_data,
                open_beam_tof_axis,
                preparation_error,
                normalized,
                dead_pixels,
                file_dead_pixels,
                beam_dead_pixels,
                detect_pixels,
                detected_dead_pixels,
                detected_total,
                spectrum_path,
                axis,
                geometry,
                file_geometry,
                proton_charge_sample,
                proton_charge_ob,
                energies,
                isotope_entries,
                isotope_groups,
                endf_library,
                resolution_enabled,
                resolution_mode,
                temperature_model,
                temperature_k,
                reference,
                reference_groups,
                exposure_beam,
                reference_source,
                calibration_source,
                counts_max_iterations,
                calibration_report,
                calibration,
                normalization_reference_ev,
                fit_temperature,
                temperature_bounds,
                fit_energy_scale,
                fit_energy_range,
                unweighted,
                uncertainty_is_estimated,
                counts_fit_anorm,
                counts_charge_ratio_override,
                baseline_enabled,
                selected_pixel,
                rois,
                selected_roi,
                pixel_fit_result,
                counts_pixel,
                spatial_result,
                map_inputs,
                counts_spatial,
                last_fit_feedback,
                fitting_type,
                data_type,
                target,
                results_tab,
                map_cursor,
                uncertainties,
                load_error,
                rebin_factor,
                rebin_applied,
                hdf5_path,
                hdf5_ob_path,
                nexus_metadata,
                nexus_probe_error,
                applied_event_params,
                event_n_bins,
                event_tof_min_us,
                event_tof_max_us,
                event_height,
                event_width,
                fit_input,
                preview_image,
                hdf5_tree,
                dirty_from,
                provenance_log,
                tile_display,
                project_file_path,
                save_data_mode,
                last_save_mode,
                analyze_tof_slice_index,
                tof_slice_index
            ],
            [
                guided_step,
                export_format,
                export_directory,
                fm_isotope_entries,
                fm_stale,
                detect_stale,
                fm_groups,
                fm_temperature_k,
                fm_resolution_enabled,
                fm_resolution_mode,
                detect_matrix_entries,
                detect_groups,
                detect_trace_entries,
                detect_snr_threshold,
                detect_i0,
                detect_energy_min,
                detect_energy_max,
                detect_n_energy_points,
                detect_temperature_k,
                detect_resolution_enabled,
                detect_resolution_mode
            ]
        )
    };
}

pub(crate) fn snapshot(s: &AppState) -> impl FnOnce() -> AppState + Send + 'static {
    macro_rules! copy {
        ($state:ident, [$($field:ident),*], [$($tool:ident),*]) => {{
            // Every field belongs to the session, a job input, or the live window.
            let AppState {
                $($field: _,)*
                $($tool: _,)*
                pending_changed: _, preview_spectrum: _, show_history_window: _,
                show_analyze_fit_info: _, show_isotope_track_picker: _,
                hidden_isotope_tracks: _, map_pixel_cache: _, expert: _, recent: _,
                tool_origin: _, theme_preference: _, display: _, about: _,
                last_applied_dark_mode: _, notices: _, job: _,
                #[cfg(test)]
                pause_publish: _,
                progress: _, history: _, confirm: _, unsaved: _, close_after_save: _,
                allow_close: _, paused: _, is_fitting: _, is_fetching_endf: _, egui_ctx: _,
                file_dialogs: _, normalize_spectrum_source: _, normalize_spectrum_axis: _,
                show_resonance_dips: _, analyze_spectrum_axis: _, map_display_isotope: _,
                is_fetching_fm_endf: _, fm_temperature_entered: _, fm_spectrum_axis: _,
                fm_spectrum: _, fm_provenance: _, fm_per_isotope_spectra: _, fm_energies: _,
                detect_results: _, is_fetching_detect_endf: _, periodic_table_open: _,
                periodic_table_target: _, periodic_table_selected_z: _,
                periodic_table_selected_isotopes: _, periodic_table_density: _,
                periodic_table_custom_z: _, periodic_table_custom_a: _, show_save_modal: _,
                is_saving: _, text_was_focused: _, retiring: _, save_join_handle: _,
                cached_session: _,
            } = $state;
            $(let $field = $state.$field.clone();)*
            $(let $tool = $state.$tool.clone();)*
            move || AppState { $($field,)* $($tool,)* ..Default::default() }
        }};
    }
    session!(copy, s)
}

fn commit(
    mut w: AppState,
    op: Operation,
    source: GuidedStep,
    log_len: usize,
    initial_view: (usize, Option<(usize, usize)>),
) -> Apply {
    let added = if matches!(
        op,
        Pixel | Region | Map | Normalize | Calibrate | Export | Fetch | Save
    ) {
        w.provenance_log
            .split_off(log_len.min(w.provenance_log.len()))
    } else {
        Vec::new()
    };
    macro_rules! apply {
        ($state:ident,$($field:ident),*) => {{
            Box::new(move |s:&mut AppState| {$(s.$field=$state.$field;)*}) as Apply
        }}
    }
    macro_rules! publish_session {
        ($state:ident, [$($field:ident),*], $tools:tt) => {
            apply!($state, $($field),*)
        };
    }
    let destination = w.guided_step;
    let failed = w
        .notices
        .active
        .iter()
        .any(|n| n.severity == Severity::Error);
    let partial = match op {
        Map => w.spatial_result.as_ref().is_some_and(|m| {
            m.report.as_ref().map_or(m.n_converged > 0, |r| {
                r.status_counts.get("fitted").is_some_and(|&n| n > 0)
            })
        }),
        Detect => !w.detect_results.is_empty(),
        Fetch => true,
        _ => false,
    };
    if !failed && matches!(op, Tiff | Nexus | Axis | Beam | Events | Rebin) {
        w.select_estimator();
    }
    let notices = w.notices;
    let publish = !failed || partial;
    let update: Apply = if !publish {
        Box::new(|_| {})
    } else {
        match op {
            Pixel | Region => apply!(w, pixel_fit_result, counts_pixel, last_fit_feedback),
            Inspect => apply!(w, map_pixel_cache),
            Map => apply!(
                w,
                map_inputs,
                map_pixel_cache,
                spatial_result,
                counts_spatial
            ),
            Forward => apply!(
                w,
                fm_spectrum,
                fm_provenance,
                fm_per_isotope_spectra,
                fm_energies
            ),
            Detect => apply!(w, detect_results),
            Fetch => apply!(
                w,
                fm_stale,
                detect_stale,
                isotope_entries,
                isotope_groups,
                fm_groups,
                fm_isotope_entries,
                detect_groups,
                detect_matrix_entries,
                detect_trace_entries
            ),
            Pulse => apply!(
                w,
                fm_stale,
                detect_stale,
                resolution_mode,
                resolution_enabled,
                geometry,
                energies,
                dirty_from,
                preparation_error,
                calibration,
                calibration_source,
                calibration_report,
                before_calibration,
                pixel_changed,
                map_changed,
                counts_settings,
                transmission_settings,
                fm_resolution_mode,
                detect_resolution_mode
            ),
            Normalize | Calibrate => apply!(
                w,
                fm_stale,
                detect_stale,
                normalized,
                energies,
                detected_dead_pixels,
                detected_total,
                dead_pixels,
                uncertainty_is_estimated,
                geometry,
                calibration,
                calibration_source,
                calibration_report,
                before_calibration
            ),
            Export => Box::new(|_| {}),
            Save => apply!(w, project_file_path, last_save_mode),
            Open => {
                let tools = apply!(
                    w,
                    fm_spectrum,
                    fm_provenance,
                    fm_per_isotope_spectra,
                    fm_energies,
                    fm_isotope_entries,
                    fm_groups,
                    detect_trace_entries,
                    detect_matrix_entries,
                    detect_groups,
                    detect_results,
                    map_pixel_cache
                );
                let project = session!(publish_session, w);
                Box::new(move |s| {
                    tools(s);
                    project(s);
                })
            }
            _ => session!(publish_session, w),
        }
    };
    Box::new(move |s| {
        if failed {
            interrupted(s, (op != Fetch).then_some(op));
            if matches!(op, Tiff | Nexus | Axis | Beam | Events) {
                s.load_error = true;
            }
        }
        if publish {
            if matches!(op, Calibrate | Pulse) {
                crate::edits::checkpoint(s);
            }
            let stale = (s.fm_stale, s.detect_stale);
            update(s);
            if op == Calibrate || (op == Pulse && s.calibration.is_none()) {
                s.notices
                    .clear_where(|n| n.action == Some(crate::notice::Action::Calibration));
            }
            if matches!(op, Fetch | Normalize | Calibrate | Pulse) {
                s.fm_stale |= stale.0;
                s.detect_stale |= stale.1;
            }
            s.provenance_log.extend(added);
            if op == Map
                && let Some(map) = &s.spatial_result
            {
                s.paused.remove(&Inspect);
                s.init_tile_display(map.density_count());
            }
            if s.guided_step == source
                && !failed
                && matches!(op, Pixel | Region | Map)
                && initial_view == (s.results_tab, s.map_cursor)
            {
                s.map_cursor = if op == Map {
                    s.selected_pixel.or(Some((0, 0)))
                } else {
                    None
                };
                s.results_tab = 0;
            }
            if s.guided_step == source
                && !failed
                && matches!(op, Pixel | Region | Map | Open | Tiff | Nexus)
            {
                s.guided_step = destination;
            }
            match op {
                Forward => s.fm_stale = false,
                Detect => s.detect_stale = false,
                Save | Open => {
                    if let Some(path) = s.project_file_path.clone() {
                        s.remember(path);
                    }
                    s.unsaved = false;
                    if op == Save && s.close_after_save {
                        s.allow_close = true;
                    }
                }
                Pixel | Region | Map => {
                    s.unsaved = true;
                    crate::edits::finished(s, op);
                }
                Normalize | Calibrate | Pulse | Rebin | Uncertainty => s.unsaved = true,
                _ => {}
            }
            let loaded = matches!(op, Tiff | Nexus | Events | Beam | Axis | Open);
            if loaded || op == Rebin {
                s.history = Default::default();
            }
            if loaded {
                s.cached_session = None;
                s.unsaved = op != Open;
                if op != Open {
                    s.reset_data_pauses();
                    s.pixel_changed = Ok(false);
                    s.map_changed = Ok(false);
                } else {
                    s.paused.clear();
                    s.fm_stale = true;
                    s.detect_stale = true;
                }
                s.notices.active.retain(|v| v.operation == Some(Crash));
            }
            if loaded || matches!(op, Calibrate | Normalize | Rebin | Uncertainty) {
                s.preview_spectrum = None;
            }
        }
        if notices.active.is_empty() {
            s.notices.route(notices.latest);
        } else {
            for n in notices.active {
                s.notices.route(n);
            }
        }
    })
}

pub(crate) fn busy(s: &mut AppState) -> bool {
    if let Some(job) = &s.job {
        s.notices.refuse(
            s.guided_step,
            Some(job.op),
            format!(
                "{} is running. Wait for it to finish or cancel it, then try again.",
                crate::notice::operation_name(job.op)
            ),
        );
        return true;
    }
    false
}

fn reap(s: &mut AppState) {
    s.retiring.retain(|j| {
        let stopping = matches!(j.rx.try_recv(), Err(mpsc::TryRecvError::Empty));
        if !stopping {
            s.notices.clear_refusals(j.op);
        }
        stopping
    });
}

pub(crate) fn start(
    s: &mut AppState,
    op: Operation,
    work: impl FnOnce(&mut AppState) + Send + 'static,
) {
    if busy(s) {
        return;
    }
    reap(s);
    if s.retiring.iter().any(|j| j.op == op) {
        s.notices.refuse(
            s.guided_step,
            Some(op),
            format!(
                "{} is still stopping. Wait a moment and try again.",
                crate::notice::operation_name(op)
            ),
        );
        return;
    }
    let log_len = s.provenance_log.len();
    let initial_view = (s.results_tab, s.map_cursor);
    let source = s.guided_step;
    s.notices.active.retain(|v| {
        v.step != source
            || (v.operation != Some(op)
                && !(v.operation.is_none() && v.action == Some(crate::notice::Action::Repeat)))
    });
    s.paused.remove(&op);
    s.is_fitting = matches!(op, Map | Pixel | Region);
    s.is_saving = op == Save;
    s.is_fetching_endf = op == Fetch && source == GuidedStep::Configure;
    s.is_fetching_fm_endf = op == Fetch && source == GuidedStep::ForwardModel;
    s.is_fetching_detect_endf = op == Fetch && source == GuidedStep::Detectability;
    if s.is_fitting {
        crate::edits::started(s);
    }
    let build = snapshot(s);
    let (tx, rx) = mpsc::channel();
    let progress = Progress {
        #[cfg(test)]
        paused: s.pause_publish.then(Default::default),
        ..Default::default()
    };
    s.progress = progress.clone();
    s.job = Some(Job {
        op,
        source,
        started: Instant::now(),
        elapsed: std::time::Duration::ZERO,
        rx,
        progress: progress.clone(),
    });
    let ctx = s.egui_ctx.clone();
    let subscriber = tracing::dispatcher::get_default(Clone::clone);
    let handle = std::thread::spawn(move || {
        let _guard = tracing::dispatcher::set_default(&subscriber);
        let mut w = if op == Open {
            AppState::default()
        } else {
            build()
        };
        w.progress = progress;
        if op == Map {
            w.spatial_result = None;
        }
        w.notices.source = source;
        if !w.progress.stopped() {
            work(&mut w);
            #[cfg(test)]
            w.progress.rendezvous();
        }
        let result = (!w.progress.stopped()).then(|| commit(w, op, source, log_len, initial_view));
        // Receiving the result must imply that the worker has finished requesting repaints.
        if let Some(ctx) = ctx {
            ctx.request_repaint();
        }
        if let Some(apply) = result {
            let _ = tx.send(apply);
        }
    });
    if op == Save {
        s.save_join_handle = Some(handle);
    }
}

fn interrupted(s: &mut AppState, pause: Option<Operation>) {
    s.close_after_save = false;
    s.paused.extend(pause);
}

fn reset(s: &mut AppState) {
    if let Some(job) = &s.job {
        s.notices.clear_refusals(job.op);
    }
    if s.job.as_ref().is_some_and(|j| j.op == Save) {
        s.save_join_handle = None;
    }
    s.job = None;
    s.is_fitting = false;
    s.is_saving = false;
    s.is_fetching_endf = false;
    s.is_fetching_fm_endf = false;
    s.is_fetching_detect_endf = false;
}

pub(crate) fn poll(s: &mut AppState) {
    reap(s);
    let Some(job) = &mut s.job else {
        return;
    };
    let source = job.source;
    let op = job.op;
    match job.rx.try_recv() {
        Ok(apply) => {
            reset(s);
            apply(s);
        }
        Err(mpsc::TryRecvError::Empty) => job.elapsed = job.started.elapsed(),
        Err(mpsc::TryRecvError::Disconnected) => {
            reset(s);
            interrupted(s, Some(op));
            s.notices.source = source;
            s.notices.error(
                op,
                crate::notice::operation::WORKER_STOPPED.into(),
                op.failure().into(),
                None,
            );
        }
    }
}

pub(crate) fn cancel(s: &mut AppState) -> bool {
    let Some(job) = &s.job else {
        return true;
    };
    if job
        .progress
        .phase
        .compare_exchange(RUNNING, CANCELLED, Relaxed, Relaxed)
        .is_err()
    {
        return false;
    }
    let op = job.op;
    s.notices.clear_refusals(op);
    interrupted(s, Some(op));
    s.notices.info(if op == Map {
        crate::state::MAP_CANCELLED.into()
    } else {
        format!("{} cancelled", crate::notice::operation_name(op))
    });
    s.retiring.push(s.job.take().unwrap());
    reset(s);
    true
}

pub(crate) fn receive(s: &mut AppState, f: EndfFetchResult) {
    let (entries, groups) = match f.target {
        FetchTarget::Configure => (&mut s.isotope_entries, &mut s.isotope_groups),
        FetchTarget::ForwardModel => (&mut s.fm_isotope_entries, &mut s.fm_groups),
        FetchTarget::DetectMatrix | FetchTarget::DetectTrace => {
            (&mut s.detect_matrix_entries, &mut s.detect_groups)
        }
    };
    let status = if f.result.is_ok() {
        EndfStatus::Loaded
    } else {
        EndfStatus::Failed
    };
    if f.target == FetchTarget::DetectTrace {
        for t in &mut s.detect_trace_entries {
            if (t.z, t.a) == (f.z, f.a) {
                t.endf_status = status;
                t.resonance_data = f.result.clone().ok().map(Arc::new);
            }
        }
    } else {
        crate::guided::tool_groups::receive(groups, &f);
        for e in entries {
            if (e.z, e.a) == (f.z, f.a) {
                e.endf_status = status;
                e.resonance_data = f.result.clone().ok().map(Arc::new);
            }
        }
    }
    if f.result.is_ok() {
        match f.target {
            FetchTarget::Configure => {}
            FetchTarget::ForwardModel => s.fm_stale = true,
            FetchTarget::DetectMatrix | FetchTarget::DetectTrace => s.detect_stale = true,
        }
        s.notices.info(format!("Loaded {}", f.symbol));
    }
}

pub(crate) fn fetch(
    s: &mut AppState,
    work: Vec<crate::widgets::design::EndfWorkItem>,
    mut missing: Vec<String>,
) {
    let target = s.guided_step;
    let (entries, groups) = match target {
        GuidedStep::ForwardModel => (&s.fm_isotope_entries, &s.fm_groups),
        GuidedStep::Detectability => (&s.detect_matrix_entries, &s.detect_groups),
        _ => (&s.isotope_entries, &s.isotope_groups),
    };
    let loaded = entries
        .iter()
        .any(|e| e.enabled && e.endf_status == EndfStatus::Loaded)
        || groups
            .iter()
            .any(|g| g.enabled && g.overall_status() == EndfStatus::Loaded);
    missing.sort();
    missing.dedup();
    let unavailable = missing
        .iter()
        .map(|symbol| {
            nereids_core::types::Isotope::parse(symbol).map_or_else(
                || format!("Invalid isotope {symbol}."),
                |iso| nereids_io::endf::unavailable(&iso, s.endf_library).to_string(),
            )
        })
        .collect::<Vec<_>>()
        .join(" ");
    if work.is_empty() {
        if !missing.is_empty() {
            s.notices.unavailable(&unavailable, loaded, None);
        }
        return;
    }
    start(s, Fetch, move |w| {
        let (tx, rx) = mpsc::channel();
        let warnings = crate::widgets::design::endf_fetch_worker(work, w.progress.clone(), tx);
        let mut detail = vec![];
        let mut partial = loaded;
        for f in rx {
            match &f.result {
                Err(error) => {
                    missing.push(f.symbol.clone());
                    detail.push(error.clone());
                }
                Ok(_) => partial = true,
            }
            receive(w, f);
        }
        w.notices.endf_warnings(&warnings);
        if !missing.is_empty() {
            if detail.is_empty() {
                w.notices.unavailable(&unavailable, partial, None);
            } else {
                if !unavailable.is_empty() {
                    detail.insert(0, unavailable);
                }
                w.notices
                    .unavailable(&missing.join(", "), partial, Some(detail.join("\n")));
            }
        }
    });
}

#[cfg(test)]
pub(crate) fn wait(s: &mut AppState) {
    while s.job.is_some() {
        poll(s);
        std::thread::yield_now();
    }
}

use crate::notice::{Action, Severity};
use crate::state::{AppState, EndfFetchResult, EndfStatus, FetchTarget, GuidedStep};
use nereids_analysis::Operation::{self, *};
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
            let start = Instant::now();
            while !self.stopped() && start.elapsed().as_secs() < 2 {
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
        let name = self.op.label();
        if n > 0 && total > 0 {
            format!("{name} · {n} of {total}")
        } else {
            format!("{name} · {:.1} s", self.started.elapsed().as_secs_f32())
        }
    }
    pub(crate) fn indicator(&self, ui: &mut egui::Ui) {
        let total = self.progress.total.load(Relaxed);
        let n = self.progress.done();
        if total > 0 && n > 0 {
            ui.add(egui::ProgressBar::new(n as f32 / total as f32).desired_width(140.));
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
            transmission_settings,
            counts_settings,
            pixel_changed,
            map_changed,
            panels_initialized,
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
            detect_pixels,
            detected_dead_pixels,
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
            temperature_k,
            counts_max_iterations,
            calibration_report,
            calibration,
            normalization_reference_ev,
            fit_temperature,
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
        )
    };
}

fn snapshot(s: &AppState) -> impl FnOnce() -> AppState + Send + 'static {
    macro_rules! copy {
        ($state:ident, $($field:ident),*) => {{
            $(let $field=$state.$field.clone();)*
            move || AppState { $($field,)* ..Default::default() }
        }};
    }
    let build = session!(copy, s);
    let tools = copy!(
        s,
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
    );
    move || {
        let mut state = build();
        let extra = tools();
        macro_rules! assign {
            ($($field:ident),*)=>{$(state.$field=extra.$field;)*};
        }
        assign!(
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
        );
        state
    }
}

fn commit(w: AppState, op: Operation, source: GuidedStep) -> Apply {
    macro_rules! apply {
        ($state:ident,$($field:ident),*) => {{
            Box::new(move |s:&mut AppState| {$(s.$field=$state.$field;)*}) as Apply
        }}
    }
    let destination = w.guided_step;
    let failed = w
        .notices
        .active
        .iter()
        .any(|n| n.severity == Severity::Error);
    let partial = match op {
        Map => w.spatial_result.as_ref().is_some_and(|m| m.n_converged > 0),
        Detect => !w.detect_results.is_empty(),
        Fetch => true,
        _ => false,
    };
    let notices = w.notices;
    let publish = !failed || partial;
    let update: Apply = if !publish {
        Box::new(|_| {})
    } else {
        match op {
            Pixel | Region => apply!(
                w,
                pixel_fit_result,
                counts_pixel,
                last_fit_feedback,
                selected_roi,
                map_cursor,
                results_tab
            ),
            Inspect => apply!(w, map_pixel_cache),
            Map => apply!(
                w,
                map_inputs,
                map_pixel_cache,
                provenance_log,
                spatial_result,
                counts_spatial,
                tile_display,
                map_cursor,
                results_tab,
                selected_roi
            ),
            Forward => apply!(w, fm_spectrum, fm_per_isotope_spectra, fm_energies),
            Detect => apply!(w, detect_results),
            Fetch => apply!(
                w,
                isotope_entries,
                isotope_groups,
                fm_groups,
                fm_isotope_entries,
                detect_groups,
                detect_matrix_entries,
                detect_trace_entries,
                provenance_log
            ),
            Pulse => apply!(
                w,
                fm_stale,
                detect_stale,
                resolution_mode,
                transmission_settings,
                fm_resolution_mode,
                detect_resolution_mode
            ),
            Normalize | Calibrate => apply!(
                w,
                normalized,
                energies,
                detected_dead_pixels,
                dead_pixels,
                uncertainty_is_estimated,
                geometry,
                calibration,
                calibration_report,
                before_calibration,
                provenance_log
            ),
            Export => apply!(w, provenance_log),
            Save => apply!(w, project_file_path, last_save_mode, provenance_log),
            _ => session!(apply, w),
        }
    };
    Box::new(move |s| {
        if failed {
            s.close_after_save = false;
            s.paused = (op != Fetch).then_some(op);
            if matches!(op, Tiff | Nexus | Axis | Beam | Events) {
                s.load_error = true;
            }
        }
        if publish {
            if matches!(op, Calibrate | Pulse) {
                crate::edits::checkpoint(s);
            }
            update(s);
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
            if matches!(op, Tiff | Nexus | Events | Beam | Axis | Open) {
                s.history = Default::default();
                s.cached_session = None;
                s.unsaved = op != Open;
                if op != Open {
                    s.pixel_changed = false;
                    s.map_changed = false;
                } else {
                    s.fm_stale = true;
                    s.detect_stale = true;
                    crate::edits::restored(s);
                }
                s.notices.active.retain(|v| v.operation == Some(Crash));
            }
            if matches!(
                op,
                Calibrate
                    | Normalize
                    | Tiff
                    | Nexus
                    | Events
                    | Beam
                    | Axis
                    | Open
                    | Rebin
                    | Uncertainty
            ) {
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

pub(crate) fn start(
    s: &mut AppState,
    op: Operation,
    work: impl FnOnce(&mut AppState) + Send + 'static,
) {
    if s.job.is_some() {
        return;
    }
    let source = s.guided_step;
    s.notices
        .active
        .retain(|v| v.operation != Some(op) || v.step != source);
    if s.paused == Some(op) {
        s.paused = None;
    }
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
        if !w.progress.stopped() {
            let _ = tx.send(commit(w, op, source));
        }
        if let Some(ctx) = ctx {
            ctx.request_repaint();
        }
    });
    if op == Save {
        s.save_join_handle = Some(handle);
    }
}

fn reset(s: &mut AppState) {
    s.job = None;
    s.save_join_handle = None;
    s.is_fitting = false;
    s.is_saving = false;
    s.is_fetching_endf = false;
    s.is_fetching_fm_endf = false;
    s.is_fetching_detect_endf = false;
}

pub(crate) fn poll(s: &mut AppState) {
    let Some(job) = &s.job else {
        return;
    };
    let source = job.source;
    let op = job.op;
    match job.rx.try_recv() {
        Ok(apply) => {
            reset(s);
            apply(s);
        }
        Err(mpsc::TryRecvError::Empty) => {}
        Err(mpsc::TryRecvError::Disconnected) => {
            reset(s);
            s.paused = Some(op);
            s.close_after_save = false;
            s.notices.source = source;
            s.notices.fail(op, "The worker stopped unexpectedly.");
        }
    }
}

pub(crate) fn cancel(s: &mut AppState) {
    let Some(job) = &s.job else {
        return;
    };
    if job
        .progress
        .phase
        .compare_exchange(RUNNING, CANCELLED, Relaxed, Relaxed)
        .is_err()
    {
        return;
    }
    s.paused = Some(job.op);
    s.close_after_save = false;
    s.notices.info(if job.op == Map {
        crate::state::MAP_CANCELLED.into()
    } else {
        format!("{} cancelled", job.op.label())
    });
    reset(s);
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
                t.resonance_data = f.result.clone().ok();
            }
        }
    } else {
        crate::guided::tool_groups::receive(groups, &f);
        for e in entries {
            if (e.z, e.a) == (f.z, f.a) {
                e.endf_status = status;
                e.resonance_data = f.result.clone().ok();
            }
        }
    }
    if let Err(error) = f.result {
        s.notices.fail(Fetch, format!("{} · {error}", f.symbol));
    } else {
        s.notices.info(format!("Loaded {}", f.symbol));
    }
}

pub(crate) fn fetch(s: &mut AppState, work: Vec<crate::widgets::design::EndfWorkItem>) {
    let total = work.len();
    start(s, Fetch, move |w| {
        let (tx, rx) = mpsc::channel();
        crate::widgets::design::endf_fetch_worker(work, w.progress.clone(), tx);
        let mut failed = vec![];
        for f in rx {
            if let Err(e) = &f.result {
                failed.push(format!("{} · {e}", f.symbol));
            }
            receive(w, f);
        }
        if !failed.is_empty() {
            let detail = failed.join("\n");
            if failed.len() < total {
                w.notices.active.clear();
                w.notices.warn(
                    "Some nuclear data are unavailable. Retry or remove the affected isotopes.",
                    detail,
                    Action::Log,
                );
            } else {
                w.notices.fail(Fetch, detail);
            }
        }
    });
}

#[cfg(test)]
pub(crate) fn wait(s: &mut AppState) {
    let start = Instant::now();
    while s.job.is_some() {
        assert!(start.elapsed().as_secs() < 2);
        poll(s);
        std::thread::yield_now();
    }
}

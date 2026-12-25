//! Native file pickers and a path field for Linux sessions without one.

#[cfg(any(test, target_os = "linux"))]
mod path_field;

use std::path::PathBuf;

use crate::state::{AppState, InputMode, SaveDataMode};
use nereids_io::endf::EndfLibrary;

/// The request captures settings that determine how to interpret the selected path.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum DialogIntent {
    /// Open a `.nrd.h5` project (toolbar, Ctrl/Cmd+O).
    OpenProject,
    /// Save the project with the data mode selected when the dialog opened.
    SaveProjectAs {
        mode: SaveDataMode,
    },
    /// Export directory for maps and spectrum reports.
    ExportDirectory,
    /// Save one result tile as a colormapped PNG (tile toolbelt).
    SaveTilePng {
        tile_idx: usize,
        replace: bool,
        label: String,
    },
    /// Install a local ENDF file into the selected library.
    InstallLocalEndf {
        library: EndfLibrary,
    },
    OpenData,
    Uncertainties,
    /// Open-beam TIFF stack — file or folder (Load step).
    TiffOpenBeam,
    /// TOF spectrum file (Load step).
    SpectrumFile,
    /// Select an open beam with the sample mode and binning captured at request time.
    Hdf5OpenBeam {
        mode: InputMode,
        event_params: nereids_io::nexus::EventBinningParams,
    },
    /// Tabulated instrument-resolution file for one of the three
    /// resolution cards.
    ResolutionFile(ResolutionTarget),
}

/// Destination panel for a tabulated resolution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ResolutionTarget {
    Configure,
    ForwardModel,
    Detectability,
}

/// File filters, starting location and title for a picker.
#[derive(Clone, Default)]
pub(crate) struct DialogOptions {
    pub(crate) title: Option<&'static str>,
    /// Named extension filters.
    pub(crate) filters: Vec<(&'static str, &'static [&'static str])>,
    /// Pre-filled file name (save dialogs).
    pub(crate) file_name: Option<String>,
    /// Initial directory, or the backend default when absent.
    pub(crate) directory: Option<PathBuf>,
}

#[derive(Clone, Copy)]
enum Mode {
    PickFile,
    PickFolder,
    SaveFile,
}

/// Run the native file picker on the calling thread.
fn run_rfd_blocking(mode: Mode, opts: &DialogOptions) -> Option<PathBuf> {
    let mut dlg = rfd::FileDialog::new();
    if let Some(t) = opts.title {
        dlg = dlg.set_title(t);
    }
    for (name, exts) in &opts.filters {
        dlg = dlg.add_filter(*name, exts);
    }
    if let Some(d) = &opts.directory {
        dlg = dlg.set_directory(d);
    }
    if let Some(n) = &opts.file_name {
        dlg = dlg.set_file_name(n);
    }
    match mode {
        Mode::PickFile => dlg.pick_file(),
        Mode::PickFolder => dlg.pick_folder(),
        Mode::SaveFile => dlg.save_file(),
    }
}

/// A native (portal/zenity) dialog request in flight on a worker thread.
#[cfg(target_os = "linux")]
struct NativeRequest {
    mode: Mode,
    intent: DialogIntent,
    /// Kept for reopening in-app if the native chain fails or the user
    /// clicks the escape hatch.
    opts: DialogOptions,
    rx: std::sync::mpsc::Receiver<Option<PathBuf>>,
    started: std::time::Instant,
    /// Show the waiting overlay immediately when another request is refused.
    overlay_forced: bool,
}

/// Poll-based dialog service stored in [`AppState`].
#[derive(Default)]
pub(crate) struct FileDialogs {
    #[cfg(test)]
    pub(crate) test_picks: Option<std::collections::VecDeque<PathBuf>>,
    /// Completed pick awaiting dispatch.
    pending: Option<(DialogIntent, PathBuf)>,
    /// Environment problem discovered by the probe/canary — surfaced by
    /// the app as a banner (consume-once).
    warning: Option<String>,
    /// Last directory selected in this session.
    last_dir: Option<PathBuf>,
    #[cfg(any(test, target_os = "linux"))]
    active_in_app: Option<(DialogIntent, path_field::PathField)>,
    #[cfg(target_os = "linux")]
    linux: LinuxTiers,
}

/// Linux portal checks and native dialog requests.
#[cfg(target_os = "linux")]
#[derive(Default)]
struct LinuxTiers {
    /// `None` until the first `update()` runs the probe.
    tier: Option<LinuxTier>,
    /// Cloned egui context so worker threads can request a repaint.
    ctx: Option<egui::Context>,
    /// Native request in flight (worker thread).
    active_native: Option<NativeRequest>,
    /// Portal-health canary result channel (worker thread).
    canary_rx: Option<std::sync::mpsc::Receiver<CanaryVerdict>>,
    /// Probe warning held until the portal canary returns.
    pending_probe_warning: Option<String>,
    /// Allow a working canary to override the initial probe.
    canary_may_upgrade: bool,
}

#[cfg(target_os = "linux")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum LinuxTier {
    /// rfd portal backend (+ its zenity fallback) on a worker thread.
    Native,
    /// Path entry when no dialog is available.
    InApp,
}

/// What the portal canary learned about the FileChooser backend.
#[cfg(target_os = "linux")]
enum CanaryVerdict {
    /// The FileChooser interface answered: a portal backend exists.
    Working,
    /// The bus call ran but the interface did not answer: no backend
    /// implements FileChooser.
    Broken(String),
    /// `busctl` itself could not run (non-systemd distro): no evidence
    /// either way.
    Inconclusive,
}

impl FileDialogs {
    pub(crate) fn pick_file(&mut self, intent: DialogIntent, opts: DialogOptions) {
        self.open(Mode::PickFile, intent, opts);
    }

    pub(crate) fn pick_folder(&mut self, intent: DialogIntent, opts: DialogOptions) {
        self.open(Mode::PickFolder, intent, opts);
    }

    pub(crate) fn save_file(&mut self, intent: DialogIntent, opts: DialogOptions) {
        self.open(Mode::SaveFile, intent, opts);
    }

    fn open(&mut self, mode: Mode, intent: DialogIntent, opts: DialogOptions) {
        #[cfg(target_os = "linux")]
        if let Some(req) = self.linux.active_native.as_mut() {
            req.overlay_forced = true;
            return;
        }
        #[cfg(any(test, target_os = "linux"))]
        if self.active_in_app.is_some() || self.pending.is_some() {
            return;
        }
        #[cfg(test)]
        if let Some(picks) = &mut self.test_picks {
            let path = picks.pop_front().expect("unexpected file dialog");
            self.remember_dir(&path);
            self.pending = Some((intent, path));
            return;
        }
        #[cfg(not(target_os = "linux"))]
        {
            self.pending = None;
            if let Some(path) = run_rfd_blocking(mode, &opts) {
                self.remember_dir(&path);
                self.pending = Some((intent, path));
            }
        }

        #[cfg(target_os = "linux")]
        {
            match self.linux.tier.unwrap_or(LinuxTier::Native) {
                LinuxTier::Native => self.open_native_worker(mode, intent, opts),
                LinuxTier::InApp => self.open_in_app(mode, intent, opts),
            }
        }
    }

    /// Advance the dialog and poll pending requests once per frame.
    pub(crate) fn update(&mut self, ctx: &egui::Context) {
        #[cfg(test)]
        if self.test_picks.is_some() {
            return;
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = ctx;
            if let Some(msg) = crate::logging::take_dialog_backend_failure() {
                self.warning = Some(format!("Native file dialog failed: {msg}"));
            }
        }

        #[cfg(target_os = "linux")]
        {
            self.linux.ctx = Some(ctx.clone());
            self.decide_tier_once();
            self.poll_canary();
            self.poll_native(ctx);
            self.drive_in_app(ctx);
        }
    }

    /// Take the completed pick, if any (consume-once).
    pub(crate) fn take_any(&mut self) -> Option<(DialogIntent, PathBuf)> {
        self.pending.take()
    }

    /// Take the pending backend warning once.
    pub(crate) fn take_warning(&mut self) -> Option<String> {
        self.warning.take()
    }

    /// Return whether a picker is open.
    pub(crate) fn dialog_in_flight(&self) -> bool {
        #[cfg(target_os = "linux")]
        {
            self.linux.active_native.is_some() || self.active_in_app.is_some()
        }
        #[cfg(not(target_os = "linux"))]
        {
            false
        }
    }

    fn remember_dir(&mut self, path: &std::path::Path) {
        self.last_dir = if path.is_dir() {
            Some(path.to_path_buf())
        } else {
            path.parent().map(std::path::Path::to_path_buf)
        };
    }

    /// Test-only: inject a completed pick as if a dialog resolved.
    #[cfg(test)]
    pub(crate) fn inject(&mut self, intent: DialogIntent, path: PathBuf) {
        self.pending = Some((intent, path));
    }
}

#[cfg(target_os = "linux")]
impl FileDialogs {
    /// Choose an initial backend without waiting for the session bus.
    fn decide_tier_once(&mut self) {
        if self.linux.tier.is_some() {
            return;
        }
        match probe_native_prerequisites() {
            Ok(()) => {
                self.linux.tier = Some(LinuxTier::Native);
            }
            Err(msg) => {
                self.linux.tier = Some(LinuxTier::InApp);
                self.linux.pending_probe_warning = Some(msg);
                self.linux.canary_may_upgrade = true;
            }
        }
        self.linux.canary_rx = Some(spawn_portal_canary(self.linux.ctx.clone()));
    }

    /// Apply the portal canary result when available.
    fn poll_canary(&mut self) {
        let Some(rx) = &self.linux.canary_rx else {
            return;
        };
        match rx.try_recv() {
            Ok(verdict) => {
                self.linux.canary_rx = None;
                self.apply_canary_verdict(verdict, which_on_path("zenity"));
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => {}
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                self.linux.canary_rx = None;
                self.apply_canary_verdict(CanaryVerdict::Inconclusive, which_on_path("zenity"));
            }
        }
    }

    /// Update the backend and reopen pending requests when the portal is unavailable.
    fn apply_canary_verdict(&mut self, verdict: CanaryVerdict, has_zenity: bool) {
        match self.linux.tier {
            Some(LinuxTier::Native) => {
                if let CanaryVerdict::Broken(msg) = verdict {
                    if has_zenity {
                        tracing::info!(
                            reason = %msg,
                            "portal canary failed; keeping native dialogs via zenity fallback"
                        );
                    } else {
                        self.linux.tier = Some(LinuxTier::InApp);
                        self.warning = Some(format!(
                            "Native file dialogs disabled: {msg}. Enter the path. Install zenity or run inside a desktop \
                             session for native dialogs."
                        ));
                        if let Some(req) = self.linux.active_native.take() {
                            self.open_in_app(req.mode, req.intent, req.opts);
                        }
                    }
                }
            }
            Some(LinuxTier::InApp) if self.linux.canary_may_upgrade => {
                self.linux.canary_may_upgrade = false;
                match verdict {
                    CanaryVerdict::Working => {
                        self.linux.tier = Some(LinuxTier::Native);
                        self.linux.pending_probe_warning = None;
                    }
                    CanaryVerdict::Broken(_) | CanaryVerdict::Inconclusive => {
                        self.warning = self.linux.pending_probe_warning.take();
                    }
                }
            }
            _ => {}
        }
    }

    fn open_native_worker(&mut self, mode: Mode, intent: DialogIntent, opts: DialogOptions) {
        let (tx, rx) = std::sync::mpsc::channel();
        let worker_opts = opts.clone();
        let ctx = self.linux.ctx.clone();
        std::thread::spawn(move || {
            let picked = run_rfd_blocking(mode, &worker_opts);
            let _ = tx.send(picked);
            if let Some(ctx) = ctx {
                ctx.request_repaint();
            }
        });
        self.linux.active_native = Some(NativeRequest {
            mode,
            intent,
            opts,
            rx,
            started: std::time::Instant::now(),
            overlay_forced: false,
        });
    }

    /// Poll the native picker and offer path entry after the grace period.
    fn poll_native(&mut self, ctx: &egui::Context) {
        use std::sync::mpsc::TryRecvError;

        let Some(req) = &self.linux.active_native else {
            return;
        };
        let picked = match req.rx.try_recv() {
            Ok(picked) => picked,
            Err(TryRecvError::Disconnected) => None,
            Err(TryRecvError::Empty) => {
                let mut escape = false;
                let elapsed = req.started.elapsed();
                if req.overlay_forced || elapsed >= std::time::Duration::from_secs(1) {
                    egui::Window::new("native_dialog_pending")
                        .title_bar(false)
                        .resizable(false)
                        .anchor(egui::Align2::CENTER_TOP, [0.0, 8.0])
                        .show(ctx, |ui| {
                            ui.horizontal(|ui| {
                                if !crate::theme::settings(ui.ctx()).reduced_motion {
                                    ui.spinner();
                                } else {
                                    ui.label(format!("{} s", elapsed.as_secs()));
                                    ctx.request_repaint_after(std::time::Duration::from_secs(1));
                                }
                                ui.label("Waiting for the system file dialog\u{2026}");
                                if ui.small_button("Enter path").clicked() {
                                    escape = true;
                                }
                            });
                        });
                } else {
                    ctx.request_repaint_after(std::time::Duration::from_secs(1) - elapsed);
                }
                if escape && let Some(req) = self.linux.active_native.take() {
                    self.linux.tier = Some(LinuxTier::InApp);
                    self.linux.canary_may_upgrade = false;
                    self.open_in_app(req.mode, req.intent, req.opts);
                }
                return;
            }
        };
        if let Some(req) = self.linux.active_native.take() {
            let latched = crate::logging::take_dialog_backend_failure();
            self.apply_native_outcome(req, picked, latched);
        }
    }

    /// Distinguish cancellation from a backend failure using the logged error.
    fn apply_native_outcome(
        &mut self,
        req: NativeRequest,
        picked: Option<PathBuf>,
        latched: Option<String>,
    ) {
        // A successful fallback can deliver a path alongside an earlier portal error.
        if let Some(path) = picked {
            self.remember_dir(&path);
            self.pending = Some((req.intent, path));
            return;
        }
        match latched {
            Some(msg) if msg.contains("zenity") => {
                self.linux.tier = Some(LinuxTier::InApp);
                self.linux.canary_may_upgrade = false;
                self.warning = Some(format!(
                    "Native file dialog failed: {msg} — enter the path."
                ));
                self.open_in_app(req.mode, req.intent, req.opts);
            }
            Some(msg) => {
                tracing::info!(
                    error = %msg,
                    "portal dialog leg failed; zenity fallback served the request"
                );
            }
            None => {}
        }
    }
}

#[cfg(any(test, target_os = "linux"))]
impl FileDialogs {
    fn open_in_app(&mut self, mode: Mode, intent: DialogIntent, opts: DialogOptions) {
        let field = path_field::PathField::new(mode, opts, self.last_dir.clone());
        self.active_in_app = Some((intent, field));
    }

    fn drive_in_app(&mut self, ctx: &egui::Context) {
        let Some((intent, field)) = &mut self.active_in_app else {
            return;
        };
        match field.show(ctx, intent) {
            path_field::Step::Waiting => return,
            path_field::Step::Cancel => {}
            path_field::Step::Picked(path) => {
                self.last_dir = match field.mode {
                    Mode::PickFolder => Some(path.clone()),
                    _ => path.parent().map(PathBuf::from),
                };
                self.pending = Some((intent.clone(), path));
            }
        }
        self.active_in_app = None;
    }
}

/// Check the environment for a usable portal or native fallback.
#[cfg(target_os = "linux")]
fn probe_native_prerequisites() -> Result<(), String> {
    let has_zenity = which_on_path("zenity");
    let has_bus = std::env::var_os("DBUS_SESSION_BUS_ADDRESS").is_some()
        || std::env::var_os("XDG_RUNTIME_DIR")
            .map(|dir| std::path::Path::new(&dir).join("bus").exists())
            .unwrap_or(false);
    let portal_installed = [
        "/usr/share/dbus-1/services/org.freedesktop.portal.Desktop.service",
        "/usr/libexec/xdg-desktop-portal",
        "/usr/lib/xdg-desktop-portal",
    ]
    .iter()
    .any(|p| std::path::Path::new(p).exists());

    native_chain_viable(has_zenity, has_bus, portal_installed)
}

/// Pure decision core of [`probe_native_prerequisites`] (unit-tested).
#[cfg(target_os = "linux")]
fn native_chain_viable(
    has_zenity: bool,
    has_bus: bool,
    portal_installed: bool,
) -> Result<(), String> {
    if has_zenity || (has_bus && portal_installed) {
        return Ok(());
    }
    let detail = if !has_bus {
        "no D-Bus session bus"
    } else {
        "xdg-desktop-portal is not installed"
    };
    Err(format!(
        "Native file dialogs unavailable ({detail}, and no 'zenity' on PATH). \
         Enter the path. Install zenity (dnf/apt install \
         zenity) or run inside a desktop session for native dialogs."
    ))
}

/// Does `bin` exist as an executable file on `$PATH`?
#[cfg(target_os = "linux")]
fn which_on_path(bin: &str) -> bool {
    use std::os::unix::fs::PermissionsExt;
    let Some(paths) = std::env::var_os("PATH") else {
        return false;
    };
    std::env::split_paths(&paths).any(|dir| {
        let candidate = dir.join(bin);
        std::fs::metadata(&candidate)
            .map(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
            .unwrap_or(false)
    })
}

/// Check the FileChooser interface asynchronously on the session bus.
#[cfg(target_os = "linux")]
fn spawn_portal_canary(ctx: Option<egui::Context>) -> std::sync::mpsc::Receiver<CanaryVerdict> {
    use rustix::{fd::BorrowedFd, fs, io};
    use std::os::unix::process::CommandExt;
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let mut cmd = std::process::Command::new("busctl");
        // SAFETY: On Linux x86-64 and aarch64 the child uses only stack storage and raw
        // syscalls (including Linux-only getdents64). Its private table keeps each borrow valid.
        unsafe {
            cmd.pre_exec(|| {
                let dir = fs::open(c"/proc/self/fd", fs::OFlags::DIRECTORY, fs::Mode::empty())?;
                let mut buf = [std::mem::MaybeUninit::uninit(); 1024];
                let mut entries = fs::RawDir::new(dir, &mut buf);
                while let Some(entry) = entries.next() {
                    if let Ok(fd @ 3..) = entry?.file_name().to_str().unwrap_or_default().parse() {
                        io::fcntl_setfd(BorrowedFd::borrow_raw(fd), io::FdFlags::CLOEXEC)?;
                    }
                }
                Ok(())
            });
        }
        let verdict = match cmd
            .args([
                "--user",
                "--timeout=2",
                "get-property",
                "org.freedesktop.portal.Desktop",
                "/org/freedesktop/portal/desktop",
                "org.freedesktop.portal.FileChooser",
                "version",
            ])
            .output()
        {
            Ok(out) if out.status.success() => CanaryVerdict::Working,
            Ok(out) => CanaryVerdict::Broken(format!(
                "portal FileChooser backend not responding ({})",
                String::from_utf8_lossy(&out.stderr).trim()
            )),
            Err(_) => CanaryVerdict::Inconclusive,
        };
        let _ = tx.send(verdict);
        if let Some(ctx) = ctx {
            ctx.request_repaint();
        }
    });
    rx
}

fn ensure_png(path: &mut PathBuf) {
    let name = path.to_string_lossy();
    if !name.to_ascii_lowercase().ends_with(".png") {
        path.as_mut_os_string().push(".png");
    }
}

/// Apply completed picker requests to their originating operation.
pub(crate) fn dispatch_results(state: &mut AppState) {
    let Some((intent, mut path)) = state.file_dialogs.take_any() else {
        return;
    };
    use crate::notice::Operation as Op;
    use DialogIntent::*;
    let op = match intent {
        OpenProject => return crate::project::load_project_from_path(state, &path),
        SaveProjectAs { mode } => return crate::project::on_save_project_picked(state, path, mode),
        ExportDirectory => {
            state
                .notices
                .active
                .retain(|n| n.operation != Some(Op::Export));
            state.export_directory = Some(path);
            return;
        }
        SaveTilePng { .. } => {
            ensure_png(&mut path);
            Op::Export
        }
        InstallLocalEndf { .. } => Op::Fetch,
        ResolutionFile(_) => Op::Pulse,
        OpenData => {
            if path.extension().is_some_and(|e| {
                ["h5", "hdf5", "nx5", "nxs"].contains(&e.to_string_lossy().to_lowercase().as_str())
            }) {
                Op::Nexus
            } else {
                Op::Tiff
            }
        }
        Uncertainties => Op::Uncertainty,
        SpectrumFile => Op::Axis,
        TiffOpenBeam | Hdf5OpenBeam { .. } => Op::Beam,
    };
    if let Some(job) = &state.job {
        let message = if matches!(intent, SaveTilePng { .. }) {
            "PNG was not saved. Wait for the job to finish or cancel it, then choose Save PNG again.".into()
        } else {
            format!(
                "{} did not start. Wait for the job to finish or cancel it, then choose the file again.",
                crate::notice::operation_name(op)
            )
        };
        state
            .notices
            .refuse(state.guided_step, Some(job.op), message);
        return;
    }
    let fitted = state.normalized.is_some() || state.has_results();
    let replace = match intent {
        OpenData => true,
        Uncertainties => fitted || state.uncertainties.is_some(),
        SpectrumFile => fitted || state.spectrum_values().is_some(),
        TiffOpenBeam | Hdf5OpenBeam { .. } => fitted || state.open_beam_data.is_some(),
        _ => false,
    };
    let name = path
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    let ask_png = matches!(intent, SaveTilePng { replace: false, .. }) && path.is_file();
    let prompt = ask_png.then(|| format!("Replace the existing file at {}?", path.display()));
    let run = move |s: &mut AppState| {
        crate::jobs::start(s, op, move |state| {
            use crate::guided::load;
            let new_beam = op == Op::Beam && state.beam_source() != Some(&path);
            match intent {
                OpenData => load::recognize(state, path),
                Uncertainties => load::uncertainties(state, path),
                SaveTilePng {
                    tile_idx,
                    label,
                    replace,
                } => crate::guided::result_widgets::save_tile_png(
                    state,
                    tile_idx,
                    &label,
                    &path,
                    replace || ask_png,
                ),
                InstallLocalEndf { library } => {
                    crate::guided::configure::install_local_endf(state, &path, library)
                }
                TiffOpenBeam => load::on_tiff_open_beam_picked(state, path),
                SpectrumFile => load::on_spectrum_picked(state, path),
                Hdf5OpenBeam { mode, event_params } => {
                    load::on_hdf5_ob_picked(
                        state,
                        path,
                        (mode == InputMode::Hdf5Event).then_some(&event_params),
                    );
                    if state.notices.latest.severity != crate::notice::Severity::Error {
                        state.clear_analyze_downstream();
                    }
                }
                ResolutionFile(target) => on_resolution_file_picked(state, target, path),
                _ => unreachable!(),
            }
            if matches!(op, Op::Axis | Op::Beam)
                && state.sample_path.is_some()
                && state.spectrum_path.is_some()
                && (state.input_mode == InputMode::TransmissionTiff
                    || state.open_beam_path.is_some())
            {
                load::load_all_data(state);
            }
            if new_beam && state.notices.latest.severity != crate::notice::Severity::Error {
                state.clear_exposure();
            }
        })
    };
    if let Some(text) = prompt {
        crate::edits::request(state, true, text, run);
    } else if replace && op == Op::Uncertainty {
        crate::edits::request(
            state,
            true,
            format!("Replace the uncertainty data with {name} and clear the normalization?"),
            run,
        );
    } else if replace {
        crate::edits::replace(state, format!("load {name}"), run);
    } else {
        run(state);
    }
}

/// Install the resolution file for the card captured when the request opened.
pub(crate) fn on_resolution_file_picked(
    state: &mut AppState,
    target: ResolutionTarget,
    path: PathBuf,
) {
    use crate::state::ResolutionMode;

    let geometry = match target {
        ResolutionTarget::Configure => state.acquisition_geometry(),
        _ => state.geometry,
    };
    if matches!(target, ResolutionTarget::Configure)
        && state.calibration.is_some()
        && (geometry.flight_path_m.is_none()
            || (state.normalized.is_some()
                && state.axis.unit == nereids_analysis::SpectrumUnit::TofMicroseconds
                && geometry.time_zero_us.is_none()))
    {
        state.notices.analysis(crate::notice::Operation::Pulse, nereids_analysis::AnalysisError::Geometry(
            "Clear the reference calibration and enter the flight path and time origin before loading the new pulse.".into()));
        return;
    }
    let Some(flight_path_m) = geometry.flight_path_m.filter(|p| p.is_finite() && *p > 0.) else {
        state.notices.analysis(
            crate::notice::Operation::Pulse,
            nereids_analysis::AnalysisError::Geometry(
                crate::state::BROADENING_PATH_REQUIRED.into(),
            ),
        );
        return;
    };
    let (mode, invalidate): (&mut ResolutionMode, fn(&mut AppState)) = match target {
        ResolutionTarget::Configure => (&mut state.resolution_mode, |s| {
            s.set_response(Some(true));
            s.settings_changed();
        }),
        ResolutionTarget::ForwardModel => (&mut state.fm_resolution_mode, |s| {
            s.fm_stale = true;
        }),
        ResolutionTarget::Detectability => (&mut state.detect_resolution_mode, |s| {
            s.detect_stale = true;
        }),
    };
    let replaced_gaussian = matches!(mode, ResolutionMode::Gaussian { .. });
    if crate::widgets::design::apply_resolution_file(mode, path, flight_path_m) {
        if let ResolutionMode::Tabulated {
            error: Some(message),
            ..
        } = mode
        {
            state.notices.io(
                crate::notice::Operation::Pulse,
                nereids_io::error::IoError::InvalidParameter(message.clone()),
            );
            return;
        }
        if replaced_gaussian {
            state.notices.info(
                "Tabulated resolution selected — replaced the Gaussian settings edited \
                 while the dialog was open"
                    .into(),
            );
        }
        invalidate(state);
    }
}

#[cfg(test)]
mod tests;

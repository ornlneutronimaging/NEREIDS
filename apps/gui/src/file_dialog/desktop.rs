use super::{CanaryVerdict, DialogOptions, Mode};
use std::io;
use std::path::PathBuf;
use std::sync::{OnceLock, mpsc};

type Task = Box<dyn FnOnce() + Send>;
static LAUNCHER: OnceLock<mpsc::Sender<Task>> = OnceLock::new();

fn isolate() -> io::Result<()> {
    unsafe extern "C" {
        fn unshare(flags: std::ffi::c_int) -> std::ffi::c_int;
    }
    const CLONE_FILES: std::ffi::c_int = 0x400;
    // The launch thread starts before project I/O. Only values, never file handles, cross tables.
    if unsafe { unshare(CLONE_FILES) } == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

pub(crate) fn initialize() -> io::Result<()> {
    let (ready, wait) = mpsc::sync_channel(0);
    let (sender, tasks) = mpsc::channel::<Task>();
    std::thread::Builder::new()
        .name("desktop".into())
        .spawn(move || {
            let status = isolate();
            let isolated = status.is_ok();
            if ready.send(status).is_ok() && isolated {
                for task in tasks {
                    if let Err(e) = std::thread::Builder::new().spawn(task) {
                        tracing::warn!("Desktop request failed. {e}");
                    }
                }
            }
        })?;
    wait.recv().map_err(io::Error::other)??;
    let _ = LAUNCHER.set(sender);
    Ok(())
}

pub(crate) fn available() -> bool {
    LAUNCHER.get().is_some()
}

fn launch(job: impl FnOnce() + Send + 'static) {
    if let Some(sender) = LAUNCHER.get()
        && sender.send(Box::new(job)).is_err()
    {
        tracing::warn!("Desktop launcher stopped");
    }
}

pub(super) fn pick(mode: Mode, opts: DialogOptions) -> Option<PathBuf> {
    let (tx, rx) = mpsc::channel();
    launch(move || {
        let _ = tx.send(super::run_rfd_blocking(mode, &opts));
    });
    rx.recv().ok().flatten()
}

pub(super) fn probe() -> CanaryVerdict {
    let (tx, rx) = mpsc::channel();
    launch(move || {
        let _ = tx.send(canary());
    });
    rx.recv().unwrap_or(CanaryVerdict::Inconclusive)
}

pub(crate) fn open_documentation() {
    launch(|| {
        if let Err(e) = opener::open(crate::widgets::toolbar::DOCS) {
            tracing::warn!("Cannot open documentation. {e}");
        }
    });
}

pub(crate) fn reveal_log() {
    launch(|| {
        crate::widgets::toolbar::reveal_log_in_file_manager(
            &crate::logging::log_file_path(),
            &crate::logging::log_dir(),
        );
    });
}

fn canary() -> CanaryVerdict {
    match std::process::Command::new("busctl")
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
    }
}

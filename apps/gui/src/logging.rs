//! Rolling desktop logs and native-dialog diagnostics.

use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, Once};
use time::OffsetDateTime;
use time::macros::format_description;
use tracing_appender::non_blocking::WorkerGuard;
use tracing_appender::rolling::{RollingFileAppender, Rotation};
use tracing_subscriber::{EnvFilter, fmt, prelude::*, registry::Registry};

const APP_DIR_NAME: &str = "NEREIDS";
const LOG_FILE_PREFIX: &str = "nereids-gui";
const LOG_FILE_SUFFIX: &str = "log";
const MAX_LOG_FILES: usize = 7;

/// Keep the writer alive until shutdown flushes pending records.
static GUARD: Mutex<Option<WorkerGuard>> = Mutex::new(None);

/// Last native-dialog backend error reported through the log bridge.
static DIALOG_BACKEND_FAILURE: Mutex<Option<String>> = Mutex::new(None);

/// Take the latched native-dialog backend failure, if any (consume-once).
pub(crate) fn take_dialog_backend_failure() -> Option<String> {
    DIALOG_BACKEND_FAILURE
        .lock()
        .ok()
        .and_then(|mut slot| slot.take())
}

/// Forward dependency log records to tracing and retain native-dialog errors.
struct LogBridge;

impl log::Log for LogBridge {
    fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
        metadata.level() <= log::max_level()
    }

    fn log(&self, record: &log::Record<'_>) {
        match record.level() {
            log::Level::Error => {
                tracing::error!(log_target = record.target(), "{}", record.args());
            }
            log::Level::Warn => {
                tracing::warn!(log_target = record.target(), "{}", record.args());
            }
            log::Level::Info => {
                tracing::info!(log_target = record.target(), "{}", record.args());
            }
            log::Level::Debug => {
                tracing::debug!(log_target = record.target(), "{}", record.args());
            }
            log::Level::Trace => {
                tracing::trace!(log_target = record.target(), "{}", record.args());
            }
        }

        if record.level() == log::Level::Error
            && record.target().starts_with("rfd")
            && let Ok(mut slot) = DIALOG_BACKEND_FAILURE.lock()
        {
            *slot = Some(record.args().to_string());
        }
    }

    fn flush(&self) {}
}

static LOG_BRIDGE: LogBridge = LogBridge;

/// Translate the tracing filter hint to a log level.
fn log_level_from_hint(hint: Option<tracing::level_filters::LevelFilter>) -> log::LevelFilter {
    use tracing::level_filters::LevelFilter;
    let Some(hint) = hint else {
        return log::LevelFilter::Trace;
    };
    if hint <= LevelFilter::ERROR {
        log::LevelFilter::Error
    } else if hint == LevelFilter::WARN {
        log::LevelFilter::Warn
    } else if hint == LevelFilter::INFO {
        log::LevelFilter::Info
    } else if hint == LevelFilter::DEBUG {
        log::LevelFilter::Debug
    } else {
        log::LevelFilter::Trace
    }
}

/// Create the log directory, falling back to a relative cache when needed.
pub(crate) fn log_dir() -> PathBuf {
    let base = dirs::data_dir().unwrap_or_else(|| PathBuf::from(".cache"));
    compute_log_dir(&base).unwrap_or_else(|(path, _err)| path)
}

/// Create the log directory under the supplied data root.
fn compute_log_dir(base: &Path) -> Result<PathBuf, (PathBuf, io::Error)> {
    let dir = base.join(APP_DIR_NAME).join("logs");
    match std::fs::create_dir_all(&dir) {
        Ok(()) => Ok(dir),
        Err(err) => Err((dir, err)),
    }
}

/// Return the rolling log path for the current UTC date.
pub(crate) fn log_file_path() -> PathBuf {
    let date = current_utc_date();
    log_dir().join(format!("{LOG_FILE_PREFIX}.{date}.{LOG_FILE_SUFFIX}"))
}

/// Return the UTC date in ISO 8601 format.
fn current_utc_date() -> String {
    let now = OffsetDateTime::now_utc();
    let fmt = format_description!("[year]-[month]-[day]");
    now.format(&fmt)
        .unwrap_or_else(|_| "unknown-date".to_string())
}

/// Install the tracing subscriber and panic hook once.
pub(crate) fn init() {
    static INITIALISED: Once = Once::new();
    INITIALISED.call_once(init_inner);
}

fn init_inner() {
    let base = dirs::data_dir().unwrap_or_else(|| PathBuf::from(".cache"));
    let dir_result = compute_log_dir(&base);
    let dir = match &dir_result {
        Ok(p) => p.clone(),
        Err((p, _)) => p.clone(),
    };

    let appender_result = RollingFileAppender::builder()
        .rotation(Rotation::DAILY)
        .filename_prefix(LOG_FILE_PREFIX)
        .filename_suffix(LOG_FILE_SUFFIX)
        .max_log_files(MAX_LOG_FILES)
        .build(&dir);

    let env_filter = || {
        EnvFilter::try_from_env("NEREIDS_LOG")
            .or_else(|_| EnvFilter::try_from_default_env())
            .unwrap_or_else(|_| EnvFilter::new("info"))
    };

    let (file_layer, appender_error) = match appender_result {
        Ok(file_appender) => {
            let (non_blocking_file, guard) = tracing_appender::non_blocking(file_appender);
            if let Ok(mut slot) = GUARD.lock() {
                *slot = Some(guard);
            }
            let layer = fmt::layer()
                .with_writer(non_blocking_file)
                .with_ansi(false)
                .with_target(true)
                .with_filter(env_filter());
            (Some(layer), None)
        }
        Err(err) => (None, Some(err.to_string())),
    };

    let stderr_layer = fmt::layer()
        .with_writer(std::io::stderr)
        .with_ansi(true)
        .with_target(true)
        .with_filter(env_filter());

    let _ = Registry::default()
        .with(file_layer)
        .with(stderr_layer)
        .with(
            fmt::layer()
                .with_writer(|| Recent)
                .with_ansi(false)
                .with_filter(env_filter()),
        )
        .try_init();

    let _restore = install_panic_hook(dir.clone());

    if log::set_logger(&LOG_BRIDGE).is_ok() {
        let hint = <EnvFilter as tracing_subscriber::layer::Filter<Registry>>::max_level_hint(
            &env_filter(),
        );
        log::set_max_level(log_level_from_hint(hint));
    }

    if let Err((path, ref err)) = dir_result {
        tracing::warn!(
            dir = %path.display(),
            error = %err,
            "failed to create log directory; logging may be degraded"
        );
    }

    match appender_error {
        None => {
            tracing::info!(
                version = env!("CARGO_PKG_VERSION"),
                log_path = %log_file_path().display(),
                "nereids-gui starting"
            );
        }
        Some(err) => {
            tracing::error!(
                version = env!("CARGO_PKG_VERSION"),
                log_dir = %dir.display(),
                error = %err,
                "rolling log appender unavailable; falling back to stderr-only logging"
            );
        }
    }
}

/// Flush queued log records before process exit.
pub(crate) fn shutdown() {
    if let Ok(mut slot) = GUARD.lock() {
        let _ = slot.take();
    }
}

fn record_crash(interface: std::thread::ThreadId, dir: &std::path::Path, message: &str) {
    if std::thread::current().id() == interface {
        let _ = std::fs::write(
            dir.join("interrupted.log"),
            format!("{message}\n{}", tail()),
        );
    }
}

pub(crate) fn install_panic_hook(directory: PathBuf) -> impl FnOnce() {
    let interface = std::thread::current().id();
    let previous = std::sync::Arc::new(std::panic::take_hook());
    let restore = previous.clone();
    std::panic::set_hook(Box::new(move |info| {
        let backtrace = std::backtrace::Backtrace::force_capture();
        let location = info
            .location()
            .map(|l| format!("{}:{}:{}", l.file(), l.line(), l.column()))
            .unwrap_or_else(|| "<unknown>".to_string());
        let payload = info
            .payload()
            .downcast_ref::<&str>()
            .copied()
            .or_else(|| info.payload().downcast_ref::<String>().map(String::as_str))
            .unwrap_or("<non-string panic payload>");
        tracing::error!(
            location = %location,
            backtrace = %backtrace,
            "panic: {payload}"
        );
        record_crash(interface, &directory, &format!("{location} {payload}"));
        previous(info);
    }));
    move || std::panic::set_hook(Box::new(move |info| restore(info)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use log::Log;
    use tempfile::tempdir;

    #[test]
    fn compute_log_dir_tail_is_nereids_logs() {
        let tmp = tempdir().expect("tempdir");
        let dir = compute_log_dir(tmp.path()).expect("create log dir");
        let tail: Vec<String> = dir
            .components()
            .rev()
            .take(2)
            .map(|c| c.as_os_str().to_string_lossy().into_owned())
            .collect();
        assert_eq!(tail, vec!["logs".to_string(), "NEREIDS".to_string()]);
    }

    #[test]
    fn compute_log_dir_creates_the_directory() {
        let tmp = tempdir().expect("tempdir");
        let dir = compute_log_dir(tmp.path()).expect("create log dir");
        assert!(
            dir.exists(),
            "compute_log_dir should create the directory: {}",
            dir.display()
        );
        assert!(dir.is_dir(), "expected a directory");
    }

    #[test]
    fn compute_log_dir_surfaces_creation_error() {
        let tmp = tempdir().expect("tempdir");
        let blocker = tmp.path().join("blocker");
        std::fs::write(&blocker, b"not a directory").expect("write blocker file");
        let result = compute_log_dir(&blocker);
        let Err((path, _err)) = result else {
            panic!("expected Err, got {result:?}");
        };
        assert!(path.ends_with("NEREIDS/logs"));
    }

    #[test]
    fn log_file_path_uses_dated_filename() {
        let p = log_file_path();
        let name = p
            .file_name()
            .and_then(|s| s.to_str())
            .expect("file name str");
        assert!(
            name.starts_with("nereids-gui."),
            "expected dated filename, got {name:?}"
        );
        assert!(name.ends_with(".log"), "expected .log suffix, got {name:?}");
        let middle = &name["nereids-gui.".len()..name.len() - ".log".len()];
        assert_eq!(
            middle.len(),
            10,
            "expected YYYY-MM-DD between prefix and suffix, got {middle:?}"
        );
        assert!(
            middle
                .chars()
                .enumerate()
                .all(|(i, c)| matches!((i, c), (4, '-') | (7, '-') | (_, '0'..='9'))),
            "expected YYYY-MM-DD digits + dashes, got {middle:?}"
        );
    }

    #[test]
    fn current_utc_date_is_yyyy_mm_dd() {
        let s = current_utc_date();
        assert_eq!(s.len(), 10, "got {s:?}");
        assert_eq!(s.as_bytes()[4], b'-');
        assert_eq!(s.as_bytes()[7], b'-');
    }

    #[test]
    fn log_level_hint_mapping_covers_every_level() {
        use tracing::level_filters::LevelFilter as Hint;
        assert_eq!(log_level_from_hint(None), log::LevelFilter::Trace);
        assert_eq!(
            log_level_from_hint(Some(Hint::OFF)),
            log::LevelFilter::Error
        );
        assert_eq!(
            log_level_from_hint(Some(Hint::ERROR)),
            log::LevelFilter::Error
        );
        assert_eq!(
            log_level_from_hint(Some(Hint::WARN)),
            log::LevelFilter::Warn
        );
        assert_eq!(
            log_level_from_hint(Some(Hint::INFO)),
            log::LevelFilter::Info
        );
        assert_eq!(
            log_level_from_hint(Some(Hint::DEBUG)),
            log::LevelFilter::Debug
        );
        assert_eq!(
            log_level_from_hint(Some(Hint::TRACE)),
            log::LevelFilter::Trace
        );
    }

    #[test]
    fn log_bridge_latches_only_rfd_errors() {
        let bridge = LogBridge;

        let _ = take_dialog_backend_failure();

        bridge.log(
            &log::Record::builder()
                .level(log::Level::Warn)
                .target("rfd::backend::xdg_desktop_portal")
                .args(format_args!("Using zenity fallback"))
                .build(),
        );
        bridge.log(
            &log::Record::builder()
                .level(log::Level::Error)
                .target("some_other_crate")
                .args(format_args!("unrelated error"))
                .build(),
        );
        assert_eq!(take_dialog_backend_failure(), None);

        bridge.log(
            &log::Record::builder()
                .level(log::Level::Error)
                .target("rfd::backend::xdg_desktop_portal::portal::libdbus")
                .args(format_args!(
                    "Failed to connect to session bus: org.freedesktop.DBus.Error.NoServer"
                ))
                .build(),
        );
        let latched = take_dialog_backend_failure();
        assert!(
            latched
                .as_deref()
                .is_some_and(|m| m.contains("session bus")),
            "expected portal-leg failure latched, got {latched:?}"
        );

        bridge.log(
            &log::Record::builder()
                .level(log::Level::Error)
                .target("rfd::backend::xdg_desktop_portal")
                .args(format_args!("Failed to pick file with zenity: not found"))
                .build(),
        );
        let latched = take_dialog_backend_failure();
        assert!(
            latched.as_deref().is_some_and(|m| m.contains("zenity")),
            "expected zenity failure latched, got {latched:?}"
        );
        assert_eq!(take_dialog_backend_failure(), None);
    }
}

type Lines = Mutex<std::collections::VecDeque<String>>;
static RECENT: Lines = Mutex::new(std::collections::VecDeque::new());

pub(crate) struct Recent;

#[cfg(test)]
#[derive(Clone, Default)]
struct Capture(std::sync::Arc<Lines>);

#[cfg(test)]
impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for Capture {}

#[cfg(test)]
pub(crate) fn capture() -> tracing::subscriber::DefaultGuard {
    let log = Capture::default();
    let subscriber = Registry::default().with(log.clone()).with(
        fmt::layer()
            .with_writer(move || log.clone())
            .with_ansi(false),
    );
    tracing::subscriber::set_default(subscriber)
}

fn append(lines: &Lines, bytes: &[u8]) -> std::io::Result<usize> {
    if let Ok(mut lines) = lines.lock() {
        if lines.len() == 16 {
            lines.pop_front();
        }
        lines.push_back(String::from_utf8_lossy(bytes).chars().take(2000).collect());
    }
    Ok(bytes.len())
}

impl std::io::Write for Recent {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        append(&RECENT, bytes)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
impl std::io::Write for Capture {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        append(&self.0, bytes)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

pub(crate) fn tail() -> String {
    #[cfg(test)]
    let log = tracing::dispatcher::get_default(|d| d.downcast_ref::<Capture>().cloned());
    #[cfg(test)]
    let lines = log.as_ref().map_or(&RECENT, |log| &log.0);
    #[cfg(not(test))]
    let lines = &RECENT;
    lines
        .lock()
        .map(|q| q.iter().cloned().collect())
        .unwrap_or_default()
}

pub(crate) fn take_crash(dir: &std::path::Path) -> Option<String> {
    let path = dir.join("interrupted.log");
    let text = std::fs::read_to_string(&path).ok()?;
    let _ = std::fs::remove_file(path);
    Some(text)
}

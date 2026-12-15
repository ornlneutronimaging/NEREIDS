mod analysis;
mod core;
mod io;
mod physics;
mod transmission;

use core::{PyIsotopeGroup, PyResonanceData};
use physics::PyResolution;
use pyo3::prelude::*;

#[pymodule]
fn nereids(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(_warning_log, m)?)?;
    core::register(m)?;
    physics::register(m)?;
    io::register(m)?;
    transmission::register(m)?;
    analysis::register(m)
}

struct WarningLog;
static WARNINGS: std::sync::Mutex<Option<Vec<String>>> = std::sync::Mutex::new(None);

impl log::Log for WarningLog {
    fn enabled(&self, meta: &log::Metadata) -> bool {
        meta.level() == log::Level::Warn && meta.target().starts_with("nereids_")
    }

    fn log(&self, record: &log::Record) {
        if self.enabled(record.metadata())
            && let Some(messages) = WARNINGS.lock().unwrap_or_else(|e| e.into_inner()).as_mut()
        {
            messages.push(record.args().to_string());
        }
    }

    fn flush(&self) {}
}

#[pyfunction]
fn _warning_log(capture: bool) -> PyResult<Vec<String>> {
    static INSTALLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if capture {
        if !INSTALLED.get_or_init(|| log::set_logger(&WarningLog).is_ok()) {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "Cannot capture NEREIDS fit warnings with another logger installed.",
            ));
        }
        log::set_max_level(log::LevelFilter::Warn);
    }
    let mut log = WARNINGS.lock().unwrap_or_else(|e| e.into_inner());
    Ok(std::mem::replace(&mut *log, capture.then(Vec::new)).unwrap_or_default())
}

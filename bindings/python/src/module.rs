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
    m.add_function(wrap_pyfunction!(_check_version, m)?)?;
    m.add("_schema_version", nereids_io::export::SCHEMA_VERSION)?;
    m.add("_writer_version", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(_warning_log, m)?)?;
    core::register(m)?;
    physics::register(m)?;
    io::register(m)?;
    transmission::register(m)?;
    analysis::register(m)
}

#[pyfunction]
fn _check_version(version: &str) -> PyResult<()> {
    nereids_io::project::check_version(version)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
}

struct WarningLog;
#[derive(Default)]
struct Captured {
    messages: Vec<String>,
    bounds: usize,
    maximum: f64,
    tolerance: f64,
}

static WARNINGS: std::sync::Mutex<Option<Captured>> = std::sync::Mutex::new(None);

impl log::Log for WarningLog {
    fn enabled(&self, meta: &log::Metadata) -> bool {
        meta.level() == log::Level::Warn && meta.target().starts_with("nereids_")
    }

    fn log(&self, record: &log::Record) {
        if self.enabled(record.metadata())
            && let Some(batch) = WARNINGS.lock().unwrap_or_else(|e| e.into_inner()).as_mut()
        {
            let number =
                |key: &'static str| record.key_values().get(key.into()).and_then(|v| v.to_f64());
            if let (Some(bound), Some(tolerance)) =
                (number("score_bound"), number("score_tolerance"))
            {
                batch.bounds += 1;
                batch.maximum = batch.maximum.max(bound);
                batch.tolerance = tolerance;
            } else {
                batch.messages.push(record.args().to_string());
            }
        }
    }

    fn flush(&self) {}
}

#[pyfunction]
fn _warning_log(capture: bool) -> PyResult<(Vec<String>, Option<String>)> {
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
    let batch = std::mem::replace(&mut *log, capture.then(Captured::default)).unwrap_or_default();
    let bounds = (batch.bounds > 0).then(|| {
        format!(
            "Poisson round-off warnings: {}, maximum projected score bound {:.3e} (score tolerance {:.1e}).",
            batch.bounds, batch.maximum, batch.tolerance
        )
    });
    Ok((batch.messages, bounds))
}

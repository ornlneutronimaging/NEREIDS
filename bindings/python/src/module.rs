mod analysis;
mod background;
mod core;
mod io;
mod physics;
mod transmission;

use core::{PyIsotopeGroup, PyResonanceData};
use physics::PyResolution;
use pyo3::prelude::*;

#[pymodule]
fn nereids(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(background::_detector_background, m)?)?;
    core::register(m)?;
    physics::register(m)?;
    io::register(m)?;
    transmission::register(m)?;
    analysis::register(m)
}

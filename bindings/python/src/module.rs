mod core;
mod counts;
mod io;
mod physics;
mod transmission;

use core::{PyIsotopeGroup, PyResonanceData};
use physics::{PyResolution, PyTabulatedResolution};
use pyo3::prelude::*;

#[pymodule]
fn nereids(m: &Bound<'_, PyModule>) -> PyResult<()> {
    core::register(m)?;
    physics::register(m)?;
    io::register(m)?;
    transmission::register(m)?;
    counts::register(m)
}

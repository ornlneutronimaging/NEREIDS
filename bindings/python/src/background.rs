use super::analysis::{_Dataset, error};
use nereids_analysis::{DetectorBackground, detector_background};
use numpy::PyReadonlyArray2;
use pyo3::{prelude::*, types::PyDict};

#[pyfunction]
pub(super) fn _detector_background<'py>(
    py: Python<'py>,
    data: Vec<Py<_Dataset>>,
    empty: PyReadonlyArray2<bool>,
    region: PyReadonlyArray2<bool>,
    pitch: f64,
    depth: f64,
    exponent: f64,
    margin: (usize, usize),
) -> PyResult<Bound<'py, PyDict>> {
    let empty = empty.as_array().to_owned();
    let region = region.as_array().to_owned();
    let pairs: Vec<_> = data.iter().map(|d| &d.get().0).collect();
    let result: DetectorBackground = py
        .detach(|| detector_background(&pairs, &empty, &region, pitch, depth, exponent, margin))
        .map_err(error)?;
    let out = PyDict::new(py);
    out.set_item("background_shapes", result.background_shapes)?;
    out.set_item("empty_pixels", result.empty_pixels)?;
    out.set_item("strength", result.strength)?;
    out.set_item("standard_error", result.standard_error)?;
    out.set_item("level", result.level)?;
    out.set_item("chi_square", result.chi_square)?;
    out.set_item("degrees_of_freedom", result.degrees_of_freedom)?;
    Ok(out)
}

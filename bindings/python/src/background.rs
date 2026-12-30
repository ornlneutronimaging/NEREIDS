use super::analysis::{_Dataset, error};
use nereids_analysis::{DetectorBackground, detector_background, detector_background_regions};
use numpy::PyReadonlyArray2;
use pyo3::{prelude::*, types::PyDict};

#[pyfunction]
pub(super) fn _detector_background<'py>(
    py: Python<'py>,
    data: Vec<Py<_Dataset>>,
    masks: Vec<(PyReadonlyArray2<bool>, PyReadonlyArray2<bool>)>,
    pitch: f64,
    depth: f64,
    exponent: f64,
    margin: (usize, usize),
) -> PyResult<Bound<'py, PyDict>> {
    let masks: Vec<_> = masks
        .iter()
        .map(|(a, b)| (a.as_array().to_owned(), b.as_array().to_owned()))
        .collect();
    let regions: Vec<_> = masks.iter().map(|(a, b)| (a, b)).collect();
    let pairs: Vec<_> = data.iter().map(|d| &d.get().0).collect();
    let result: DetectorBackground = py
        .detach(|| match regions.as_slice() {
            [(empty, one)] => {
                detector_background(&pairs, empty, one, pitch, depth, exponent, margin)
            }
            _ => detector_background_regions(&pairs, &regions, pitch, depth, exponent, margin),
        })
        .map_err(error)?;
    background_record(py, &result)
}

pub(super) fn background_record<'py>(
    py: Python<'py>,
    result: &DetectorBackground,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("background_shapes", &result.background_shapes)?;
    out.set_item("empty_pixels", result.empty_pixels)?;
    out.set_item("empty_counts", &result.empty_counts)?;
    out.set_item("strengths", &result.strengths)?;
    out.set_item("strength", result.strength)?;
    out.set_item("standard_error", result.standard_error)?;
    out.set_item("level", &result.level)?;
    out.set_item("chi_square", result.chi_square)?;
    out.set_item("degrees_of_freedom", result.degrees_of_freedom)?;
    Ok(out)
}

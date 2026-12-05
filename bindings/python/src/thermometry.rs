//! Natives of `nereids.thermometry` and `nereids._region`, called by their Python wrappers.

use numpy::ndarray::{Array2, ArrayView, ArrayView2, ArrayView3, Dimension, Ix2};
use numpy::{Element, PyArray1, PyArray2, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use nereids_pipeline::error::PipelineError;
use nereids_pipeline::live::Shutter;
use nereids_pipeline::thermometry::pool::{self, Pooled, Run};
use nereids_pipeline::thermometry::region::{self, FoilRegion};

/// A refusal as a ValueError that holds the refusal's own text.
fn refused(error: PipelineError) -> PyErr {
    match error {
        PipelineError::InvalidParameter(message) | PipelineError::ShapeMismatch(message) => {
            PyValueError::new_err(message)
        }
        other => PyValueError::new_err(other.to_string()),
    }
}

/// The fields of `FoilRegion`, by name.
fn region_fields<'py>(py: Python<'py>, found: FoilRegion) -> PyResult<Bound<'py, PyDict>> {
    let fields = PyDict::new(py);
    fields.set_item("pixels", PyArray2::from_owned_array(py, found.pixels))?;
    fields.set_item("foil", PyArray2::from_owned_array(py, found.foil))?;
    fields.set_item("depth", PyArray2::from_owned_array(py, found.depth))?;
    fields.set_item("margin", found.margin)?;
    fields.set_item("cuts", found.cuts)?;
    fields.set_item("levels", found.levels)?;
    fields.set_item("plateau", found.plateau)?;
    fields.set_item("tolerance", found.tolerance)?;
    Ok(fields)
}

/// The array as a view of rank `D`, or `refusal`; the rank is checked before the array is viewed.
fn view<'a, T: Element, D: Dimension>(
    array: &'a PyReadonlyArrayDyn<'_, T>,
    refusal: &str,
) -> PyResult<ArrayView<'a, T, D>> {
    let refused = || PyValueError::new_err(refusal.to_string());
    if Some(array.ndim()) != D::NDIM {
        return Err(refused());
    }
    array
        .as_array()
        .into_dimensionality::<D>()
        .map_err(|_| refused())
}

/// A mask of bytes as booleans, true where a byte is not 0.
fn bits(mask: &PyReadonlyArrayDyn<'_, u8>, refusal: &str) -> PyResult<Array2<bool>> {
    Ok(view::<u8, Ix2>(mask, refusal)?.mapv(|byte| byte != 0))
}

fn mask(
    excluded: &Option<PyReadonlyArrayDyn<'_, u8>>,
    refusal: &str,
) -> PyResult<Option<Array2<bool>>> {
    excluded
        .as_ref()
        .map(|excluded| bits(excluded, refusal))
        .transpose()
}

fn image<'a>(name: &str, counts: &'a PyReadonlyArrayDyn<'_, f64>) -> PyResult<ArrayView2<'a, f64>> {
    view(
        counts,
        &format!("{name} must be an image of the shape of the others"),
    )
}

fn cube<'a>(counts: &'a PyReadonlyArrayDyn<'_, f64>) -> PyResult<ArrayView3<'a, f64>> {
    view(counts, "the two runs must share (time bin, row, column)")
}

#[pyfunction]
#[pyo3(name = "_foil_region_from_images")]
#[allow(clippy::too_many_arguments)]
fn foil_region_from_images<'py>(
    py: Python<'py>,
    sample_on: PyReadonlyArrayDyn<'py, f64>,
    open_on: PyReadonlyArrayDyn<'py, f64>,
    sample_off: PyReadonlyArrayDyn<'py, f64>,
    open_off: PyReadonlyArrayDyn<'py, f64>,
    charge_ratio: f64,
    excluded: Option<PyReadonlyArrayDyn<'py, u8>>,
    tolerance: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let images = (
        image("sample_on", &sample_on)?,
        image("open_on", &open_on)?,
        image("sample_off", &sample_off)?,
        image("open_off", &open_off)?,
    );
    let excluded = mask(&excluded, "excluded must have the shape of the images")?;
    let found = py
        .detach(|| {
            region::foil_region_from_images(
                images.0,
                images.1,
                images.2,
                images.3,
                charge_ratio,
                excluded.as_ref().map(|mask| mask.view()),
                tolerance,
            )
        })
        .map_err(refused)?;
    region_fields(py, found)
}

#[pyfunction]
#[pyo3(name = "_foil_region")]
fn foil_region<'py>(
    py: Python<'py>,
    sample_counts: PyReadonlyArrayDyn<'py, f64>,
    open_counts: PyReadonlyArrayDyn<'py, f64>,
    charge_ratio: f64,
    excluded: Option<PyReadonlyArrayDyn<'py, u8>>,
    tolerance: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let (sample, open) = (cube(&sample_counts)?, cube(&open_counts)?);
    let excluded = mask(&excluded, "excluded must have the shape of one time bin")?;
    let found = py
        .detach(|| {
            let excluded = excluded.as_ref().map(|mask| mask.view());
            region::foil_region(sample, open, charge_ratio, excluded, tolerance)
        })
        .map_err(refused)?;
    region_fields(py, found)
}

/// Each `(start_us, end_us, triggers)` as a shutter.
pub(crate) fn shutters(shutters: Vec<(f64, f64, f64)>) -> Vec<Shutter> {
    let shutter = |(start_us, end_us, triggers)| Shutter {
        start_us,
        end_us,
        triggers,
    };
    shutters.into_iter().map(shutter).collect()
}

/// The fields of `Pooled`, by name.
fn pooled_fields<'py>(py: Python<'py>, pooled: Pooled) -> PyResult<Bound<'py, PyDict>> {
    let array = |values: Vec<f64>| PyArray1::from_vec(py, values);
    let fields = PyDict::new(py);
    fields.set_item("time_edges_us", array(pooled.time_edges_us))?;
    fields.set_item("open_counts", array(pooled.open_counts))?;
    fields.set_item("sample_counts", array(pooled.sample_counts))?;
    fields.set_item("charge_ratio", pooled.charge_ratio)?;
    fields.set_item("pixels", pooled.pixels)?;
    fields.set_item("open_live", pooled.open_live.map(array))?;
    fields.set_item("sample_live", pooled.sample_live.map(array))?;
    fields.set_item("chunks", pooled.chunks)?;
    Ok(fields)
}

#[pyfunction]
#[pyo3(name = "_pooled")]
#[allow(clippy::too_many_arguments)]
fn pooled<'py>(
    py: Python<'py>,
    sample_counts: PyReadonlyArrayDyn<'py, f64>,
    open_counts: PyReadonlyArrayDyn<'py, f64>,
    time_edges_us: Vec<f64>,
    sample_shutters: Vec<(f64, f64, f64)>,
    open_shutters: Vec<(f64, f64, f64)>,
    charge_ratio: f64,
    bad: PyReadonlyArrayDyn<'py, u8>,
    region: PyReadonlyArrayDyn<'py, u8>,
    chunks: Option<(String, String)>,
) -> PyResult<Bound<'py, PyDict>> {
    let (sample, open) = (cube(&sample_counts)?, cube(&open_counts)?);
    let detector = PyTuple::new(py, &sample.shape()[1..])?;
    let unlike = |what: &str, mask: &PyReadonlyArrayDyn<'py, u8>| -> PyResult<String> {
        let shape = PyTuple::new(py, mask.shape())?;
        Ok(format!(
            "{what} {} and the detector {}",
            shape.repr()?,
            detector.repr()?
        ))
    };
    let region = bits(&region, &unlike("region is", &region)?)?;
    let bad = bits(&bad, &unlike("the bad pixels are", &bad)?)?;
    let (sample_shutters, open_shutters) = (shutters(sample_shutters), shutters(open_shutters));
    let runs = (
        Run {
            counts: sample,
            shutters: &sample_shutters,
        },
        Run {
            counts: open,
            shutters: &open_shutters,
        },
    );
    let pooled = py
        .detach(|| {
            let (bad, region) = (bad.view(), region.view());
            pool::pool(
                runs.0,
                runs.1,
                &time_edges_us,
                charge_ratio,
                bad,
                region,
                chunks,
            )
        })
        .map_err(refused)?;
    pooled_fields(py, pooled)
}

/// Add the natives to the module.
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(foil_region_from_images, module)?)?;
    module.add_function(wrap_pyfunction!(foil_region, module)?)?;
    module.add_function(wrap_pyfunction!(pooled, module)?)?;
    module.add("_MAX_ARRIVALS_PER_TRIGGER", pool::MAX_ARRIVALS_PER_TRIGGER)?;
    Ok(())
}

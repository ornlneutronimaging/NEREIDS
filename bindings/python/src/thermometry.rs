//! Natives of `nereids.thermometry` and `nereids._region`, called by their Python wrappers.

use numpy::ndarray::{Array2, ArrayView, ArrayView2, ArrayView3, Dimension, Ix2};
use numpy::{
    Element, PyArray1, PyArray2, PyReadonlyArray2, PyReadonlyArrayDyn, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use nereids_core::elements::{element_symbol, symbol_to_z};
use nereids_core::materials::linear_expansion;
use nereids_endf::retrieval::{EndfRetriever, mat_number};
use nereids_pipeline::error::PipelineError;
use nereids_pipeline::live::Shutter;
use nereids_pipeline::thermometry::foil::{self, ROOM_TEMPERATURE_K};
use nereids_pipeline::thermometry::pool::{self, Pooled, Run};
use nereids_pipeline::thermometry::reading::{
    self, Evaluation, FoilIsotope, HeldInstrument, Instrument, InstrumentCovariance, Nearby,
    Reading,
};
use nereids_pipeline::thermometry::region::{self, FoilRegion};

use super::{PyPhononSpectrum, PyResonanceData, parse_library_name};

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

/// `value` as float64 numbers along one dimension, or `refusal` of its shape.
fn vector(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    refusal: impl FnOnce(&Bound<'_, PyTuple>) -> PyResult<String>,
) -> PyResult<Vec<f64>> {
    let array = py
        .import("numpy")?
        .call_method1("require", (value, "float64", "A"))?;
    let array: PyReadonlyArrayDyn<'_, f64> = array.extract()?;
    if array.ndim() != 1 {
        let shape = PyTuple::new(py, array.shape())?;
        return Err(PyValueError::new_err(refusal(&shape)?));
    }
    Ok(array.as_array().iter().copied().collect())
}

/// The `Pooled` dataclass as the core's.
fn pooled_of(py: Python<'_>, pair: &Bound<'_, PyAny>) -> PyResult<Pooled> {
    let edges = vector(py, &pair.getattr("time_edges_us")?, |_| {
        Ok("the time edges must be finite and increasing".into())
    })?;
    let bins = edges.len().saturating_sub(1);
    let counts = |name: &str| -> PyResult<Option<Vec<f64>>> {
        let value = pair.getattr(name)?;
        if value.is_none() {
            return Ok(None);
        }
        let unlike = |shape: &Bound<'_, PyTuple>| {
            let shape = shape.repr()?;
            Ok(format!(
                "{name} has shape {shape} and the edges make {bins} bins"
            ))
        };
        vector(py, &value, unlike).map(Some)
    };
    let held = |name: &str| {
        counts(name)?.ok_or_else(|| PyValueError::new_err(format!("{name} holds no counts")))
    };
    Ok(Pooled {
        open_counts: held("open_counts")?,
        sample_counts: held("sample_counts")?,
        charge_ratio: pair.getattr("charge_ratio")?.extract()?,
        pixels: pair.getattr("pixels")?.extract()?,
        open_live: counts("open_live")?,
        sample_live: counts("sample_live")?,
        chunks: pair.getattr("chunks")?.extract()?,
        time_edges_us: edges,
    })
}

/// A calibration's held instrument and foil, from the wrapper's dict.
fn held_of(held: &Bound<'_, PyDict>) -> PyResult<HeldInstrument> {
    let item = |key: &str| held.as_any().get_item(key);
    let values = item("values")?;
    let value = |name: &str| values.get_item(name)?.extract::<f64>();
    let names: Vec<String> = item("names")?.extract()?;
    let isotopes: Vec<PyResonanceData> = item("isotopes")?.extract()?;
    let stated: Vec<f64> = item("stated_densities")?.extract()?;
    if names.len() != isotopes.len() || names.len() != stated.len() {
        return Err(PyValueError::new_err(format!(
            "{} isotope names, {} isotopes and {} stated densities",
            names.len(),
            isotopes.len(),
            stated.len()
        )));
    }
    let lattice: Option<PyPhononSpectrum> = item("lattice")?.extract()?;
    let library_name: String = item("library")?.extract()?;
    Ok(HeldInstrument {
        instrument: Instrument {
            t0_us: value("t0_us")?,
            flight_path_m: value("flight_path_m")?,
            alpha0: value("alpha0")?,
            beta0: value("beta0")?,
            r: value("r")?,
            fwhm_squared_us2: value("fwhm_squared_us2")?,
        },
        temperature_k: item("temperature_k")?.extract()?,
        isotopes: names
            .into_iter()
            .zip(isotopes)
            .zip(stated)
            .map(|((name, data), stated_density)| FoilIsotope {
                name,
                data: (*data.inner).clone(),
                stated_density,
            })
            .collect(),
        lattice: lattice.map(|spectrum| spectrum.inner),
        library: parse_library_name(&library_name)?,
        library_name,
        density_sd: item("density_sd")?.extract()?,
        read_upper_energy_ev: item("read_upper_energy_ev")?.extract()?,
        window_flight_path_m: item("window_flight_path_m")?.extract()?,
        unusable: item("unusable")?.extract()?,
    })
}

/// Each `(found, text)` as an evaluation's text, or as why there is none.
fn evaluations_of(given: Vec<(bool, String)>) -> Vec<Evaluation> {
    let evaluation = |(found, text)| match found {
        true => Evaluation::Text(text),
        false => Evaluation::Unreadable(text),
    };
    given.into_iter().map(evaluation).collect()
}

/// The fields of `Reading`, by name.
fn reading_fields<'py>(py: Python<'py>, reading: Reading) -> PyResult<Bound<'py, PyDict>> {
    let array = |values: Vec<f64>| PyArray1::from_vec(py, values);
    let fields = PyDict::new(py);
    fields.set_item("converged", reading.converged)?;
    fields.set_item("unconverged", reading.unconverged)?;
    fields.set_item("temperature_k", reading.temperature_k)?;
    fields.set_item("sigma_k", reading.sigma_k)?;
    fields.set_item("on_bound", PyTuple::new(py, reading.on_bound)?)?;
    fields.set_item("densities", PyTuple::new(py, reading.densities)?)?;
    fields.set_item("density_pulls", PyTuple::new(py, reading.density_pulls)?)?;
    fields.set_item("pulled", PyTuple::new(py, reading.pulled)?)?;
    fields.set_item("normalization", reading.normalization)?;
    fields.set_item("deviance", reading.deviance)?;
    fields.set_item("overdispersion", PyTuple::new(py, reading.overdispersion)?)?;
    fields.set_item("bins", reading.bins)?;
    fields.set_item("region", py.None())?;
    fields.set_item("region_shift", reading.region_shift)?;
    fields.set_item("chunks", reading.chunks)?;
    fields.set_item("predicted_open", reading.predicted_open.map(array))?;
    fields.set_item("predicted_sample", reading.predicted_sample.map(array))?;
    fields.set_item("sigma_fit_k", reading.sigma_fit_k)?;
    fields.set_item("sigma_flight_path_k", reading.sigma_flight_path_k)?;
    fields.set_item("slope_k_per_m", reading.slope_k_per_m)?;
    fields.set_item("sigma_nuclear_k", reading.sigma_nuclear_k)?;
    fields.set_item("nuclear_data_included", reading.nuclear_data_included)?;
    fields.set_item("nuclear_data_note", reading.nuclear_data_note)?;
    fields.set_item("density_prior_scale", reading.density_prior_scale)?;
    fields.set_item(
        "density_prior_temperature_k",
        reading.density_prior_temperature_k,
    )?;
    fields.set_item("sigma_instrument_k", reading.sigma_instrument_k)?;
    Ok(fields)
}

#[pyfunction]
#[pyo3(name = "_density_scale")]
fn density_scale(names: Vec<String>, temperature_k: f64) -> Option<f64> {
    foil::density_scale(&names, temperature_k)
}

#[pyfunction]
#[pyo3(name = "_linear_expansion")]
fn expansion(symbol: &str) -> Option<(f64, f64, f64)> {
    let z = symbol_to_z(symbol).filter(|&z| element_symbol(z) == Some(symbol))?;
    let law = linear_expansion(z)?;
    Some((law.origin_k, law.linear_per_k, law.quadratic_per_k2))
}

#[pyfunction]
#[pyo3(name = "_window")]
fn window(
    py: Python<'_>,
    pair: &Bound<'_, PyAny>,
    upper_energy_ev: f64,
    flight_path_m: f64,
) -> PyResult<(usize, usize)> {
    let pair = pooled_of(py, pair)?;
    let bins = reading::window(&pair, upper_energy_ev, flight_path_m).map_err(refused)?;
    Ok((bins.start, bins.end))
}

/// The text of the library's evaluation file of an isotope, as `load_endf` fetches it.
#[pyfunction]
#[pyo3(name = "_endf_text")]
fn endf_text(py: Python<'_>, data: PyResonanceData, library: &str) -> PyResult<String> {
    let lib = parse_library_name(library)?;
    let isotope = data.inner.isotope;
    let mat = mat_number(&isotope, lib).ok_or_else(|| {
        PyValueError::new_err(format!(
            "MAT number not found for Z={} A={}; provide mat= explicitly",
            isotope.z(),
            isotope.a()
        ))
    })?;
    py.detach(move || EndfRetriever::new().get_endf_file(&isotope, lib, mat))
        .map(|(_, text)| text)
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))
}

#[pyfunction]
#[pyo3(name = "_settled_read", signature = (held, pair, evaluations=None))]
fn settled_read<'py>(
    py: Python<'py>,
    held: &Bound<'py, PyDict>,
    pair: &Bound<'py, PyAny>,
    evaluations: Option<Vec<(bool, String)>>,
) -> PyResult<Bound<'py, PyDict>> {
    let (held, pair) = (held_of(held)?, pooled_of(py, pair)?);
    let evaluations = evaluations.map(evaluations_of);
    let found = py
        .detach(|| reading::settled_read(&held, &pair, evaluations.as_deref()))
        .map_err(refused)?;
    reading_fields(py, found)
}

#[pyfunction]
#[pyo3(name = "_read_pooled", signature = (held, pair, evaluations, covariance=None, nearby=None))]
fn read_pooled<'py>(
    py: Python<'py>,
    held: &Bound<'py, PyDict>,
    pair: &Bound<'py, PyAny>,
    evaluations: Vec<(bool, String)>,
    covariance: Option<(Vec<String>, PyReadonlyArray2<'py, f64>)>,
    nearby: Option<(Bound<'py, PyDict>, f64)>,
) -> PyResult<Bound<'py, PyDict>> {
    let (held, pair) = (held_of(held)?, pooled_of(py, pair)?);
    let evaluations = evaluations_of(evaluations);
    let covariance = covariance
        .map(|(names, matrix)| {
            let matrix = matrix.as_array();
            if matrix.dim() != (names.len(), names.len()) {
                return Err(PyValueError::new_err(format!(
                    "the instrument covariance is {:?} for {} quantities",
                    matrix.dim(),
                    names.len()
                )));
            }
            Ok(InstrumentCovariance {
                names,
                covariance: matrix.iter().copied().collect(),
            })
        })
        .transpose()?;
    let nearby = nearby
        .map(|(there, flight_path_sd_m)| {
            Ok::<_, PyErr>(Nearby {
                held: held_of(&there)?,
                flight_path_sd_m,
            })
        })
        .transpose()?;
    let found = py
        .detach(|| {
            reading::read_pooled(
                &held,
                &pair,
                &evaluations,
                covariance.as_ref(),
                nearby.as_ref(),
            )
        })
        .map_err(refused)?;
    reading_fields(py, found)
}

/// Add the natives to the module.
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(foil_region_from_images, module)?)?;
    module.add_function(wrap_pyfunction!(foil_region, module)?)?;
    module.add_function(wrap_pyfunction!(pooled, module)?)?;
    module.add_function(wrap_pyfunction!(density_scale, module)?)?;
    module.add_function(wrap_pyfunction!(expansion, module)?)?;
    module.add_function(wrap_pyfunction!(window, module)?)?;
    module.add_function(wrap_pyfunction!(endf_text, module)?)?;
    module.add_function(wrap_pyfunction!(settled_read, module)?)?;
    module.add_function(wrap_pyfunction!(read_pooled, module)?)?;
    module.add("_MAX_ARRIVALS_PER_TRIGGER", pool::MAX_ARRIVALS_PER_TRIGGER)?;
    module.add("_ROOM_TEMPERATURE_K", ROOM_TEMPERATURE_K)?;
    module.add("_MIN_BINS", reading::MIN_BINS)?;
    module.add("_COVARIANCE_MARGIN", reading::COVARIANCE_MARGIN)?;
    module.add("_PRIOR_SCALE_TOLERANCE", reading::PRIOR_SCALE_TOLERANCE)?;
    module.add("_PULL_WARNING", reading::PULL_WARNING)?;
    module.add("_PULSE_SPAN_EV", reading::PULSE_SPAN_EV)?;
    Ok(())
}

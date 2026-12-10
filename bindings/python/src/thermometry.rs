//! Natives of `nereids.thermometry` and `nereids._region`, called by their Python wrappers.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use numpy::ndarray::{Array2, ArrayView, ArrayView2, ArrayView3, Dimension, Ix2};
use numpy::{
    Element, PyArray1, PyArray2, PyReadonlyArray2, PyReadonlyArray3, PyReadonlyArrayDyn,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyKeyboardInterrupt, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString, PyTuple};

use nereids_core::elements::element_symbol;
use nereids_core::materials::linear_expansion;
use nereids_endf::retrieval::{EndfRetriever, mat_number};
use nereids_pipeline::error::PipelineError;
use nereids_pipeline::live::Shutter;
use nereids_pipeline::thermometry::calibration::{
    self, FlightPathRule, FoilCalibration, Progress, Rules, Settings, Values,
};
use nereids_pipeline::thermometry::foil::{self, Foil, ROOM_TEMPERATURE_K};
use nereids_pipeline::thermometry::pool::{self, Pooled, Run};
use nereids_pipeline::thermometry::reading::{
    self, Evaluation, FoilIsotope, HeldInstrument, Instrument, InstrumentCovariance, Nearby,
    PULL_WARNING, Reading,
};
use nereids_pipeline::thermometry::region::{self, FoilRegion, Frames};
use nereids_pipeline::thermometry::search::{self, Gap, GapLine, Trial};

use nereids_workflow::thermometry::{
    self as workflow, Beamline, CalibrateOptions, FetchError, Files, Held, Hooks, Note, RawRun,
    Step, WorkflowError,
};

use super::{
    PyCalibration, PyCountsFit, PyMeasurement, PyPhononSpectrum, PyResonanceData, counts_error,
    fits_error, map_io_error, parse_library_name, retrieval_error, warn_unevaluated,
};

/// A refusal as a ValueError that holds the refusal's own text.
fn refused(error: PipelineError) -> PyErr {
    match error {
        PipelineError::InvalidParameter(message) | PipelineError::ShapeMismatch(message) => {
            PyValueError::new_err(message)
        }
        other => PyValueError::new_err(other.to_string()),
    }
}

/// fit_counts with each region's open-beam ladder fitting beams of at most most_intervals intervals.
#[pyfunction]
#[pyo3(name = "_fit_counts_with_beam_at_most")]
fn fit_counts_with_beam_at_most(
    py: Python<'_>,
    measurement: PyRef<'_, PyMeasurement>,
    calibration: PyRef<'_, PyCalibration>,
    most_intervals: usize,
) -> PyResult<PyCountsFit> {
    let measurement = measurement.inner.clone();
    let calibration = calibration.inner.clone();
    let fit = py
        .detach(move || {
            nereids_pipeline::counts_fit::fit_counts_with_beam_at_most(
                &measurement,
                &calibration,
                most_intervals,
            )
        })
        .map_err(counts_error)?;
    Ok(PyCountsFit { inner: fit })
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

/// A refusal of the core's, or what a Python call raised.
enum Failed {
    Refused(PipelineError),
    Raised(PyErr),
}

impl From<PipelineError> for Failed {
    fn from(error: PipelineError) -> Self {
        Self::Refused(error)
    }
}

impl From<PyErr> for Failed {
    fn from(error: PyErr) -> Self {
        Self::Raised(error)
    }
}

/// A run's counts behind `read`, a function from time bins to their float64 counts.
struct Slices<'py> {
    read: Bound<'py, PyAny>,
    dim: (usize, usize, usize),
}

impl<'py> Slices<'py> {
    fn new(shape: &[usize], read: Bound<'py, PyAny>) -> PyResult<Self> {
        match *shape {
            [bins, rows, columns] => Ok(Self {
                read,
                dim: (bins, rows, columns),
            }),
            _ => Err(PyValueError::new_err(
                "the two runs must share (time bin, row, column)",
            )),
        }
    }
}

impl Frames for Slices<'_> {
    type Error = Failed;

    fn dim(&self) -> (usize, usize, usize) {
        self.dim
    }

    fn each(
        &self,
        bins: &[usize],
        frame: &mut dyn FnMut(ArrayView2<'_, f64>) -> Result<(), PipelineError>,
    ) -> Result<(), Failed> {
        let part = self.read.call1((bins.to_vec(),))?;
        let part: PyReadonlyArray3<'_, f64> = part.extract().map_err(PyErr::from)?;
        Ok(part.as_array().outer_iter().try_for_each(frame)?)
    }
}

#[pyfunction]
#[pyo3(name = "_foil_region_in_slices")]
#[allow(clippy::too_many_arguments)]
fn foil_region_in_slices<'py>(
    py: Python<'py>,
    sample_shape: Vec<usize>,
    sample_read: Bound<'py, PyAny>,
    open_shape: Vec<usize>,
    open_read: Bound<'py, PyAny>,
    charge_ratio: f64,
    excluded: Option<PyReadonlyArrayDyn<'py, u8>>,
    tolerance: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let sample = Slices::new(&sample_shape, sample_read)?;
    let open = Slices::new(&open_shape, open_read)?;
    let excluded = mask(&excluded, "excluded must have the shape of one time bin")?;
    let excluded = excluded.as_ref().map(|mask| mask.view());
    let found = region::foil_region_of(&sample, &open, charge_ratio, excluded, tolerance).map_err(
        |failed| match failed {
            Failed::Refused(error) => refused(error),
            Failed::Raised(error) => error,
        },
    )?;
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
    let library: String = item("library")?.extract()?;
    Ok(HeldInstrument {
        instrument: instrument_of(held)?,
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
        library: parse_library_name(&library)?,
        density_sd: item("density_sd")?.extract()?,
        read_upper_energy_ev: item("read_upper_energy_ev")?.extract()?,
        window_flight_path_m: item("window_flight_path_m")?.extract()?,
        unusable: item("unusable")?.extract()?,
    })
}

/// The six numbers under `values` of what a reading holds of a calibration.
fn instrument_of(held: &Bound<'_, PyDict>) -> PyResult<Instrument> {
    let values = held.as_any().get_item("values")?;
    let value = |name: &str| values.get_item(name)?.extract::<f64>();
    Ok(Instrument {
        t0_us: value("t0_us")?,
        flight_path_m: value("flight_path_m")?,
        alpha0: value("alpha0")?,
        beta0: value("beta0")?,
        r: value("r")?,
        fwhm_squared_us2: value("fwhm_squared_us2")?,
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
        .detach(|| reading::settled_read(&held, &pair, evaluations.as_deref(), None))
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
    let (held, covariance, nearby) = held_parts(held, covariance, nearby)?;
    let pair = pooled_of(py, pair)?;
    let evaluations = evaluations_of(evaluations);
    let raised: Mutex<Option<PyErr>> = Mutex::new(None);
    // A warning raised as an error ends the reading before the reads for the sd's other shares.
    let warn = |central: &Reading| {
        let warned = Python::attach(|py| {
            (held.isotopes.iter().zip(&central.density_pulls))
                .filter(|(_, pull)| pull.abs() > PULL_WARNING)
                .try_for_each(|(isotope, pull)| warn_pulled(py, &isotope.name, *pull))
        });
        warned.map_err(|error| {
            if let Ok(mut held) = raised.lock() {
                held.get_or_insert(error);
            }
            PipelineError::Cancelled
        })
    };
    let found = py.detach(|| {
        reading::read_pooled(
            &held,
            &pair,
            &evaluations,
            covariance.as_ref(),
            nearby.as_ref(),
            Some(&warn),
        )
    });
    let raised = raised.lock().ok().and_then(|mut held| held.take());
    match (found, raised) {
        (_, Some(raised)) => Err(raised),
        (found, None) => reading_fields(py, found.map_err(refused)?),
    }
}

/// Each `(flight path, gap, sd)` as a trial.
fn trials_of(trials: Vec<(f64, f64, f64)>) -> Vec<Trial> {
    let trial = |(flight_path_m, gap_k, sigma_k)| Trial {
        flight_path_m,
        gap_k,
        sigma_k,
    };
    trials.into_iter().map(trial).collect()
}

fn trial_tuples(trials: &[Trial]) -> Vec<(f64, f64, f64)> {
    let tuple = |trial: &Trial| (trial.flight_path_m, trial.gap_k, trial.sigma_k);
    trials.iter().map(tuple).collect()
}

/// A gap line's numbers, by name.
fn line_fields<'py>(
    py: Python<'py>,
    line: Option<GapLine>,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let Some(line) = line else {
        return Ok(None);
    };
    let fields = PyDict::new(py);
    fields.set_item("slope_k_per_m", line.slope_k_per_m)?;
    fields.set_item("slope_sd_k_per_m", line.slope_sd_k_per_m)?;
    fields.set_item("root_m", line.root_m)?;
    fields.set_item("noise_k", line.noise_k)?;
    fields.set_item("root_sd_m", line.root_sd_m)?;
    fields.set_item("trials", line.trials as f64)?;
    fields.set_item("curvature_f", line.curvature_f)?;
    Ok(Some(fields))
}

/// The index of a trial, or a refusal of one the trials do not hold.
fn kept(trials: &[Trial], chosen: usize) -> PyResult<usize> {
    if chosen < trials.len() {
        return Ok(chosen);
    }
    Err(PyValueError::new_err(format!(
        "trial {chosen} of {} trials",
        trials.len()
    )))
}

#[pyfunction]
#[pyo3(name = "_gap_line")]
fn gap_line<'py>(
    py: Python<'py>,
    trials: Vec<(f64, f64, f64)>,
    center_m: f64,
    half_width_m: f64,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    line_fields(
        py,
        search::gap_line(&trials_of(trials), center_m, half_width_m),
    )
}

#[pyfunction]
#[pyo3(name = "_curved")]
fn curved(trials: usize, curvature_f: f64, quantiles: [f64; 7]) -> bool {
    let line = GapLine {
        slope_k_per_m: f64::NAN,
        slope_sd_k_per_m: f64::NAN,
        root_m: f64::NAN,
        noise_k: f64::NAN,
        root_sd_m: f64::NAN,
        trials,
        curvature_f,
    };
    search::curved(&line, &quantiles)
}

#[pyfunction]
#[pyo3(name = "_slope_line")]
fn slope_line<'py>(
    py: Python<'py>,
    trials: Vec<(f64, f64, f64)>,
    length_m: f64,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    line_fields(py, search::slope_line(&trials_of(trials), length_m))
}

#[pyfunction]
#[pyo3(name = "_gap_slope")]
fn gap_slope(trials: Vec<(f64, f64, f64)>, chosen: usize) -> PyResult<f64> {
    let trials = trials_of(trials);
    search::gap_slope(&trials, kept(&trials, chosen)?)
        .ok_or_else(|| PyValueError::new_err("no other trial read the reference"))
}

#[pyfunction]
#[pyo3(name = "_flight_path_sd")]
fn flight_path_sd(
    trials: Vec<(f64, f64, f64)>,
    chosen: usize,
    temperature_sd_k: f64,
) -> PyResult<Option<f64>> {
    let trials = trials_of(trials);
    Ok(search::flight_path_sd(
        &trials,
        kept(&trials, chosen)?,
        temperature_sd_k,
    ))
}

/// The trials, the kept index, why none is kept, and the kept trial's line.
type Searched<'py> = (
    Vec<(f64, f64, f64)>,
    Option<usize>,
    Option<String>,
    Option<Bound<'py, PyDict>>,
);

#[pyfunction]
#[pyo3(name = "_zero_gap")]
fn zero_gap<'py>(
    py: Python<'py>,
    gap_of: &Bound<'py, PyAny>,
    start_m: f64,
) -> PyResult<Searched<'py>> {
    let mut raised: Option<PyErr> = None;
    let mut ask = |length: f64| -> Result<Gap, PipelineError> {
        let answer = || -> PyResult<Gap> {
            let result = gap_of.call1((length,))?;
            if let Ok(reason) = result.cast::<PyString>() {
                return Ok(Gap::Unreadable(reason.to_string()));
            }
            Ok(Gap::Read {
                gap_k: result.get_item(0)?.extract()?,
                sigma_k: result.get_item(1)?.extract()?,
            })
        };
        // The search ends on any error; the exception itself is raised once it has.
        answer().map_err(|error| {
            raised = Some(error);
            PipelineError::Cancelled
        })
    };
    let found = search::zero_gap(&mut ask, start_m);
    if let Some(error) = raised {
        return Err(error);
    }
    let found = found.map_err(refused)?;
    Ok((
        trial_tuples(&found.trials),
        found.chosen,
        found.reason,
        line_fields(py, found.line)?,
    ))
}

/// The element's fitted isotopes, their stated densities and its Debye temperature, by name.
#[pyfunction]
#[pyo3(name = "_foil_plan")]
fn foil_plan<'py>(
    py: Python<'py>,
    material: &str,
    thickness_mm: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let plan = foil::plan(material, thickness_mm).map_err(refused)?;
    let fields = PyDict::new(py);
    fields.set_item("z", plan.z)?;
    let isotopes = plan
        .isotopes
        .iter()
        .map(|(isotope, _, _)| (isotope.z(), isotope.a()));
    fields.set_item("isotopes", PyTuple::new(py, isotopes)?)?;
    let stated = plan.isotopes.iter().map(|(_, _, density)| *density);
    fields.set_item("stated", PyTuple::new(py, stated)?)?;
    let names = plan.isotopes.iter().map(|(_, name, _)| name);
    fields.set_item("names", PyTuple::new(py, names)?)?;
    fields.set_item("left_out", PyTuple::new(py, plan.left_out)?)?;
    fields.set_item("debye_k", plan.debye_temperature_k)?;
    Ok(fields)
}

/// The wrapper's foil as the core's.
fn foil_of(foil: &Bound<'_, PyDict>) -> PyResult<Foil> {
    let item = |key: &str| foil.as_any().get_item(key);
    let names: Vec<String> = item("names")?.extract()?;
    let isotopes: Vec<PyResonanceData> = item("isotopes")?.extract()?;
    let stated: Vec<f64> = item("stated")?.extract()?;
    if names.len() != isotopes.len() || names.len() != stated.len() {
        return Err(PyValueError::new_err(format!(
            "{} isotope names, {} isotopes and {} stated densities",
            names.len(),
            isotopes.len(),
            stated.len()
        )));
    }
    let lattice: Option<PyPhononSpectrum> = item("lattice")?.extract()?;
    Ok(Foil {
        material: item("material")?.extract()?,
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
        left_out: item("left_out")?.extract()?,
        debye_temperature_k: item("debye_k")?.extract()?,
        lattice: lattice.map(|spectrum| spectrum.inner),
    })
}

/// The rule of the name given, or a refusal that shows the name as Python writes it.
fn rule_of(flight_path_rule: &Bound<'_, PyAny>) -> PyResult<FlightPathRule> {
    let named = flight_path_rule.extract::<String>().ok();
    named
        .and_then(|name| FlightPathRule::named(&name))
        .ok_or_else(|| {
            let [zero_gap, fitted] = FlightPathRule::NAMES;
            let given = flight_path_rule
                .repr()
                .map_or_else(|_| "?".to_string(), |repr| repr.to_string());
            PyValueError::new_err(format!(
                "flight_path_rule must be one of ('{zero_gap}', '{fitted}'), got {given}"
            ))
        })
}

/// The choices a calibration follows, or the refusal of ones it cannot follow.
#[allow(clippy::too_many_arguments)]
fn rules_of(
    flight_path_rule: &Bound<'_, PyAny>,
    temperature_sd_k: f64,
    read_upper_energy_ev: f64,
    upper_energy_ev: f64,
    flight_path_m: f64,
    density_sd: f64,
    search_start_m: Option<f64>,
) -> PyResult<Rules> {
    let rules = Rules {
        flight_path_m,
        upper_energy_ev,
        read_upper_energy_ev,
        density_sd,
        flight_path_rule: rule_of(flight_path_rule)?,
        temperature_sd_k,
        search_start_m,
    };
    rules.check().map_err(refused)?;
    Ok(rules)
}

#[pyfunction]
#[pyo3(
    name = "_check_rules",
    signature = (flight_path_rule, temperature_sd_k, read_upper_energy_ev, upper_energy_ev, search_start_m=None)
)]
fn check_rules(
    flight_path_rule: &Bound<'_, PyAny>,
    temperature_sd_k: f64,
    read_upper_energy_ev: f64,
    upper_energy_ev: f64,
    search_start_m: Option<f64>,
) -> PyResult<()> {
    rules_of(
        flight_path_rule,
        temperature_sd_k,
        read_upper_energy_ev,
        upper_energy_ev,
        f64::NAN,
        f64::NAN,
        search_start_m,
    )
    .map(|_| ())
}

/// A calibration's settings, by name and in the order they were made, the library as the caller named it.
fn settings_fields<'py>(
    py: Python<'py>,
    settings: &Settings,
    library: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let fields = PyDict::new(py);
    fields.set_item("library", library)?;
    fields.set_item("isotopes", PyTuple::new(py, &settings.isotopes)?)?;
    fields.set_item(
        "isotopes_left_out",
        PyTuple::new(py, &settings.isotopes_left_out)?,
    )?;
    fields.set_item("debye_temperature_k", settings.debye_temperature_k)?;
    fields.set_item("debye_points", settings.debye_points)?;
    fields.set_item("density_sd", settings.density_sd)?;
    fields.set_item("room_temperature_k", settings.room_temperature_k)?;
    let law = settings
        .thermal_expansion
        .map(|law| (law.origin_k, law.linear_per_k, law.quadratic_per_k2));
    fields.set_item("thermal_expansion", law)?;
    fields.set_item("upper_energy_ev", settings.upper_energy_ev)?;
    fields.set_item("read_upper_energy_ev", settings.read_upper_energy_ev)?;
    fields.set_item("flight_path_start_m", settings.flight_path_start_m)?;
    fields.set_item("flight_path_rule", settings.flight_path_rule.name())?;
    fields.set_item("fitted_flight_path", settings.fitted_flight_path)?;
    fields.set_item("storage_term", settings.storage_term)?;
    fields.set_item("pulse_start", PyTuple::new(py, settings.pulse_start)?)?;
    fields.set_item("restart_beam_intervals", settings.restart_beam_intervals)?;
    let aligned = PyDict::new(py);
    aligned.set_item("t0_us", settings.aligned_start.t0_us)?;
    aligned.set_item("flight_path_m", settings.aligned_start.flight_path_m)?;
    aligned.set_item("converged", settings.aligned_start.converged)?;
    fields.set_item("aligned_start", aligned)?;
    fields.set_item("pulse_span_ev", settings.pulse_span_ev)?;
    fields.set_item("background", settings.background)?;
    fields.set_item("law", settings.law)?;
    if let Some(search) = &settings.search {
        fields.set_item("gap_tolerance_sd", search.gap_tolerance_sd)?;
        fields.set_item("length_probe", search.length_probe)?;
        fields.set_item("length_step", search.length_step)?;
        fields.set_item("length_reach", search.length_reach)?;
        fields.set_item("max_trials", search.max_trials)?;
    }
    if let Some(free) = &settings.free_fit {
        let instrument = PyDict::new(py);
        instrument.set_item("t0_us", free.t0_us)?;
        instrument.set_item("flight_path_m", free.flight_path_m)?;
        instrument.set_item("alpha0", free.alpha0)?;
        instrument.set_item("beta0", free.beta0)?;
        instrument.set_item("r", free.r)?;
        instrument.set_item("fwhm_squared_us2", free.fwhm_squared_us2)?;
        fields.set_item("free_fit", instrument)?;
    }
    Ok(fields)
}

/// The fields of `FoilCalibration`, by name, without the isotopes, the lattice and the region.
fn calibration_fields<'py>(
    py: Python<'py>,
    calibration: FoilCalibration,
    library: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let array = |values: Vec<f64>| PyArray1::from_vec(py, values);
    let fields = PyDict::new(py);
    fields.set_item("converged", calibration.converged)?;
    fields.set_item("unconverged", calibration.unconverged)?;
    fields.set_item("usable", calibration.usable)?;
    let values = PyDict::new(py);
    for name in Values::NAMES {
        values.set_item(name, calibration.values.get(name))?;
    }
    fields.set_item("values", values)?;
    let sd = PyDict::new(py);
    for (name, value) in &calibration.sd {
        sd.set_item(name, *value)?;
    }
    fields.set_item("sd", sd)?;
    fields.set_item("on_bound", PyTuple::new(py, calibration.on_bound)?)?;
    fields.set_item("densities", PyTuple::new(py, calibration.densities)?)?;
    fields.set_item(
        "density_pulls",
        PyTuple::new(py, calibration.density_pulls)?,
    )?;
    fields.set_item("pulled", PyTuple::new(py, calibration.pulled)?)?;
    fields.set_item("temperature_k", calibration.temperature_k)?;
    fields.set_item("deviance", calibration.deviance)?;
    fields.set_item(
        "overdispersion",
        PyTuple::new(py, calibration.overdispersion)?,
    )?;
    fields.set_item("bins", calibration.bins)?;
    fields.set_item(
        "defaults",
        settings_fields(py, &calibration.defaults, library)?,
    )?;
    fields.set_item(
        "stated_densities",
        PyTuple::new(py, calibration.stated_densities)?,
    )?;
    fields.set_item("chunks", calibration.chunks)?;
    fields.set_item("predicted_open", calibration.predicted_open.map(array))?;
    fields.set_item("predicted_sample", calibration.predicted_sample.map(array))?;
    fields.set_item("gap_k", calibration.gap_k)?;
    let trials = trial_tuples(&calibration.gap_trials);
    fields.set_item("gap_trials", PyTuple::new(py, trials)?)?;
    let reference = calibration
        .reference
        .map(|reading| reading_fields(py, reading))
        .transpose()?;
    fields.set_item("reference", reference)?;
    fields.set_item("temperature_sd_k", calibration.temperature_sd_k)?;
    let nearby = calibration
        .nearby
        .map(|nearby| calibration_fields(py, *nearby, library))
        .transpose()?;
    fields.set_item("nearby", nearby)?;
    fields.set_item("gap_line", line_fields(py, calibration.gap_line)?)?;
    fields.set_item(
        "instrument_names",
        PyTuple::new(py, calibration.instrument_names)?,
    )?;
    let covariance = calibration
        .instrument_covariance
        .map(|matrix| {
            Array2::from_shape_vec((matrix.nrows, matrix.ncols), matrix.data)
                .map(|matrix| PyArray2::from_owned_array(py, matrix))
                .map_err(|error| PyRuntimeError::new_err(error.to_string()))
        })
        .transpose()?;
    fields.set_item("instrument_covariance", covariance)?;
    Ok(fields)
}

#[pyfunction]
#[pyo3(
    name = "_calibrate_pooled",
    signature = (pair, foil, library, temperature_k, flight_path_m, upper_energy_ev, read_upper_energy_ev, density_sd, flight_path_rule, temperature_sd_k, search_start_m=None)
)]
#[allow(clippy::too_many_arguments)]
fn calibrate_pooled<'py>(
    py: Python<'py>,
    pair: &Bound<'py, PyAny>,
    foil: &Bound<'py, PyDict>,
    library: &str,
    temperature_k: f64,
    flight_path_m: f64,
    upper_energy_ev: f64,
    read_upper_energy_ev: f64,
    density_sd: f64,
    flight_path_rule: &Bound<'py, PyAny>,
    temperature_sd_k: f64,
    search_start_m: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let rules = rules_of(
        flight_path_rule,
        temperature_sd_k,
        read_upper_energy_ev,
        upper_energy_ev,
        flight_path_m,
        density_sd,
        search_start_m,
    )?;
    let (foil, pair) = (foil_of(foil)?, pooled_of(py, pair)?);
    let lib = parse_library_name(library)?;
    let cancel = AtomicBool::new(false);
    let interrupt: Mutex<Option<PyErr>> = Mutex::new(None);
    // Each step looks for a signal, and the core stops at the step that finds one.
    let watch = |_: Progress| {
        if let Err(error) = Python::attach(|py| py.check_signals()) {
            cancel.store(true, Ordering::Relaxed);
            if let Ok(mut held) = interrupt.lock() {
                held.get_or_insert(error);
            }
        }
    };
    let found = py.detach(|| {
        calibration::calibrate_pooled(
            &pair,
            &foil,
            lib,
            temperature_k,
            &rules,
            None,
            Some(&watch),
            Some(&cancel),
        )
    });
    let raised = interrupt.lock().ok().and_then(|mut held| held.take());
    match (found, raised) {
        (_, Some(raised)) => Err(raised),
        (Ok(calibration), None) => calibration_fields(py, calibration, library),
        (Err(PipelineError::Cancelled), None) => Err(PyKeyboardInterrupt::new_err(())),
        (Err(error), None) => Err(refused(error)),
    }
}

/// A raw run as `(frame folder, NeXus file)`.
fn raw_run((frames, log): (String, String)) -> RawRun {
    RawRun {
        frames: frames.into(),
        log: log.into(),
    }
}

/// A region given by the caller as a mask of (row, column), or a refusal of its shape.
fn given_region(
    py: Python<'_>,
    region: &Option<PyReadonlyArrayDyn<'_, u8>>,
) -> PyResult<Option<Array2<bool>>> {
    let Some(region) = region else {
        return Ok(None);
    };
    let shape = PyTuple::new(py, region.shape())?;
    let refusal = format!("region is {}, not (row, column)", shape.repr()?);
    bits(region, &refusal).map(Some)
}

/// VENUS with the foil thermocouples the caller names.
fn beamline(foil_thermocouples: Vec<String>) -> Beamline {
    Beamline {
        foil_thermocouples,
        ..Beamline::venus()
    }
}

/// The Python error of a workflow that did not finish; `reading` for a failure at a reading.
fn failed(error: WorkflowError, reading: bool) -> PyErr {
    match error {
        WorkflowError::Log { source, .. } => map_io_error(source),
        WorkflowError::Frames { source, .. } => fits_error(source),
        WorkflowError::Fetch(FetchError::Retrieval { source, .. }) if reading => {
            PyRuntimeError::new_err(source.to_string())
        }
        WorkflowError::Fetch(FetchError::Retrieval { cache_path, source }) => {
            retrieval_error("", &cache_path, source)
        }
        WorkflowError::Refused(refusal) => refused(refusal),
        WorkflowError::Cancelled => PyKeyboardInterrupt::new_err(()),
        other => PyValueError::new_err(other.to_string()),
    }
}

/// Warning stack level of the caller of the `nereids.thermometry` function that calls a native.
///
/// A native runs in the frame of that function, which is level 1.
const CALLER: i32 = 2;

/// Warns that a reading's fitted density of `isotope` lies `pull` prior sd from its prior's centre.
fn warn_pulled(py: Python<'_>, isotope: &str, pull: f64) -> PyResult<()> {
    let text = format!(
        "reading: the fitted density of {isotope} is {pull:+.2} prior sd from its stated value"
    );
    let message =
        std::ffi::CString::new(text).map_err(|error| PyValueError::new_err(error.to_string()))?;
    let category = py.get_type::<pyo3::exceptions::PyUserWarning>();
    PyErr::warn(py, category.as_any(), &message, CALLER)
}

/// A workflow's note as a UserWarning of the caller of the Python function that ran it.
fn warn_of(py: Python<'_>, note: &Note) -> PyResult<()> {
    match note {
        Note::DuplicateChunks {
            frames,
            chunk,
            duplicates,
        } => {
            let text = format!(
                "{frames}: loaded chunk {chunk}; chunks {duplicates:?} hold the same frames and sidecars"
            );
            let message = std::ffi::CString::new(text)
                .map_err(|error| PyValueError::new_err(error.to_string()))?;
            let category = py.get_type::<pyo3::exceptions::PyUserWarning>();
            PyErr::warn(py, category.as_any(), &message, CALLER)
        }
        Note::UnevaluatedRanges {
            z,
            a,
            ranges,
            left_out,
        } => warn_unevaluated(py, &format!("ENDF Z={z} A={a}"), *ranges, left_out, CALLER),
        Note::PulledDensity { isotope, pull } => warn_pulled(py, isotope, *pull),
    }
}

/// Runs `work` with the interpreter released, warning of each note and looking for a signal at each step.
fn followed<T: Send>(
    py: Python<'_>,
    reading: bool,
    work: impl FnOnce(Hooks<'_>) -> Result<T, WorkflowError> + Send,
) -> PyResult<T> {
    let cancel = AtomicBool::new(false);
    let interrupt: Mutex<Option<PyErr>> = Mutex::new(None);
    // The workflow stops where a signal is found or a warning is raised as an error.
    let stop_on = |outcome: PyResult<()>| {
        if let Err(error) = outcome {
            cancel.store(true, Ordering::Relaxed);
            if let Ok(mut held) = interrupt.lock() {
                held.get_or_insert(error);
            }
        }
    };
    let watch = |_: Step| stop_on(Python::attach(|py| py.check_signals()));
    let warn = |note: &Note| stop_on(Python::attach(|py| warn_of(py, note)));
    let hooks = Hooks {
        progress: Some(&watch),
        cancel: Some(&cancel),
        note: Some(&warn),
    };
    let found = py.detach(|| work(hooks));
    let raised = interrupt.lock().ok().and_then(|mut held| held.take());
    match (found, raised) {
        (_, Some(raised)) => Err(raised),
        (Ok(found), None) => Ok(found),
        (Err(error), None) => Err(failed(error, reading)),
    }
}

/// The pooled counts of a raw pair and the region found, by field name.
#[pyfunction]
#[pyo3(name = "_pool", signature = (sample, open_beam, region=None))]
fn pool_runs<'py>(
    py: Python<'py>,
    sample: (String, String),
    open_beam: (String, String),
    region: Option<PyReadonlyArrayDyn<'py, u8>>,
) -> PyResult<(Bound<'py, PyDict>, Option<Bound<'py, PyDict>>)> {
    let region = given_region(py, &region)?;
    let (sample, open_beam) = (raw_run(sample), raw_run(open_beam));
    let pooling = followed(py, false, |hooks| {
        let region = region.as_ref().map(|mask| mask.view());
        workflow::pool(
            &Files,
            &sample,
            &open_beam,
            region,
            &Beamline::venus(),
            hooks,
        )
    })?;
    let found = pooling.region.map(|found| region_fields(py, found));
    Ok((pooled_fields(py, pooling.pooled)?, found.transpose()?))
}

/// A calibration on raw runs: its fields, its isotopes' data, its lattice and the region found.
#[pyfunction]
#[pyo3(
    name = "_calibrate",
    signature = (sample, open_beam, material, thickness_mm, temperature_k, region, flight_path_m, flight_path_rule, temperature_sd_k, library, foil_thermocouples)
)]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn calibrate_runs<'py>(
    py: Python<'py>,
    sample: (String, String),
    open_beam: (String, String),
    material: &str,
    thickness_mm: f64,
    temperature_k: f64,
    region: Option<PyReadonlyArrayDyn<'py, u8>>,
    flight_path_m: f64,
    flight_path_rule: &Bound<'py, PyAny>,
    temperature_sd_k: Option<f64>,
    library: &str,
    foil_thermocouples: Vec<String>,
) -> PyResult<(
    Bound<'py, PyDict>,
    Vec<PyResonanceData>,
    Option<PyPhononSpectrum>,
    Option<Bound<'py, PyDict>>,
)> {
    let options = CalibrateOptions {
        region: given_region(py, &region)?,
        flight_path_m: Some(flight_path_m),
        rule: rule_of(flight_path_rule)?,
        temperature_sd_k,
        library: parse_library_name(library)?,
    };
    let (sample, open_beam) = (raw_run(sample), raw_run(open_beam));
    let beamline = beamline(foil_thermocouples);
    let calibrated = followed(py, false, |hooks| {
        workflow::calibrate(
            &Files,
            &sample,
            &open_beam,
            material,
            thickness_mm,
            temperature_k,
            &options,
            &beamline,
            hooks,
        )
    })?;
    let mut calibration = calibrated.calibration;
    let isotopes = (calibration.isotopes.iter().cloned())
        .map(|data| PyResonanceData {
            inner: std::sync::Arc::new(data),
        })
        .collect();
    let lattice = (calibration.lattice.clone()).map(|inner| PyPhononSpectrum { inner });
    let region = calibration
        .region
        .take()
        .map(|found| region_fields(py, found));
    Ok((
        calibration_fields(py, calibration, library)?,
        isotopes,
        lattice,
        region.transpose()?,
    ))
}

/// What a reading holds of a calibration, from the Python calibration's parts.
fn held_parts(
    held: &Bound<'_, PyDict>,
    covariance: Option<(Vec<String>, PyReadonlyArray2<'_, f64>)>,
    nearby: Option<(Bound<'_, PyDict>, f64)>,
) -> PyResult<(HeldInstrument, Option<InstrumentCovariance>, Option<Nearby>)> {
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
                instrument: instrument_of(&there)?,
                unusable: there.as_any().get_item("unusable")?.extract()?,
                flight_path_sd_m,
            })
        })
        .transpose()?;
    Ok((held_of(held)?, covariance, nearby))
}

/// A reading from raw runs: its fields, the region found and that region's shift from the calibration's.
#[pyfunction]
#[pyo3(
    name = "_read_temperature",
    signature = (held, covariance, nearby, calibrated_region, sample, open_beam, region=None)
)]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn read_runs<'py>(
    py: Python<'py>,
    held: &Bound<'py, PyDict>,
    covariance: Option<(Vec<String>, PyReadonlyArray2<'py, f64>)>,
    nearby: Option<(Bound<'py, PyDict>, f64)>,
    calibrated_region: Option<PyReadonlyArrayDyn<'py, u8>>,
    sample: (String, String),
    open_beam: (String, String),
    region: Option<PyReadonlyArrayDyn<'py, u8>>,
) -> PyResult<(
    Bound<'py, PyDict>,
    Option<Bound<'py, PyDict>>,
    Option<(f64, f64)>,
)> {
    let (instrument, covariance, nearby) = held_parts(held, covariance, nearby)?;
    let calibrated = calibrated_region
        .as_ref()
        .map(|mask| {
            bits(
                mask,
                "the calibration's region is not a mask of (row, column)",
            )
        })
        .transpose()?;
    let held = Held {
        instrument,
        covariance,
        nearby,
        region: calibrated,
    };
    let region = given_region(py, &region)?;
    let (sample, open_beam) = (raw_run(sample), raw_run(open_beam));
    let read = followed(py, true, |hooks| {
        let region = region.as_ref().map(|mask| mask.view());
        workflow::read_temperature(
            &Files,
            &held,
            &sample,
            &open_beam,
            region,
            &Beamline::venus(),
            hooks,
        )
    })?;
    let mut reading = read.reading;
    let found = (reading.region.take()).map(|found| region_fields(py, found));
    let shift = reading.region_shift;
    Ok((reading_fields(py, reading)?, found.transpose()?, shift))
}

/// Add the natives to the module.
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(fit_counts_with_beam_at_most, module)?)?;
    module.add_function(wrap_pyfunction!(foil_region_from_images, module)?)?;
    module.add_function(wrap_pyfunction!(foil_region, module)?)?;
    module.add_function(wrap_pyfunction!(foil_region_in_slices, module)?)?;
    module.add_function(wrap_pyfunction!(pooled, module)?)?;
    module.add_function(wrap_pyfunction!(density_scale, module)?)?;
    module.add_function(wrap_pyfunction!(window, module)?)?;
    module.add_function(wrap_pyfunction!(endf_text, module)?)?;
    module.add_function(wrap_pyfunction!(settled_read, module)?)?;
    module.add_function(wrap_pyfunction!(read_pooled, module)?)?;
    module.add_function(wrap_pyfunction!(gap_line, module)?)?;
    module.add_function(wrap_pyfunction!(curved, module)?)?;
    module.add_function(wrap_pyfunction!(slope_line, module)?)?;
    module.add_function(wrap_pyfunction!(gap_slope, module)?)?;
    module.add_function(wrap_pyfunction!(flight_path_sd, module)?)?;
    module.add_function(wrap_pyfunction!(zero_gap, module)?)?;
    module.add_function(wrap_pyfunction!(foil_plan, module)?)?;
    module.add_function(wrap_pyfunction!(check_rules, module)?)?;
    module.add_function(wrap_pyfunction!(calibrate_pooled, module)?)?;
    module.add_function(wrap_pyfunction!(pool_runs, module)?)?;
    module.add_function(wrap_pyfunction!(calibrate_runs, module)?)?;
    module.add_function(wrap_pyfunction!(read_runs, module)?)?;
    let venus = Beamline::venus();
    module.add(
        "_FOIL_THERMOCOUPLES",
        PyTuple::new(module.py(), &venus.foil_thermocouples)?,
    )?;
    module.add("_FLIGHT_PATH_M", venus.flight_path_m)?;
    // Each element with an expansion law: (origin in K, linear term in 1/K, quadratic term in 1/K²).
    let laws = PyDict::new(module.py());
    for z in 1..=118 {
        if let (Some(symbol), Some(law)) = (element_symbol(z), linear_expansion(z)) {
            let terms = (law.origin_k, law.linear_per_k, law.quadratic_per_k2);
            laws.set_item(symbol, terms)?;
        }
    }
    module.add("_THERMAL_EXPANSION", laws)?;
    module.add("_LIBRARY", CalibrateOptions::default().library.name())?;
    module.add("_FLIGHT_PATH_RULES", FlightPathRule::NAMES)?;
    module.add("_UPPER_ENERGY_EV", calibration::UPPER_ENERGY_EV)?;
    module.add("_READ_UPPER_ENERGY_EV", calibration::READ_UPPER_ENERGY_EV)?;
    module.add("_PULSE_START", calibration::PULSE_START)?;
    module.add("_START_BEAM_INTERVALS", calibration::START_BEAM_INTERVALS)?;
    module.add("_STORAGE_HALF_DEVIANCE", calibration::STORAGE_HALF_DEVIANCE)?;
    module.add("_DENSITY_SD", calibration::DENSITY_SD)?;
    module.add("_MIN_ABUNDANCE", foil::MIN_ABUNDANCE)?;
    module.add("_DEBYE_POINTS", foil::DEBYE_POINTS)?;
    module.add("_GAP_TOLERANCE", search::GAP_TOLERANCE)?;
    module.add("_LENGTH_PROBE", search::LENGTH_PROBE)?;
    module.add("_LENGTH_STEP", search::LENGTH_STEP)?;
    module.add("_LENGTH_REACH", search::LENGTH_REACH)?;
    module.add("_LENGTH_RESOLUTION", search::LENGTH_RESOLUTION)?;
    module.add("_MAX_TRIALS", search::MAX_TRIALS)?;
    module.add("_GAP_LINE_HALF_WIDTH_M", search::GAP_LINE_HALF_WIDTH_M)?;
    module.add("_GAP_NOISE_FACTOR", search::GAP_NOISE_FACTOR)?;
    module.add("_GAP_NOISE_TRIALS", search::GAP_NOISE_TRIALS)?;
    module.add("_GAP_CURVATURE_F", search::GAP_CURVATURE_F)?;
    module.add("_GAP_SLOPE_CURVATURE_F", search::GAP_SLOPE_CURVATURE_F)?;
    module.add("_MAX_ARRIVALS_PER_TRIGGER", pool::MAX_ARRIVALS_PER_TRIGGER)?;
    module.add("_ROOM_TEMPERATURE_K", ROOM_TEMPERATURE_K)?;
    module.add("_MIN_BINS", reading::MIN_BINS)?;
    module.add("_COVARIANCE_MARGIN", reading::COVARIANCE_MARGIN)?;
    module.add("_PRIOR_SCALE_TOLERANCE", reading::PRIOR_SCALE_TOLERANCE)?;
    module.add("_PULL_WARNING", reading::PULL_WARNING)?;
    module.add("_PULSE_SPAN_EV", reading::PULSE_SPAN_EV)?;
    Ok(())
}

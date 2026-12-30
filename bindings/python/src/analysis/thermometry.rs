use super::{
    _Dataset, FitSettings, Measurement, PyCalibration, PyResonanceData, error, error_message,
    fit_record, input, material, parse, record, warn_fit,
};
use crate::{core::with_progress, physics::temperature_record};
use nereids_analysis::{AnalysisError, thermometry as th};
use numpy::{PyReadonlyArray2, PyReadonlyArray3, PyReadwriteArray3};
use pyo3::{IntoPyObjectExt, exceptions::PyValueError, prelude::*, types::IntoPyDict};

fn exception(e: th::Error) -> PyErr {
    match e {
        th::Error::Analysis(e) => error(e),
        th::Error::Calibration(message, cause) => error_message(cause, Some(message)),
        e => PyValueError::new_err(e.to_string()),
    }
}

#[pyfunction]
fn _block_sums(
    image: PyReadonlyArray3<f64>,
    block: usize,
    mut out: PyReadwriteArray3<f64>,
) -> PyResult<()> {
    th::block_sums(image.as_array(), block, out.as_array_mut()).map_err(error)
}

#[pyclass(frozen)]
struct Run(th::Spectrum);

#[pyclass(frozen)]
struct Thermometer(th::Calibration);

#[pyfunction]
fn _thermometry_spectra(
    py: Python<'_>,
    data: Vec<Py<_Dataset>>,
    masks: Vec<(PyReadonlyArray2<bool>, PyReadonlyArray2<bool>)>,
    model: (f64, (usize, usize), f64, f64),
    params: &str,
    window_ev: (f64, f64),
) -> PyResult<Py<PyAny>> {
    let (pixel_pitch_mm, margin, depth_mm, energy_exponent) = model;
    let (flight_path_m, t0_us) = parse(params)?;
    let geometry = th::GeometrySettings {
        pixel_pitch_mm,
        margin,
        depth_mm,
        energy_exponent,
        flight_path_m,
        t0_us,
        window_ev,
    };
    let pairs = data
        .iter()
        .zip(masks)
        .map(|(d, (empty, foil))| th::Pair {
            data: d.get().0.clone(),
            empty: empty.as_array().to_owned(),
            foil: foil.as_array().to_owned(),
        })
        .collect::<Vec<_>>();
    let series = py.detach(|| th::spectra(&pairs, &geometry)).map_err(|e| {
        if let AnalysisError::Io(io) = &e
            && let Some(cause @ nereids_io::error::IoError::InvalidParameter(_)) =
                io.source.as_deref()
        {
            return PyValueError::new_err(cause.to_string());
        }
        error(e)
    })?;
    let bg = crate::background::background_record(py, &series[0].background)?;
    let mut runs = Vec::new();
    for s in series {
        let Measurement::Counts {
            sample, open_beam, ..
        } = &s.data.measurement
        else {
            return Err(input("Supply paired count images."));
        };
        let values = |a: &ndarray::Array3<f64>| a.iter().copied().collect::<Vec<_>>();
        let arms = (values(sample), values(open_beam));
        runs.push((arms, s.data.axis.values.clone(), s.shapes.clone(), Run(s)));
    }
    (bg, runs).into_py_any(py)
}

#[pymethods]
impl Run {
    fn calibrate(
        &self,
        py: Python<'_>,
        data: Vec<PyResonanceData>,
        settings: &str,
        temperatures: (f64, f64, f64),
    ) -> PyResult<Py<PyAny>> {
        let (debye, known, se) = temperatures;
        let settings: FitSettings = parse(settings)?;
        let mut s = self.0.clone();
        let groups = settings.spectrum.groups;
        let (isotopes, library) = material(data, &groups)?;
        s.data.endf_library = library;
        let group = groups
            .into_iter()
            .next()
            .ok_or_else(|| input("Supply a reference material."))?;
        let pulse = settings.instrument.ok_or_else(|| {
            input("Choose an instrument response or explicitly select None for no broadening.")
        })?;
        let cal = py
            .detach(|| {
                with_progress(None, |cb| {
                    th::calibrate(&s, isotopes, group, pulse, debye, known, se, cb)
                })
            })?
            .map_err(exception)?;
        if let Some(p) = &cal.report.provenance {
            warn_fit(py, p)?;
        }
        let report = record(py, &cal.report)?;
        let mut probes = Vec::new();
        for (name, pair) in &cal.probes {
            let values = pair
                .clone()
                .map(|(inner, scale)| (PyCalibration { inner }, scale));
            probes.push((*name, Vec::from(values)));
        }
        let lines = cal.lines.clone();
        let note = cal.note.clone();
        (report, lines, probes, note, Thermometer(cal)).into_py_any(py)
    }
}

#[pymethods]
impl Thermometer {
    fn read(&self, py: Python<'_>, run: &Run, temperature: &str) -> PyResult<Py<PyAny>> {
        let mut s = run.0.clone();
        let temperature = parse(temperature)?;
        let cal = &self.0;
        s.data
            .endf_library
            .clone_from(&cal.reference.data.endf_library);
        let r = py
            .detach(|| with_progress(None, |cb| th::read(&s, cal, temperature, cb)))?
            .map_err(exception)?;
        warn_fit(py, &r.fit.provenance)?;
        let fit = fit_record(py, &r.fit)?;
        let conversion = temperature_record(
            py,
            r.effective_k,
            cal.debye_k,
            cal.lines.clone(),
            r.conversion,
        )?;
        let errors = r.effective_errors_k.into_py_dict(py)?;
        (r.error_k, r.interval_k, r.note, fit, conversion, errors).into_py_any(py)
    }
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(_block_sums, m)?)?;
    m.add_function(wrap_pyfunction!(_thermometry_spectra, m)?)
}

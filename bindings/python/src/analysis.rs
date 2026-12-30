use super::{PyResonanceData, physics::PyCalibration};
use analysis::{
    Axis, Dataset, FitSettings, Geometry, Isotopes, Measurement, Selection, SpectrumUnit,
    SpectrumValueKind, defaults,
};
use nereids_analysis as analysis;
use nereids_io::endf::EndfLibrary;
use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, ToPyArray};
use pyo3::{IntoPyObjectExt, exceptions::PyValueError, prelude::*, types::PyDict};
use serde::{Serialize, de::DeserializeOwned};

pyo3::create_exception!(nereids, AnalysisError, PyValueError);
pub(super) fn warn_scattering(
    py: Python<'_>,
    limit: Option<&analysis::ScatteringLimit>,
) -> PyResult<()> {
    warn(py, limit.map(|s| s.warning.as_str()))
}

fn warn_fit(py: Python<'_>, p: &analysis::Provenance) -> PyResult<()> {
    warn_scattering(py, p.scattering_limit.as_ref())?;
    warn(py, p.warnings.iter().map(String::as_str))
}

fn warn<'a>(py: Python<'_>, messages: impl IntoIterator<Item = &'a str>) -> PyResult<()> {
    for message in messages {
        if let Err(error) = py.import("warnings")?.call_method1("warn", (message,)) {
            if !error.is_instance_of::<pyo3::exceptions::PyUserWarning>(py) {
                return Err(error);
            }
            py.import("logging")?
                .call_method1("getLogger", ("nereids",))?
                .call_method1("warning", (message,))?;
        }
    }
    Ok(())
}

pub(super) fn error(e: analysis::AnalysisError) -> PyErr {
    Python::attach(|py| -> PyResult<PyErr> {
        let summary = e.summary();
        let detail = e.detail();
        let text = if summary == detail {
            summary.clone()
        } else {
            let first = summary.split_inclusive(". ").next().unwrap_or_default();
            let reason = detail.strip_prefix(first).unwrap_or(&detail);
            format!("{summary} {reason}")
        };
        let special = match &e {
            analysis::AnalysisError::Model { context, .. } => {
                context.pre_origin_stop.map(|p| match p {
                    analysis::FitPath::Counts => "CountsPreOriginLimitError",
                    analysis::FitPath::Transmission => "TransmissionPreOriginLimitError",
                })
            }
            _ => None,
        };
        let exc = if let Some(class) = special {
            let ty = py.import("nereids.solver_errors")?.getattr(class)?;
            PyErr::from_value(ty.call1((text,))?)
        } else if let analysis::AnalysisError::Convergence { last, .. } = &e {
            let class = match last.statistic {
                Some(analysis::Statistic::Deviance(_)) => "CountsDidNotConverge",
                Some(analysis::Statistic::ChiSquare(_)) => "TransmissionDidNotConverge",
                None => "FitDidNotConverge",
            };
            let ty = py.import("nereids.solver_errors")?.getattr(class)?;
            let err = PyErr::from_value(ty.call1((text,))?);
            if let Some(cause) = &last.cause {
                err.set_cause(py, Some(AnalysisError::new_err(cause.clone())));
            }
            err
        } else {
            AnalysisError::new_err(text)
        };
        let value = exc.value(py);
        if matches!(e, analysis::AnalysisError::Cancelled) {
            value.setattr("kind", "Cancelled")?;
        } else {
            for (kind, fields) in record(py, &e)? {
                value.setattr("kind", kind)?;
                if let Ok(fields) = fields.cast::<PyDict>() {
                    for (name, field) in fields {
                        value.setattr(name.cast::<pyo3::types::PyString>()?, field)?;
                    }
                }
            }
        }
        if let analysis::AnalysisError::Convergence { last, .. } = &e {
            if last.cancelled {
                value.setattr("kind", "Cancelled")?;
            }
            value.setattr(
                "statistic",
                last.statistic.map(|s| match s {
                    analysis::Statistic::ChiSquare(x) | analysis::Statistic::Deviance(x) => x,
                }),
            )?;
            value.setattr(
                "active_bounds",
                last.active_bounds
                    .iter()
                    .map(|b| match b {
                        analysis::Bound::Lower => "lower",
                        analysis::Bound::Upper => "upper",
                        analysis::Bound::Free => "free",
                        analysis::Bound::Fixed => "fixed",
                    })
                    .collect::<Vec<_>>(),
            )?;
        }
        if let analysis::AnalysisError::Input(diagnostic) = &e
            && let Some(context) = diagnostic.context.as_deref()
        {
            for (name, field) in record(py, context)? {
                if !field.is_none() {
                    value.setattr(name.cast::<pyo3::types::PyString>()?, field)?;
                }
            }
        }
        if let analysis::AnalysisError::Model { context, .. } = &e {
            value.setattr("value", context.value)?;
        }
        value.setattr("detail", detail)?;
        value.setattr("message", &summary)?;
        value.setattr("summary", summary)?;
        Ok(exc)
    })
    .unwrap_or_else(|err| err)
}

fn input(message: &str) -> PyErr {
    error(analysis::AnalysisError::Input(message.into()))
}

pub(super) fn parse<T: DeserializeOwned>(data: &str) -> PyResult<T> {
    serde_json::from_str(data)
        .map_err(|_| input("Check the fields and values in the analysis record."))
}

pub(super) fn record<'py>(py: Python<'py>, value: &impl Serialize) -> PyResult<Bound<'py, PyDict>> {
    let encoded = serde_json::to_string(value).map_err(|_| input("Check the analysis record."))?;
    Ok(py
        .import("json")?
        .call_method1("loads", (encoded,))?
        .cast_into()?)
}

#[pyfunction]
fn _defaults(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let d = PyDict::new(py);
    for (name, path) in [
        ("transmission", analysis::FitPath::Transmission),
        ("counts", analysis::FitPath::Counts),
    ] {
        d.set_item(name, record(py, &defaults::fit(vec![], path))?)?;
    }
    d.set_item(
        "density",
        record(py, &defaults::density(defaults::INITIAL_DENSITY))?,
    )?;
    d.set_item(
        "free_temperature",
        record(py, &defaults::temperature(defaults::TEMPERATURE_K, true))?,
    )?;
    d.set_item(
        "baseline",
        defaults::normalization(true, true)
            .iter()
            .map(|p| record(py, p))
            .collect::<PyResult<Vec<_>>>()?,
    )?;
    d.set_item("moderator_units", analysis::calibration::MODERATOR_UNITS)?;
    d.set_item("moderator_grid", defaults::MODERATOR_GRID)?;
    d.set_item("table", defaults::TABLE_WIDTHS)?;
    d.set_item("gaussian", defaults::GAUSSIAN_WIDTHS)?;
    d.set_item("gaussian_input", defaults::GAUSSIAN_INPUT)?;
    d.set_item("moderator_input", defaults::MODERATOR_INPUT)?;
    d.set_item("detect_pixels", defaults::DETECT_PIXELS)?;
    d.set_item("calibration_note", analysis::CALIBRATION_NOTE)?;
    d.set_item("fitted", analysis::FITTED)?;
    d.set_item("unvisited", analysis::UNVISITED)?;
    let termination = PyDict::new(py);
    termination.set_item(analysis::STATISTICAL, "statistical")?;
    termination.set_item(analysis::STEP_SIZE, "step_size")?;
    termination.set_item(analysis::STATIONARY, "stationary")?;
    termination.set_item(analysis::ROUNDOFF, "roundoff")?;
    termination.set_item(analysis::SEARCH_STOP, "roundoff")?;
    d.set_item("roundoff_code", analysis::ROUNDOFF_CODE)?;
    d.set_item("termination", termination)?;
    d.set_item("regional", defaults::REGION_PARAMETERS)?;
    d.set_item("reference_ev", defaults::REFERENCE_ENERGY_EV)?;
    d.set_item("markdown", defaults::markdown())?;
    d.set_item("range", defaults::TOOL_ENERGY_RANGE)?;
    d.set_item("points", defaults::TOOL_GRID_POINTS)?;
    d.set_item("threshold", defaults::TRACE_THRESHOLD)?;
    d.set_item("incident", defaults::INCIDENT_COUNTS)?;
    Ok(d)
}

#[pyfunction]
fn _calibration_defaults<'py>(
    py: Python<'py>,
    settings: &str,
    geometry: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let settings = defaults::reference(parse(settings)?, parse(geometry)?).map_err(error)?;
    record(py, &settings)
}

#[pyfunction]
fn _energy_grid(low: f64, high: f64, n: usize, spacing: &str) -> PyResult<Vec<f64>> {
    let spacing = match spacing {
        "log" => analysis::Spacing::Log,
        "linear" => analysis::Spacing::Linear,
        _ => return Err(input("Choose log or linear energy spacing.")),
    };
    analysis::energy_grid(low, high, n, spacing).map_err(error)
}

fn cube(data: &Bound<'_, PyAny>, chunks: &Bound<'_, PyAny>) -> PyResult<ndarray::Array3<f64>> {
    if data.getattr("dtype")?.getattr("isnative")?.is_truthy()?
        && let Ok(a) = data.extract::<PyReadonlyArray3<f64>>()
    {
        return Ok(a.as_array().to_owned());
    }
    let shape: (usize, usize, usize) = data.getattr("shape")?.extract()?;
    let size: usize = data.getattr("size")?.extract()?;
    let mut values = Vec::with_capacity(size);
    for chunk in chunks.call1((data,))?.try_iter()? {
        let array = chunk?.extract::<PyReadonlyArray1<f64>>()?;
        values.extend_from_slice(array.as_slice()?);
    }
    ndarray::Array3::from_shape_vec(shape, values)
        .map_err(|_| input("Supply matching detector dimensions."))
}

#[pyclass(frozen)]
pub(super) struct _Dataset(pub(super) Dataset);

#[pymethods]
impl _Dataset {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        axis: &str,
        geometry: &str,
        values: &Bound<'_, PyAny>,
        open: Option<&Bound<'_, PyAny>>,
        sigma: Option<&Bound<'_, PyAny>>,
        unweighted: bool,
        declared: Option<PyReadonlyArray2<bool>>,
        saved: Option<PyReadonlyArray2<bool>>,
        charges: Option<(f64, f64)>,
        exposure: Option<f64>,
        flux: Option<Vec<(f64, f64)>>,
        centres: Option<Vec<f64>>,
        energies: Option<Vec<f64>>,
        detect: bool,
        chunks: &Bound<'_, PyAny>,
        endf_library: Option<&str>,
    ) -> PyResult<Self> {
        let axis: Axis = parse(axis)?;
        let geometry: Geometry = parse(geometry)?;
        let values = cube(values, chunks)?;
        let open = open.map(|v| cube(v, chunks)).transpose()?;
        let sigma = sigma.map(|v| cube(v, chunks)).transpose()?;
        let (bins, h, w) = values.dim();
        if bins == 0
            || h == 0
            || w == 0
            || open.as_ref().is_some_and(|o| o.dim() != values.dim())
            || sigma.as_ref().is_some_and(|s| s.dim() != values.dim())
        {
            return Err(input("Supply matching nonempty detector arrays."));
        }
        if axis.values.len() != bins + usize::from(axis.kind == SpectrumValueKind::BinEdges) {
            return Err(input(
                "Supply one centre per bin or one more edge than bins.",
            ));
        }
        if let Some(edges) = (axis.kind == SpectrumValueKind::BinEdges).then_some(&axis.values) {
            let check = |c: &[f64]| {
                c.len() == bins
                    && edges
                        .windows(2)
                        .zip(c)
                        .all(|(w, t)| *t > w[0].min(w[1]) && *t < w[0].max(w[1]))
            };
            let check_energy = if let Some(values) = energies {
                let a = Axis {
                    values,
                    unit: SpectrumUnit::EnergyEv,
                    kind: SpectrumValueKind::BinCenters,
                };
                check(
                    &a.detector_times(analysis::energy_scale(geometry, true).map_err(error)?)
                        .map_err(|e| error(e.into()))?,
                )
            } else {
                true
            };
            if centres.as_ref().is_some_and(|c| !check(c)) || !check_energy {
                return Err(input(
                    "Supply a centre inside each measured bin in frame order.",
                ));
            }
        }
        let declared = declared.map(|m| m.as_array().to_owned());
        if declared.as_ref().is_some_and(|m| m.dim() != (h, w)) {
            return Err(input("Check the detector mask dimensions."));
        }
        let detected = if detect {
            Some(analysis::detected_mask(&values, open.as_ref(), detect).map_err(error)?)
        } else {
            None
        };
        let saved = saved.map(|m| m.as_array().to_owned());
        if saved.as_ref().is_some_and(|m| m.dim() != (h, w)) {
            return Err(input("Check the detected mask dimensions."));
        }
        let (detected, _) = analysis::effective_pixel_mask(saved.as_ref(), detected.as_ref());
        let (pixel_mask, _) = analysis::effective_pixel_mask(declared.as_ref(), detected.as_ref());
        let measurement = match open {
            Some(open) => Measurement::Counts {
                sample: values.into(),
                open_beam: open.into(),
                exposure: analysis::resolve_exposure(charges, exposure).map_err(error)?,
            },
            None => Measurement::Transmission {
                values: values.into(),
                uncertainty: analysis::transmission_uncertainty(sigma.map(Into::into), unweighted)
                    .map_err(error)?,
            },
        };
        Ok(Self(Dataset {
            axis,
            geometry,
            measurement,
            pixel_mask,
            endf_library: endf_library
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|s| {
                    EndfLibrary::from_name(s)
                        .map_or_else(|| s.to_owned(), |lib| lib.name().to_owned())
                }),
            detected_count: detected
                .as_ref()
                .map_or(0, |m| m.iter().filter(|&&v| v).count()),
            incident_flux: flux,
        }))
    }

    #[getter]
    fn flight_path_m(&self) -> Option<f64> {
        self.0.geometry.flight_path_m
    }
    #[getter]
    fn endf_library(&self) -> Option<&str> {
        self.0.endf_library.as_deref()
    }
    #[getter]
    fn detected_count(&self) -> usize {
        self.0.detected_count
    }
    #[getter]
    fn exposure_source(&self) -> Option<&str> {
        match self.0.measurement {
            Measurement::Counts { exposure, .. } => Some(match exposure {
                analysis::Exposure::Override(_) => "explicit",
                analysis::Exposure::ProtonCharges { .. } => "charges",
            }),
            _ => None,
        }
    }

    fn energies(&self) -> PyResult<Vec<f64>> {
        let scale = analysis::energy_scale(
            self.0.geometry,
            self.0.axis.unit == SpectrumUnit::TofMicroseconds,
        )
        .map_err(error)?;
        analysis::display_energies(&self.0.axis, scale).map_err(error)
    }

    fn mask<'py>(&self, py: Python<'py>) -> Option<Bound<'py, numpy::PyArray2<bool>>> {
        self.0.pixel_mask.as_ref().map(|m| m.to_pyarray(py))
    }

    fn count_correlations(
        &self,
        py: Python<'_>,
        selection: &str,
        excluded: Vec<bool>,
    ) -> PyResult<Py<PyAny>> {
        let target = parse(selection)?;
        let report = py
            .detach(|| analysis::count_correlations(&self.0, &target, &excluded))
            .map_err(error)?;
        report.into_py_any(py)
    }

    fn spectrum<'py>(&self, py: Python<'py>, selection: &str) -> PyResult<Bound<'py, PyDict>> {
        let data = analysis::spectrum(&self.0, &parse(selection)?).map_err(error)?;
        let d = record(py, &data)?;
        d.set_item("uncertainty", data.uncertainty)?;
        Ok(d)
    }

    fn fit_observations(
        &self,
        py: Python<'_>,
        settings: &str,
        calibration: Option<PyCalibration>,
        selection: Option<&str>,
    ) -> PyResult<Py<PyAny>> {
        let (energies, data) = analysis::fit_observations(
            &self.0,
            &parse(settings)?,
            calibration.as_ref().map(|c| &c.inner),
            selection.map(parse).transpose()?.as_ref(),
        )
        .map_err(error)?;
        let observed = if let Some(data) = data {
            let d = record(py, &data)?;
            d.set_item("uncertainty", data.uncertainty)?;
            Some(d)
        } else {
            None
        };
        (energies, observed).into_py_any(py)
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        py: Python<'_>,
        mode: &str,
        selection: &str,
        data: Vec<PyResonanceData>,
        settings: &str,
        calibration: Option<PyCalibration>,
        progress: Option<Py<PyAny>>,
        excluded: Option<PyReadonlyArray3<bool>>,
        prediction: Option<(Vec<f64>, usize)>,
    ) -> PyResult<Py<PyAny>> {
        let settings: FitSettings = parse(settings)?;
        let mut libraries = std::collections::BTreeSet::new();
        let mut isotopes = Isotopes::new();
        for d in data {
            let key = (d.inner.isotope.z(), d.inner.isotope.a());
            if let Some(name) = d.endf_library()
                && settings
                    .spectrum
                    .groups
                    .iter()
                    .flat_map(|g| &g.members)
                    .any(|&(z, a, _)| (z, a) == key)
            {
                libraries.insert(name);
            }
            if let Some(previous) = isotopes.insert(key, d.inner.clone())
                && !std::sync::Arc::ptr_eq(&previous, &d.inner)
                && serde_json::to_vec(previous.as_ref())
                    .map_err(|_| input("Check the resonance data."))?
                    != serde_json::to_vec(d.inner.as_ref())
                        .map_err(|_| input("Check the resonance data."))?
            {
                return Err(input(&format!(
                    "Duplicate resonance data for Z={}, A={}.",
                    key.0, key.1
                )));
            }
        }
        let selection: Selection = parse(selection)?;
        let mut dataset = std::borrow::Cow::Borrowed(&self.0);
        if !libraries.is_empty() {
            let name = libraries.into_iter().collect::<Vec<_>>().join(", ");
            if dataset.endf_library.as_ref() != Some(&name) {
                dataset.to_mut().endf_library = Some(name);
            }
        }
        let dataset = dataset.as_ref();
        let cal = calibration.as_ref().map(|c| &c.inner);
        match mode {
            "fit" => {
                let result = py
                    .detach(|| {
                        super::core::with_progress(progress.as_ref(), |cb| {
                            analysis::fit(dataset, &selection, &isotopes, &settings, cal, cb)
                        })
                    })?
                    .map_err(error)?;
                warn_fit(py, &result.provenance)?;
                fit_record(py, &result)?.into_py_any(py)
            }
            "calibrate" | "foil" => {
                let result = py
                    .detach(|| {
                        super::core::with_progress(progress.as_ref(), |cb| {
                            if mode == "foil" {
                                analysis::calibration::calibrate_foil(
                                    dataset, &selection, &isotopes, &settings, cb,
                                )
                            } else {
                                analysis::calibrate(
                                    dataset, &selection, &isotopes, &settings, cal, cb,
                                )
                            }
                        })
                    })?
                    .map_err(error)?;
                if let Some(p) = &result.provenance {
                    warn_fit(py, p)?;
                }
                record(py, &result)?.into_py_any(py)
            }
            "predict" => {
                let (beam, level) =
                    prediction.ok_or_else(|| input("Supply a beam and refinement level."))?;
                let report = py
                    .detach(|| {
                        analysis::predict_bins(
                            dataset, &selection, &isotopes, &settings, cal, &beam, level,
                        )
                    })
                    .map_err(error)?;
                warn_fit(py, &report.provenance)?;
                (report.predicted, record(py, &report.provenance)?).into_py_any(py)
            }
            "map" => {
                let (_, h, w) = dataset.shape();
                let mask = analysis::region_mask((h, w), &selection, None).map_err(error)?;
                let excluded = excluded.map(|m| m.as_array().to_owned());
                let (map, analysis::RegionalFit { fit, held }) = py
                    .detach(|| {
                        super::core::with_progress(progress.as_ref(), |cb| {
                            analysis::map_with_region(
                                dataset,
                                &mask,
                                &isotopes,
                                &settings,
                                cal,
                                cb,
                                excluded.as_ref(),
                            )
                        })
                    })?
                    .map_err(error)?;
                warn_fit(py, &map.provenance)?;
                let d = planes(py, &map)?;
                let gaps = map.dropped_bins.iter().any(|&n| n > 0);
                let region = fit.as_ref().map(|f| fit_record(py, f)).transpose()?;
                d.set_item("region_fit", region)?;
                d.set_item("held_nuisance", held)?;
                d.set_item(
                    "_replay",
                    py.detach(|| Replay {
                        missing: match &dataset.measurement {
                            Measurement::Transmission {
                                values,
                                uncertainty,
                            } if gaps => {
                                let sigma = uncertainty.supplied();
                                pack(values.indexed_iter().map(|(p, &v)| {
                                    nereids_io::reduce::missing_transmission(
                                        v,
                                        sigma.map_or(1., |s| s[p]),
                                    )
                                }))
                            }
                            Measurement::Counts { open_beam, .. }
                                if gaps && settings.path == analysis::FitPath::Transmission =>
                            {
                                pack(open_beam.iter().map(|&beam| beam == 0.))
                            }
                            _ => Vec::new(),
                        },
                        excluded: excluded
                            .as_ref()
                            .map(|m| pack(m.iter().copied()))
                            .unwrap_or_default(),
                        isotopes,
                        map,
                    }),
                )?;
                d.into_py_any(py)
            }
            _ => Err(input("Choose a supported analysis operation.")),
        }
    }
}

fn planes<'py>(py: Python<'py>, map: &analysis::MapReport) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("provenance", record(py, &map.provenance)?)?;
    d.set_item("region_warning", &map.region_warning)?;
    d.set_item("complete", map.complete)?;
    d.set_item("threads_used", map.threads_used)?;
    d.set_item("unweighted", map.unweighted)?;
    d.set_item("names", &map.names)?;
    d.set_item("status_counts", &map.status_counts)?;
    d.set_item("domain_excluded", &map.domain_excluded)?;
    let fraction = map
        .max_pre_origin_fraction
        .as_ref()
        .map(|m| m.to_pyarray(py));
    d.set_item("max_pre_origin_fraction", fraction)?;
    if map.provenance.settings.path == analysis::FitPath::Counts {
        let (half, _) = analysis::counts_statistic_maps(map);
        d.set_item("half_deviance", half.to_pyarray(py))?;
    }
    macro_rules! planes {
        ($($key:ident),*) => {$(
            d.set_item(stringify!($key),map.$key.to_pyarray(py))?;
        )*};
    }
    planes!(
        status,
        statistic,
        degrees_of_freedom,
        iterations,
        refinement_level,
        uniform_fallback_bins,
        termination,
        max_shift,
        reference_ev,
        dropped_bins
    );
    let estimates = PyDict::new(py);
    for (name, plane) in &map.estimates {
        let fields = PyDict::new(py);
        fields.set_item("value", plane.value.to_pyarray(py))?;
        fields.set_item("standard_error", plane.standard_error.to_pyarray(py))?;
        fields.set_item("bound", plane.bound.to_pyarray(py))?;
        let limit = map.at_limit(name).unwrap();
        fields.set_item("at_limit", numpy::PyArray2::from_owned_array(py, limit))?;
        fields.set_item("determined", plane.determined.to_pyarray(py))?;
        estimates.set_item(name, fields)?;
    }
    d.set_item("estimates", estimates)?;
    Ok(d)
}

fn fit_record<'py>(py: Python<'py>, fit: &analysis::FitReport) -> PyResult<Bound<'py, PyDict>> {
    let d = record(py, fit)?;
    let grid = analysis::fitted_energies(fit).map_err(error)?;
    d.set_item("energies_ev", grid.to_pyarray(py))?;
    d.set_item("_reduced", fit.statistic.reduced(fit.degrees_of_freedom))?;
    Ok(d)
}

fn pack(flags: impl ExactSizeIterator<Item = bool>) -> Vec<u8> {
    let n = flags.len();
    let mut bits = Vec::new();
    for (i, flag) in flags.enumerate() {
        if flag {
            if bits.is_empty() {
                bits.resize(n.div_ceil(8), 0);
            }
            bits[i / 8] |= 1 << (i % 8);
        }
    }
    bits
}

#[pyclass(frozen)]
struct Replay {
    missing: Vec<u8>,
    isotopes: Isotopes,
    map: analysis::MapReport,
    excluded: Vec<u8>,
}

#[pymethods]
impl Replay {
    fn pixel<'py>(
        &self,
        py: Python<'py>,
        row: usize,
        column: usize,
        dataset: Option<&_Dataset>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let unpack = |bits: &[u8]| {
            let shape = self.map.status.dim();
            if bits.is_empty() || row >= shape.0 || column >= shape.1 {
                return None;
            }
            let data = (0..self.map.domain_excluded.len())
                .map(|j| {
                    let i = (j * shape.0 + row) * shape.1 + column;
                    bits[i / 8] & (1 << (i % 8)) != 0
                })
                .collect::<Vec<_>>();
            Some(data)
        };
        let report = py
            .detach(|| {
                analysis::predict_pixel_with_exclusions(
                    dataset.map(|d| &d.0),
                    &self.isotopes,
                    &self.map,
                    row,
                    column,
                    unpack(&self.excluded).as_deref(),
                    unpack(&self.missing).as_deref(),
                )
            })
            .map_err(error)?;
        fit_record(py, &report)
    }
}

#[pyfunction]
fn _project_inputs<'py>(py: Python<'py>, path: &str) -> PyResult<Bound<'py, PyDict>> {
    let project = py
        .detach(|| analysis::load_project(std::path::Path::new(path)))
        .map_err(error)?;
    let out = PyDict::new(py);
    let name = project.endf_library.as_str();
    let library = super::core::parse_library_name((!name.is_empty()).then_some(name))?;
    out.set_item("endf_library", library.name())?;
    out.set_item("transmission", record(py, &project.transmission)?)?;
    out.set_item("counts", record(py, &project.counts)?)?;
    out.set_item(
        "isotopes",
        project
            .endf_cache
            .into_iter()
            .map(|(_, data)| PyResonanceData {
                inner: data.into(),
                library: Some(library),
            })
            .collect::<Vec<_>>(),
    )?;
    out.set_item(
        "sample",
        project
            .sample_data
            .map(|v| numpy::PyArray3::from_owned_array(py, std::sync::Arc::unwrap_or_clone(v))),
    )?;
    out.set_item(
        "open",
        project
            .open_beam_data
            .map(|v| numpy::PyArray3::from_owned_array(py, std::sync::Arc::unwrap_or_clone(v))),
    )?;
    out.set_item("edges", project.measured_edges_us)?;
    out.set_item(
        "charges",
        (project.proton_charge_sample, project.proton_charge_ob),
    )?;
    out.set_item("ratio", project.counts_charge_ratio_override)?;
    let scale = project.calibration.as_ref();
    out.set_item("time", scale.map_or(project.delay_us, |c| c.time_zero_us))?;
    out.set_item(
        "path",
        scale.map_or(project.flight_path_m, |c| c.flight_path_m),
    )?;
    Ok(out)
}

#[pyfunction]
fn _compare_libraries<'py>(
    py: Python<'py>,
    provenance: &str,
    retained: Vec<bool>,
    temperature_k: f64,
    time_zero_us: Option<f64>,
    flight_path_m: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let p = parse(provenance)?;
    let report: analysis::comparison::LibraryComparison = py
        .detach(move || {
            analysis::comparison::compare_libraries(
                &p,
                &retained,
                temperature_k,
                time_zero_us,
                flight_path_m,
            )
        })
        .map_err(error)?;
    warn_scattering(py, report.scattering_limit.as_ref())?;
    record(py, &report)
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(_compare_libraries, m)?)?;
    m.add("AnalysisError", m.py().get_type::<AnalysisError>())?;
    m.add_class::<_Dataset>()?;
    m.add_function(wrap_pyfunction!(_project_inputs, m)?)?;
    m.add_function(wrap_pyfunction!(_defaults, m)?)?;
    m.add_function(wrap_pyfunction!(_calibration_defaults, m)?)?;
    m.add_function(wrap_pyfunction!(_energy_grid, m)?)
}

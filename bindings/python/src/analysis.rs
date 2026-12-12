use super::{PyResolution, PyResonanceData, physics::PyCalibration};
use analysis::{
    Axis, Dataset, FitSettings, Geometry, Isotopes, Measurement, Selection, SpectrumUnit,
    SpectrumValueKind, defaults,
};
use nereids_analysis as analysis;
use numpy::{PyReadonlyArray2, PyReadonlyArray3, ToPyArray};
use pyo3::{IntoPyObjectExt, exceptions::PyValueError, prelude::*, types::PyDict};
use serde::{Serialize, de::DeserializeOwned};

pyo3::create_exception!(nereids, AnalysisError, PyValueError);

pub(super) fn error(e: analysis::AnalysisError) -> PyErr {
    Python::attach(|py| {
        let exc = AnalysisError::new_err(e.to_string());
        let value = exc.value(py);
        let details = || -> PyResult<()> {
            if matches!(e, analysis::AnalysisError::Cancelled) {
                value.setattr("kind", "Cancelled")?;
            } else {
                for (kind, fields) in record(py, &e)? {
                    value.setattr("kind", kind)?;
                    if let Ok(fields) = fields.cast::<PyDict>() {
                        value
                            .getattr("__dict__")?
                            .call_method1("update", (fields,))?;
                    }
                }
            }
            value.setattr("message", e.to_string())
        };
        details().err().unwrap_or(exc)
    })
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
    d.set_item(
        "table",
        defaults::table_calibration()
            .iter()
            .map(|p| record(py, p))
            .collect::<PyResult<Vec<_>>>()?,
    )?;
    d.set_item("gaussian", defaults::GAUSSIAN_WIDTHS)?;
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
fn _calibration_defaults(
    py: Python<'_>,
    time: f64,
    path: f64,
    widths: [f64; 3],
) -> PyResult<Vec<Bound<'_, PyDict>>> {
    let (time, path) = defaults::calibration(time, path);
    [time, path]
        .into_iter()
        .chain(defaults::gaussian_calibration(
            widths[0], widths[1], widths[2],
        ))
        .map(|p| record(py, &p))
        .collect()
}

#[pyfunction]
fn _resolution(py: Python<'_>, resolution: PyResolution) -> PyResult<Bound<'_, PyDict>> {
    record(
        py,
        &analysis::calibration::save_resolution(&resolution.into()),
    )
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

#[pyclass(frozen)]
struct _Dataset(Dataset);

#[pymethods]
impl _Dataset {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        axis: &str,
        geometry: &str,
        values: PyReadonlyArray3<f64>,
        open: Option<PyReadonlyArray3<f64>>,
        sigma: Option<PyReadonlyArray3<f64>>,
        unweighted: bool,
        declared: Option<PyReadonlyArray2<bool>>,
        saved: Option<PyReadonlyArray2<bool>>,
        charges: Option<(f64, f64)>,
        exposure: Option<f64>,
        flux: Option<Vec<(f64, f64)>>,
        centres: Option<Vec<f64>>,
        energies: Option<Vec<f64>>,
        detect: bool,
    ) -> PyResult<Self> {
        let axis: Axis = parse(axis)?;
        let geometry: Geometry = parse(geometry)?;
        let values = values.as_array().to_owned();
        let open = open.map(|v| v.as_array().to_owned());
        let (bins, h, w) = values.dim();
        if bins == 0
            || h == 0
            || w == 0
            || open.as_ref().is_some_and(|o| o.dim() != values.dim())
            || sigma
                .as_ref()
                .is_some_and(|s| s.as_array().dim() != values.dim())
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
            Some(analysis::detected_mask(&values, open.as_ref()).map_err(error)?)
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
                exposure: analysis::resolve_exposure(charges, exposure),
            },
            None => Measurement::Transmission {
                values: values.into(),
                uncertainty: analysis::transmission_uncertainty(
                    sigma.map(|s| s.as_array().to_owned().into()),
                    unweighted,
                )
                .map_err(error)?,
            },
        };
        Ok(Self(Dataset {
            axis,
            geometry,
            measurement,
            pixel_mask,
            incident_flux: flux,
        }))
    }

    fn energies(&self) -> PyResult<Vec<f64>> {
        let scale = analysis::energy_scale(
            self.0.geometry,
            self.0.axis.unit == SpectrumUnit::TofMicroseconds,
        )
        .map_err(error)?;
        self.0.axis.energies(scale).map_err(|e| error(e.into()))
    }

    fn mask<'py>(&self, py: Python<'py>) -> Option<Bound<'py, numpy::PyArray2<bool>>> {
        self.0.pixel_mask.as_ref().map(|m| m.to_pyarray(py))
    }

    fn spectrum<'py>(&self, py: Python<'py>, selection: &str) -> PyResult<Bound<'py, PyDict>> {
        let data = analysis::spectrum(&self.0, &parse(selection)?).map_err(error)?;
        let d = record(py, &data)?;
        d.set_item("uncertainty", data.uncertainty)?;
        Ok(d)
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
    ) -> PyResult<Py<PyAny>> {
        let dataset = &self.0;
        let isotopes = data
            .into_iter()
            .map(|d| ((d.inner.isotope.z(), d.inner.isotope.a()), d.inner))
            .collect::<Isotopes>();
        let selection: Selection = parse(selection)?;
        let settings: FitSettings = parse(settings)?;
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
                let fields = record(py, &result)?;
                fields.set_item(
                    "_reduced",
                    result.statistic.reduced(result.degrees_of_freedom),
                )?;
                fields.into_py_any(py)
            }
            "calibrate" => {
                let result = py
                    .detach(|| {
                        super::core::with_progress(progress.as_ref(), |cb| {
                            analysis::calibrate(dataset, &selection, &isotopes, &settings, cal, cb)
                        })
                    })?
                    .map_err(error)?;
                record(py, &result)?.into_py_any(py)
            }
            "open" => py
                .detach(|| analysis::open_beam_shape(dataset, &selection, &settings, cal))
                .map_err(error)?
                .into_py_any(py),
            "map" => {
                let (_, h, w) = dataset.shape();
                let mask = analysis::region_mask((h, w), &selection, None).map_err(error)?;
                let excluded = excluded.map(|m| m.as_array().to_owned());
                let (map, region) = py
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
                let d = planes(py, &map)?;
                d.set_item(
                    "region_fit",
                    region.as_ref().map(|f| record(py, f)).transpose()?,
                )?;
                d.set_item(
                    "_replay",
                    Replay {
                        dataset: dataset.clone(),
                        excluded,
                        isotopes,
                        map,
                    },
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
    d.set_item("complete", map.complete)?;
    d.set_item("unweighted", map.unweighted)?;
    d.set_item("names", &map.names)?;
    d.set_item("status_counts", &map.status_counts)?;
    d.set_item("domain_excluded", &map.domain_excluded)?;
    d.set_item("shared_beam", &map.shared_beam)?;
    d.set_item(
        "max_pre_origin_fraction",
        map.max_pre_origin_fraction
            .as_ref()
            .map(|m| m.to_pyarray(py)),
    )?;
    if map.provenance.settings.path == analysis::FitPath::Counts {
        d.set_item(
            "half_deviance",
            analysis::counts_statistic_maps(map).0.to_pyarray(py),
        )?;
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
        fields.set_item("determined", plane.determined.to_pyarray(py))?;
        estimates.set_item(name, fields)?;
    }
    d.set_item("estimates", estimates)?;
    Ok(d)
}

#[pyclass(frozen)]
struct Replay {
    dataset: Dataset,
    isotopes: Isotopes,
    map: analysis::MapReport,
    excluded: Option<ndarray::Array3<bool>>,
}

#[pymethods]
impl Replay {
    fn pixel<'py>(
        &self,
        py: Python<'py>,
        row: usize,
        column: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let report = py
            .detach(|| {
                analysis::predict_pixel_with_exclusions(
                    &self.dataset,
                    &self.isotopes,
                    &self.map,
                    row,
                    column,
                    self.excluded.as_ref(),
                )
            })
            .map_err(error)?;
        record(py, &report)
    }
}

#[pyfunction]
fn _project_inputs<'py>(py: Python<'py>, path: &str) -> PyResult<Bound<'py, PyDict>> {
    let project = py
        .detach(|| analysis::load_project(std::path::Path::new(path)))
        .map_err(error)?;
    let out = PyDict::new(py);
    out.set_item("transmission", record(py, &project.transmission)?)?;
    out.set_item("counts", record(py, &project.counts)?)?;
    out.set_item(
        "isotopes",
        project
            .endf_cache
            .into_iter()
            .map(|(_, data)| PyResonanceData { inner: data.into() })
            .collect::<Vec<_>>(),
    )?;
    out.set_item(
        "sample",
        project
            .sample_data
            .map(|v| numpy::PyArray3::from_owned_array(py, v)),
    )?;
    out.set_item(
        "open",
        project
            .open_beam_data
            .map(|v| numpy::PyArray3::from_owned_array(py, v)),
    )?;
    out.set_item("edges", project.measured_edges_us)?;
    out.set_item(
        "charges",
        (project.proton_charge_sample, project.proton_charge_ob),
    )?;
    out.set_item("ratio", project.counts_charge_ratio_override)?;
    out.set_item("time", project.delay_us)?;
    out.set_item("path", project.flight_path_m)?;
    Ok(out)
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("AnalysisError", m.py().get_type::<AnalysisError>())?;
    m.add_class::<_Dataset>()?;
    m.add_function(wrap_pyfunction!(_project_inputs, m)?)?;
    m.add_function(wrap_pyfunction!(_defaults, m)?)?;
    m.add_function(wrap_pyfunction!(_calibration_defaults, m)?)?;
    m.add_function(wrap_pyfunction!(_resolution, m)?)?;
    m.add_function(wrap_pyfunction!(_energy_grid, m)?)
}

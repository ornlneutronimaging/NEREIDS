use super::core::{Limits, members};
use super::physics::{GridSpec, PyCalibration, grid};
use super::{PyIsotopeGroup, PyResolution, PyResonanceData};
use nereids_counts::{
    Beam, Calibration, CalibrationKernel, CountsConfig, CountsCube, CountsData, CountsError,
    CountsFit, CountsGroup, EnergyScale, GaussianParams, Parameter, Reference, Resolution,
    calibrate_counts_with_control, fit_counts_with_control, map_counts,
};
use numpy::PyReadonlyArray2;
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pyo3::create_exception!(nereids, CountsFitError, PyValueError);

pyo3::create_exception!(nereids, CountsPreOriginLimitError, CountsFitError);

fn bound_names(active_bounds: &[Option<nereids_counts::ActiveBound>]) -> Vec<&'static str> {
    active_bounds
        .iter()
        .map(|b| match b {
            Some(nereids_counts::ActiveBound::Lower) => "lower",
            Some(nereids_counts::ActiveBound::Upper) => "upper",
            Some(nereids_counts::ActiveBound::Both) => "fixed",
            None => "free",
        })
        .collect()
}

fn error(e: CountsError) -> PyErr {
    if matches!(e, CountsError::PreOriginLimit(_)) {
        return CountsPreOriginLimitError::new_err(e.to_string());
    }
    let message = e.to_string();
    if let CountsError::InvalidBin {
        arm,
        bin,
        time_us,
        quantity,
        value,
    } = &e
    {
        return Python::attach(|py| -> PyResult<PyErr> {
            let err = CountsFitError::new_err(message);
            let exc = err.value(py);
            exc.setattr("arm", *arm)?;
            exc.setattr("bin", *bin)?;
            exc.setattr("time_us", *time_us)?;
            exc.setattr("quantity", quantity)?;
            exc.setattr("value", *value)?;
            Ok(err)
        })
        .unwrap_or_else(|err| err);
    }
    let no_progress = matches!(e, CountsError::NoProgress(_));
    let omission = match &e {
        CountsError::OmissionLimit {
            fraction, limit, ..
        } => Some((*fraction, *limit)),
        _ => None,
    };
    let (CountsError::IterationLimit(state)
    | CountsError::NoProgress(state)
    | CountsError::OmissionLimit { state, .. }) = e
    else {
        let err = CountsFitError::new_err(message);
        if let CountsError::GridNotConverged { max_grid_shift } = e {
            return Python::attach(|py| {
                err.value(py)
                    .setattr("max_grid_shift", max_grid_shift)
                    .map(|()| err)
            })
            .unwrap_or_else(|e| e);
        }
        return err;
    };
    let bounds = bound_names(&state.active_bounds);
    let names = |indices: &[usize]| {
        indices
            .iter()
            .map(|&i| state.parameter_names[i].clone())
            .collect::<Vec<_>>()
    };
    let moving = names(&state.moving);
    let insensitive = names(&state.insensitive);
    Python::attach(|py| -> PyResult<PyErr> {
        let class = py
            .import("nereids.solver_errors")?
            .getattr("CountsDidNotConverge")?;
        let error = PyErr::from_value(class.call1((message,))?);
        if let Some(invalid) = state.last_invalid {
            error.set_cause(py, Some(self::error(*invalid)));
        }
        let value = error.value(py);
        if let Some((fraction, limit)) = omission {
            value.setattr("max_pre_origin_fraction", fraction)?;
            value.setattr("pre_origin_limit", limit)?;
        }
        value.setattr("parameters", state.parameters)?;
        value.setattr("parameter_names", state.parameter_names)?;
        value.setattr("active_bounds", bounds)?;
        value.setattr("moving", moving)?;
        value.setattr("statistic", state.deviance)?;
        value.setattr("iterations", state.iterations)?;
        value.setattr("cancelled", state.cancelled)?;
        value.setattr("refinement_level", state.refinement_level)?;
        value.setattr("no_progress", no_progress)?;
        value.setattr("insensitive", insensitive)?;
        Ok(error)
    })
    .unwrap_or_else(|e| e)
}

type ReferenceSpec = (Limits, Limits, String, Vec<Limits>, Option<GridSpec>, f64);

fn parameter((initial, lower, upper): Limits) -> Parameter {
    Parameter {
        initial,
        lower,
        upper,
    }
}

/// Poisson fit estimates, uncertainties and expected counts in acquisition order.
#[pyclass(name = "CountsFit", get_all, frozen)]
struct PyCountsFit {
    fitted_calibration: Option<PyCalibration>,
    undetermined: Vec<String>,
    max_pre_origin_fraction: f64,
    refinement_level: usize,
    max_grid_shift: Option<f64>,
    beam_shape_held: bool,
    expected_open: Vec<f64>,
    expected_sample: Vec<f64>,
    densities: Vec<f64>,
    uncertainties: Vec<Option<f64>>,
    temperature_k: f64,
    temperature_uncertainty: Option<f64>,
    beam_coefficients: Vec<f64>,
    beam_knots_us: Vec<f64>,
    normalization: [f64; 3],
    reference_energy_ev: f64,
    fitted_background: [Option<f64>; 2],
    covariance: Vec<Vec<f64>>,
    roles: Vec<String>,
    statistic: f64,
    half_deviance: f64,
    degrees_of_freedom: usize,
    active_bounds: Vec<&'static str>,
    iterations: usize,
}

impl From<CountsFit> for PyCountsFit {
    fn from(f: CountsFit) -> Self {
        Self {
            undetermined: f
                .fitted_calibration
                .as_ref()
                .into_iter()
                .flat_map(|c| c.covariance_roles.iter().zip(&c.active_bounds))
                .filter_map(|(role, bound)| {
                    (*bound == Some(nereids_physics::calibration::CalibrationBound::Undetermined))
                        .then(|| role.to_string())
                })
                .collect(),
            fitted_calibration: f.fitted_calibration.map(|inner| PyCalibration { inner }),
            max_pre_origin_fraction: f.max_pre_origin_fraction,
            beam_shape_held: f.beam_shape_held,
            expected_open: f.expected_open,
            expected_sample: f.expected_sample,
            densities: f.densities,
            uncertainties: f.density_errors,
            temperature_k: f.temperature_k,
            temperature_uncertainty: f.temperature_error,
            beam_coefficients: f.beam_shape.coefficients,
            beam_knots_us: f.beam_shape.knots_us,
            normalization: f.normalization,
            reference_energy_ev: f.reference_energy_ev,
            fitted_background: f.fitted_background,
            roles: f.parameter_names,
            covariance: f
                .covariance
                .into_iter()
                .map(|row| row.into_iter().map(|v| v.unwrap_or(f64::NAN)).collect())
                .collect(),
            statistic: 2. * f.half_deviance,
            half_deviance: f.half_deviance,
            degrees_of_freedom: f.degrees_of_freedom,
            active_bounds: bound_names(&f.active_bounds),
            iterations: f.iterations,
            refinement_level: f.refinement_level,
            max_grid_shift: f.max_grid_shift,
        }
    }
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature=(mode, sample, open, edges, exposure, excluded, backgrounds, scales, isotopes, groups, densities, temperature, shape, interior_knots, nodes_per_bin, max_iterations, normalization, reference_energy_ev, shared_beam_shape, t0_us, flight_path_m, delta_t_us, delta_l_m, delta_e_us, resolution, fit_energy_range, calibration, reference, progress, keep_map_spectra, pre_origin_limit=1e-6, moderator=None, prediction=None))]
fn _counts(
    py: Python<'_>,
    mode: &str,
    sample: PyReadonlyArray2<u64>,
    open: PyReadonlyArray2<u64>,
    edges: Vec<f64>,
    exposure: f64,
    excluded: Option<Vec<bool>>,
    backgrounds: [Option<Vec<f64>>; 2],
    scales: [Limits; 2],
    isotopes: Option<Vec<PyResonanceData>>,
    groups: Option<Vec<PyIsotopeGroup>>,
    densities: Vec<Limits>,
    temperature: Limits,
    shape: Option<(Vec<f64>, Vec<f64>)>,
    interior_knots: usize,
    nodes_per_bin: usize,
    max_iterations: usize,
    normalization: [Limits; 3],
    reference_energy_ev: Option<f64>,
    shared_beam_shape: bool,
    t0_us: f64,
    flight_path_m: Option<f64>,
    delta_t_us: Option<f64>,
    delta_l_m: Option<f64>,
    delta_e_us: Option<f64>,
    resolution: Option<PyResolution>,
    fit_energy_range: Option<(f64, f64)>,
    calibration: Option<PyCalibration>,
    reference: Option<ReferenceSpec>,
    progress: Option<Py<PyAny>>,
    keep_map_spectra: bool,
    pre_origin_limit: f64,
    moderator: Option<(GridSpec, [Limits; 6])>,
    prediction: Option<(Vec<f64>, usize)>,
) -> PyResult<Py<PyAny>> {
    let single = mode != "map";
    let table = match &resolution {
        Some(PyResolution::Tabulated(t)) => Some(t.inner.clone()),
        _ => None,
    };
    let calibration = if let Some(c) = calibration {
        c.inner
    } else {
        let resolution: Resolution = match resolution {
            Some(r)
                if [flight_path_m, delta_t_us, delta_l_m, delta_e_us]
                    .iter()
                    .all(Option::is_none) =>
            {
                r.into()
            }
            Some(_) => {
                return Err(CountsFitError::new_err(
                    "provide a resolution object or Gaussian parameters",
                ));
            }
            None => Resolution::Gaussian(
                GaussianParams::new(
                    flight_path_m.ok_or_else(|| {
                        CountsFitError::new_err("counts calibration requires flight_path_m")
                    })?,
                    delta_t_us.unwrap_or(0.0),
                    delta_l_m.unwrap_or(0.0),
                    delta_e_us.unwrap_or(0.0),
                )
                .map_err(|e| CountsFitError::new_err(e.to_string()))?,
            ),
        };
        let energy_scale = EnergyScale {
            t0_us,
            flight_path_m: resolution.flight_path_m(),
        };
        Calibration::new(energy_scale, resolution)
    };
    let energy_scale = reference
        .as_ref()
        .map_or(calibration.energy_scale, |(t0, path, ..)| EnergyScale {
            t0_us: t0.0,
            flight_path_m: path.0,
        });
    let members = members(isotopes, groups)?;
    if members.len() != densities.len() {
        return Err(CountsFitError::new_err(
            "one density per component is required",
        ));
    }
    let config = CountsConfig {
        moderator: moderator.map(|(g, shape)| {
            nereids_physics::resolution::Moderator::new(grid(g), shape.map(parameter))
        }),
        pre_origin_limit,
        groups: members
            .into_iter()
            .zip(densities)
            .map(|(members, p)| CountsGroup {
                members,
                density: parameter(p),
            })
            .collect(),
        temperature: parameter(temperature),
        beam: shape.map_or(Beam::Free, |(knots_us, coefficients)| {
            Beam::FixedShape(nereids_counts::BeamShape {
                knots_us,
                coefficients,
            })
        }),
        interior_knots,
        nodes_per_bin,
        max_iterations,
        normalization: normalization.map(parameter),
        reference_energy_ev,
        background_scales: scales.map(parameter),
        shared_beam_shape,
        keep_map_spectra,
    };
    if edges.is_empty() {
        return Err(error(CountsError::EdgesRequired));
    }
    let mut excluded = excluded.unwrap_or_else(|| vec![false; edges.len() - 1]);
    if excluded.len() != edges.len() - 1 {
        return Err(CountsFitError::new_err(
            "one exclusion flag per measured bin is required",
        ));
    }
    if let Some((lo, hi)) = fit_energy_range {
        if !lo.is_finite() || !hi.is_finite() || lo <= 0.0 || lo > hi {
            return Err(CountsFitError::new_err("invalid fit energy range"));
        }
        for (masked, bin) in excluded.iter_mut().zip(edges.windows(2)) {
            let energy = energy_scale.energy_ev(bin[0].midpoint(bin[1]));
            *masked |= !(lo..=hi).contains(&energy);
        }
    }
    let sample = sample.as_array();
    let open = open.as_array();
    if sample.dim() != open.dim() || (single && sample.nrows() != 1) {
        return Err(CountsFitError::new_err("inconsistent region counts"));
    }
    let edges: std::sync::Arc<[f64]> = edges.into();
    let excluded: std::sync::Arc<[bool]> = excluded.into();
    let backgrounds = backgrounds.map(|shape| shape.map(std::sync::Arc::<[f64]>::from));
    let cube = CountsCube {
        regions: sample
            .rows()
            .into_iter()
            .zip(open.rows())
            .map(|(sample, open)| CountsData {
                bin_edges_us: edges.clone(),
                sample: if mode == "open" {
                    Vec::new()
                } else {
                    sample.to_vec()
                },
                open: open.to_vec(),
                exposure_ratio: exposure,
                background: backgrounds.clone(),
                excluded: Some(excluded.clone()),
            })
            .collect(),
    };
    if mode == "predict" {
        let (beam, level) = prediction
            .ok_or_else(|| CountsFitError::new_err("supply beam coefficients and a grid level"))?;
        let region = cube
            .regions
            .first()
            .ok_or_else(|| CountsFitError::new_err("supply one reference spectrum"))?;
        return py
            .detach(|| {
                nereids_counts::predict_counts_at_level(region, &calibration, &config, &beam, level)
            })
            .map_err(error)?
            .into_py_any(py);
    }
    if mode == "open" {
        let total = cube.regions.into_iter().next().unwrap();
        let shape = py
            .detach(|| {
                super::core::with_fit_progress(
                    config.max_iterations,
                    progress.as_ref(),
                    |control| {
                        nereids_counts::fit_open_beam_shape_with_control(
                            total,
                            &calibration,
                            &config,
                            control,
                        )
                    },
                )
            })?
            .map_err(error)?
            .beam_shape;
        let record = pyo3::types::PyDict::new(py);
        record.set_item("knots_us", shape.knots_us)?;
        record.set_item("coefficients", shape.coefficients)?;
        return record.into_py_any(py);
    }
    if let Some((t0, path, family, shape, synthesis, reference_ev)) = reference {
        if !single {
            return Err(CountsFitError::new_err(
                "calibration needs one reference spectrum",
            ));
        }
        let shape: Vec<_> = shape.into_iter().map(parameter).collect();
        let bad_shape = |_| CountsFitError::new_err("wrong number of calibration shape parameters");
        let kernel = match family.as_str() {
            "fixed" => CalibrationKernel::Fixed(calibration.resolution.clone()),
            "gaussian" => CalibrationKernel::Gaussian(shape.try_into().map_err(bad_shape)?),
            "tabulated" => CalibrationKernel::Tabulated {
                table: table.ok_or_else(|| {
                    CountsFitError::new_err("tabulated calibration requires a table")
                })?,
                reference_ev,
                widths: shape.try_into().map_err(bad_shape)?,
            },
            "moderator" => {
                CalibrationKernel::Moderator(nereids_physics::resolution::Moderator::new(
                    grid(synthesis.ok_or_else(|| {
                        CountsFitError::new_err("moderator requires synthesis grid")
                    })?),
                    shape.try_into().map_err(bad_shape)?,
                ))
            }
            _ => return Err(CountsFitError::new_err("unknown calibration family")),
        };
        let reference = Reference {
            composition: config.groups.clone(),
            temperature_k: temperature.0,
            t0_us: parameter(t0),
            flight_path_m: parameter(path),
            kernel,
        };
        let (inner, stats) = py
            .detach(|| {
                super::core::with_fit_progress(
                    config.max_iterations,
                    progress.as_ref(),
                    |control| {
                        calibrate_counts_with_control(
                            &cube.regions[0],
                            &reference,
                            &config,
                            control,
                        )
                    },
                )
            })?
            .map_err(error)?;
        return super::transmission::calibration_result(py, (inner, stats));
    }
    if single {
        let fit = py
            .detach(|| {
                super::core::with_fit_progress(
                    config.max_iterations,
                    progress.as_ref(),
                    |control| {
                        fit_counts_with_control(&cube.regions[0], &calibration, &config, control)
                    },
                )
            })?
            .map_err(error)?;
        return vec![(PyCountsFit::from(fit), Option::<String>::None)].into_py_any(py);
    }
    let map = py
        .detach(|| {
            super::core::with_progress(progress.as_ref(), |cancel| {
                map_counts(&cube, &calibration, &config, cancel)
            })
        })?
        .map_err(error)?;
    let fits: Vec<_> = map
        .fits
        .into_iter()
        .map(|r| match r {
            Ok(f) => (Some(PyCountsFit::from(f)), None),
            Err(e) => (None, Some(error(e).into_value(py))),
        })
        .collect();
    (fits, map.complete).into_py_any(py)
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCountsFit>()?;
    m.add(
        "CountsPreOriginLimitError",
        m.py().get_type::<CountsPreOriginLimitError>(),
    )?;
    m.add("CountsFitError", m.py().get_type::<CountsFitError>())?;
    m.add_function(wrap_pyfunction!(_counts, m)?)
}

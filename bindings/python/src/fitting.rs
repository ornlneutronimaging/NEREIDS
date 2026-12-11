use super::{PyIsotopeGroup, PyResolution, PyResonanceData, PyTabulatedResolution};
use nereids_core::units::EnergyScale;
use nereids_endf::resonance::ResonanceData;
use nereids_physics::calibration::Calibration;
use nereids_physics::resolution::ikeda_carpenter::{
    EnergyLaw, IkedaCarpenter, IkedaCarpenterParams, SynthesisGrid,
};
use nereids_physics::resolution::{GaussianParams, Resolution, TabulatedResolution};
use nereids_transmission::fit::*;
use nereids_transmission::{Instrument, Layout, Normalization, Parameter, Role};
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::sync::Arc;

pub(super) type Limits = (f64, f64, f64);
type Group = Vec<(Arc<ResonanceData>, f64)>;

pub(super) fn members(
    isotopes: Option<Vec<PyResonanceData>>,
    groups: Option<Vec<PyIsotopeGroup>>,
) -> PyResult<Vec<Group>> {
    match (isotopes, groups) {
        (Some(isotopes), None) => Ok(isotopes.into_iter().map(|i| vec![(i.inner, 1.)]).collect()),
        (None, Some(groups)) => groups
            .into_iter()
            .map(|g| {
                g.resonance_data
                    .into_iter()
                    .zip(g.inner.members())
                    .map(|(data, (_, f))| {
                        Ok((
                            data.ok_or_else(|| {
                                PyValueError::new_err("load every isotope group member")
                            })?,
                            *f,
                        ))
                    })
                    .collect()
            })
            .collect(),
        _ => Err(PyValueError::new_err("provide isotopes or groups")),
    }
}

fn parameter((start, lower, upper): Limits) -> PyResult<Parameter> {
    if !start.is_finite() || !(lower <= start && start <= upper) {
        return Err(PyValueError::new_err(
            "parameter must have a finite initial value within bounds",
        ));
    }
    Ok(if lower == upper {
        Parameter::Fixed(start)
    } else {
        Parameter::Free {
            start,
            lower,
            upper,
        }
    })
}

fn parameters<const N: usize>(values: Vec<Limits>) -> PyResult<[Parameter; N]> {
    values
        .into_iter()
        .map(parameter)
        .collect::<PyResult<Vec<_>>>()?
        .try_into()
        .map_err(|_| PyValueError::new_err(format!("expected {N} parameters")))
}

pub(super) type GridSpec = (f64, f64, usize, usize);
pub(super) fn grid((e_min_ev, e_max_ev, n_energies, n_tau): GridSpec) -> SynthesisGrid {
    SynthesisGrid {
        e_min_ev,
        e_max_ev,
        n_energies,
        n_tau,
    }
}

type LawSpec = (String, Vec<f64>);

fn encode_law(law: &EnergyLaw) -> (&'static str, Vec<f64>) {
    match *law {
        EnergyLaw::Const(c) => ("constant", vec![c]),
        EnergyLaw::SqrtE { a0, a1 } => ("sqrt_energy", vec![a0, a1]),
        EnergyLaw::InverseLambda { a0, a1 } => ("inverse_lambda", vec![a0, a1]),
        EnergyLaw::ExpMilliEv { kappa } => ("exp_mev", vec![kappa]),
    }
}
fn decode_law((name, parameters): LawSpec) -> PyResult<EnergyLaw> {
    match (name.as_str(), parameters.as_slice()) {
        ("constant", [c]) => Ok(EnergyLaw::Const(*c)),
        ("sqrt_energy", [a, b]) => Ok(EnergyLaw::SqrtE { a0: *a, a1: *b }),
        ("inverse_lambda", [a, b]) => Ok(EnergyLaw::InverseLambda { a0: *a, a1: *b }),
        ("exp_mev", [k]) => Ok(EnergyLaw::ExpMilliEv { kappa: *k }),
        _ => Err(PyValueError::new_err("invalid moderator energy law")),
    }
}

#[pyclass(name = "Calibration", from_py_object, frozen)]
#[derive(Clone)]
pub(super) struct PyCalibration {
    pub(super) inner: Calibration,
}

#[pymethods]
impl PyCalibration {
    #[getter]
    fn t0_us(&self) -> f64 {
        self.inner.energy_scale.t0_us
    }
    #[getter]
    fn flight_path_m(&self) -> f64 {
        self.inner.energy_scale.flight_path_m
    }
    #[getter]
    fn covariance_roles(&self) -> Vec<String> {
        self.inner
            .covariance_roles
            .iter()
            .map(|r| format!("{r:?}"))
            .collect()
    }
    #[getter]
    fn values(&self) -> Vec<f64> {
        self.inner.values.clone()
    }
    #[getter]
    fn covariance(&self) -> Vec<Vec<Option<f64>>> {
        self.inner.covariance.clone()
    }
    #[getter]
    fn active_bounds(&self) -> Vec<Option<String>> {
        self.inner
            .active_bounds
            .iter()
            .map(|b| b.map(|x| format!("{x:?}")))
            .collect()
    }
    fn as_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("t0_us", self.t0_us())?;
        d.set_item("flight_path_m", self.flight_path_m())?;
        d.set_item("covariance_roles", self.covariance_roles())?;
        d.set_item("active_bounds", self.active_bounds())?;
        d.set_item("values", self.values())?;
        d.set_item("covariance", self.covariance())?;
        let table = match &self.inner.resolution {
            Resolution::Gaussian(g) => {
                d.set_item("gaussian", [g.delta_t_us(), g.delta_l_m(), g.delta_e_us()])?;
                return Ok(d);
            }
            Resolution::Tabulated(t) => t.as_ref(),
            Resolution::IkedaCarpenter(ic) => {
                let p = ic.params();
                let g = ic.synthesis_grid();
                d.set_item(
                    "moderator",
                    (
                        encode_law(&p.alpha),
                        p.beta,
                        encode_law(&p.r),
                        p.burst_sigma_us,
                        p.channel_fwhm_us,
                    ),
                )?;
                d.set_item("grid", (g.e_min_ev, g.e_max_ev, g.n_energies, g.n_tau))?;
                return Ok(d);
            }
        };
        d.set_item("ref_energies", table.ref_energies())?;
        d.set_item("kernels", table.kernels())?;
        Ok(d)
    }
    #[staticmethod]
    fn from_dict(d: &Bound<'_, PyDict>) -> PyResult<Self> {
        let item = |k: &str| {
            d.get_item(k)?
                .ok_or_else(|| PyValueError::new_err(format!("missing {k}")))
        };
        let t0_us = item("t0_us")?.extract()?;
        let flight_path_m = item("flight_path_m")?.extract()?;
        let r = if let Some(g) = d.get_item("gaussian")? {
            let [a, b, c] = g.extract::<[f64; 3]>()?;
            Resolution::Gaussian(
                GaussianParams::new(flight_path_m, a, b, c)
                    .map_err(|e| PyValueError::new_err(e.to_string()))?,
            )
        } else if let Some(p) = d.get_item("moderator")? {
            let (alpha, beta, r, burst_sigma_us, channel_fwhm_us) =
                p.extract::<(LawSpec, f64, LawSpec, Option<f64>, Option<f64>)>()?;
            let params = IkedaCarpenterParams {
                alpha: decode_law(alpha)?,
                beta,
                r: decode_law(r)?,
                burst_sigma_us,
                channel_fwhm_us,
            };
            let synthesis = grid(item("grid")?.extract()?);
            Resolution::IkedaCarpenter(Arc::new(
                IkedaCarpenter::new(params, flight_path_m, &synthesis)
                    .map_err(|e| PyValueError::new_err(e.to_string()))?,
            ))
        } else {
            Resolution::Tabulated(Arc::new(
                TabulatedResolution::from_kernels(
                    item("ref_energies")?.extract()?,
                    item("kernels")?.extract()?,
                    flight_path_m,
                )
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
            ))
        };
        use nereids_physics::calibration::{CalibrationBound, CalibrationRole::*};
        let mut inner = Calibration::new(
            EnergyScale {
                t0_us,
                flight_path_m,
            },
            r,
        );
        let roles = [
            TimeZero,
            FlightPath,
            TimingWidth,
            PathWidth,
            DecayTime,
            WidthScale,
            WidthExponent,
            AlphaSqrt,
            AlphaConstant,
            Beta,
            StorageFraction,
            BurstSigma,
            ChannelFwhm,
        ];
        for name in item("covariance_roles")?.extract::<Vec<String>>()? {
            inner.covariance_roles.push(
                *roles
                    .iter()
                    .find(|r| format!("{r:?}") == name)
                    .ok_or_else(|| PyValueError::new_err("unknown calibration role"))?,
            );
        }
        inner.values = item("values")?.extract()?;
        inner.covariance = item("covariance")?.extract()?;
        inner.active_bounds = item("active_bounds")?
            .extract::<Vec<Option<String>>>()?
            .into_iter()
            .map(|v| match v.as_deref() {
                None => Ok(None),
                Some("Lower") => Ok(Some(CalibrationBound::Lower)),
                Some("Upper") => Ok(Some(CalibrationBound::Upper)),
                _ => Err(PyValueError::new_err("invalid calibration bound")),
            })
            .collect::<PyResult<_>>()?;
        let n = inner.covariance_roles.len();
        if !t0_us.is_finite()
            || inner.values.len() != n
            || inner.active_bounds.len() != n
            || inner.covariance.len() != n
            || inner.covariance.iter().any(|r| r.len() != n)
        {
            return Err(PyValueError::new_err("invalid calibration metadata"));
        }
        Ok(Self { inner })
    }
}

pub(super) fn calibration_result(
    py: Python<'_>,
    (inner, quality): (
        Calibration,
        nereids_physics::calibration::CalibrationStatistics,
    ),
) -> PyResult<Py<PyAny>> {
    use nereids_physics::calibration::FitStatistic;
    let stats = PyDict::new(py);
    match quality.statistic {
        FitStatistic::ChiSquare(x) => stats.set_item("chi_square", x)?,
        FitStatistic::Deviance(x) => stats.set_item("deviance", x)?,
    }
    stats.set_item("degrees_of_freedom", quality.degrees_of_freedom)?;
    stats.set_item("termination", quality.termination)?;
    stats.set_item("iterations", quality.iterations)?;
    stats.set_item("refinement_level", quality.refinement_level)?;
    stats.set_item("max_grid_shift", quality.max_grid_shift)?;
    stats.set_item("reference_energy_ev", quality.reference_energy_ev)?;
    (PyCalibration { inner }, stats).into_py_any(py)
}

#[pyclass(name = "TransmissionFit", get_all, frozen)]
struct PyFit {
    undetermined: Vec<String>,
    dropped_infinite_sigma: usize,
    bin_averaged: bool,
    refinement_level: usize,
    max_grid_shift: Option<f64>,
    termination: &'static str,
    predicted: Vec<f64>,
    densities: Vec<f64>,
    uncertainties: Vec<Option<f64>>,
    temperature_k: f64,
    temperature_uncertainty: Option<f64>,
    normalization: [f64; 3],
    background: [f64; 5],
    reference_energy_ev: f64,
    t0_us: f64,
    flight_path_m: f64,
    chi_square: f64,
    degrees_of_freedom: usize,
    iterations: usize,
    covariance: Vec<Vec<f64>>,
    roles: Vec<String>,
    values: Vec<f64>,
    active_bounds: Vec<String>,
}
impl From<TransmissionFit> for PyFit {
    fn from(f: TransmissionFit) -> Self {
        let mut out = Self {
            undetermined: f.undetermined.iter().map(|r| format!("{r:?}")).collect(),
            dropped_infinite_sigma: f.dropped_infinite_sigma,
            bin_averaged: f.bin_averaged,
            termination: match f.termination {
                Termination::Statistical => "statistical",
                Termination::StepSize => "step_size",
            },
            predicted: f.predicted,
            densities: vec![],
            uncertainties: vec![],
            temperature_k: 0.,
            temperature_uncertainty: None,
            normalization: [0.; 3],
            background: [0.; 5],
            reference_energy_ev: f.reference_energy_ev,
            t0_us: 0.,
            flight_path_m: 0.,
            chi_square: f.chi_square,
            degrees_of_freedom: f.degrees_of_freedom,
            iterations: f.iterations,
            refinement_level: f.refinement_level,
            max_grid_shift: f.max_grid_shift,
            covariance: f.covariance,
            roles: vec![],
            values: vec![],
            active_bounds: vec![],
        };
        for p in f.parameters {
            out.roles.push(format!("{:?}", p.role));
            out.values.push(p.value);
            out.active_bounds.push(format!("{:?}", p.bound));
            match p.role {
                Role::Density(_) => {
                    out.densities.push(p.value);
                    out.uncertainties.push(p.standard_error);
                }
                Role::Temperature => {
                    out.temperature_k = p.value;
                    out.temperature_uncertainty = p.standard_error;
                }
                Role::Normalization(i) => out.normalization[i] = p.value,
                Role::Background(i) => out.background[i] = p.value,
                Role::TimeZero => out.t0_us = p.value,
                Role::FlightPath => out.flight_path_m = p.value,
                Role::Resolution(_) => {}
            }
        }
        out
    }
}

#[derive(FromPyObject)]
#[pyo3(from_item_all)]
struct Options {
    region: Option<(Vec<bool>, bool, bool, bool)>,
    bin_edges_us: Option<Vec<f64>>,
    incident_flux: Option<Vec<(f64, f64)>>,
    densities: Vec<Limits>,
    temperature: Limits,
    normalization: Vec<Limits>,
    reference_energy_ev: Option<f64>,
    background: Vec<Limits>,
    t0_us: Limits,
    flight_path_m: Limits,
    family: String,
    shape: Vec<Limits>,
    grid: Option<GridSpec>,
    width_reference_ev: f64,
}
fn error(e: TransmissionError) -> PyErr {
    PyValueError::new_err(format!("{e:?}"))
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature=(mode, times, values, sigma, excluded, rows, columns, isotopes, groups, options, resolution, calibration, progress))]
fn _transmission(
    py: Python<'_>,
    mode: &str,
    times: Vec<f64>,
    values: Vec<f64>,
    sigma: Vec<f64>,
    excluded: Option<Vec<bool>>,
    rows: usize,
    columns: usize,
    isotopes: Option<Vec<PyResonanceData>>,
    groups: Option<Vec<PyIsotopeGroup>>,
    options: Options,
    resolution: Option<PyResolution>,
    calibration: Option<PyCalibration>,
    progress: Option<Py<PyAny>>,
) -> PyResult<Py<PyAny>> {
    let members = members(isotopes, groups)?;
    let groups: Vec<Vec<_>> = members
        .iter()
        .map(|g| g.iter().map(|(d, f)| (d.as_ref(), *f)).collect())
        .collect();
    let scale = calibration.as_ref().map_or(
        EnergyScale {
            t0_us: options.t0_us.0,
            flight_path_m: options.flight_path_m.0,
        },
        |c| c.inner.energy_scale,
    );
    let instrument = match options.family.as_str() {
        "fixed" => Instrument::Fixed(
            resolution
                .ok_or_else(|| PyValueError::new_err("fixed resolution requires an instrument"))?
                .into(),
        ),
        "gaussian" => Instrument::Gaussian(parameters(options.shape)?),
        "moderator" => Instrument::Moderator {
            grid: grid(
                options
                    .grid
                    .ok_or_else(|| PyValueError::new_err("moderator requires synthesis grid"))?,
            ),
            shape: parameters(options.shape)?,
        },
        "tabulated" => {
            let Some(PyResolution::Tabulated(PyTabulatedResolution { inner })) = resolution else {
                return Err(PyValueError::new_err("tabulated widths require a table"));
            };
            Instrument::Tabulated {
                base: inner,
                width: parameters(options.shape)?,
                reference_ev: options.width_reference_ev,
            }
        }
        _ => return Err(PyValueError::new_err("unknown resolution family")),
    };
    let mut window_mask = vec![true; times.len()];
    if times.is_empty()
        || sigma.len() != values.len()
        || !sigma.len().is_multiple_of(times.len())
        || excluded.as_ref().is_some_and(|m| m.len() != sigma.len())
    {
        return Err(PyValueError::new_err(
            "mask and uncertainty lengths must match spectra",
        ));
    }
    for (i, &s) in sigma.iter().enumerate() {
        window_mask[i % times.len()] &=
            s == f64::INFINITY || excluded.as_ref().is_some_and(|m| m[i]);
    }
    let mut layout = Layout {
        densities: options
            .densities
            .iter()
            .copied()
            .map(parameter)
            .collect::<PyResult<_>>()?,
        temperature_k: parameter(options.temperature)?,
        normalization: Normalization::new(
            parameters(options.normalization)?,
            options.reference_energy_ev,
            &times,
            scale,
            Some(&window_mask),
        )
        .map_err(|e| PyValueError::new_err(format!("{e:?}")))?,
        background: parameters(options.background)?,
        time_zero_us: parameter(options.t0_us)?,
        path_m: parameter(options.flight_path_m)?,
        instrument,
    };
    if let Some(c) = calibration {
        layout.apply_calibration(&c.inner);
    }
    let config = TransmissionConfig {
        groups: &groups,
        layout,
    };
    let data = TransmissionData {
        bin_edges_us: options.bin_edges_us.as_deref(),
        incident_flux: options.incident_flux.as_deref(),
        times_us: &times,
        transmission: &values,
        sigma: &sigma,
        excluded: excluded.as_deref(),
    };
    match mode {
        "fit" => PyFit::from(
            py.detach(|| fit_transmission(&data, &config))
                .map_err(error)?,
        )
        .into_py_any(py),
        "calibrate" => {
            let densities: Vec<_> = options.densities.iter().map(|p| p.0).collect();
            let reference = Reference {
                densities: &densities,
                temperature_k: options.temperature.0,
            };
            calibration_result(
                py,
                py.detach(|| calibrate_transmission(&data, &reference, &config))
                    .map_err(error)?,
            )
        }
        "map" => {
            let cube = TransmissionCube {
                bin_edges_us: data.bin_edges_us,
                incident_flux: data.incident_flux,
                rows,
                columns,
                times_us: &times,
                transmission: &values,
                sigma: &sigma,
                excluded: excluded.as_deref(),
            };
            let region = options
                .region
                .as_ref()
                .map(|(pixels, n, b, t)| RegionNuisance {
                    pixels,
                    normalization: *n,
                    background: *b,
                    temperature: *t,
                });
            let (map, callback_error) = py.detach(|| {
                let callback_error = std::cell::RefCell::new(None);
                let cancel = |n, total| {
                    progress.as_ref().is_some_and(|cb| {
                        Python::attach(|py| {
                            match cb.call1(py, (n, total)).and_then(|r| r.is_truthy(py)) {
                                Ok(b) => b,
                                Err(e) => {
                                    *callback_error.borrow_mut() = Some(e);
                                    true
                                }
                            }
                        })
                    })
                };
                (
                    map_transmission_with_region(
                        &cube,
                        &config,
                        &Progress { cancel: &cancel },
                        region.as_ref(),
                    ),
                    callback_error.into_inner(),
                )
            });
            if let Some(e) = callback_error {
                return Err(e);
            }
            let map = map.map_err(error)?;
            let pixels: Vec<_> = map
                .pixels
                .into_iter()
                .map(|r| match r {
                    Ok(f) => (Some(PyFit::from(f)), None),
                    Err(e) => (None, Some(format!("{e:?}"))),
                })
                .collect();
            let held: Vec<_> = map
                .held_nuisance
                .into_iter()
                .map(|(role, bound, determined)| {
                    (format!("{role:?}"), format!("{bound:?}"), determined)
                })
                .collect();
            (pixels, map.complete, map.region_fit.map(PyFit::from), held).into_py_any(py)
        }
        _ => Err(PyValueError::new_err("unknown transmission operation")),
    }
}

pub(super) fn preview(
    energies: &[f64],
    materials: &[(ResonanceData, f64)],
    temperature: f64,
    resolution: Option<Resolution>,
) -> PyResult<Vec<f64>> {
    if energies.is_empty() {
        return Ok(vec![]);
    }
    use Parameter::Fixed;
    let scale = EnergyScale::nominal(resolution.as_ref().map_or(1., Resolution::flight_path_m));
    let times = energies
        .iter()
        .map(|&e| scale.tof_us(e))
        .collect::<Vec<_>>();
    let groups = materials
        .iter()
        .map(|(d, _)| vec![(d, 1.)])
        .collect::<Vec<_>>();
    let layout = Layout {
        densities: materials.iter().map(|(_, n)| Fixed(*n)).collect(),
        temperature_k: Fixed(temperature),
        normalization: Normalization {
            reference_ev: 1.,
            coefficients: [Fixed(1.), Fixed(0.), Fixed(0.)],
        },
        background: [Fixed(0.); 5],
        time_zero_us: Fixed(0.),
        path_m: Fixed(scale.flight_path_m),
        instrument: resolution.map_or(Instrument::Gaussian([Fixed(0.); 3]), Instrument::Fixed),
    };
    predict_transmission(
        &times,
        &TransmissionConfig {
            groups: &groups,
            layout,
        },
    )
    .map_err(error)
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCalibration>()?;
    m.add_class::<PyFit>()?;
    m.add_function(wrap_pyfunction!(_transmission, m)?)
}

use super::core::{Group, Limits, members};
use super::physics::{
    GridSpec, PyCalibration, build_resolution, grid, require_non_empty_energy_grid,
    validate_energy_grid,
};
use super::{PyIsotopeGroup, PyResolution, PyResonanceData, PyTabulatedResolution};
use nereids_core::units::EnergyScale;
use nereids_endf::resonance::ResonanceData;
use nereids_physics::resolution::Resolution;
use nereids_transmission::detectability;
use nereids_transmission::fit::*;
use nereids_transmission::{Instrument, Layout, Normalization, Parameter, Role};
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::sync::Arc;

/// Compute transmission for a sample of isotopes or isotope groups.
///
/// Supply isotope densities or group densities with member fractions. Gaussian parameters and a tabulated or moderator resolution object are mutually exclusive.
///
/// # Arguments
/// - `energies` — Energy grid in eV (1D numpy array).
/// - `isotopes` — List of (ResonanceData, areal_density) tuples (mutually exclusive with groups).
/// - `temperature_k` — Sample temperature in Kelvin (default 293.6).
/// - `flight_path_m` — Flight path in meters for Gaussian resolution (optional).
/// - `delta_t_us` — Gaussian timing W in microseconds (optional).
/// - `delta_l_m` — Gaussian path W in meters (optional).
/// - `delta_e_us` — Exponential tail parameter in SAMMY Deltae units (optional,
///         default None/0.0). When non-zero, adds an exponential tail to the
///         resolution kernel (SAMMY Iesopr=3).
/// - `resolution` — TabulatedResolution or IkedaCarpenter (optional).
/// - `groups` — List of (IsotopeGroup, group_density) tuples (mutually exclusive with isotopes).
///
/// # Returns
///     1D numpy array of transmission values.
#[pyfunction]
#[pyo3(signature = (energies, isotopes=None, temperature_k=293.6, flight_path_m=None, delta_t_us=None, delta_l_m=None, resolution=None, delta_e_us=None, groups=None))]
#[allow(clippy::too_many_arguments)]
fn forward_model<'py>(
    py: Python<'py>,
    energies: PyReadonlyArray1<f64>,
    isotopes: Option<Vec<(PyResonanceData, f64)>>,
    temperature_k: f64,
    flight_path_m: Option<f64>,
    delta_t_us: Option<f64>,
    delta_l_m: Option<f64>,
    resolution: Option<PyResolution>,
    delta_e_us: Option<f64>,
    groups: Option<Vec<(PyIsotopeGroup, f64)>>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let energies = energies.as_slice()?;
    validate_energy_grid(energies)?;
    let (materials, densities): (Vec<Group>, Vec<f64>) = match (isotopes, groups) {
        (Some(spec), None) => {
            let (data, densities) = spec.into_iter().unzip();
            (members(Some(data), None)?, densities)
        }
        (None, Some(spec)) => {
            let (groups, densities) = spec.into_iter().unzip();
            (members(None, Some(groups))?, densities)
        }
        _ => return Err(PyValueError::new_err("provide isotopes or groups")),
    };
    let resolution =
        build_resolution(flight_path_m, delta_t_us, delta_l_m, resolution, delta_e_us)?;
    let energies = energies.to_vec();
    let t =
        py.detach(move || preview(&energies, &materials, &densities, temperature_k, resolution))?;
    Ok(PyArray1::from_vec(py, t))
}

/// Result of a trace-detectability analysis.
///
/// Returned by ``trace_detectability()`` and ``trace_detectability_survey()``.
/// Contains the peak SNR, the energy at which peak contrast occurs, and the
/// full |ΔT| spectrum for plotting.
#[pyclass(name = "TraceDetectabilityReport")]
struct PyTraceDetectabilityReport {
    inner: detectability::TraceMetrics,
}

#[pymethods]
impl PyTraceDetectabilityReport {
    /// Peak |ΔT| per ppm concentration at the most sensitive energy.
    #[getter]
    fn peak_delta_t_per_ppm(&self) -> f64 {
        self.inner.peak_delta_t_per_ppm
    }

    /// Energy at which peak contrast occurs (eV).
    #[getter]
    fn peak_energy_ev(&self) -> f64 {
        self.inner.peak_energy_ev
    }

    /// Estimated peak SNR at the given concentration and I₀.
    #[getter]
    fn peak_snr(&self) -> f64 {
        self.inner.peak_snr
    }

    /// Whether the combination is detectable (SNR > threshold).
    #[getter]
    fn detectable(&self) -> bool {
        self.inner.detectable
    }

    /// Energy-resolved |ΔT| spectrum for the given concentration.
    #[getter]
    fn delta_t_spectrum<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.inner.delta_t_spectrum.clone())
    }

    /// Energies used (eV).
    #[getter]
    fn energies<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.inner.energies.clone())
    }

    /// Fraction of energy bins where the matrix baseline is opaque (T < 1e-15).
    #[getter]
    fn opaque_fraction(&self) -> f64 {
        self.inner.opaque_fraction
    }

    fn __repr__(&self) -> String {
        format!(
            "TraceDetectabilityReport(detectable={}, peak_snr={:.2}, peak_energy_ev={:.2}, opaque_fraction={:.2})",
            self.inner.detectable,
            self.inner.peak_snr,
            self.inner.peak_energy_ev,
            self.inner.opaque_fraction,
        )
    }
}

/// Estimate the detectability of a trace isotope in a matrix.
///
/// # Arguments
/// - `matrix` — ResonanceData for the matrix isotope.
/// - `matrix_density` — Matrix areal density in atoms/barn.
/// - `trace` — ResonanceData for the trace isotope.
/// - `trace_ppm` — Trace concentration in ppm by atom.
/// - `energies` — Energy grid in eV (1D numpy array, sorted ascending).
/// - `i0` — Expected counts per energy bin (for Poisson noise estimate).
/// - `temperature_k` — Sample temperature in Kelvin (default 293.6).
/// - `flight_path_m` — Flight path for Gaussian resolution (optional).
/// - `delta_t_us` — Timing W in microseconds for Gaussian resolution (optional).
/// - `delta_l_m` — Path W in meters for Gaussian resolution (optional).
/// - `resolution` — TabulatedResolution or IkedaCarpenter for instrument broadening (optional).
/// - `snr_threshold` — Detection threshold in σ (default 3.0).
///
/// # Returns
///     TraceDetectabilityReport with peak SNR, peak energy, and |ΔT| spectrum.
#[pyfunction]
#[pyo3(name = "trace_detectability", signature = (matrix, matrix_density, trace, trace_ppm, energies, i0, temperature_k=293.6, flight_path_m=None, delta_t_us=None, delta_l_m=None, resolution=None, delta_e_us=None, snr_threshold=3.0))]
#[allow(clippy::too_many_arguments)]
fn py_trace_detectability(
    py: Python<'_>,
    matrix: &PyResonanceData,
    matrix_density: f64,
    trace: &PyResonanceData,
    trace_ppm: f64,
    energies: PyReadonlyArray1<f64>,
    i0: f64,
    temperature_k: f64,
    flight_path_m: Option<f64>,
    delta_t_us: Option<f64>,
    delta_l_m: Option<f64>,
    resolution: Option<PyResolution>,
    delta_e_us: Option<f64>,
    snr_threshold: f64,
) -> PyResult<PyTraceDetectabilityReport> {
    let e = energies.as_slice()?;
    require_non_empty_energy_grid(e)?;

    let res_fn = build_resolution(flight_path_m, delta_t_us, delta_l_m, resolution, delta_e_us)?;

    let e_owned = e.to_vec();
    let matrix_data = matrix.inner.clone();
    let trace_data = trace.inner.clone();

    let report = py.detach(move || {
        let matrix_isotopes = vec![(matrix_data.as_ref(), matrix_density)];
        let config = detectability::TraceWindow {
            matrix: &matrix_isotopes,
            energies: &e_owned,
            i0,
            temperature_k,
            resolution: res_fn.as_ref(),
            snr_threshold,
        };
        detectability::trace_detectability(&detectability::TraceConfig {
            window: &config,
            trace: &trace_data,
            trace_ppm,
        })
        .map_err(|e| format!("trace_detectability failed: {e}"))
    });
    let report = report.map_err(pyo3::exceptions::PyValueError::new_err)?;

    Ok(PyTraceDetectabilityReport { inner: report })
}

/// Estimate detectability for each trace isotope in a common matrix.
///
/// # Arguments
/// - `matrix` — ResonanceData for the matrix isotope.
/// - `matrix_density` — Matrix areal density in atoms/barn.
/// - `trace_candidates` — List of ResonanceData for candidate trace isotopes.
/// - `trace_ppm` — Trace concentration in ppm by atom.
/// - `energies` — Energy grid in eV (1D numpy array, sorted ascending).
/// - `i0` — Expected counts per energy bin (for Poisson noise estimate).
/// - `temperature_k` — Sample temperature in Kelvin (default 293.6).
/// - `flight_path_m` — Flight path for Gaussian resolution (optional).
/// - `delta_t_us` — Timing W in microseconds for Gaussian resolution (optional).
/// - `delta_l_m` — Path W in meters for Gaussian resolution (optional).
/// - `resolution` — TabulatedResolution or IkedaCarpenter for instrument broadening (optional).
/// - `snr_threshold` — Detection threshold in σ (default 3.0).
///
/// # Returns
///     List of (isotope_name, TraceDetectabilityReport) sorted by peak_snr descending.
#[pyfunction]
#[pyo3(name = "trace_detectability_survey", signature = (matrix, matrix_density, trace_candidates, trace_ppm, energies, i0, temperature_k=293.6, flight_path_m=None, delta_t_us=None, delta_l_m=None, resolution=None, delta_e_us=None, snr_threshold=3.0))]
#[allow(clippy::too_many_arguments)]
fn py_trace_detectability_survey(
    py: Python<'_>,
    matrix: &PyResonanceData,
    matrix_density: f64,
    trace_candidates: Vec<PyResonanceData>,
    trace_ppm: f64,
    energies: PyReadonlyArray1<f64>,
    i0: f64,
    temperature_k: f64,
    flight_path_m: Option<f64>,
    delta_t_us: Option<f64>,
    delta_l_m: Option<f64>,
    resolution: Option<PyResolution>,
    delta_e_us: Option<f64>,
    snr_threshold: f64,
) -> PyResult<Vec<(String, PyTraceDetectabilityReport)>> {
    let e = energies.as_slice()?;
    require_non_empty_energy_grid(e)?;

    let res_fn = build_resolution(flight_path_m, delta_t_us, delta_l_m, resolution, delta_e_us)?;

    let candidates: Vec<ResonanceData> = trace_candidates
        .into_iter()
        .map(|d| Arc::unwrap_or_clone(d.inner))
        .collect();

    let e_owned = e.to_vec();
    let matrix_data = matrix.inner.clone();

    let results = py.detach(move || {
        let matrix_isotopes = vec![(matrix_data.as_ref(), matrix_density)];
        let config = detectability::TraceWindow {
            matrix: &matrix_isotopes,
            energies: &e_owned,
            i0,
            temperature_k,
            resolution: res_fn.as_ref(),
            snr_threshold,
        };
        detectability::trace_detectability_survey(
            &config,
            &candidates.iter().collect::<Vec<_>>(),
            trace_ppm,
        )
        .map_err(|e| format!("trace_detectability_survey failed: {e}"))
    });
    let results = results.map_err(pyo3::exceptions::PyValueError::new_err)?;

    Ok(results
        .into_iter()
        .map(|(name, report)| (name, PyTraceDetectabilityReport { inner: report }))
        .collect())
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

/// Weighted transmission fit with parameter estimates and covariance.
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
    statistic: f64,
    degrees_of_freedom: usize,
    iterations: usize,
    covariance: Vec<Vec<f64>>,
    roles: Vec<String>,
    values: Vec<f64>,
    active_bounds: Vec<String>,
}
impl From<TransmissionFit> for PyFit {
    fn from(f: TransmissionFit) -> Self {
        let n = f.parameters.len();
        let mut covariance = vec![vec![f64::NAN; n]; n];
        let estimated: Vec<_> = f
            .parameters
            .iter()
            .enumerate()
            .filter_map(|(i, p)| p.standard_error.map(|_| i))
            .collect();
        for (&i, row) in estimated.iter().zip(&f.covariance) {
            for (&j, &value) in estimated.iter().zip(row) {
                covariance[i][j] = value;
            }
        }
        let mut out = Self {
            undetermined: f.undetermined.iter().map(ToString::to_string).collect(),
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
            statistic: f.chi_square,
            degrees_of_freedom: f.degrees_of_freedom,
            iterations: f.iterations,
            refinement_level: f.refinement_level,
            max_grid_shift: f.max_grid_shift,
            covariance,
            roles: vec![],
            values: vec![],
            active_bounds: vec![],
        };
        for p in f.parameters {
            out.roles.push(p.role.to_string());
            out.values.push(p.value);
            out.active_bounds.push(bound_name(p.bound).into());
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
    max_iterations: usize,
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

fn bound_name(bound: ActiveBound) -> &'static str {
    match bound {
        ActiveBound::Lower => "lower",
        ActiveBound::Upper => "upper",
        ActiveBound::Fixed => "fixed",
        ActiveBound::Free => "free",
    }
}

fn error(e: TransmissionError) -> PyErr {
    let message = e.to_string();
    let TransmissionError::IterationLimit(last) = e else {
        return Python::attach(|py| -> PyResult<PyErr> {
            let err = PyValueError::new_err(message);
            let value = err.value(py);
            match e {
                TransmissionError::InvalidSigma { point }
                | TransmissionError::NonFinitePrediction { point } => {
                    value.setattr("bin", point)?
                }
                TransmissionError::NonFiniteJacobian { point, role } => {
                    value.setattr("bin", point)?;
                    value.setattr("parameter", role.to_string())?;
                }
                TransmissionError::LostSensitivity { role }
                | TransmissionError::Model(
                    ModelError::OutsideBounds(role) | ModelError::DifferenceStep(role),
                ) => value.setattr("parameter", role.to_string())?,
                TransmissionError::InsufficientPoints { included, free } => {
                    value.setattr("included", included)?;
                    value.setattr("free", free)?;
                }
                TransmissionError::GridNotConverged {
                    level,
                    max_grid_shift,
                } => {
                    value.setattr("level", level)?;
                    value.setattr("max_grid_shift", max_grid_shift)?;
                }
                _ => {}
            }
            Ok(err)
        })
        .unwrap_or_else(|err| err);
    };
    let parameters: Vec<_> = last.parameters.iter().map(|p| p.value).collect();
    let parameter_names: Vec<_> = last.parameters.iter().map(|p| p.role.to_string()).collect();
    let bounds: Vec<_> = last
        .parameters
        .iter()
        .map(|p| bound_name(p.bound))
        .collect();
    let moving: Vec<_> = last.moving.iter().map(ToString::to_string).collect();
    let statistic = last.chi_square;
    let iterations = last.iterations;
    let cancelled = last.cancelled;
    Python::attach(|py| -> PyResult<PyErr> {
        let class = py
            .import("nereids.solver_errors")?
            .getattr("TransmissionDidNotConverge")?;
        let error = PyErr::from_value(class.call1((message,))?);
        let value = error.value(py);
        value.setattr("parameters", parameters)?;
        value.setattr("parameter_names", parameter_names)?;
        value.setattr("active_bounds", bounds)?;
        value.setattr("moving", moving)?;
        value.setattr("statistic", statistic)?;
        value.setattr("iterations", iterations)?;
        value.setattr("cancelled", cancelled)?;
        Ok(error)
    })
    .unwrap_or_else(|e| e)
}

fn owned_spectra<T: numpy::Element + Copy>(
    input: numpy::PyReadonlyArrayDyn<T>,
    live: Option<&[bool]>,
) -> PyResult<Vec<T>> {
    let array = input.as_array();
    let Some((&bins, detector)) = array.shape().split_first() else {
        return Err(PyValueError::new_err("expected a time axis"));
    };
    let size = if let Some(mask) = live {
        if mask.len() != detector.iter().product::<usize>() {
            return Err(PyValueError::new_err("mask must match detector dimensions"));
        }
        bins * mask.iter().filter(|p| **p).count()
    } else {
        array.len()
    };
    let mut spectra = Vec::with_capacity(size);
    for (pixel, spectrum) in array.lanes(ndarray::Axis(0)).into_iter().enumerate() {
        if live.is_none_or(|mask| mask[pixel]) {
            spectra.extend(spectrum.iter().copied());
        }
    }
    Ok(spectra)
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature=(mode, times, values, sigma, excluded, rows, columns, isotopes, groups, options, resolution, calibration, progress, live=None))]
fn _transmission(
    py: Python<'_>,
    mode: &str,
    times: numpy::PyReadonlyArray1<f64>,
    values: numpy::PyReadonlyArrayDyn<f64>,
    sigma: numpy::PyReadonlyArrayDyn<f64>,
    excluded: numpy::PyReadonlyArrayDyn<bool>,
    rows: usize,
    columns: usize,
    isotopes: Option<Vec<PyResonanceData>>,
    groups: Option<Vec<PyIsotopeGroup>>,
    options: Options,
    resolution: Option<PyResolution>,
    calibration: Option<PyCalibration>,
    progress: Option<Py<PyAny>>,
    live: Option<numpy::PyReadonlyArray1<bool>>,
) -> PyResult<Py<PyAny>> {
    let times = times.as_slice()?.to_vec();
    let live = live.as_ref().map(|a| a.as_slice()).transpose()?;
    let values = owned_spectra(values, live)?;
    let sigma = owned_spectra(sigma, live)?;
    let excluded = owned_spectra(excluded, live)?;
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
        || excluded.len() != sigma.len()
        || !sigma.len().is_multiple_of(times.len())
    {
        return Err(PyValueError::new_err(
            "mask and uncertainty lengths must match spectra",
        ));
    }
    for (i, &s) in sigma.iter().enumerate() {
        window_mask[i % times.len()] &= s == f64::INFINITY || excluded[i];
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
        .map_err(|e| PyValueError::new_err(format!("{e}")))?,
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
        excluded: Some(&excluded),
    };
    match mode {
        "fit" => PyFit::from(
            py.detach(|| {
                super::core::with_fit_progress(
                    options.max_iterations,
                    progress.as_ref(),
                    |control| fit_transmission_with_control(&data, &config, control),
                )
            })?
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
                py.detach(|| {
                    super::core::with_fit_progress(
                        options.max_iterations,
                        progress.as_ref(),
                        |control| {
                            calibrate_transmission_with_control(&data, &reference, &config, control)
                        },
                    )
                })?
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
                excluded: Some(&excluded),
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
            let map = py
                .detach(|| {
                    super::core::with_progress(progress.as_ref(), |cancel| {
                        map_transmission_with_control(
                            &cube,
                            &config,
                            &Progress { cancel },
                            region.as_ref(),
                            &FitControl::new(options.max_iterations),
                        )
                    })
                })?
                .map_err(error)?;
            let pixels: Vec<_> = map
                .pixels
                .into_iter()
                .map(|r| match r {
                    Ok(f) => (Some(PyFit::from(f)), None),
                    Err(e) => (None, Some(error(e).into_value(py))),
                })
                .collect();
            let held: Vec<_> = map
                .held_nuisance
                .into_iter()
                .map(|(role, bound, determined)| (role.to_string(), bound_name(bound), determined))
                .collect();
            (pixels, map.complete, map.region_fit.map(PyFit::from), held).into_py_any(py)
        }
        _ => Err(PyValueError::new_err("unknown transmission operation")),
    }
}

fn preview(
    energies: &[f64],
    materials: &[Group],
    densities: &[f64],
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
        .map(|group| group.iter().map(|(d, f)| (d.as_ref(), *f)).collect())
        .collect::<Vec<_>>();
    let layout = Layout {
        densities: densities.iter().copied().map(Fixed).collect(),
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
    m.add_class::<PyTraceDetectabilityReport>()?;
    m.add_function(wrap_pyfunction!(forward_model, m)?)?;
    m.add_function(wrap_pyfunction!(py_trace_detectability, m)?)?;
    m.add_function(wrap_pyfunction!(py_trace_detectability_survey, m)?)?;

    m.add_class::<PyFit>()?;
    m.add_function(wrap_pyfunction!(_transmission, m)?)
}

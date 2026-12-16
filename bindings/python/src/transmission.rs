use super::core::{Group, members};
use super::physics::PredictionResponse;
use super::physics::{build_resolution, require_non_empty_energy_grid, validate_energy_grid};
use super::{PyIsotopeGroup, PyResonanceData};
use nereids_analysis::{defaults, detectability, member_density, predict};
use nereids_core::types::SubsetInfo;
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Compute transmission for a sample of isotopes or isotope groups.
///
/// Supply isotope densities or group densities with member fractions. Gaussian parameters and a tabulated or moderator resolution object are mutually exclusive.
///
/// # Arguments
/// - `energies` — Energy grid in eV (1D numpy array).
/// - `isotopes` — List of (ResonanceData, areal_density) tuples (mutually exclusive with groups).
/// - `temperature_k` — Free-gas effective temperature in kelvin (default 293.6).
/// - `flight_path_m` — Flight path in meters for Gaussian resolution (optional).
/// - `delta_t_us` — Gaussian timing W in microseconds (optional).
/// - `delta_l_m` — Gaussian path W in meters (optional).
/// - `delta_e_us` — Exponential tail parameter in SAMMY Deltae units (optional,
///         default None/0.0). When non-zero, adds an exponential tail to the
///         resolution kernel (SAMMY Iesopr=3).
/// - `resolution` — TabulatedResolution, IkedaCarpenter or "none" for no broadening.
/// - `groups` — List of (IsotopeGroup, group_density) tuples (mutually exclusive with isotopes).
///
/// # Returns
///     1D numpy array of transmission values.
#[pyfunction]
#[pyo3(signature = (energies, isotopes=None, temperature_k=defaults::TEMPERATURE_K, flight_path_m=None, delta_t_us=None, delta_l_m=None, resolution=None, delta_e_us=None, groups=None))]
#[allow(clippy::too_many_arguments)]
fn forward_model<'py>(
    py: Python<'py>,
    energies: PyReadonlyArray1<f64>,
    isotopes: Option<Vec<(PyResonanceData, f64)>>,
    temperature_k: f64,
    flight_path_m: Option<f64>,
    delta_t_us: Option<f64>,
    delta_l_m: Option<f64>,
    resolution: Option<PredictionResponse>,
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
            let (groups, densities) = spec
                .into_iter()
                .map(|(group, density)| {
                    let scale = group
                        .inner
                        .subset_info()
                        .map_or(1., SubsetInfo::density_scale);
                    (group, density * scale)
                })
                .unzip();
            (members(None, Some(groups))?, densities)
        }
        _ => return Err(PyValueError::new_err("provide isotopes or groups")),
    };
    let resolution =
        build_resolution(flight_path_m, delta_t_us, delta_l_m, resolution, delta_e_us)?;
    let energies = energies.to_vec();
    let t = py
        .detach(move || {
            let mut inputs = Vec::new();
            for (group, density) in materials.into_iter().zip(densities) {
                for (member, fraction) in group {
                    inputs.push((
                        std::sync::Arc::unwrap_or_clone(member),
                        member_density(density, fraction),
                    ));
                }
            }
            predict(&energies, &inputs, temperature_k, &resolution)
        })
        .map_err(super::analysis::error)?;
    super::analysis::warn_scattering(py, t.provenance.scattering_limit.as_ref())?;
    let values = PyArray1::from_vec(py, t.predicted);
    let result = values.call_method1(
        "view",
        (py.import("nereids.analysis")?.getattr("_Prediction")?,),
    )?;
    result.setattr("provenance", super::analysis::record(py, &t.provenance)?)?;
    Ok(result.cast_into()?)
}

/// Result of a trace-detectability analysis.
///
/// Returned by ``trace_detectability()`` and ``trace_detectability_survey()``.
/// Contains the peak SNR, the energy at which peak contrast occurs, and the
/// full |ΔT| spectrum for plotting.
#[pyclass(name = "TraceDetectabilityReport")]
struct PyTraceDetectabilityReport {
    inner: nereids_analysis::DetectabilityReport,
}

#[pymethods]
impl PyTraceDetectabilityReport {
    #[getter]
    fn provenance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        super::analysis::record(py, &self.inner.provenance)
    }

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
/// - `temperature_k` — Free-gas effective temperature in kelvin (default 293.6).
/// - `flight_path_m` — Flight path for Gaussian resolution (optional).
/// - `delta_t_us` — Timing W in microseconds for Gaussian resolution (optional).
/// - `delta_l_m` — Path W in meters for Gaussian resolution (optional).
/// - `resolution` — TabulatedResolution, IkedaCarpenter or "none" for no broadening.
/// - `snr_threshold` — Detection threshold in σ (default 3.0).
///
/// # Returns
///     TraceDetectabilityReport with peak SNR, peak energy, and |ΔT| spectrum.
#[pyfunction]
#[pyo3(name = "trace_detectability", signature = (matrix, matrix_density, trace, trace_ppm, energies, i0, temperature_k=defaults::TEMPERATURE_K, flight_path_m=None, delta_t_us=None, delta_l_m=None, resolution=None, delta_e_us=None, snr_threshold=defaults::TRACE_THRESHOLD))]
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
    resolution: Option<PredictionResponse>,
    delta_e_us: Option<f64>,
    snr_threshold: f64,
) -> PyResult<PyTraceDetectabilityReport> {
    let e = energies.as_slice()?;
    require_non_empty_energy_grid(e)?;

    let res_fn = build_resolution(flight_path_m, delta_t_us, delta_l_m, resolution, delta_e_us)?;

    let e_owned = e.to_vec();
    let matrix_data = matrix.inner.clone();
    let trace_data = trace.inner.clone();

    let (mut results, mut errors) = py.detach(move || {
        detectability(
            &[((*matrix_data).clone(), matrix_density)],
            [(String::new(), (*trace_data).clone(), trace_ppm)],
            &e_owned,
            temperature_k,
            &res_fn,
            i0,
            snr_threshold,
        )
    });
    if let Some((_, r)) = results.first() {
        super::analysis::warn_scattering(py, r.provenance.scattering_limit.as_ref())?;
    }
    if let Some((_, error)) = errors.pop() {
        return Err(super::analysis::error(error));
    }
    Ok(PyTraceDetectabilityReport {
        inner: results.remove(0).1,
    })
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
/// - `temperature_k` — Free-gas effective temperature in kelvin (default 293.6).
/// - `flight_path_m` — Flight path for Gaussian resolution (optional).
/// - `delta_t_us` — Timing W in microseconds for Gaussian resolution (optional).
/// - `delta_l_m` — Path W in meters for Gaussian resolution (optional).
/// - `resolution` — TabulatedResolution, IkedaCarpenter or "none" for no broadening.
/// - `snr_threshold` — Detection threshold in σ (default 3.0).
///
/// # Returns
///     List of (isotope_name, TraceDetectabilityReport) sorted by peak_snr descending.
#[pyfunction]
#[pyo3(name = "trace_detectability_survey", signature = (matrix, matrix_density, trace_candidates, trace_ppm, energies, i0, temperature_k=defaults::TEMPERATURE_K, flight_path_m=None, delta_t_us=None, delta_l_m=None, resolution=None, delta_e_us=None, snr_threshold=defaults::TRACE_THRESHOLD))]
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
    resolution: Option<PredictionResponse>,
    delta_e_us: Option<f64>,
    snr_threshold: f64,
) -> PyResult<Vec<(String, PyTraceDetectabilityReport)>> {
    let e = energies.as_slice()?;
    require_non_empty_energy_grid(e)?;

    let res_fn = build_resolution(flight_path_m, delta_t_us, delta_l_m, resolution, delta_e_us)?;

    let energies = e.to_vec();
    let traces = trace_candidates.into_iter().map(|d| {
        let iso = &d.inner.isotope;
        (
            format!("{}-{}", iso.element_symbol().unwrap_or("?"), iso.a()),
            std::sync::Arc::unwrap_or_clone(d.inner),
            trace_ppm,
        )
    });
    let (results, errors) = py.detach(move || {
        detectability(
            &[((*matrix.inner).clone(), matrix_density)],
            traces,
            &energies,
            temperature_k,
            &res_fn,
            i0,
            snr_threshold,
        )
    });
    if let Some((_, r)) = results.first() {
        super::analysis::warn_scattering(py, r.provenance.scattering_limit.as_ref())?;
    }
    if let Some((_, error)) = errors.into_iter().next() {
        return Err(super::analysis::error(error));
    }
    Ok(results
        .into_iter()
        .map(|(name, inner)| (name, PyTraceDetectabilityReport { inner }))
        .collect())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn _detectability(
    py: Python<'_>,
    matrix: Vec<(PyResonanceData, f64)>,
    traces: Vec<(String, PyResonanceData, f64)>,
    energies: Vec<f64>,
    temperature_k: f64,
    i0: f64,
    snr_threshold: f64,
    resolution: Option<PredictionResponse>,
) -> PyResult<Vec<(String, Py<PyAny>)>> {
    let resolution = build_resolution(None, None, None, resolution, None)?;
    let (results, errors) = py.detach(move || {
        let matrix: Vec<_> = matrix
            .into_iter()
            .map(|(r, d)| (std::sync::Arc::unwrap_or_clone(r.inner), d))
            .collect();
        let traces = traces
            .into_iter()
            .map(|(n, r, d)| (n, std::sync::Arc::unwrap_or_clone(r.inner), d));
        detectability(
            &matrix,
            traces,
            &energies,
            temperature_k,
            &resolution,
            i0,
            snr_threshold,
        )
    });
    if let Some((_, r)) = results.first() {
        super::analysis::warn_scattering(py, r.provenance.scattering_limit.as_ref())?;
    }
    if let Some((_, error)) = errors.into_iter().next() {
        return Err(super::analysis::error(error));
    }
    results
        .into_iter()
        .map(|(name, report)| {
            Ok((
                name,
                super::analysis::record(py, &report)?.into_any().unbind(),
            ))
        })
        .collect()
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTraceDetectabilityReport>()?;
    m.add_function(wrap_pyfunction!(forward_model, m)?)?;
    m.add_function(wrap_pyfunction!(py_trace_detectability, m)?)?;
    m.add_function(wrap_pyfunction!(py_trace_detectability_survey, m)?)?;
    m.add_function(wrap_pyfunction!(_detectability, m)?)
}

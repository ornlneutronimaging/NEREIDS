use super::core::PyResonanceData;
use nereids_analysis::ScatteringLimit;
use nereids_physics::calibration::Calibration;
use nereids_physics::doppler;
use nereids_physics::resolution::ikeda_carpenter::{
    EnergyLaw, IkedaCarpenter, IkedaCarpenterParams, SynthesisGrid,
};
use nereids_physics::resolution::{self, GaussianParams, Resolution, TabulatedResolution};
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::sync::Arc;

/// Resolution kernels tabulated at reference energies.
#[pyclass(name = "TabulatedResolution", from_py_object)]
#[derive(Clone)]
pub(super) struct PyTabulatedResolution {
    pub(super) inner: Arc<TabulatedResolution>,
}

#[pymethods]
impl PyTabulatedResolution {
    #[getter]
    fn extend_response_nearest(&self) -> bool {
        self.inner.coverage.allows_nearest()
    }

    /// Number of reference energies.
    #[getter]
    fn n_energies(&self) -> usize {
        self.inner.ref_energies().len()
    }

    /// Energy range (min, max) of the reference kernels in eV.
    #[getter]
    fn energy_range(&self) -> (f64, f64) {
        let e = self.inner.ref_energies();
        if e.is_empty() {
            (0.0, 0.0)
        } else {
            (e[0], e[e.len() - 1])
        }
    }

    /// Flight path length in meters.
    #[getter]
    fn flight_path_m(&self) -> f64 {
        self.inner.flight_path_m()
    }

    /// Number of points per kernel.
    #[getter]
    fn points_per_kernel(&self) -> usize {
        self.inner
            .kernels()
            .first()
            .map(|(o, _)| o.len())
            .unwrap_or(0)
    }

    fn __repr__(&self) -> String {
        let (lo, hi) = self.energy_range();
        format!(
            "TabulatedResolution(n_energies={}, range=[{:.4e}, {:.4e}] eV, flight_path={:.1} m)",
            self.n_energies(),
            lo,
            hi,
            self.inner.flight_path_m(),
        )
    }
}

/// Energy-dependence law for an Ikeda–Carpenter parameter.
///
/// Build via the static constructors:
/// `EnergyLaw.const(c)`, `EnergyLaw.sqrt_e(a0, a1)`,
/// `EnergyLaw.inverse_lambda(a0, a1)`, `EnergyLaw.exp_mev(kappa)`.
#[pyclass(name = "EnergyLaw", from_py_object)]
#[derive(Clone)]
struct PyEnergyLaw {
    inner: EnergyLaw,
}

#[pymethods]
impl PyEnergyLaw {
    /// Energy-independent constant value.
    #[staticmethod]
    #[pyo3(name = "const")]
    fn const_law(value: f64) -> Self {
        Self {
            inner: EnergyLaw::Const(value),
        }
    }

    /// `a0·√(E[eV]) + a1` — leading epithermal scaling of the fast rate α(E).
    #[staticmethod]
    fn sqrt_e(a0: f64, a1: f64) -> Self {
        Self {
            inner: EnergyLaw::SqrtE { a0, a1 },
        }
    }

    /// Mantid IC form `1/(a0 + a1·λ)`, λ[Å] ∝ 1/√E (α ∝ √E low-E, → 1/a0 high-E).
    #[staticmethod]
    fn inverse_lambda(a0: f64, a1: f64) -> Self {
        Self {
            inner: EnergyLaw::InverseLambda { a0, a1 },
        }
    }

    /// `exp(−E[meV]/kappa)` — storage fraction R(E), → 0 in the eV regime.
    #[staticmethod]
    fn exp_mev(kappa: f64) -> Self {
        Self {
            inner: EnergyLaw::ExpMilliEv { kappa },
        }
    }

    /// Evaluate the law at `energy_ev` (eV).
    fn eval(&self, energy_ev: f64) -> f64 {
        self.inner.eval(energy_ev)
    }

    fn __repr__(&self) -> String {
        format!("EnergyLaw({:?})", self.inner)
    }
}

/// Moderator resolution on the emission clock, with optional burst and channel broadening.
#[pyclass(name = "IkedaCarpenter", from_py_object)]
#[derive(Clone)]
pub(super) struct PyIkedaCarpenter {
    inner: Arc<IkedaCarpenter>,
}

#[derive(FromPyObject)]
pub(super) enum PyResolution {
    Tabulated(PyTabulatedResolution),
    Pulse(PyIkedaCarpenter),
}

impl From<PyResolution> for Resolution {
    fn from(input: PyResolution) -> Self {
        match input {
            PyResolution::Tabulated(t) => Self::Tabulated(t.inner),
            PyResolution::Pulse(p) => Self::IkedaCarpenter(p.inner),
        }
    }
}

#[pymethods]
impl PyIkedaCarpenter {
    #[new]
    #[pyo3(signature = (
        flight_path_m,
        e_min_ev,
        e_max_ev,
        alpha,
        beta,
        r,
        n_energies = 64,
        n_tau = 600,
        burst_sigma_us = None,
        channel_fwhm_us = None,
        *,extend_response_nearest=false,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        flight_path_m: f64,
        e_min_ev: f64,
        e_max_ev: f64,
        alpha: PyEnergyLaw,
        beta: f64,
        r: PyEnergyLaw,
        n_energies: usize,
        n_tau: usize,
        burst_sigma_us: Option<f64>,
        channel_fwhm_us: Option<f64>,
        extend_response_nearest: bool,
    ) -> PyResult<Self> {
        for (name, v) in [
            ("burst_sigma_us", burst_sigma_us),
            ("channel_fwhm_us", channel_fwhm_us),
        ] {
            if let Some(x) = v
                && (!x.is_finite() || x < 0.0)
            {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "{name} must be finite and >= 0, got {x}"
                )));
            }
        }
        let params = IkedaCarpenterParams {
            alpha: alpha.inner,
            beta,
            r: r.inner,
            burst_sigma_us,
            channel_fwhm_us,
        };
        let grid = SynthesisGrid {
            e_min_ev,
            e_max_ev,
            n_energies,
            n_tau,
        };
        let mut ic = IkedaCarpenter::new(params, flight_path_m, &grid)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        if extend_response_nearest {
            ic.coverage = resolution::KernelCoverage::nearest();
        }
        Ok(Self {
            inner: Arc::new(ic),
        })
    }

    #[getter]
    fn extend_response_nearest(&self) -> bool {
        self.inner.coverage.allows_nearest()
    }
    /// The synthesized tabulated kernel — pass this anywhere a loaded
    /// resolution file (`TabulatedResolution`) is accepted.
    fn as_tabulated(&self) -> PyResult<PyTabulatedResolution> {
        Ok(PyTabulatedResolution {
            inner: Arc::new(
                self.inner
                    .tabulated()
                    .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?,
            ),
        })
    }

    /// Sample emission delays in microseconds and densities in inverse microseconds.
    ///
    /// Symmetric burst or channel broadening can give negative offsets.
    fn kernel_at(&self, py: Python<'_>, energy_ev: f64) -> PyResult<(Vec<f64>, Vec<f64>)> {
        let values = self
            .inner
            .kernel_at(energy_ev)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        let g = self.inner.synthesis_grid();
        let used = energy_ev.clamp(g.e_min_ev, g.e_max_ev);
        if used != energy_ev {
            py.import("warnings")?.call_method1(
                "warn",
                (format!(
                    "Moderator grid extended from {used} to {energy_ev} eV."
                ),),
            )?;
        }
        Ok(values)
    }

    /// Flight path length in meters.
    #[getter]
    fn flight_path_m(&self) -> f64 {
        self.inner.flight_path_m()
    }

    /// Number of synthesized reference energies.
    #[getter]
    fn n_energies(&self) -> usize {
        self.inner.ref_energies().len()
    }

    fn __repr__(&self) -> String {
        let e = self.inner.ref_energies();
        format!(
            "IkedaCarpenter(n_energies={}, range=[{:.4e}, {:.4e}] eV, flight_path={:.1} m)",
            e.len(),
            e.first().copied().unwrap_or(0.0),
            e.last().copied().unwrap_or(0.0),
            self.inner.flight_path_m(),
        )
    }
}

fn cross_section_arrays<'py>(
    py: Python<'py>,
    data: &PyResonanceData,
    energies: &[f64],
) -> PyResult<impl Fn(Vec<f64>) -> PyResult<Bound<'py, PyArray1<f64>>> + use<'py>> {
    let limit = energies.first().copied().and_then(ScatteringLimit::at);
    super::analysis::warn_scattering(py, limit.as_ref())?;
    let provenance = PyDict::new(py);
    provenance.set_item(
        "evaluations",
        [super::analysis::record(py, &data.inner.identity())?],
    )?;
    provenance.set_item("library_spread_assessed", false)?;
    provenance.set_item(
        "scattering_limit",
        limit.map(|l| super::analysis::record(py, &l)).transpose()?,
    )?;
    let class = py.import("nereids.analysis")?.getattr("_Prediction")?;
    Ok(move |values| {
        let array = PyArray1::from_vec(py, values).call_method1("view", (&class,))?;
        array.setattr("provenance", &provenance)?;
        Ok(array.cast_into()?)
    })
}

/// Compute cross-sections at given energies for an isotope.
///
/// # Arguments
/// - `energies` — Energy grid in eV (1D numpy array).  Must be **strictly
///         ascending**, with every value **finite and positive** — these
///         constraints are enforced by ``validate_energy_grid`` before any
///         physics is evaluated.  Empty grids are accepted and return
///         empty arrays.
/// - `data` — ResonanceData for the isotope.
///
/// # Returns
///     Dictionary with 'total', 'elastic', 'capture', 'fission', and 'reaction' arrays.
///
/// # Errors
/// - `ValueError` — If the grid contains NaN/∞, non-positive entries, or
///         is not strictly ascending, or a resonance range is unsupported at a requested energy.
#[pyfunction]
fn cross_sections<'py>(
    py: Python<'py>,
    energies: PyReadonlyArray1<f64>,
    data: &PyResonanceData,
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    let e_slice = energies.as_slice()?;
    validate_energy_grid(e_slice)?;
    let e_owned = e_slice.to_vec();
    let res_data = data.inner.clone();

    let results = py
        .detach(move || nereids_physics::xs::CrossSectionPlan::new(&res_data)?.evaluate(&e_owned))
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    let mut total = Vec::with_capacity(results.len());
    let mut elastic = Vec::with_capacity(results.len());
    let mut capture = Vec::with_capacity(results.len());
    let mut fission = Vec::with_capacity(results.len());
    let mut reaction = Vec::with_capacity(results.len());
    for xs in results {
        reaction.push(xs.reaction);
        total.push(xs.total);
        elastic.push(xs.elastic);
        capture.push(xs.capture);
        fission.push(xs.fission);
    }

    let dict = pyo3::types::PyDict::new(py);
    let array = cross_section_arrays(py, data, e_slice)?;
    dict.set_item("total", array(total)?)?;
    dict.set_item("elastic", array(elastic)?)?;
    dict.set_item("capture", array(capture)?)?;
    dict.set_item("fission", array(fission)?)?;
    dict.set_item("reaction", array(reaction)?)?;
    Ok(dict)
}

/// Beer-Lambert transmission: T = exp(-thickness * sigma).
///
/// # Arguments
/// - `cross_sections` — Cross-sections in barns (1D numpy array).
/// - `thickness` — Areal density in atoms/barn.
///
/// # Returns
///     1D numpy array of transmission values.
#[pyfunction]
fn beer_lambert<'py>(
    py: Python<'py>,
    cross_sections: PyReadonlyArray1<f64>,
    thickness: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let xs = cross_sections.as_slice()?;
    let t = xs.iter().map(|s| (-thickness * s).exp()).collect();
    Ok(PyArray1::from_vec(py, t))
}

pub(super) fn validate_energy_grid(e: &[f64]) -> PyResult<()> {
    if e.is_empty() {
        return Ok(());
    }
    if !e[0].is_finite() || e[0] <= 0.0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "energies must be finite and positive",
        ));
    }
    for i in 1..e.len() {
        if !e[i].is_finite() || e[i] <= 0.0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "energies must be finite and positive",
            ));
        }
        if e[i] <= e[i - 1] {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "energies must be sorted in strictly ascending order",
            ));
        }
    }
    Ok(())
}

pub(super) fn require_non_empty_energy_grid(e: &[f64]) -> PyResult<()> {
    if e.is_empty() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "energies must not be empty",
        ));
    }
    validate_energy_grid(e)
}

#[derive(FromPyObject)]
pub(super) enum PredictionResponse {
    Measured(PyResolution),
    Named(String),
}

/// Build an instrument response from Python arguments.
///
/// Validates mutual exclusivity (Gaussian vs. tabulated) and completeness
/// of Gaussian parameters.
pub(super) fn build_resolution(
    flight_path_m: Option<f64>,
    delta_t_us: Option<f64>,
    delta_l_m: Option<f64>,
    resolution: Option<PredictionResponse>,
    delta_e_us: Option<f64>,
) -> PyResult<nereids_analysis::InstrumentResponse> {
    use nereids_analysis::InstrumentResponse::*;
    let has_gaussian = [flight_path_m, delta_t_us, delta_l_m, delta_e_us]
        .iter()
        .any(Option::is_some);
    if has_gaussian && resolution.is_some() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Cannot specify both Gaussian resolution parameters and a resolution object",
        ));
    }
    let all_gaussian = flight_path_m.is_some() && delta_t_us.is_some() && delta_l_m.is_some();
    if has_gaussian && !all_gaussian {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Gaussian resolution requires all three parameters: flight_path_m, delta_t_us, and delta_l_m",
        ));
    }
    if let Some(response) = resolution {
        match response {
            PredictionResponse::Measured(tab) => Ok(Measured(tab.into())),
            PredictionResponse::Named(name) if name.eq_ignore_ascii_case("none") => {
                Ok(NoBroadening)
            }
            _ => Err(pyo3::exceptions::PyValueError::new_err(
                "Choose a measured instrument response, Gaussian widths or 'none'.",
            )),
        }
    } else if let (Some(fp), Some(dt), Some(dl)) = (flight_path_m, delta_t_us, delta_l_m) {
        let de = delta_e_us.unwrap_or(0.0);
        let rp = GaussianParams::new(fp, dt, dl, de)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        Ok(Measured(Resolution::Gaussian(rp)))
    } else {
        Err(pyo3::exceptions::PyValueError::new_err(
            "Supply the instrument response or specify resolution='none' for no broadening.",
        ))
    }
}

/// Integrate the free-gas cross section for one isotope and reaction channel.
///
/// Energies are positive, increasing values in eV. The free-gas effective temperature is in kelvin.
/// The result contains one cross section in barns per energy.
#[pyfunction]
#[pyo3(signature = (energies, data, temperature_k, channel="total"))]
fn doppler_broaden<'py>(
    py: Python<'py>,
    energies: PyReadonlyArray1<f64>,
    data: &PyResonanceData,
    temperature_k: f64,
    channel: &str,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let e = energies.as_slice()?;
    validate_energy_grid(e)?;
    let select: fn(nereids_physics::xs::CrossSections) -> f64 = match channel {
        "total" => |xs| xs.total,
        "elastic" => |xs| xs.elastic,
        "capture" => |xs| xs.capture,
        "fission" => |xs| xs.fission,
        "reaction" => |xs| xs.reaction,
        _ => {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "expected total, elastic, capture, fission or reaction",
            ));
        }
    };
    let energies = e.to_vec();
    let material = data.inner.clone();
    let values = py
        .detach(move || {
            let plan = nereids_physics::xs::CrossSectionPlan::new(&material)?;
            if temperature_k == 0.0 {
                plan.evaluate(&energies)
            } else {
                doppler::broaden(&plan, &energies, temperature_k).map(|spectrum| spectrum.sigma)
            }
        })
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    cross_section_arrays(py, data, e)?(values.into_iter().map(select).collect())
}

/// Apply Gaussian resolution broadening to a cross-section or spectrum array.
///
/// The energy-dependent Gaussian kernel combines timing and flight path uncertainties.
///
/// # Arguments
/// - `energies` — Energy grid in eV (1D numpy array, sorted ascending).
/// - `cross_sections` — Values to broaden (1D numpy array, same length).
/// - `flight_path_m` — Flight path length in meters (source to detector).
/// - `delta_t_us` — Gaussian timing width W = √2 σ in microseconds.
/// - `delta_l_m` — Gaussian flight path width W = √2 σ in meters.
/// - `ends` — "supported" for NaN outside the input support or "nearest" to hold endpoint values.
///
/// # Returns
///     1D numpy array with the unsupported count and extended energy ranges in `provenance`.
///
/// # References
///     SAMMY Manual Section 3.2 (Resolution Broadening).
#[pyfunction]
#[pyo3(signature = (energies, cross_sections, flight_path_m, delta_t_us, delta_l_m, delta_e_us=0.0, *, ends))]
fn resolution_broaden<'py>(
    energies: PyReadonlyArray1<'py, f64>,
    cross_sections: PyReadonlyArray1<f64>,
    flight_path_m: f64,
    delta_t_us: f64,
    delta_l_m: f64,
    delta_e_us: f64,
    ends: &str,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let py = energies.py();
    let e = energies.as_slice()?;
    let xs = cross_sections.as_slice()?;

    if e.len() != xs.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "energies length ({}) must match cross_sections length ({})",
            e.len(),
            xs.len(),
        )));
    }
    validate_energy_grid(e)?;
    let params = GaussianParams::new(flight_path_m, delta_t_us, delta_l_m, delta_e_us)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;

    sampled_resolution(py, Resolution::Gaussian(params), e, xs, ends)
}

fn sampled_resolution<'py>(
    py: Python<'py>,
    res: Resolution,
    energies: &[f64],
    spectrum: &[f64],
    ends: &str,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    use resolution::SpectrumEnds;
    let choice = match ends {
        "supported" => SpectrumEnds::Supported,
        "nearest" => SpectrumEnds::Nearest,
        _ => {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Choose ends='supported' or ends='nearest'.",
            ));
        }
    };
    let energies = energies.to_vec();
    let spectrum = spectrum.to_vec();
    let resolution::SampledSpectrum {
        values,
        unsupported_points,
        extensions,
    } = py
        .detach(move || res.broaden_sampled(&energies, &spectrum, choice))
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    let result = PyArray1::from_vec(py, values).call_method1(
        "view",
        (py.import("nereids.analysis")?.getattr("_Prediction")?,),
    )?;
    let record = serde_json::json!({
        "ends": ends,
        "unsupported_points": unsupported_points,
        "extensions": extensions,
    });
    result.setattr("provenance", super::analysis::record(py, &record)?)?;
    Ok(result.cast_into()?)
}

/// Load a tabulated resolution function from a VENUS/FTS-format file.
///
/// The file contains reference kernels R(Δt; E_ref) at discrete energies,
/// stored as (TOF_offset_μs, weight) pairs. Kernels are interpolated between
/// reference energies and converted from TOF to energy space during broadening.
///
/// # Arguments
/// - `path` — Path to the resolution file.
/// - `flight_path_m` — Flight path length in meters (source to detector).
///
/// # Returns
///     TabulatedResolution object for use with ``forward_model()`` or
///     ``fit_spectrum()``.
#[pyfunction]
#[pyo3(signature=(path,flight_path_m,*,extend_response_nearest=false))]
fn load_resolution(
    path: &str,
    flight_path_m: f64,
    extend_response_nearest: bool,
) -> PyResult<PyTabulatedResolution> {
    if !flight_path_m.is_finite() || flight_path_m <= 0.0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "flight_path_m must be finite and positive",
        ));
    }

    let mut tab = TabulatedResolution::from_text(&std::fs::read_to_string(path)?, flight_path_m)
        .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("{}", e)))?;

    if extend_response_nearest {
        tab.coverage = resolution::KernelCoverage::nearest();
    }
    Ok(PyTabulatedResolution {
        inner: Arc::new(tab),
    })
}

/// Apply tabulated resolution broadening to a spectrum.
///
/// Convolves the input spectrum with the tabulated instrument resolution
/// function. For each energy point, the kernel is interpolated between
/// reference energies and converted from TOF-offset space to energy space.
///
/// # Arguments
/// - `energies` — Energy grid in eV (1D numpy array, sorted ascending).
/// - `spectrum` — Values to broaden (1D numpy array, same length).
/// - `resolution` — TabulatedResolution or IkedaCarpenter.
/// - `ends` — "supported" for NaN outside the input support or "nearest" to hold endpoint values.
///
/// # Returns
///     1D numpy array with the unsupported count and extended energy ranges in `provenance`.
#[pyfunction]
#[pyo3(name = "apply_resolution",signature=(energies,spectrum,resolution,*,ends))]
fn py_apply_resolution<'py>(
    py: Python<'py>,
    energies: PyReadonlyArray1<f64>,
    spectrum: PyReadonlyArray1<f64>,
    resolution: PyResolution,
    ends: &str,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let e = energies.as_slice()?;
    let s = spectrum.as_slice()?;

    if e.len() != s.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "energies length ({}) must match spectrum length ({})",
            e.len(),
            s.len(),
        )));
    }
    validate_energy_grid(e)?;

    sampled_resolution(py, resolution.into(), e, s, ends)
}

#[pyfunction]
fn _sample_temperature<'py>(
    py: Python<'py>,
    effective_k: f64,
    debye_k: f64,
    lines: Vec<(f64, f64, f64)>,
) -> PyResult<Bound<'py, PyDict>> {
    let value: doppler::SampleTemperature =
        doppler::sample_temperature(effective_k, debye_k, &lines)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    let out = PyDict::new(py);
    out.set_item("effective_k", effective_k)?;
    out.set_item("debye_k", debye_k)?;
    out.set_item("sample_k", value.sample_k)?;
    out.set_item("lines", lines)?;
    out.set_item("weak_binding_ratios", value.weak_binding_ratios)?;
    out.set_item("caution", value.caution)?;
    Ok(out)
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTabulatedResolution>()?;
    m.add_class::<PyCalibration>()?;
    m.add_class::<PyEnergyLaw>()?;
    m.add_class::<PyIkedaCarpenter>()?;
    m.add_function(wrap_pyfunction!(cross_sections, m)?)?;
    m.add_function(wrap_pyfunction!(beer_lambert, m)?)?;
    m.add_function(wrap_pyfunction!(_sample_temperature, m)?)?;
    m.add_function(wrap_pyfunction!(doppler_broaden, m)?)?;
    m.add_function(wrap_pyfunction!(resolution_broaden, m)?)?;
    m.add_function(wrap_pyfunction!(load_resolution, m)?)?;
    m.add_function(wrap_pyfunction!(py_apply_resolution, m)?)?;
    Ok(())
}

/// Reference geometry, instrument resolution and their fitted covariance.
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
            .map(ToString::to_string)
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
    fn active_bounds(&self) -> Vec<String> {
        nereids_analysis::calibration::save(&self.inner)
            .bounds
            .into_iter()
            .map(|b| b.as_deref().unwrap_or("free").to_lowercase())
            .collect()
    }
    /// Return a calibration record suitable for JSON storage.
    fn as_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        super::analysis::record(py, &nereids_analysis::calibration::save(&self.inner))
    }
    /// Read a geometry and resolution record with its covariance.
    #[staticmethod]
    fn from_dict(d: &Bound<'_, PyDict>) -> PyResult<Self> {
        let data = d
            .py()
            .import("json")?
            .call_method1("dumps", (d,))?
            .extract::<String>()?;
        let saved = super::analysis::parse(&data)?;
        let inner = nereids_analysis::calibration::load(saved).map_err(super::analysis::error)?;
        Ok(Self { inner })
    }
}

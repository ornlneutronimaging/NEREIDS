use super::core::PyResonanceData;
use nereids_core::units::EnergyScale;
use nereids_physics::calibration::{Calibration, CalibrationBound};
use nereids_physics::doppler;
use nereids_physics::resolution::ikeda_carpenter::{
    EnergyLaw, IkedaCarpenter, IkedaCarpenterParams, SynthesisGrid,
};
use nereids_physics::resolution::{self, GaussianParams, Resolution, TabulatedResolution};
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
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
        let ic = IkedaCarpenter::new(params, flight_path_m, &grid)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        Ok(Self {
            inner: Arc::new(ic),
        })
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
    fn kernel_at(&self, energy_ev: f64) -> PyResult<(Vec<f64>, Vec<f64>)> {
        self.inner
            .kernel_at(energy_ev)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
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
    dict.set_item("total", PyArray1::from_vec(py, total))?;
    dict.set_item("elastic", PyArray1::from_vec(py, elastic))?;
    dict.set_item("capture", PyArray1::from_vec(py, capture))?;
    dict.set_item("fission", PyArray1::from_vec(py, fission))?;
    dict.set_item("reaction", PyArray1::from_vec(py, reaction))?;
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

/// Build a `Resolution` from Python arguments.
///
/// Validates mutual exclusivity (Gaussian vs. tabulated) and completeness
/// of Gaussian parameters. Returns `None` when no resolution is requested.
pub(super) fn build_resolution(
    flight_path_m: Option<f64>,
    delta_t_us: Option<f64>,
    delta_l_m: Option<f64>,
    resolution: Option<PyResolution>,
    delta_e_us: Option<f64>,
) -> PyResult<Option<Resolution>> {
    let has_gaussian = flight_path_m.is_some() || delta_t_us.is_some() || delta_l_m.is_some();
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
    if let Some(tab) = resolution {
        Ok(Some(tab.into()))
    } else if let (Some(fp), Some(dt), Some(dl)) = (flight_path_m, delta_t_us, delta_l_m) {
        let de = delta_e_us.unwrap_or(0.0);
        let rp = GaussianParams::new(fp, dt, dl, de)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        Ok(Some(Resolution::Gaussian(rp)))
    } else {
        Ok(None)
    }
}

/// Integrate the free-gas cross section for one isotope and reaction channel.
///
/// Energies are positive, increasing values in eV. The temperature is in kelvin.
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
    Ok(PyArray1::from_vec(
        py,
        values.into_iter().map(select).collect(),
    ))
}

/// Apply Gaussian resolution broadening to a cross-section or spectrum array.
///
/// Convolves the input with an energy-dependent Gaussian kernel derived from
/// the instrument's timing uncertainty and flight path length uncertainty.
///
/// # Arguments
/// - `energies` — Energy grid in eV (1D numpy array, sorted ascending).
/// - `cross_sections` — Values to broaden (1D numpy array, same length).
/// - `flight_path_m` — Flight path length in meters (source to detector).
/// - `delta_t_us` — Gaussian timing width W = √2 σ in microseconds.
/// - `delta_l_m` — Gaussian flight path width W = √2 σ in meters.
///
/// # Returns
///     1D numpy array of resolution-broadened values.
///
/// # References
///     SAMMY Manual Section 3.2 (Resolution Broadening).
#[pyfunction]
#[pyo3(signature = (energies, cross_sections, flight_path_m, delta_t_us, delta_l_m, delta_e_us=0.0))]
fn resolution_broaden<'py>(
    py: Python<'py>,
    energies: PyReadonlyArray1<f64>,
    cross_sections: PyReadonlyArray1<f64>,
    flight_path_m: f64,
    delta_t_us: f64,
    delta_l_m: f64,
    delta_e_us: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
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

    if delta_t_us == 0.0 && delta_l_m == 0.0 && delta_e_us == 0.0 {
        return Ok(PyArray1::from_vec(py, xs.to_vec()));
    }

    let e_owned = e.to_vec();
    let xs_owned = xs.to_vec();

    let result =
        py.detach(move || sampled_resolution(&Resolution::Gaussian(params), &e_owned, &xs_owned));
    let result = result.map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("{}", e)))?;
    Ok(PyArray1::from_vec(py, result))
}

fn sampled_resolution(
    res: &Resolution,
    energies: &[f64],
    spectrum: &[f64],
) -> Result<Vec<f64>, resolution::ResolutionError> {
    let grid = resolution::working_grid(energies, res, &[], 0)?;
    res.broaden(&grid, &grid.extend_spectrum(spectrum)?)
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
fn load_resolution(path: &str, flight_path_m: f64) -> PyResult<PyTabulatedResolution> {
    if !flight_path_m.is_finite() || flight_path_m <= 0.0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "flight_path_m must be finite and positive",
        ));
    }

    let tab = TabulatedResolution::from_text(&std::fs::read_to_string(path)?, flight_path_m)
        .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("{}", e)))?;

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
///
/// # Returns
///     1D numpy array of resolution-broadened values.
#[pyfunction]
#[pyo3(name = "apply_resolution")]
fn py_apply_resolution<'py>(
    py: Python<'py>,
    energies: PyReadonlyArray1<f64>,
    spectrum: PyReadonlyArray1<f64>,
    resolution: PyResolution,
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

    let res_fn = resolution.into();

    let e_owned = e.to_vec();
    let s_owned = s.to_vec();

    let result = py.detach(move || sampled_resolution(&res_fn, &e_owned, &s_owned));
    let result = result.map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("{}", e)))?;
    Ok(PyArray1::from_vec(py, result))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTabulatedResolution>()?;
    m.add_class::<PyCalibration>()?;
    m.add_class::<PyEnergyLaw>()?;
    m.add_class::<PyIkedaCarpenter>()?;
    m.add_function(wrap_pyfunction!(cross_sections, m)?)?;
    m.add_function(wrap_pyfunction!(beer_lambert, m)?)?;
    m.add_function(wrap_pyfunction!(doppler_broaden, m)?)?;
    m.add_function(wrap_pyfunction!(resolution_broaden, m)?)?;
    m.add_function(wrap_pyfunction!(load_resolution, m)?)?;
    m.add_function(wrap_pyfunction!(py_apply_resolution, m)?)?;
    Ok(())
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
    fn active_bounds(&self) -> Vec<&'static str> {
        self.inner
            .active_bounds
            .iter()
            .map(|b| match b {
                Some(CalibrationBound::Lower) => "lower",
                Some(CalibrationBound::Undetermined) => "undetermined",
                Some(CalibrationBound::Upper) => "upper",
                None => "free",
            })
            .collect()
    }
    /// Return a calibration record suitable for JSON storage.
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
    /// Read a geometry and resolution record with its covariance.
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
        use nereids_physics::calibration::CalibrationRole::*;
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
                    .find(|r| r.to_string() == name || format!("{r:?}") == name)
                    .ok_or_else(|| PyValueError::new_err("unknown calibration role"))?,
            );
        }
        inner.values = item("values")?.extract()?;
        inner.covariance = item("covariance")?.extract()?;
        inner.active_bounds = item("active_bounds")?
            .extract::<Vec<Option<String>>>()?
            .into_iter()
            .map(|v| match v.as_deref() {
                None | Some("free") => Ok(None),
                Some("Lower" | "lower") => Ok(Some(CalibrationBound::Lower)),
                Some("Upper" | "upper") => Ok(Some(CalibrationBound::Upper)),
                Some("Undetermined" | "undetermined") => Ok(Some(CalibrationBound::Undetermined)),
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

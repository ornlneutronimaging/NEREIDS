//! # nereids-python
//!
//! PyO3 Python bindings for the NEREIDS neutron resonance imaging library.
//!
//! Provides a Pythonic API for:
//! - Computing theoretical transmission spectra (`forward_model`)
//! - Spatial mapping across imaging data (`map_transmission` and `map_counts`)
//! - Trace-detectability analysis (`trace_detectability`)
//! - Energy calibration (`calibrate_transmission` and `calibrate_counts`)
//!
//! ## Typed Input Data API
//!
//! Fit measured count histograms with `fit_counts` or `map_counts`.
//! Fit transmission measured on detector-time centres with `fit_transmission` or `map_transmission`.
//!
//! ## Usage
//! ```python
//! import nereids
//! import numpy as np
//!
//! # Load ENDF data for U-238
//! isotope = nereids.load_endf(92, 238)
//!
//! # Compute transmission spectrum
//! energies = np.linspace(1.0, 30.0, 1000)
//! transmission = nereids.forward_model(energies, [(isotope, 0.001)], temperature_k=293.6)
//!
//! times = [nereids.energy_to_tof(e, 25.) for e in energies]
//! cube = transmission[:, None, None]
//! result = nereids.map_transmission(times, cube, np.full_like(cube, 0.01), [(isotope, 0.001)], flight_path_m=25.)
//! ```

use std::sync::Arc;

type ResonanceTuple = (f64, f64, f64, f64);
type CubePair<'py> = (Bound<'py, PyArray3<f64>>, Bound<'py, PyArray3<f64>>);

use numpy::{
    PyArray1, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3,
    PyUntypedArrayMethods,
};
use pyo3::prelude::*;

use nereids_core::types::{Isotope, IsotopeGroup};
use nereids_endf::resonance::{
    LGroup, Resonance, ResonanceData, ResonanceFormalism, ResonanceRange,
};
use nereids_io::endf::{self, EndfLibrary, EndfRetrievalError};
use nereids_io::reduce::{self as norm, NormalizationParams};
use nereids_io::tof::BeamlineParams;
use nereids_physics::doppler;
use nereids_physics::resolution::ikeda_carpenter::{
    EnergyLaw, IkedaCarpenter, IkedaCarpenterParams, SynthesisGrid,
};
use nereids_physics::resolution::{self, GaussianParams, Resolution, TabulatedResolution};
use nereids_transmission::detectability;

/// Python wrapper for ENDF resonance data.
///
/// Uses `Arc` internally so that `.clone()` in `py.detach()` closures is O(1)
/// (refcount bump) instead of deep-copying the entire resonance dataset.
#[pyclass(name = "ResonanceData", from_py_object)]
#[derive(Clone)]
struct PyResonanceData {
    inner: Arc<ResonanceData>,
}

#[pymethods]
impl PyResonanceData {
    /// String representation.
    fn __repr__(&self) -> String {
        // Formalism-aware count (covers LRF=7 R-matrix-limited spin groups too).
        let n_res: usize = self.inner.total_resonance_count();
        format!(
            "ResonanceData(Z={}, A={}, AWR={:.3}, n_resonances={})",
            self.inner.isotope.z(),
            self.inner.isotope.a(),
            self.inner.awr,
            n_res
        )
    }

    /// Atomic number.
    #[getter]
    fn z(&self) -> u32 {
        self.inner.isotope.z()
    }

    /// Mass number.
    #[getter]
    fn a(&self) -> u32 {
        self.inner.isotope.a()
    }

    /// Atomic weight ratio.
    #[getter]
    fn awr(&self) -> f64 {
        self.inner.awr
    }

    /// Number of resonances (across all ranges and all formalisms).
    ///
    /// Delegates to the formalism-aware
    /// [`ResonanceData::total_resonance_count`], so LRF=7 R-matrix-limited
    /// evaluations (whose resonances live in `rml.spin_groups`, not
    /// `l_groups`) are counted correctly instead of reporting 0.
    #[getter]
    fn n_resonances(&self) -> usize {
        self.inner.total_resonance_count()
    }

    /// Total resonance count across all ranges and formalisms.
    ///
    /// Explicit alias for [`Self::n_resonances`]; both delegate to the
    /// formalism-aware Rust `ResonanceData::total_resonance_count()` (covers
    /// LRF=1/2/3 L-groups and LRF=7 R-matrix-limited spin groups).
    #[getter]
    fn total_resonance_count(&self) -> usize {
        self.inner.total_resonance_count()
    }

    /// Target spin (I) of the first resonance range.
    #[getter]
    fn target_spin(&self) -> f64 {
        self.inner
            .ranges
            .first()
            .map(|r| r.target_spin)
            .unwrap_or(0.0)
    }

    /// Effective scattering radius (fm).
    ///
    /// Returns the global AP from the first range. If AP=0 (common in
    /// ENDF Reich-Moore data that uses energy-dependent radii), falls back
    /// to the first L-group's channel radius APL.
    #[getter]
    fn scattering_radius(&self) -> f64 {
        self.inner
            .ranges
            .first()
            .map(|r| {
                if r.scattering_radius != 0.0 {
                    r.scattering_radius
                } else {
                    // Fall back to first L-group's channel radius
                    r.l_groups.first().map(|lg| lg.apl).unwrap_or(0.0)
                }
            })
            .unwrap_or(0.0)
    }

    /// Orbital angular momentum values (L) present in the data.
    #[getter]
    fn l_values(&self) -> Vec<u32> {
        let mut ls: Vec<u32> = self
            .inner
            .ranges
            .iter()
            .flat_map(|r| &r.l_groups)
            .map(|lg| lg.l)
            .collect();
        ls.sort();
        ls.dedup();
        ls
    }
}

/// Parse a library name string into an `EndfLibrary` enum variant.
fn parse_library_name(library: &str) -> PyResult<EndfLibrary> {
    match library {
        "endf8.0" | "endf/b-viii.0" => Ok(EndfLibrary::EndfB8_0),
        "endf8.1" | "endf/b-viii.1" => Ok(EndfLibrary::EndfB8_1),
        "jeff3.3" => Ok(EndfLibrary::Jeff3_3),
        "jendl5" => Ok(EndfLibrary::Jendl5),
        "tendl2023" | "tendl-2023" => Ok(EndfLibrary::Tendl2023),
        "cendl3.2" | "cendl-3.2" => Ok(EndfLibrary::Cendl3_2),
        _ => Err(pyo3::exceptions::PyValueError::new_err(format!(
            "Unknown library '{}'. Use one of: endf8.0, endf8.1, jeff3.3, jendl5, tendl2023, cendl3.2",
            library
        ))),
    }
}

fn endf_error(error: EndfRetrievalError) -> PyErr {
    use pyo3::exceptions::{PyConnectionError, PyOSError, PyValueError};
    match error {
        e if e.is_unavailable() => PyConnectionError::new_err(e.to_string()),
        EndfRetrievalError::Io(e) => PyOSError::new_err(e.to_string()),
        e => PyValueError::new_err(e.to_string()),
    }
}

/// Python wrapper for isotope groups.
///
/// An isotope group binds multiple isotopes with fixed fractional ratios
/// to a single fitted density parameter. The effective cross-section
/// `σ_eff(E) = Σ fᵢ · σᵢ(E)` reduces the group to a virtual isotope.
#[pyclass(name = "IsotopeGroup", from_py_object)]
#[derive(Clone)]
struct PyIsotopeGroup {
    inner: IsotopeGroup,
    /// Loaded ENDF resonance data for each member (indexed by position).
    resonance_data: Vec<Option<Arc<ResonanceData>>>,
}

#[pymethods]
impl PyIsotopeGroup {
    /// Create a group from all natural isotopes of element Z at IUPAC abundances.
    #[staticmethod]
    fn natural(z: u32) -> PyResult<Self> {
        let group = IsotopeGroup::natural(z)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        let n = group.n_members();
        Ok(Self {
            inner: group,
            resonance_data: vec![None; n],
        })
    }

    /// Create a group from a subset of natural isotopes, re-normalized.
    #[staticmethod]
    fn subset(z: u32, mass_numbers: Vec<u32>) -> PyResult<Self> {
        let group = IsotopeGroup::subset(z, &mass_numbers)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        let n = group.n_members();
        Ok(Self {
            inner: group,
            resonance_data: vec![None; n],
        })
    }

    /// Create a group with arbitrary isotope/ratio pairs.
    ///
    /// Args:
    ///     name: Display name for the group.
    ///     members: List of (z, a, ratio) tuples.
    #[staticmethod]
    fn custom(name: String, members: Vec<(u32, u32, f64)>) -> PyResult<Self> {
        let isotope_members: Vec<(Isotope, f64)> = members
            .into_iter()
            .map(|(z, a, ratio)| {
                let iso = Isotope::new(z, a).map_err(|e| {
                    pyo3::exceptions::PyValueError::new_err(format!("Invalid isotope: {}", e))
                })?;
                Ok((iso, ratio))
            })
            .collect::<PyResult<Vec<_>>>()?;
        let group = IsotopeGroup::custom(name, isotope_members)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        let n = group.n_members();
        Ok(Self {
            inner: group,
            resonance_data: vec![None; n],
        })
    }

    /// Build a group from loaded isotope evaluations and their fixed fractions.
    #[staticmethod]
    fn from_data(name: String, members: Vec<(PyResonanceData, f64)>) -> PyResult<Self> {
        let specs = members
            .iter()
            .map(|(data, f)| (data.inner.isotope, *f))
            .collect();
        let inner = IsotopeGroup::custom(name, specs)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        Ok(Self {
            inner,
            resonance_data: members
                .into_iter()
                .map(|(data, _)| Some(data.inner))
                .collect(),
        })
    }

    /// Fetch and validate ENDF data for all members.
    ///
    /// Raises ConnectionError for an unavailable service, OSError for cache access, and ValueError for an invalid isotope or evaluation.
    ///
    /// Args:
    ///     library: ENDF library name (default "endf8.1").
    #[pyo3(signature = (library=None))]
    fn load_endf(&mut self, py: Python<'_>, library: Option<&str>) -> PyResult<()> {
        let lib = parse_library_name(library.unwrap_or("endf8.1"))?;

        let members = self.inner.members();
        let data = py
            .detach(|| {
                members
                    .iter()
                    .map(|(iso, _)| endf::load_endf(iso, lib).map(|data| Some(Arc::new(data))))
                    .collect::<Result<Vec<_>, _>>()
            })
            .map_err(endf_error)?;
        self.resonance_data = data;
        Ok(())
    }

    /// Group display name.
    #[getter]
    fn name(&self) -> String {
        self.inner.name().to_string()
    }

    /// Number of member isotopes.
    #[getter]
    fn n_members(&self) -> usize {
        self.inner.n_members()
    }

    /// Member isotopes with their fractional ratios.
    ///
    /// Returns a list of ((z, a), ratio) tuples.
    #[getter]
    fn members(&self) -> Vec<((u32, u32), f64)> {
        self.inner
            .members()
            .iter()
            .map(|(iso, ratio)| ((iso.z(), iso.a()), *ratio))
            .collect()
    }

    /// Whether ENDF data has been loaded for all members.
    #[getter]
    fn is_loaded(&self) -> bool {
        self.resonance_data.iter().all(|d| d.is_some())
    }

    /// Get loaded resonance data for all members.
    ///
    /// Returns a list of ResonanceData objects, one per member.
    ///
    /// Raises:
    ///     ValueError: If not all members have loaded ENDF data.
    #[getter]
    fn resonance_data(&self) -> PyResult<Vec<PyResonanceData>> {
        if !self.resonance_data.iter().all(|d| d.is_some()) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Not all group members have loaded ENDF data. Call load_endf() first.",
            ));
        }
        Ok(self
            .resonance_data
            .iter()
            .map(|d| PyResonanceData {
                inner: d.clone().unwrap(),
            })
            .collect())
    }

    fn __repr__(&self) -> String {
        format!(
            "IsotopeGroup(name='{}', n_members={}, loaded={})",
            self.inner.name(),
            self.inner.n_members(),
            self.is_loaded(),
        )
    }
}

/// Python wrapper for tabulated resolution function.
///
/// Uses `Arc` internally so that `.clone()` in `py.detach()` closures is O(1).
#[pyclass(name = "TabulatedResolution", from_py_object)]
#[derive(Clone)]
struct PyTabulatedResolution {
    inner: Arc<TabulatedResolution>,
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
struct PyIkedaCarpenter {
    inner: Arc<IkedaCarpenter>,
}

#[derive(FromPyObject)]
enum PyResolution {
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
    fn as_tabulated(&self) -> PyTabulatedResolution {
        PyTabulatedResolution {
            inner: Arc::new(self.inner.tabulated().clone()),
        }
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
/// Args:
///     energies: Energy grid in eV (1D numpy array).  Must be **strictly
///         ascending**, with every value **finite and positive** — these
///         constraints are enforced by ``validate_energy_grid`` before any
///         physics is evaluated.  Empty grids are accepted and return
///         empty arrays.
///     data: ResonanceData for the isotope.
///
/// Returns:
///     Dictionary with 'total', 'elastic', 'capture', 'fission', and 'reaction' arrays.
///
/// Raises:
///     ValueError: If the grid contains NaN/∞, non-positive entries, or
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

/// Compute theoretical transmission spectrum.
///
/// Resolution broadening can be applied via either Gaussian parameters
/// (``flight_path_m``, ``delta_t_us``, ``delta_l_m``) or a tabulated
/// resolution function (``resolution``). Providing both is an error.
///
/// Either ``isotopes`` or ``groups`` must be provided, but not both.
/// When ``groups`` is provided, each group is expanded into its members with
/// effective densities = group_density × member_ratio.
///
/// Args:
///     energies: Energy grid in eV (1D numpy array).
///     isotopes: List of (ResonanceData, areal_density) tuples (mutually exclusive with groups).
///     temperature_k: Sample temperature in Kelvin (default 293.6).
///     flight_path_m: Flight path in meters for Gaussian resolution (optional).
///     delta_t_us: Gaussian timing W in microseconds (optional).
///     delta_l_m: Gaussian path W in meters (optional).
///     delta_e_us: Exponential tail parameter in SAMMY Deltae units (optional,
///         default None/0.0). When non-zero, adds an exponential tail to the
///         resolution kernel (SAMMY Iesopr=3).
///     resolution: TabulatedResolution or IkedaCarpenter (optional).
///     groups: List of (IsotopeGroup, group_density) tuples (mutually exclusive with isotopes).
///
/// Returns:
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
    let has_isotopes = isotopes.is_some();
    let has_groups = groups.is_some();
    if has_isotopes && has_groups {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Provide either 'isotopes' or 'groups', not both.",
        ));
    }
    if !has_isotopes && !has_groups {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Must provide either 'isotopes' or 'groups'.",
        ));
    }

    // Validate the energy grid up front so invalid input surfaces as
    // ValueError rather than a release-mode `PanicException` from the
    // per-point `assert!(energy_ev.is_finite() && energy_ev > 0.0)` guards
    // added to the SLBW / RML / URR / Reich-Moore leaf paths.  Empty
    // grids are accepted (the downstream `transmission::forward_model`
    // returns an empty vector for an empty grid).
    let e_slice = energies.as_slice()?;
    validate_energy_grid(e_slice)?;
    let e_owned = e_slice.to_vec();

    // Build sample isotopes list from either isotopes or groups
    let sample_isotopes: Vec<(ResonanceData, f64)> = if let Some(isotopes) = isotopes {
        isotopes
            .into_iter()
            .map(|(d, thick)| (Arc::unwrap_or_clone(d.inner), thick))
            .collect()
    } else {
        let groups = groups.unwrap();
        let mut expanded = Vec::new();
        for (group, group_density) in &groups {
            if !group.is_loaded() {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "IsotopeGroup '{}' has not been fully loaded. Call load_endf() first.",
                    group.inner.name(),
                )));
            }
            for (i, (_iso, ratio)) in group.inner.members().iter().enumerate() {
                let rd = Arc::unwrap_or_clone(group.resonance_data[i].clone().unwrap());
                expanded.push((rd, group_density * ratio));
            }
        }
        expanded
    };

    let resolution =
        build_resolution(flight_path_m, delta_t_us, delta_l_m, resolution, delta_e_us)?;
    let t =
        py.detach(move || fitting::preview(&e_owned, &sample_isotopes, temperature_k, resolution))?;
    Ok(PyArray1::from_vec(py, t))
}

/// Convert time-of-flight (μs) to energy (eV).
///
/// Args:
///     tof_us: Time-of-flight in microseconds (must be positive and finite).
///     flight_path_m: Flight path in meters (must be positive and finite).
///
/// Returns:
///     Energy in eV.
///
/// Raises:
///     ValueError: If ``tof_us`` or ``flight_path_m`` is non-positive or
///         non-finite. The underlying conversion returns NaN for such input;
///         the binding rejects it explicitly so a bad TOF axis surfaces as an
///         error here rather than silently poisoning a downstream energy grid.
#[pyfunction]
fn tof_to_energy(tof_us: f64, flight_path_m: f64) -> PyResult<f64> {
    if !tof_us.is_finite() || tof_us <= 0.0 {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "tof_us must be positive and finite, got {tof_us}"
        )));
    }
    if !flight_path_m.is_finite() || flight_path_m <= 0.0 {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "flight_path_m must be positive and finite, got {flight_path_m}"
        )));
    }
    Ok(nereids_core::units::EnergyScale::nominal(flight_path_m).energy_ev(tof_us))
}

/// Convert energy (eV) to time-of-flight (μs).
///
/// Args:
///     energy_ev: Energy in eV (must be positive and finite).
///     flight_path_m: Flight path in meters (must be positive and finite).
///
/// Returns:
///     Time-of-flight in microseconds.
///
/// Raises:
///     ValueError: If ``energy_ev`` or ``flight_path_m`` is non-positive or
///         non-finite (mirrors ``tof_to_energy``).
#[pyfunction]
fn energy_to_tof(energy_ev: f64, flight_path_m: f64) -> PyResult<f64> {
    if !energy_ev.is_finite() || energy_ev <= 0.0 {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "energy_ev must be positive and finite, got {energy_ev}"
        )));
    }
    if !flight_path_m.is_finite() || flight_path_m <= 0.0 {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "flight_path_m must be positive and finite, got {flight_path_m}"
        )));
    }
    Ok(nereids_core::units::EnergyScale::nominal(flight_path_m).tof_us(energy_ev))
}

/// Load the selected library evaluation and verify its isotope.
///
/// Raises ConnectionError for an unavailable service, OSError for cache access, and ValueError for an invalid isotope or evaluation.
///
/// Args:
///     z: Atomic number (e.g. 92 for uranium).
///     a: Mass number (e.g. 238).
///     library: ENDF library name. One of "endf8.0", "endf8.1" (default),
///              "jeff3.3", "jendl5", "tendl2023", "cendl3.2".
///     mat: ENDF material number. The library table supplies the default.
///
/// Returns:
///     ResonanceData parsed from the ENDF file.
#[pyfunction]
#[pyo3(signature = (z, a, library="endf8.1", mat=None))]
fn load_endf(
    py: Python<'_>,
    z: u32,
    a: u32,
    library: &str,
    mat: Option<u32>,
) -> PyResult<PyResonanceData> {
    let lib = parse_library_name(library)?;

    let isotope = Isotope::new(z, a)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("Invalid isotope: {}", e)))?;

    let data = py
        .detach(|| match mat {
            Some(mat) => endf::load_endf_with_mat(&isotope, lib, mat),
            None => endf::load_endf(&isotope, lib),
        })
        .map_err(endf_error)?;

    Ok(PyResonanceData {
        inner: Arc::new(data),
    })
}

/// Load a local ENDF text file or ZIP archive.
///
/// Raises OSError if the file cannot be read and ValueError if the evaluation is invalid.
///
/// Args:
///     path: Path to an ENDF-format file on disk.
///
/// Returns:
///     ResonanceData parsed from the file.
#[pyfunction]
fn load_endf_file(py: Python<'_>, path: &str) -> PyResult<PyResonanceData> {
    let (data, _) = py
        .detach(|| endf::EndfRetriever::read_local(std::path::Path::new(path)))
        .map_err(endf_error)?;
    Ok(PyResonanceData {
        inner: Arc::new(data),
    })
}

/// Create ResonanceData from parameters (for testing/custom isotopes).
///
/// Args:
///     z: Atomic number.
///     a: Mass number.
///     awr: Atomic weight ratio.
///     scattering_radius: Scattering radius in fm.
///     resonances: List of (energy_eV, j, gn, gg) tuples for L=0.
///     target_spin: Target nuclear spin (default 0.0).
///     l_groups: Optional list of (l_value, [(energy, j, gn, gg), ...]) tuples
///               for multiple L-groups. If provided, the ``resonances`` parameter
///               is ignored.
///     formalism: Resonance formalism to use. Accepted values:
///                - ``None`` or ``"reich_moore"`` (also ``"ReichMoore"``, ``"rm"``,
///                  ``"RM"``, ``"reich-moore"``) — Reich-Moore R-matrix (default).
///                - ``"slbw"`` or ``"SLBW"`` — Single-Level Breit-Wigner.
///
/// Returns:
///     ResonanceData object.
#[pyfunction]
#[pyo3(signature = (z, a, awr, scattering_radius, resonances, target_spin=0.0, l_groups=None, formalism=None))]
#[allow(clippy::too_many_arguments)]
fn create_resonance_data(
    z: u32,
    a: u32,
    awr: f64,
    scattering_radius: f64,
    resonances: Vec<(f64, f64, f64, f64)>,
    target_spin: f64,
    l_groups: Option<Vec<(u32, Vec<ResonanceTuple>)>>,
    formalism: Option<&str>,
) -> PyResult<PyResonanceData> {
    let res_formalism = match formalism {
        Some("slbw" | "SLBW") => ResonanceFormalism::SLBW,
        Some("reich_moore" | "ReichMoore" | "reich-moore" | "rm" | "RM") | None => {
            ResonanceFormalism::ReichMoore
        }
        Some(other) => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Unknown formalism '{other}'. Use 'slbw' or 'reich_moore'."
            )));
        }
    };
    let groups = match l_groups {
        Some(lg) => lg
            .into_iter()
            .map(|(l_val, res_list)| LGroup {
                l: l_val,
                awr,
                apl: 0.0,
                qx: 0.0,
                lrx: 0,
                resonances: res_list
                    .into_iter()
                    .map(|(energy, j, gn, gg)| Resonance {
                        energy,
                        j,
                        gn,
                        gg,
                        gfa: 0.0,
                        gfb: 0.0,
                    })
                    .collect(),
            })
            .collect(),
        None => {
            let res: Vec<Resonance> = resonances
                .into_iter()
                .map(|(energy, j, gn, gg)| Resonance {
                    energy,
                    j,
                    gn,
                    gg,
                    gfa: 0.0,
                    gfb: 0.0,
                })
                .collect();
            vec![LGroup {
                l: 0,
                awr,
                apl: 0.0,
                qx: 0.0,
                lrx: 0,
                resonances: res,
            }]
        }
    };

    Ok(PyResonanceData {
        inner: Arc::new(ResonanceData {
            smooth: Default::default(),
            isotope: Isotope::new(z, a).map_err(|e| {
                pyo3::exceptions::PyValueError::new_err(format!("Invalid isotope: {}", e))
            })?,
            za: z * 1000 + a,
            awr,
            ranges: vec![ResonanceRange {
                energy_low: 1e-5,
                energy_high: 1e6,
                resolved: true,
                formalism: res_formalism,
                target_spin,
                scattering_radius,
                naps: 1,
                l_groups: groups,
                rml: None,
                urr: None,
                ap_table: None,
                r_external: vec![],
            }],
        }),
    })
}

/// Beer-Lambert transmission: T = exp(-thickness * sigma).
///
/// Args:
///     cross_sections: Cross-sections in barns (1D numpy array).
///     thickness: Areal density in atoms/barn.
///
/// Returns:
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

/// Validate that an energy grid is finite, positive, and sorted ascending.
/// Empty grids are accepted (callers that need non-empty should use
/// `require_non_empty_energy_grid` instead).
fn validate_energy_grid(e: &[f64]) -> PyResult<()> {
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

/// Validate that an energy grid is **non-empty**, finite, positive, and sorted.
fn require_non_empty_energy_grid(e: &[f64]) -> PyResult<()> {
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
fn build_resolution(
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
/// This is the same broadening applied internally by `forward_model()`, but
/// exposed here for independent use on arbitrary arrays.
///
/// Args:
///     energies: Energy grid in eV (1D numpy array, sorted ascending).
///     cross_sections: Values to broaden (1D numpy array, same length).
///     flight_path_m: Flight path length in meters (source to detector).
///     delta_t_us: Gaussian timing width W = √2 σ in microseconds.
///     delta_l_m: Gaussian flight path width W = √2 σ in meters.
///
/// Returns:
///     1D numpy array of resolution-broadened values.
///
/// Reference:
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

    // Copy numpy slices to owned vectors so we can release the GIL.
    let e_owned = e.to_vec();
    let xs_owned = xs.to_vec();

    // Release the GIL for the resolution broadening convolution.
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
    let grid = resolution::working_grid(energies, res)?;
    res.broaden(&grid, &grid.extend_spectrum(spectrum)?)
}

/// Load a tabulated resolution function from a VENUS/FTS-format file.
///
/// The file contains reference kernels R(Δt; E_ref) at discrete energies,
/// stored as (TOF_offset_μs, weight) pairs. Kernels are interpolated between
/// reference energies and converted from TOF to energy space during broadening.
///
/// Args:
///     path: Path to the resolution file.
///     flight_path_m: Flight path length in meters (source to detector).
///
/// Returns:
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
/// Args:
///     energies: Energy grid in eV (1D numpy array, sorted ascending).
///     spectrum: Values to broaden (1D numpy array, same length).
///     resolution: TabulatedResolution or IkedaCarpenter.
///
/// Returns:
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

    // Copy numpy slices to owned vectors so we can release the GIL.
    let e_owned = e.to_vec();
    let s_owned = s.to_vec();

    let result = py.detach(move || sampled_resolution(&res_fn, &e_owned, &s_owned));
    let result = result.map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("{}", e)))?;
    Ok(PyArray1::from_vec(py, result))
}

/// Parse a Python-facing pixel-value policy string.
///
/// Accepted values: ``"reject"`` (default — negative or non-finite pixels
/// are an error), ``"clip"`` (clamp negatives to 0.0; NaN still errors),
/// ``"allow"`` (verbatim pass-through for pre-normalized transmission).
fn parse_pixel_policy(policy: &str) -> PyResult<nereids_io::tiff::PixelValuePolicy> {
    use nereids_io::tiff::PixelValuePolicy;
    match policy {
        "reject" => Ok(PixelValuePolicy::Reject),
        "clip" => Ok(PixelValuePolicy::ClipToZero),
        "allow" => Ok(PixelValuePolicy::Allow),
        other => Err(pyo3::exceptions::PyValueError::new_err(format!(
            "invalid pixel_policy '{}': expected \"reject\", \"clip\", or \"allow\"",
            other
        ))),
    }
}

/// True when `e` is an [`IoError::FileNotFound`] whose underlying OS error
/// kind is genuinely `NotFound`.
///
/// `IoError::FileNotFound` wraps *any* `std::io::Error` raised while
/// opening a path (permission denied, `InvalidInput`, ...), so mapping the
/// variant unconditionally to Python ``FileNotFoundError`` would mislabel
/// e.g. a permission-denied file as missing.  Callers use this guard and
/// fall through to ``OSError`` for every other kind.
///
/// [`IoError::FileNotFound`]: nereids_io::error::IoError::FileNotFound
fn is_genuine_not_found(e: &nereids_io::error::IoError) -> bool {
    matches!(
        e,
        nereids_io::error::IoError::FileNotFound(_, source)
            if source.kind() == std::io::ErrorKind::NotFound
    )
}

/// Emit Python ``UserWarning``s for semantically significant TIFF-load
/// events recorded in a [`nereids_io::tiff::TiffLoadInfo`].
///
/// Python callers otherwise have zero observability of chunk summing (a
/// semantic change versus the old concatenate behavior: the returned stack
/// is the element-wise *sum* of k DAQ chunks), of a *mixed* folder whose
/// non-conforming files disabled chunk detection (silently reinstating the
/// legacy concatenated load — potentially a k× stack), and of
/// negative-pixel clipping under ``pixel_policy="clip"`` — all alter the
/// data relative to the caller's expectation, so they are surfaced as
/// warnings the caller can catch, filter, or escalate with the stdlib
/// ``warnings`` module (mirroring the GUI's provenance-log entries for the
/// same events).
///
/// ``stacklevel=1`` attributes the warning to the frame that invoked this
/// pyo3 function — which *is* the Python call site: extension functions
/// execute inside the caller's Python frame without pushing a frame of
/// their own, so there is no "extension frame" to skip.
fn emit_tiff_load_warnings(
    py: Python<'_>,
    info: &nereids_io::tiff::TiffLoadInfo,
) -> PyResult<()> {
    /// ``warnings.warn`` stacklevel.  pyo3 ``#[pyfunction]``s run in the
    /// *caller's* Python frame (no extension frame exists), so level 1 is
    /// already the Python call site; 2 would blame the caller's caller
    /// (empirically: pytest internals when called from the test suite).
    const WARN_STACKLEVEL: i32 = 1;
    let mut messages: Vec<String> = Vec::new();
    if info.chunks_summed {
        let ids: Vec<String> = info.chunk_ids.iter().map(|id| id.to_string()).collect();
        messages.push(format!(
            "summed {} DAQ chunks ({}) element-wise into one stack; \
             pass sum_chunks=False to load the raw per-file stack instead",
            info.n_chunks,
            ids.join(", "),
        ));
    }
    if info.n_unrecognized_files > 0 {
        messages.push(format!(
            "{} file(s) did not match the chunk naming pattern (e.g. {}); \
             chunk detection disabled, frames loaded in lexicographic order \
             — check for stray TIFFs or pass pattern=... to exclude them",
            info.n_unrecognized_files,
            info.unrecognized_examples.join(", "),
        ));
    }
    if info.chunk_inconsistent {
        // Chunk-patterned files that are internally inconsistent (ragged
        // frame counts/sets or a duplicate (chunk, frame) pair).  With
        // sum_chunks=True this is a ValueError; the caller passed
        // sum_chunks=False, so the files were concatenated lexicographically
        // verbatim instead of raising — surface that so a ragged folder that
        // would otherwise error is not silently accepted.
        messages.push(
            "DAQ chunks are internally inconsistent (ragged frame counts/sets \
             or duplicate (chunk, frame) pairs); loaded as the lexicographic \
             concatenation of all files because sum_chunks=False — pass \
             sum_chunks=True to make this a hard error instead"
                .to_string(),
        );
    }
    if info.n_clipped_pixels > 0 {
        messages.push(format!(
            "{} negative pixel(s) clipped to 0.0 under pixel_policy=\"clip\"",
            info.n_clipped_pixels,
        ));
    }
    let category = py.get_type::<pyo3::exceptions::PyUserWarning>();
    for msg in messages {
        // The messages above are built from numeric fields and contain no
        // NUL bytes, but map the error instead of unwrapping on principle.
        let c_msg = std::ffi::CString::new(msg).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "internal TIFF-load warning message contained a NUL byte: {e}"
            ))
        })?;
        PyErr::warn(py, category.as_any(), &c_msg, WARN_STACKLEVEL)?;
    }
    Ok(())
}

/// Load a multi-frame TIFF file into a 3D numpy array.
///
/// Each TIFF frame becomes one slice along the first axis.
/// Data is converted to float64 regardless of the source pixel type.
///
/// Args:
///     path: Path to the multi-frame TIFF file.
///     pixel_policy: ``"reject"`` (default) errors on negative or
///         non-finite pixels — raw counts are non-negative by
///         construction, so a violation signals corruption (mask corrupt
///         readout pixels per acquisition with ``detect_bad_pixels()``
///         instead).  ``"clip"`` clamps negatives to 0.0 (NaN still
///         errors).  ``"allow"`` passes all values through verbatim —
///         use for pre-normalized transmission stacks.
///
/// Returns:
///     3D numpy array with shape (n_frames, height, width).
///
/// Warns:
///     UserWarning: When ``pixel_policy="clip"`` clamped one or more
///         negative pixels (the message reports the count).
///
/// Raises:
///     FileNotFoundError: If the file does not exist.
///     ValueError: For bad pixel values under the active policy, or an
///         invalid ``pixel_policy`` string.
///     IOError: For TIFF decoding errors or other I/O failures
///         (e.g. permission denied).
#[pyfunction]
#[pyo3(signature = (path, pixel_policy="reject"))]
fn load_tiff_stack<'py>(
    py: Python<'py>,
    path: &str,
    pixel_policy: &str,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    let policy = parse_pixel_policy(pixel_policy)?;
    if std::path::Path::new(path).is_dir() {
        return Err(pyo3::exceptions::PyIsADirectoryError::new_err(
            path.to_owned(),
        ));
    }
    let (arr, info) = nereids_io::tiff::load(
        std::path::Path::new(path),
        None,
        &nereids_io::tiff::TiffOptions {
            pixel_policy: policy,
            ..Default::default()
        },
    )
    .map_err(|e| match &e {
        nereids_io::error::IoError::BadPixelValue { .. } => {
            pyo3::exceptions::PyValueError::new_err(format!("{}", e))
        }
        err if is_genuine_not_found(err) => {
            pyo3::exceptions::PyFileNotFoundError::new_err(format!("{}", e))
        }
        _ => pyo3::exceptions::PyIOError::new_err(format!("{}", e)),
    })?;
    emit_tiff_load_warnings(py, &info)?;
    Ok(PyArray3::from_owned_array(py, arr))
}

/// Load a folder of single-frame TIFFs into a 3D numpy array.
///
/// Chunked VENUS folders (files named ``<prefix>_<chunk>_<frame>.tif``)
/// are detected automatically: when every filename follows the convention
/// with one common prefix, frames are ordered by numeric frame index and
/// chunks covering identical frame ranges are summed element-wise
/// (``sum_chunks=True``, the default).  Ragged chunks or duplicate
/// (chunk, frame) pairs are an error under the default summing path — never
/// a silent stack; with ``sum_chunks=False`` they are instead loaded as the
/// lexicographic concatenation (there is nothing to corrupt when not
/// summing) and flagged via ``chunk_inconsistent`` (see below).  Folders not
/// following the convention (or with several distinct prefixes) load in
/// lexicographic filename order, so name legacy files with zero-padded
/// indices (e.g., ``frame_0001.tif``, ``frame_0002.tif``, ...).  A *mixed*
/// folder — at least one chunk-patterned name alongside files that do not
/// match (a stray overview TIFF, a misnamed frame) — also loads
/// lexicographically, with a ``UserWarning`` counting the non-conforming
/// files (naming up to three).
///
/// The chunk heuristic assumes **one acquisition per folder** (the VENUS
/// autoreduce layout: one run folder per directory).  It cannot
/// distinguish same-prefix sibling *runs* co-located in one folder from
/// DAQ chunks — they would be summed.  Use ``pattern`` to select one run,
/// or ``sum_chunks=False``, when a folder may hold multiple runs.
///
/// Args:
///     folder: Path to the directory containing TIFF files.
///     pattern: Optional glob pattern matched against each filename (not the
///              full path).  Supports ``*`` and ``?`` wildcards
///              (case-insensitive).  Only files with ``.tif`` or ``.tiff``
///              extensions are ever loaded; the pattern adds an additional
///              filename filter on top of that.
///     sum_chunks: Sum DAQ chunks element-wise when a chunked folder is
///                 detected (default ``True``).  ``False`` loads the legacy
///                 lexicographic concatenation of all files.  The flag only
///                 affects folders with **two or more** chunks: a
///                 *consistent* single-chunk (or non-chunk-patterned)
///                 folder loads identically either way — chunk-patterned
///                 names in numeric frame order, others lexicographically.
///                 It also
///                 decides how *inconsistent* chunks are handled: ragged or
///                 duplicated chunks raise ``ValueError`` with
///                 ``sum_chunks=True`` but, with ``sum_chunks=False``, load
///                 as the lexicographic concatenation and set
///                 ``chunk_inconsistent`` (a ``UserWarning`` is emitted).
///     pixel_policy: ``"reject"`` (default) errors on negative or
///         non-finite pixels; ``"clip"`` clamps negatives to 0.0 (NaN
///         still errors); ``"allow"`` passes values through verbatim (for
///         pre-normalized transmission stacks).
///     return_info: Keyword-only.  When ``True``, return ``(array, info)``
///         where ``info`` is a dict with keys ``n_files``, ``n_chunks``,
///         ``chunk_ids``, ``chunks_summed``, ``n_clipped_pixels``,
///         ``n_unrecognized_files`` (files that broke chunk detection in a
///         mixed folder; 0 otherwise), ``unrecognized_examples`` (up to
///         three of their names), and ``chunk_inconsistent`` (``True`` when
///         inconsistent chunks were concatenated under ``sum_chunks=False``
///         instead of raising) (default ``False`` — return just the array).
///
/// Returns:
///     3D numpy array with shape (n_frames, height, width), dtype float64;
///     or an ``(array, info)`` tuple when ``return_info=True``.
///
/// Warns:
///     UserWarning: When chunks were summed element-wise (the message
///         names the chunk count and ids and the ``sum_chunks=False``
///         escape hatch), when a mixed folder disabled chunk detection
///         (the message counts the non-conforming files and names up to
///         three), when inconsistent chunks were concatenated under
///         ``sum_chunks=False`` instead of raising, and when
///         ``pixel_policy="clip"`` clamped one or more negative pixels (the
///         message reports the count).
///
/// Raises:
///     FileNotFoundError: If the folder does not exist, or no files match
///         the pattern.
///     NotADirectoryError: If the provided path exists but is not a
///         directory.
///     ValueError: If matched frames have inconsistent dimensions, the
///         chunked layout is internally inconsistent *and*
///         ``sum_chunks=True`` (with ``sum_chunks=False`` an inconsistent
///         layout is concatenated and flagged, not raised), a pixel value
///         violates the active policy, or ``pixel_policy`` is invalid.
///     IOError: For TIFF decoding errors or other I/O failures.
#[pyfunction]
#[pyo3(signature = (folder, pattern=None, sum_chunks=true, pixel_policy="reject", *, return_info=false))]
fn load_tiff_folder<'py>(
    py: Python<'py>,
    folder: &str,
    pattern: Option<&str>,
    sum_chunks: bool,
    pixel_policy: &str,
    return_info: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let options = nereids_io::tiff::TiffOptions {
        sum_chunks,
        pixel_policy: parse_pixel_policy(pixel_policy)?,
    };
    if std::path::Path::new(folder)
        .metadata()
        .is_ok_and(|m| !m.is_dir())
    {
        return Err(pyo3::exceptions::PyNotADirectoryError::new_err(
            folder.to_owned(),
        ));
    }
    let (arr, info) = nereids_io::tiff::load(std::path::Path::new(folder), pattern, &options)
        .map_err(|e| match &e {
            nereids_io::error::IoError::NoMatchingFiles { .. } => {
                pyo3::exceptions::PyFileNotFoundError::new_err(format!("{}", e))
            }
            nereids_io::error::IoError::NotADirectory(_) => {
                pyo3::exceptions::PyNotADirectoryError::new_err(format!("{}", e))
            }
            err if is_genuine_not_found(err) => {
                pyo3::exceptions::PyFileNotFoundError::new_err(format!("{}", e))
            }
            nereids_io::error::IoError::DimensionMismatch { .. } => {
                pyo3::exceptions::PyValueError::new_err(format!("{}", e))
            }
            nereids_io::error::IoError::ChunkMismatch { .. } => {
                pyo3::exceptions::PyValueError::new_err(format!("{}", e))
            }
            nereids_io::error::IoError::BadPixelValue { .. } => {
                pyo3::exceptions::PyValueError::new_err(format!("{}", e))
            }
            _ => pyo3::exceptions::PyIOError::new_err(format!("{}", e)),
        })?;
    emit_tiff_load_warnings(py, &info)?;
    let arr = PyArray3::from_owned_array(py, arr);
    if return_info {
        let d = pyo3::types::PyDict::new(py);
        d.set_item("n_files", info.n_files)?;
        d.set_item("n_chunks", info.n_chunks)?;
        d.set_item("chunk_ids", info.chunk_ids)?;
        d.set_item("chunks_summed", info.chunks_summed)?;
        d.set_item("n_clipped_pixels", info.n_clipped_pixels)?;
        d.set_item("n_unrecognized_files", info.n_unrecognized_files)?;
        d.set_item("unrecognized_examples", info.unrecognized_examples)?;
        d.set_item("chunk_inconsistent", info.chunk_inconsistent)?;
        Ok((arr, d).into_pyobject(py)?.into_any())
    } else {
        Ok(arr.into_any())
    }
}

/// Read a VENUS ``*_Spectra.txt`` TOF sidecar into bin edges (µs).
///
/// The sidecar's first CSV column is each frame's start time in SECONDS
/// (one row per TOF frame; the second column is counts).  Values are
/// converted to microseconds and the closing edge of the last frame is
/// synthesized by extrapolating the last frame width, yielding N+1
/// ascending edges for N rows — exactly what ``tof_to_energy_centers``
/// expects.  Bin uniformity is not enforced (MCP shutter segments change
/// the frame width mid-run).
///
/// The start-time = left-bin-edge semantics is verified on measured
/// VENUS autoreduce output: every ``shutter_time`` value is an exact
/// integer multiple of the bin width, which only edges (not centers)
/// satisfy.  Note PLEIADES uses these values directly as frame TOFs,
/// which differs by half a bin width; see the NEREIDS data-io guide.
///
/// A sidecar whose first start time is exactly 0 s parses fine, but the
/// t = 0 edge cannot be energy-converted (E is undefined at t = 0) —
/// crop the first frame from BOTH the stack and the edges
/// (``stack[1:]``, ``edges[1:]``) before conversion.  Real autoreduce
/// sidecars start after the pre-trigger bins (e.g. at 1.12 µs), so this
/// only arises for hand-made files.
///
/// Args:
///     path: Path to the ``*_Spectra.txt`` sidecar file.
///     n_frames: When given, validate the edge count against the TIFF
///         stack's frame count (``n_frames + 1`` edges).
///
/// Returns:
///     1D numpy array of N+1 ascending TOF bin edges in microseconds.
///
/// Raises:
///     FileNotFoundError: If the sidecar file does not exist (genuinely
///         missing — other open failures such as permission denied raise
///         ``OSError`` instead).
///     ValueError: For malformed content (fewer than 2 rows, non-finite
///         or non-increasing start times, a negative first start) or an
///         edge/frame count mismatch.
///     IOError: For other I/O failures (e.g. permission denied).
#[pyfunction]
#[pyo3(signature = (path, n_frames=None))]
fn read_tof_sidecar<'py>(
    py: Python<'py>,
    path: &str,
    n_frames: Option<usize>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let edges = nereids_io::spectrum::read(
        std::path::Path::new(path),
        nereids_io::spectrum::SpectrumFormat::FrameStartsSeconds,
        n_frames,
    )
    .map_err(|e| match &e {
        nereids_io::error::IoError::InvalidParameter(_)
        | nereids_io::error::IoError::ShapeMismatch(_) => {
            pyo3::exceptions::PyValueError::new_err(format!("{}", e))
        }
        err if is_genuine_not_found(err) => {
            pyo3::exceptions::PyFileNotFoundError::new_err(format!("{}", e))
        }
        _ => pyo3::exceptions::PyIOError::new_err(format!("{}", e)),
    })?;
    Ok(PyArray1::from_vec(py, edges))
}

/// Normalize raw sample and open-beam data to transmission.
///
/// Computes T = (C_sample / C_ob) × (PC_ob / PC_sample) with Poisson
/// uncertainty propagation.
///
/// Args:
///     sample: 3D numpy array of raw sample counts (n_tof, height, width).
///     open_beam: 3D numpy array of open-beam counts (same shape).
///     pc_sample: Proton charge for the sample measurement.
///     pc_ob: Proton charge for the open-beam measurement.
///     dark_current: Optional 2D numpy array (height, width) to subtract.
///
/// Returns:
///     Tuple of (transmission, uncertainty) as 3D numpy arrays.
#[pyfunction]
#[pyo3(signature = (sample, open_beam, pc_sample, pc_ob, dark_current=None))]
fn normalize<'py>(
    py: Python<'py>,
    sample: PyReadonlyArray3<f64>,
    open_beam: PyReadonlyArray3<f64>,
    pc_sample: f64,
    pc_ob: f64,
    dark_current: Option<PyReadonlyArray2<f64>>,
) -> PyResult<CubePair<'py>> {
    // Validate shapes using cheap PyReadonly views before cloning
    let s_shape = sample.shape();
    let ob_shape = open_beam.shape();
    if s_shape != ob_shape {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "sample shape {:?} must match open_beam shape {:?}",
            s_shape, ob_shape,
        )));
    }

    if let Some(ref dc_arr) = dark_current {
        let dc_shape = dc_arr.shape();
        if dc_shape[0] != s_shape[1] || dc_shape[1] != s_shape[2] {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "dark_current shape ({}, {}) must match spatial dimensions ({}, {}) of sample",
                dc_shape[0], dc_shape[1], s_shape[1], s_shape[2],
            )));
        }
    }

    // Clone arrays only after all validation passes
    let s = sample.as_array().to_owned();
    let ob = open_beam.as_array().to_owned();
    let dc = dark_current.map(|d| d.as_array().to_owned());

    let params = NormalizationParams {
        proton_charge_sample: pc_sample,
        proton_charge_ob: pc_ob,
    };

    // Release the GIL for the normalization computation.
    let result = py.detach(move || norm::normalize(&s, &ob, &params, dc.as_ref()));
    let result = result.map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("{}", e)))?;

    Ok((
        PyArray3::from_owned_array(py, result.transmission),
        PyArray3::from_owned_array(py, result.uncertainty),
    ))
}

/// Convert TOF bin edges to energy bin centers.
///
/// Returns the geometric mean of adjacent energy bin edges (ascending order).
/// This is the standard energy grid for neutron resonance analysis.
///
/// Args:
///     tof_edges: 1D numpy array of TOF bin edges in microseconds (ascending).
///     flight_path_m: Total flight path in meters.
///     delay_us: Electronic/moderator delay in microseconds (default 0.0).
///
/// Returns:
///     1D numpy array of energy bin centers in eV (ascending).
///     Length = len(tof_edges) - 1.
#[pyfunction]
#[pyo3(signature = (tof_edges, flight_path_m, delay_us=0.0))]
fn tof_to_energy_centers<'py>(
    py: Python<'py>,
    tof_edges: PyReadonlyArray1<f64>,
    flight_path_m: f64,
    delay_us: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let edges = tof_edges.as_slice()?;
    let params = BeamlineParams {
        flight_path_m,
        delay_us,
    };

    let centers = nereids_io::tof::tof_edges_to_energy_centers(edges, &params)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("{}", e)))?;

    Ok(PyArray1::from_owned_array(py, centers))
}

// ── Element / isotope utilities ──────────────────────────────────────

/// Get the element symbol for a given atomic number Z.
///
/// Args:
///     z: Atomic number (e.g. 92 for uranium).
///
/// Returns:
///     Element symbol (e.g. "U"), or None if Z is out of range.
#[pyfunction]
#[pyo3(name = "element_symbol")]
fn py_element_symbol(z: u32) -> Option<String> {
    endf_mat::element_symbol(z).map(|s| s.to_string())
}

/// Get the element name for a given atomic number Z.
///
/// Args:
///     z: Atomic number (e.g. 92 for uranium).
///
/// Returns:
///     Element name (e.g. "Uranium"), or None if Z is out of range.
#[pyfunction]
#[pyo3(name = "element_name")]
fn py_element_name(z: u32) -> Option<String> {
    endf_mat::element_name(z).map(|s| s.to_string())
}

/// Parse an isotope string like "U-238" into (Z, A).
///
/// Args:
///     s: Isotope string in "Symbol-A" format (e.g. "U-238", "Fe-56").
///
/// Returns:
///     Tuple (z, a) or None if the string cannot be parsed.
#[pyfunction]
#[pyo3(name = "parse_isotope_str")]
fn py_parse_isotope_str(s: &str) -> Option<(u32, u32)> {
    Isotope::parse(s).map(|iso| (iso.z(), iso.a()))
}

/// Get the natural isotopic abundance for a specific isotope.
///
/// Args:
///     z: Atomic number.
///     a: Mass number.
///
/// Returns:
///     Abundance as a fraction (0.0 to 1.0), or None for synthetic isotopes.
#[pyfunction]
#[pyo3(name = "natural_abundance")]
fn py_natural_abundance(z: u32, a: u32) -> Option<f64> {
    Isotope::new(z, a)
        .ok()
        .and_then(|iso| iso.natural_abundance())
}

/// Get all naturally occurring isotopes for an element.
///
/// Args:
///     z: Atomic number (e.g. 74 for tungsten).
///
/// Returns:
///     List of ((z, a), abundance) tuples for all stable isotopes.
#[pyfunction]
#[pyo3(name = "natural_isotopes")]
fn py_natural_isotopes(z: u32) -> Vec<((u32, u32), f64)> {
    nereids_core::types::Isotope::natural_isotopes(z)
        .into_iter()
        .map(|(iso, frac)| ((iso.z(), iso.a()), frac))
        .collect()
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

/// Compute trace-detectability for a matrix + trace isotope pair.
///
/// Determines whether a trace isotope is detectable at a given concentration
/// (in ppm) within a matrix, by computing the peak spectral SNR over the
/// supplied energy window.
///
/// Resolution broadening can be applied via either Gaussian parameters
/// (``flight_path_m``, ``delta_t_us``, ``delta_l_m``) or a tabulated
/// resolution function (``resolution``). Providing both is an error.
///
/// Args:
///     matrix: ResonanceData for the matrix isotope.
///     matrix_density: Matrix areal density in atoms/barn.
///     trace: ResonanceData for the trace isotope.
///     trace_ppm: Trace concentration in ppm by atom.
///     energies: Energy grid in eV (1D numpy array, sorted ascending).
///     i0: Expected counts per energy bin (for Poisson noise estimate).
///     temperature_k: Sample temperature in Kelvin (default 293.6).
///     flight_path_m: Flight path for Gaussian resolution (optional).
///     delta_t_us: Timing W in microseconds for Gaussian resolution (optional).
///     delta_l_m: Path W in meters for Gaussian resolution (optional).
///     resolution: TabulatedResolution or IkedaCarpenter for instrument broadening (optional).
///     snr_threshold: Detection threshold in σ (default 3.0).
///
/// Returns:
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

    if matrix_density <= 0.0 || !matrix_density.is_finite() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "matrix_density must be finite and positive",
        ));
    }
    if trace_ppm < 0.0 || !trace_ppm.is_finite() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "trace_ppm must be finite and non-negative",
        ));
    }
    if i0 <= 0.0 || !i0.is_finite() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "i0 must be finite and positive",
        ));
    }
    if !temperature_k.is_finite() || temperature_k < 0.0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "temperature_k must be finite and non-negative",
        ));
    }
    if snr_threshold < 0.0 || !snr_threshold.is_finite() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "snr_threshold must be finite and non-negative",
        ));
    }

    let res_fn = build_resolution(flight_path_m, delta_t_us, delta_l_m, resolution, delta_e_us)?;

    // Clone data to owned types so we can release the GIL.
    let e_owned = e.to_vec();
    let matrix_data = matrix.inner.clone();
    let trace_data = trace.inner.clone();

    // Release the GIL for the detectability computation.
    // Wrap single matrix in a vec — Rust API supports multi-matrix but Python
    // API preserves backward compatibility with a single matrix argument.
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
        .map_err(|e| format!("trace_detectability failed: {e:?}"))
    });
    let report = report.map_err(pyo3::exceptions::PyValueError::new_err)?;

    Ok(PyTraceDetectabilityReport { inner: report })
}

/// Survey multiple trace candidates against a single matrix.
///
/// Returns a list of
/// ``(isotope_name, TraceDetectabilityReport)`` tuples sorted by
/// ``peak_snr`` descending.
///
/// Resolution broadening can be applied via either Gaussian parameters
/// (``flight_path_m``, ``delta_t_us``, ``delta_l_m``) or a tabulated
/// resolution function (``resolution``). Providing both is an error.
///
/// Args:
///     matrix: ResonanceData for the matrix isotope.
///     matrix_density: Matrix areal density in atoms/barn.
///     trace_candidates: List of ResonanceData for candidate trace isotopes.
///     trace_ppm: Trace concentration in ppm by atom.
///     energies: Energy grid in eV (1D numpy array, sorted ascending).
///     i0: Expected counts per energy bin (for Poisson noise estimate).
///     temperature_k: Sample temperature in Kelvin (default 293.6).
///     flight_path_m: Flight path for Gaussian resolution (optional).
///     delta_t_us: Timing W in microseconds for Gaussian resolution (optional).
///     delta_l_m: Path W in meters for Gaussian resolution (optional).
///     resolution: TabulatedResolution or IkedaCarpenter for instrument broadening (optional).
///     snr_threshold: Detection threshold in σ (default 3.0).
///
/// Returns:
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

    if matrix_density <= 0.0 || !matrix_density.is_finite() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "matrix_density must be finite and positive",
        ));
    }
    if trace_ppm < 0.0 || !trace_ppm.is_finite() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "trace_ppm must be finite and non-negative",
        ));
    }
    if i0 <= 0.0 || !i0.is_finite() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "i0 must be finite and positive",
        ));
    }
    if !temperature_k.is_finite() || temperature_k < 0.0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "temperature_k must be finite and non-negative",
        ));
    }
    if snr_threshold < 0.0 || !snr_threshold.is_finite() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "snr_threshold must be finite and non-negative",
        ));
    }
    if trace_candidates.is_empty() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "trace_candidates must not be empty",
        ));
    }

    let res_fn = build_resolution(flight_path_m, delta_t_us, delta_l_m, resolution, delta_e_us)?;

    let candidates: Vec<ResonanceData> = trace_candidates
        .into_iter()
        .map(|d| Arc::unwrap_or_clone(d.inner))
        .collect();

    // Clone data to owned types so we can release the GIL.
    let e_owned = e.to_vec();
    let matrix_data = matrix.inner.clone();

    // Release the GIL for the parallelised detectability survey.
    // Wrap single matrix in a vec — Rust API supports multi-matrix but Python
    // API preserves backward compatibility with a single matrix argument.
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
        .map_err(|e| format!("trace_detectability_survey failed: {e:?}"))
    });
    let results = results.map_err(pyo3::exceptions::PyValueError::new_err)?;

    Ok(results
        .into_iter()
        .map(|(name, report)| (name, PyTraceDetectabilityReport { inner: report }))
        .collect())
}

/// Detect dead pixels in a 3D image stack.
///
/// A pixel is marked as "dead" when all its counts across the spectral/TOF
/// axis are exactly zero.  The returned mask can be passed directly to
/// ``map_transmission(dead_pixels=...)``.
///
/// Pixel masks are a **pipeline-integrity screen only** — they exclude
/// pixels whose data stream is broken (dead, hot/railed), never low-count
/// or poorly covered pixels.  Low-count pixels are alive and must be kept.
/// Prefer ``detect_bad_pixels()`` (validating, unions sample and open-beam,
/// optional hot screen); see also ``detect_hot_pixels()`` and
/// ``detect_dead_pixels_chunked()`` for intermittent deadness across
/// acquisition chunks.
///
/// Args:
///     data: 3D numpy array with shape ``(n_frames, height, width)``.
///         Typically an open-beam stack or raw sample stack.
///
/// Returns:
///     2D boolean numpy array with shape ``(height, width)``.
///     ``True`` marks a dead pixel.
#[pyfunction]
fn detect_dead_pixels<'py>(
    py: Python<'py>,
    data: PyReadonlyArray3<f64>,
) -> PyResult<Bound<'py, PyArray2<bool>>> {
    let arr = data.as_array().to_owned();
    let mask = py.detach(move || norm::detect_dead_pixels(&arr));
    Ok(PyArray2::from_owned_array(py, mask))
}

/// Detect hot (railed / runaway) pixels — two-stage screen.
///
/// Stage 1 (global): robust one-sided cut on per-pixel total counts — a
/// pixel is a candidate when ``ln(total) > median + k_mad * sigma``, where
/// median and MAD are computed over the live (``total > 0``) pixels only
/// and ``sigma`` is the MAD-based robust scale floored by the Poisson
/// counting noise of the median total.  Stage 2 (local), iterated to a
/// fixpoint: a candidate is flagged only if its total also exceeds 10x the
/// median of its 8-neighborhood reference sample — live unflagged
/// neighbors contribute their totals, already-flagged neighbors contribute
/// 0 (a known defect cannot vouch for its neighbors), dead neighbors are
/// omitted; edge pixels use whatever neighbors exist, and a candidate with
/// no live neighbor keeps the global verdict.  Passes repeat until no new
/// flag is added (bounded by ``height * width`` passes; in practice ~the
/// defect-cluster radius), eroding railed CLUSTERS from the boundary
/// inward — a single pass would miss the interior of clusters >= 2 px
/// wide, whose neighbors are railed too.  Clusters up to 3 px wide are
/// fully consumed PROVIDED they expose at least one end cap or convex
/// corner to normal-scene neighbors (erosion must seed somewhere): an
/// EDGE-TO-EDGE railed band >= 2 px wide, spanning the full detector
/// width or height with both ends off-detector, has no seed and is NOT
/// caught — deliberately, because a slit-aperture open beam produces a
/// genuine full-width bright scene band pixel-for-pixel
/// indistinguishable from it, and a full-span screen would mask that
/// scene (the bimodal failure).  Declare such full-span detector
/// pathologies in a file mask.  A full-span width-1 railed line IS
/// caught (each pixel keeps >= 4 normal neighbors).  The local
/// confirmation keeps bimodal scenes honest:
/// with a dark majority holding the median, the global statistics describe
/// only the dark population and the entire bright region would otherwise
/// be masked — a contiguous bright region is scene, not a defect.  Upper
/// tail only — stuck-low pixels are indistinguishable from low-count-alive
/// pixels and are kept (masks are pipeline-integrity only, never a
/// low-count screen).
///
/// Bright SCENE regions never erode: a boundary pixel of a contiguous
/// bright region >= 2 px wide keeps >= 4 same-side neighbors for any
/// straight or diagonal edge, so its reference median stays bright and
/// scene gradients (<= 2-3x across real edges) never reach the 10x factor
/// — the erosion has no seed.  Documented width-1 limitation (accepted
/// trade-off): a 1-px-wide bright scene line at >= 10x local contrast is
/// spatially indistinguishable from a railed line and IS masked; real
/// scene features on VENUS are PSF-blurred over >= 2 px, so >= 10x
/// single-pixel scene contrast is physically rare, and contiguous bright
/// regions of width >= 2 are safe from the local stage.
///
/// ``data`` must be RAW detected counts (unscaled): the Poisson floor
/// assumes ``Var[N] = N``, so scaled inputs silently distort it —
/// down-scaling (proton-charge-normalized rates << 1, gain division)
/// inflates the floor and can suppress real flags; up-scaling (event
/// weights > 1) deflates it.  Detect on raw counts, normalize afterwards.
///
/// Args:
///     data: 3D numpy array of raw counts with shape
///         ``(n_frames, height, width)``.
///     k_mad: Robust-sigma multiplier for the stage-1 upper-tail cut
///         (default 6.0: one-sided Gaussian tail ~1e-9, on a unimodal
///         image essentially never flags a statistically plausible pixel).
///
/// Returns:
///     2D boolean numpy array with shape ``(height, width)``.
///     ``True`` marks a hot pixel.
///
/// Raises:
///     ValueError: If ``data`` contains non-finite or negative values or
///         has zero frames (``shape[0] == 0``), or ``k_mad`` is not finite
///         and positive.
#[pyfunction]
#[pyo3(signature = (data, k_mad = norm::HOT_PIXEL_K_MAD))]
fn detect_hot_pixels<'py>(
    py: Python<'py>,
    data: PyReadonlyArray3<f64>,
    k_mad: f64,
) -> PyResult<Bound<'py, PyArray2<bool>>> {
    let arr = data.as_array().to_owned();
    let mask = py.detach(move || norm::detect_hot_pixels(&arr, k_mad));
    let mask = mask.map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("{}", e)))?;
    Ok(PyArray2::from_owned_array(py, mask))
}

/// Detect dead pixels across acquisition chunks (dead in ANY chunk).
///
/// Catches intermittent deadness that ``detect_dead_pixels()`` on the
/// summed stack cannot see: a pixel dead for one acquisition chunk but
/// alive in another has nonzero summed counts, yet its dead-chunk data
/// corrupts the combined spectrum.  Chunk the acquisition so each live
/// pixel has an expected >= 20 total counts per chunk (misflag probability
/// per live pixel is ``m * exp(-lambda)`` over ``m`` chunks).
///
/// Chunks may have different numbers of frames (ragged event
/// re-histogramming is fine); spatial dimensions must agree.
///
/// Args:
///     chunks: List of 3D numpy arrays, one per acquisition chunk, each
///         with shape ``(n_frames_i, height, width)``.
///
/// Returns:
///     2D boolean numpy array with shape ``(height, width)``.
///     ``True`` marks a pixel that is all-zero in at least one chunk.
///
/// Raises:
///     ValueError: If ``chunks`` is empty, any chunk has zero frames
///         (``shape[0] == 0`` — its all-zero test would vacuously mark
///         every pixel dead), any chunk contains non-finite or negative
///         values, or the spatial dimensions differ.
#[pyfunction]
fn detect_dead_pixels_chunked<'py>(
    py: Python<'py>,
    chunks: Vec<PyReadonlyArray3<f64>>,
) -> PyResult<Bound<'py, PyArray2<bool>>> {
    // Copy to owned arrays before releasing the GIL.
    let owned: Vec<_> = chunks.iter().map(|c| c.as_array().to_owned()).collect();
    let mask = py.detach(move || norm::detect_dead_pixels_chunked(&owned));
    let mask = mask.map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("{}", e)))?;
    Ok(PyArray2::from_owned_array(py, mask))
}

/// Detect all pipeline-corrupting pixels: dead + hot over sample and
/// (optionally) open beam.
///
/// This is the validating entry point.  Deadness/hotness is
/// per-acquisition — a pixel dead only in the open-beam run still corrupts
/// every transmission ratio computed from it — so the masks of both stacks
/// are unioned: ``dead(sample) | hot(sample) [| dead(ob) | hot(ob)]``.
/// The stacks' frame counts may differ; spatial dimensions must agree.
///
/// Both stacks must be RAW detected counts (unscaled) — see
/// ``detect_hot_pixels()``: scaling distorts the Poisson floor of the hot
/// screen.  Detect on raw counts, before any normalization.
///
/// Args:
///     sample: 3D numpy array of raw counts with shape
///         ``(n_frames, height, width)``.
///     open_beam: Optional 3D numpy array of raw counts with shape
///         ``(n_frames2, height, width)``.
///     hot_k_mad: Robust-sigma multiplier for the hot-pixel screen
///         (default 6.0), or ``None`` to disable it (dead-only detection).
///
/// Returns:
///     2D boolean numpy array with shape ``(height, width)``.
///     ``True`` marks a pixel to exclude.
///
/// Raises:
///     ValueError: If either stack contains non-finite or negative values
///         or has zero frames (``shape[0] == 0``), the spatial dimensions
///         differ, or ``hot_k_mad`` is not finite and positive.
#[pyfunction]
#[pyo3(signature = (sample, open_beam = None, hot_k_mad = Some(norm::HOT_PIXEL_K_MAD)))]
fn detect_bad_pixels<'py>(
    py: Python<'py>,
    sample: PyReadonlyArray3<f64>,
    open_beam: Option<PyReadonlyArray3<f64>>,
    hot_k_mad: Option<f64>,
) -> PyResult<Bound<'py, PyArray2<bool>>> {
    let s = sample.as_array().to_owned();
    let ob = open_beam.map(|o| o.as_array().to_owned());
    let mask = py.detach(move || norm::detect_bad_pixels(&s, ob.as_ref(), hot_k_mad));
    let mask = mask.map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("{}", e)))?;
    Ok(PyArray2::from_owned_array(py, mask))
}

/// Result of probing a NeXus file for available data.
#[pyclass(name = "NexusMetadata")]
struct PyNexusMetadata {
    inner: nereids_io::nexus::NexusMetadata,
}

#[pymethods]
impl PyNexusMetadata {
    /// Whether the file contains a pre-histogrammed dataset.
    #[getter]
    fn has_histogram(&self) -> bool {
        self.inner.has_histogram
    }

    /// Whether the file contains event data.
    #[getter]
    fn has_events(&self) -> bool {
        self.inner.has_events
    }

    /// Shape of the histogram dataset as (rotation, y, x, tof), if present.
    #[getter]
    fn histogram_shape(&self) -> Option<[usize; 4]> {
        self.inner.histogram_shape
    }

    /// Number of neutron events, if present.
    #[getter]
    fn n_events(&self) -> Option<usize> {
        self.inner.n_events
    }

    /// Flight path in metres from file metadata, if present.
    #[getter]
    fn flight_path_m(&self) -> Option<f64> {
        self.inner.flight_path_m
    }

    /// TOF offset in nanoseconds, if present.
    #[getter]
    fn tof_offset_ns(&self) -> Option<f64> {
        self.inner.tof_offset_ns
    }

    fn __repr__(&self) -> String {
        format!(
            "NexusMetadata(histogram={}, events={}, n_events={:?}, flight_path={:?})",
            self.inner.has_histogram,
            self.inner.has_events,
            self.inner.n_events,
            self.inner.flight_path_m,
        )
    }
}

/// Result of loading NeXus histogram or event data.
#[pyclass(name = "NexusData")]
struct PyNexusData {
    counts: Py<PyArray3<f64>>,
    tof_edges_us: Py<PyArray1<f64>>,
    flight_path_m: Option<f64>,
    dead_pixels: Option<Py<PyArray2<bool>>>,
    n_rotation_angles: usize,
    event_total: Option<usize>,
    event_kept: Option<usize>,
}

#[pymethods]
impl PyNexusData {
    /// 3D counts array with shape (n_tof, height, width).
    #[getter]
    fn counts<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray3<f64>> {
        self.counts.bind(py).clone()
    }

    /// TOF bin edges in microseconds (length = n_tof + 1).
    #[getter]
    fn tof_edges_us<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.tof_edges_us.bind(py).clone()
    }

    /// Flight path in metres from file metadata, if present.
    #[getter]
    fn flight_path_m(&self) -> Option<f64> {
        self.flight_path_m
    }

    /// Dead pixel mask (height, width), if present.  True = dead.
    #[getter]
    fn dead_pixels<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<bool>>> {
        self.dead_pixels.as_ref().map(|m| m.bind(py).clone())
    }

    /// Number of rotation angles summed (1 for single-angle data).
    #[getter]
    fn n_rotation_angles(&self) -> usize {
        self.n_rotation_angles
    }

    /// Total events before filtering (event data only).
    #[getter]
    fn event_total(&self) -> Option<usize> {
        self.event_total
    }

    /// Events kept after filtering (event data only).
    #[getter]
    fn event_kept(&self) -> Option<usize> {
        self.event_kept
    }

    fn __repr__(&self, py: Python<'_>) -> String {
        let shape = self.counts.bind(py).shape();
        format!(
            "NexusData(shape=({}, {}, {}), tof_bins={}, flight_path={:?})",
            shape[0], shape[1], shape[2], shape[0], self.flight_path_m,
        )
    }
}

/// Probe a NeXus/HDF5 file for available data without loading it.
///
/// Returns metadata about what the file contains (histogram, events,
/// flight path, etc.) without reading the full dataset.
///
/// Args:
///     path: Path to the NeXus/HDF5 file.
///
/// Returns:
///     NexusMetadata with has_histogram, has_events, n_events, etc.
/// Map nereids_io::IoError to appropriate Python exception.
fn map_io_error(e: nereids_io::error::IoError) -> pyo3::PyErr {
    use nereids_io::error::IoError;
    match e {
        IoError::FileNotFound(..) => pyo3::exceptions::PyFileNotFoundError::new_err(format!("{e}")),
        IoError::InvalidParameter(..) | IoError::ShapeMismatch(..) => {
            pyo3::exceptions::PyValueError::new_err(format!("{e}"))
        }
        _ => pyo3::exceptions::PyIOError::new_err(format!("{e}")),
    }
}

#[pyfunction]
fn probe_nexus(path: &str) -> PyResult<PyNexusMetadata> {
    let meta = nereids_io::nexus::probe_nexus(std::path::Path::new(path)).map_err(map_io_error)?;
    Ok(PyNexusMetadata { inner: meta })
}

/// DASlogs-based run-health summary.
#[pyclass(name = "RunHealth")]
struct PyRunHealth {
    inner: nereids_io::daslogs::RunHealth,
}

#[pymethods]
impl PyRunHealth {
    /// Time-weighted fraction of the run spent paused, if the pause PV
    /// is present.
    #[getter]
    fn pause_fraction(&self) -> Option<f64> {
        self.inner.pause_fraction
    }

    /// Time-weighted fraction of the run with power below
    /// `power_dip_fraction × median(power)`.  ``None`` when the power PV
    /// is absent or empty, or when the dip threshold is undefined because
    /// the sample median of the power entries is non-positive (e.g. the
    /// beam was off for at least half the entries) — check
    /// ``median_power``, which is co-reported.
    #[getter]
    fn beam_dip_fraction(&self) -> Option<f64> {
        self.inner.beam_dip_fraction
    }

    /// Sample median of the power PV entries (not time-weighted), if
    /// present.
    #[getter]
    fn median_power(&self) -> Option<f64> {
        self.inner.median_power
    }

    /// Run duration in seconds (`/entry/duration`, or the latest log
    /// timestamp as a lower bound), if determinable.
    #[getter]
    fn duration_s(&self) -> Option<f64> {
        self.inner.duration_s
    }

    /// Number of pause-PV log entries read (0 when absent).
    #[getter]
    fn n_pause_entries(&self) -> usize {
        self.inner.n_pause_entries
    }

    /// Number of power-PV log entries read (0 when absent).
    #[getter]
    fn n_power_entries(&self) -> usize {
        self.inner.n_power_entries
    }

    fn __repr__(&self) -> String {
        format!(
            "RunHealth(pause_fraction={:?}, beam_dip_fraction={:?}, median_power={:?}, duration_s={:?})",
            self.inner.pause_fraction,
            self.inner.beam_dip_fraction,
            self.inner.median_power,
            self.inner.duration_s,
        )
    }
}

/// Compute a run-health summary from /entry/DASlogs of a NeXus file.
///
/// DASlogs PVs log transitions, not regular samples, so entry means are
/// wrong; this uses last-value-held time-weighted integration over the
/// run window (``/entry/duration`` when present, else the latest log
/// timestamp — a lower bound).  Absent PVs (or a missing DASlogs group)
/// and present-but-empty PVs (zero entries logged) yield ``None`` fields,
/// not errors.  ``beam_dip_fraction`` is additionally ``None`` when the
/// sample median of the power entries is non-positive (dip threshold
/// undefined); ``median_power`` is co-reported so callers can see why.
///
/// Args:
///     path: Path to the NeXus/HDF5 file.
///     pause_pv: DASlogs PV nonzero while the DAQ is paused
///         (SNS default ``"pause"``).
///     power_pv: DASlogs PV proxying beam power (SNS default
///         ``"proton_charge"``).  Other facilities pass their own names.
///     power_dip_fraction: Beam-dip threshold as a fraction of the
///         median power (default 0.5 — between nominal source jitter
///         and true beam-off dips).
///
/// Returns:
///     RunHealth with pause_fraction, beam_dip_fraction, median_power,
///     duration_s, n_pause_entries, n_power_entries.
///
/// Raises:
///     ValueError: For a present-but-malformed PV (length mismatch,
///         non-finite entries, negative power values, decreasing
///         timestamps), a non-positive run window, or an invalid
///         power_dip_fraction.
///     IOError: If the file is missing/unreadable or /entry is absent
///         (HDF5 access failures).
#[pyfunction]
#[pyo3(signature = (path, pause_pv="pause", power_pv="proton_charge", power_dip_fraction=nereids_io::daslogs::DEFAULT_POWER_DIP_FRACTION))]
fn run_health(
    path: &str,
    pause_pv: &str,
    power_pv: &str,
    power_dip_fraction: f64,
) -> PyResult<PyRunHealth> {
    let options = nereids_io::daslogs::RunHealthOptions {
        pause_pv: pause_pv.to_string(),
        power_pv: power_pv.to_string(),
        power_dip_fraction,
    };
    let health = nereids_io::daslogs::run_health(std::path::Path::new(path), &options)
        .map_err(map_io_error)?;
    Ok(PyRunHealth { inner: health })
}

/// Load pre-histogrammed counts from a NeXus/HDF5 file.
///
/// Reads `/entry/histogram/counts` (4D: rotation × y × x × tof) and
/// transposes the caller-selected single-angle slice to
/// `(tof, y, x)`.
///
/// **Issue #430**: by default this function refuses multi-angle files
/// (more than one rotation angle) because silently summing them
/// destroys projection-resolved information on import.  Callers with
/// a multi-angle file must choose a policy via `multi_angle_mode`.
///
/// Args:
///     path: Path to the NeXus/HDF5 file.
///     multi_angle_mode: one of:
///         - ``"error"`` (default): reject multi-angle files with a clear error.
///         - ``"sum"``: sum over all rotation angles into one volume
///           (legacy behaviour, now opt-in).
///         - ``"select"``: extract a single rotation angle by
///           ``angle_index`` (default 0).
///     angle_index: index of the rotation angle to extract when
///         ``multi_angle_mode="select"``.  Ignored otherwise.
///
/// Returns:
///     NexusData with counts, tof_edges_us, flight_path_m, dead_pixels.
#[pyfunction]
#[pyo3(signature = (path, multi_angle_mode="error", angle_index=0))]
fn load_nexus_histogram(
    py: Python<'_>,
    path: &str,
    multi_angle_mode: &str,
    angle_index: usize,
) -> PyResult<PyNexusData> {
    use nereids_io::nexus::MultiAngleMode;
    let mode = match multi_angle_mode {
        "error" => MultiAngleMode::Error,
        "sum" => MultiAngleMode::Sum,
        "select" => MultiAngleMode::SelectAngle(angle_index),
        other => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "multi_angle_mode must be 'error', 'sum', or 'select', got {other:?}"
            )));
        }
    };
    let data = nereids_io::nexus::load_histogram(std::path::Path::new(path), mode)
        .map_err(map_io_error)?;
    Ok(nexus_data_to_py(py, data))
}

/// Load event data from a NeXus/HDF5 file, histogramming into TOF bins.
///
/// Reads `/entry/neutrons/event_time_offset`, `/x`, `/y` and bins
/// events into a linear TOF grid with the specified parameters.
///
/// Args:
///     path: Path to the NeXus/HDF5 file.
///     n_bins: Number of TOF bins.
///     tof_min_us: Minimum TOF in microseconds.
///     tof_max_us: Maximum TOF in microseconds.
///     height: Detector height in pixels.
///     width: Detector width in pixels.
///
/// Returns:
///     NexusData with counts, tof_edges_us, flight_path_m, and event stats.
#[pyfunction]
#[pyo3(signature = (path, n_bins, tof_min_us, tof_max_us, height, width))]
fn load_nexus_events(
    py: Python<'_>,
    path: &str,
    n_bins: usize,
    tof_min_us: f64,
    tof_max_us: f64,
    height: usize,
    width: usize,
) -> PyResult<PyNexusData> {
    let params = nereids_io::nexus::EventBinningParams {
        n_bins,
        tof_min_us,
        tof_max_us,
        height,
        width,
    };
    let data = nereids_io::nexus::load_nexus_events(std::path::Path::new(path), &params)
        .map_err(map_io_error)?;
    Ok(nexus_data_to_py(py, data))
}

/// A slow-control PV read from `/entry/DASlogs/<pv>` as a transition log.
#[pyclass(name = "RunLog")]
struct PyRunLog {
    times: Py<PyArray1<f64>>,
    values: Py<PyArray1<f64>>,
    duration_s: f64,
    offset_iso: Option<String>,
    n_dropped_corrupt: usize,
}

#[pymethods]
impl PyRunLog {
    /// Transition times in seconds relative to run start (ascending).
    #[getter]
    fn times<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.times.bind(py).clone()
    }

    /// Value taking effect at the matching `times` entry.
    #[getter]
    fn values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.values.bind(py).clone()
    }

    /// Total run duration in seconds (`/entry/duration`).
    #[getter]
    fn duration_s(&self) -> f64 {
        self.duration_s
    }

    /// ISO-8601 epoch of the time axis, when recorded.  Compare with
    /// `BankSpectrum.pulse_time_offset_iso` to confirm both clocks share
    /// a zero point.
    #[getter]
    fn offset_iso(&self) -> Option<String> {
        self.offset_iso.clone()
    }

    /// Entries dropped as corrupt device-reconnect records (backward time
    /// jump or subnormal value payload, both seen in real SNS files).
    /// Non-zero is worth a mention in run-health screens.
    #[getter]
    fn n_dropped_corrupt(&self) -> usize {
        self.n_dropped_corrupt
    }

    fn __repr__(&self, py: Python<'_>) -> String {
        let offset = match &self.offset_iso {
            Some(o) => format!("{o:?}"),
            None => "None".to_string(),
        };
        format!(
            "RunLog(n_entries={}, duration_s={}, offset={}, n_dropped_corrupt={})",
            self.times.bind(py).len(),
            self.duration_s,
            offset,
            self.n_dropped_corrupt,
        )
    }
}

/// Read a DASlogs PV from a NeXus file as a transition log (issue #637).
///
/// SNS/HFIR DASlogs are **transition logs**, not uniformly-sampled time
/// series: `values[i]` takes effect at `times[i]` and persists until the
/// next entry (the last value persists to the end of the run).  Averaging
/// `values` directly is therefore wrong whenever entries are unevenly
/// spaced — on a real VENUS run the entry-mean of the `pause` log read
/// 0.43 while the time-weighted truth was 0.90.  Use `intervals_where`
/// to derive time intervals with the correct step-function semantics.
///
/// Args:
///     path: Path to the NeXus/HDF5 file.
///     pv: PV name under `/entry/DASlogs/` (e.g. "pause",
///         "BL10:Det:rtdl:BeamPowerAvg").
///
/// Returns:
///     RunLog with times (s, relative to run start), values, duration_s,
///     the ISO-8601 epoch of the time axis when recorded, and
///     n_dropped_corrupt — the number of corrupt device-reconnect
///     records (backward time jump or subnormal value payload) dropped.
#[pyfunction]
#[pyo3(signature = (path, pv))]
fn read_run_log(py: Python<'_>, path: &str, pv: &str) -> PyResult<PyRunLog> {
    let log =
        nereids_io::runlog::read_run_log(std::path::Path::new(path), pv).map_err(map_io_error)?;
    Ok(PyRunLog {
        times: PyArray1::from_vec(py, log.times).unbind(),
        values: PyArray1::from_vec(py, log.values).unbind(),
        duration_s: log.duration_s,
        offset_iso: log.offset_iso,
        n_dropped_corrupt: log.n_dropped_corrupt,
    })
}

/// Derive run-time intervals where a transition-log PV satisfies
/// `min_value <= value <= max_value` (issue #637).
///
/// Uses the correct step-function semantics: `values[i]` holds on
/// `[times[i], times[i+1])` and the last value holds to `duration_s`.
/// Time before the first log entry is treated as NOT matching (the state
/// is unrecorded — the conservative choice for a keep-filter), and NaN
/// values never match.  Adjacent matching segments are merged.
///
/// Example — beam-state filtering for a paused run::
///
///     pause = read_run_log(path, "pause")
///     live = intervals_where(pause.times, pause.values,
///                            pause.duration_s, max_value=0.5)
///     power = read_run_log(path, "BL10:Det:rtdl:BeamPowerAvg")
///     stable = intervals_where(power.times, power.values,
///                              power.duration_s, min_value=1.5)
///     keep = intervals_intersect(live, stable)
///
/// Args:
///     times: Transition times in seconds (ascending).
///     values: PV values taking effect at each time.
///     duration_s: Total run duration in seconds.
///     min_value: Keep intervals where value >= min_value (optional).
///     max_value: Keep intervals where value <= max_value (optional).
///
/// Returns:
///     List of (t_start, t_end) tuples in seconds, sorted, non-overlapping.
#[pyfunction]
#[pyo3(signature = (times, values, duration_s, min_value=None, max_value=None))]
fn intervals_where(
    times: Vec<f64>,
    values: Vec<f64>,
    duration_s: f64,
    min_value: Option<f64>,
    max_value: Option<f64>,
) -> PyResult<Vec<(f64, f64)>> {
    nereids_io::runlog::intervals_where(&times, &values, duration_s, min_value, max_value)
        .map_err(map_io_error)
}

/// Intersect two interval lists (issue #637).
///
/// Composes conditions across PVs, e.g. `pause == 0` AND
/// `beam_power > 1.5 MW`.  Inputs are lists of (t_start, t_end) tuples;
/// unsorted or overlapping lists are normalised first (every pair must be
/// finite with t_end > t_start).  The output is sorted, non-overlapping,
/// and drops empty intersections.
#[pyfunction]
#[pyo3(signature = (a, b))]
fn intervals_intersect(a: Vec<(f64, f64)>, b: Vec<(f64, f64)>) -> PyResult<Vec<(f64, f64)>> {
    nereids_io::runlog::intervals_intersect(&a, &b).map_err(map_io_error)
}

/// A 1-D TOF spectrum from one NXevent_data bank, with pulse/event
/// retention statistics.
#[pyclass(name = "BankSpectrum")]
struct PyBankSpectrum {
    tof_edges_us: Py<PyArray1<f64>>,
    counts: Py<PyArray1<u64>>,
    pulses_total: usize,
    pulses_kept: usize,
    events_total: usize,
    events_kept: usize,
    dropped_tof_range: usize,
    dropped_non_finite: usize,
    pulse_time_offset_iso: Option<String>,
}

#[pymethods]
impl PyBankSpectrum {
    /// TOF bin edges in microseconds (length = n_bins + 1).
    #[getter]
    fn tof_edges_us<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.tof_edges_us.bind(py).clone()
    }

    /// Event counts per TOF bin (length = n_bins).
    #[getter]
    fn counts<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u64>> {
        self.counts.bind(py).clone()
    }

    /// Total pulses recorded in the bank.
    #[getter]
    fn pulses_total(&self) -> usize {
        self.pulses_total
    }

    /// Pulses inside keep_intervals (= pulses_total when unfiltered).
    #[getter]
    fn pulses_kept(&self) -> usize {
        self.pulses_kept
    }

    /// Total events recorded in the bank.
    #[getter]
    fn events_total(&self) -> usize {
        self.events_total
    }

    /// Events on kept pulses inside the TOF window.
    #[getter]
    fn events_kept(&self) -> usize {
        self.events_kept
    }

    /// Events on kept pulses dropped for TOF outside the window.
    #[getter]
    fn dropped_tof_range(&self) -> usize {
        self.dropped_tof_range
    }

    /// Events on kept pulses dropped for non-finite TOF.
    #[getter]
    fn dropped_non_finite(&self) -> usize {
        self.dropped_non_finite
    }

    /// ISO-8601 epoch of the pulse clock, when recorded.  Compare with
    /// `RunLog.offset_iso` to confirm both clocks share a zero point.
    #[getter]
    fn pulse_time_offset_iso(&self) -> Option<String> {
        self.pulse_time_offset_iso.clone()
    }

    fn __repr__(&self, py: Python<'_>) -> String {
        format!(
            "BankSpectrum(n_bins={}, pulses={}/{}, events={}/{})",
            self.counts.bind(py).len(),
            self.pulses_kept,
            self.pulses_total,
            self.events_kept,
            self.events_total,
        )
    }
}

/// Load one NXevent_data bank (e.g. a beam monitor) as a 1-D TOF spectrum,
/// optionally keeping only pulses inside wall-clock intervals (issue #637).
///
/// Reads `/entry/<bank>/{event_time_offset, event_index, event_time_zero}`
/// (the facility NeXus convention).  The `units` attributes on
/// `event_time_offset` AND `event_time_zero` are required — NXevent_data
/// specifies no defaults, and refusing to guess closes the #554
/// silent-rescale class.
/// A bank with zero events loads to an all-zero spectrum with correct
/// pulse statistics — it never errors (on VENUS every imaging-detector
/// bank is empty because tpx1 is frame-mode; only monitors carry events).
///
/// Args:
///     path: Path to the NeXus/HDF5 file.
///     bank: Bank group name under `/entry` (e.g. "monitor1",
///         "bank100_events").
///     n_bins: Number of TOF bins.
///     tof_min_us: Minimum TOF in microseconds (inclusive).
///     tof_max_us: Maximum TOF in microseconds (exclusive).
///     keep_intervals: Optional list of (t_start, t_end) pairs in seconds
///         on the pulse clock (at SNS: seconds since run start, the same
///         clock as DASlogs times — pass the output of `intervals_where`
///         / `intervals_intersect` directly).  A pulse is kept iff
///         t_start <= event_time_zero < t_end for some interval.
///
/// Returns:
///     BankSpectrum with tof_edges_us, counts, and pulse/event stats.
#[pyfunction]
#[pyo3(signature = (path, bank, n_bins, tof_min_us, tof_max_us, keep_intervals=None))]
fn load_nexus_bank_spectrum(
    py: Python<'_>,
    path: &str,
    bank: &str,
    n_bins: usize,
    tof_min_us: f64,
    tof_max_us: f64,
    keep_intervals: Option<Vec<(f64, f64)>>,
) -> PyResult<PyBankSpectrum> {
    let params = nereids_io::nexus::BankBinningParams {
        n_bins,
        tof_min_us,
        tof_max_us,
    };
    let s: nereids_io::nexus::BankSpectrum = nereids_io::nexus::load_nexus_bank_spectrum(
        std::path::Path::new(path),
        bank,
        &params,
        keep_intervals.as_deref(),
    )
    .map_err(map_io_error)?;
    Ok(PyBankSpectrum {
        tof_edges_us: PyArray1::from_vec(py, s.tof_edges_us).unbind(),
        counts: PyArray1::from_vec(py, s.counts).unbind(),
        pulses_total: s.pulses_total,
        pulses_kept: s.pulses_kept,
        events_total: s.events_total,
        events_kept: s.events_kept,
        dropped_tof_range: s.dropped_tof_range,
        dropped_non_finite: s.dropped_non_finite,
        pulse_time_offset_iso: s.pulse_time_offset_iso,
    })
}

/// Convert Rust NexusHistogramData to Python PyNexusData.
fn nexus_data_to_py(py: Python<'_>, data: nereids_io::nexus::NexusHistogramData) -> PyNexusData {
    let (event_total, event_kept) = data
        .event_stats
        .as_ref()
        .map(|s| (Some(s.total), Some(s.kept)))
        .unwrap_or((None, None));
    PyNexusData {
        counts: PyArray3::from_owned_array(py, data.counts).unbind(),
        tof_edges_us: PyArray1::from_vec(py, data.tof_edges_us).unbind(),
        flight_path_m: data.flight_path_m,
        dead_pixels: data
            .dead_pixels
            .map(|dp| PyArray2::from_owned_array(py, dp).unbind()),
        n_rotation_angles: data.n_rotation_angles,
        event_total,
        event_kept,
    }
}

pyo3::create_exception!(nereids, EdgeMismatchError, pyo3::exceptions::PyValueError);

#[pyfunction]
fn require_matching_edges(sample: Vec<f64>, open_beam: Vec<f64>) -> PyResult<()> {
    nereids_io::reduce::require_matching_edges(&sample, &open_beam)
        .map_err(|e| EdgeMismatchError::new_err(e.to_string()))
}

mod counts;
mod fitting;

/// NEREIDS Python module.
#[pymodule]
fn nereids(m: &Bound<'_, PyModule>) -> PyResult<()> {
    counts::register(m)?;
    fitting::register(m)?;
    m.add_class::<PyResonanceData>()?;
    m.add_class::<PyTabulatedResolution>()?;
    m.add_class::<PyEnergyLaw>()?;
    m.add_class::<PyIkedaCarpenter>()?;
    m.add_class::<PyTraceDetectabilityReport>()?;
    m.add_function(wrap_pyfunction!(cross_sections, m)?)?;
    m.add_function(wrap_pyfunction!(forward_model, m)?)?;
    m.add_function(wrap_pyfunction!(tof_to_energy, m)?)?;
    m.add_function(wrap_pyfunction!(energy_to_tof, m)?)?;
    m.add_function(wrap_pyfunction!(load_endf, m)?)?;
    m.add_function(wrap_pyfunction!(load_endf_file, m)?)?;
    m.add_function(wrap_pyfunction!(create_resonance_data, m)?)?;
    m.add_function(wrap_pyfunction!(beer_lambert, m)?)?;
    m.add_function(wrap_pyfunction!(doppler_broaden, m)?)?;
    m.add_function(wrap_pyfunction!(resolution_broaden, m)?)?;
    m.add_function(wrap_pyfunction!(load_resolution, m)?)?;
    m.add_function(wrap_pyfunction!(py_apply_resolution, m)?)?;
    m.add_function(wrap_pyfunction!(load_tiff_stack, m)?)?;
    m.add_function(wrap_pyfunction!(load_tiff_folder, m)?)?;
    m.add_function(wrap_pyfunction!(read_tof_sidecar, m)?)?;
    m.add_class::<PyNexusMetadata>()?;
    m.add_class::<PyNexusData>()?;
    m.add_class::<PyRunHealth>()?;
    m.add_function(wrap_pyfunction!(probe_nexus, m)?)?;
    m.add_function(wrap_pyfunction!(run_health, m)?)?;
    m.add("EdgeMismatchError", m.py().get_type::<EdgeMismatchError>())?;
    m.add_function(wrap_pyfunction!(require_matching_edges, m)?)?;
    m.add_function(wrap_pyfunction!(load_nexus_histogram, m)?)?;
    m.add_function(wrap_pyfunction!(load_nexus_events, m)?)?;
    m.add_class::<PyRunLog>()?;
    m.add_class::<PyBankSpectrum>()?;
    m.add_function(wrap_pyfunction!(read_run_log, m)?)?;
    m.add_function(wrap_pyfunction!(intervals_where, m)?)?;
    m.add_function(wrap_pyfunction!(intervals_intersect, m)?)?;
    m.add_function(wrap_pyfunction!(load_nexus_bank_spectrum, m)?)?;
    m.add_function(wrap_pyfunction!(normalize, m)?)?;
    m.add_function(wrap_pyfunction!(tof_to_energy_centers, m)?)?;
    m.add_function(wrap_pyfunction!(py_element_symbol, m)?)?;
    m.add_function(wrap_pyfunction!(py_element_name, m)?)?;
    m.add_function(wrap_pyfunction!(py_parse_isotope_str, m)?)?;
    m.add_function(wrap_pyfunction!(py_natural_abundance, m)?)?;
    m.add_function(wrap_pyfunction!(py_natural_isotopes, m)?)?;
    m.add_function(wrap_pyfunction!(py_trace_detectability, m)?)?;
    m.add_function(wrap_pyfunction!(py_trace_detectability_survey, m)?)?;
    m.add_function(wrap_pyfunction!(detect_dead_pixels, m)?)?;
    m.add_function(wrap_pyfunction!(detect_hot_pixels, m)?)?;
    m.add_function(wrap_pyfunction!(detect_dead_pixels_chunked, m)?)?;
    m.add_function(wrap_pyfunction!(detect_bad_pixels, m)?)?;
    m.add_class::<PyIsotopeGroup>()?;
    Ok(())
}

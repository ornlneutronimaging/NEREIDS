use nereids_core::types::{Isotope, IsotopeGroup, SubsetMode};
use nereids_endf::resonance::{
    LGroup, Resonance, ResonanceData, ResonanceFormalism, ResonanceRange,
};
use nereids_io::endf::{self, EndfLibrary, EndfRetrievalError};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::sync::Arc;
type ResonanceTuple = (f64, f64, f64, f64);

/// Evaluated resonance parameters for one isotope.
#[pyclass(name = "ResonanceData", from_py_object)]
#[derive(Clone)]
pub(super) struct PyResonanceData {
    pub(super) inner: Arc<ResonanceData>,
    pub(super) library: Option<EndfLibrary>,
}

#[pymethods]
impl PyResonanceData {
    /// Source, library, ENDF identifiers and SHA-256 of the input text when available.
    #[getter]
    fn evaluation<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        super::analysis::record(py, &self.inner.evaluation)
    }

    #[getter]
    pub(super) fn endf_library(&self) -> Option<&'static str> {
        self.library.map(EndfLibrary::name)
    }

    fn __repr__(&self) -> String {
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
    #[getter]
    fn n_resonances(&self) -> usize {
        self.inner.total_resonance_count()
    }

    /// Total resonance count across all ranges and formalisms.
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
fn parse_library_name(library: Option<&str>) -> PyResult<EndfLibrary> {
    let Some(library) = library else {
        return Ok(EndfLibrary::default());
    };
    EndfLibrary::from_name(library).ok_or_else(|| PyValueError::new_err(format!(
        "Unknown library '{}'. Use one of: endf8.0, endf8.1, jeff3.3, jendl5, tendl2023, cendl3.2",
        library
    )))
}

fn endf_error(error: EndfRetrievalError) -> PyErr {
    use pyo3::exceptions::{PyConnectionError, PyOSError, PyValueError};
    match error {
        e if e.is_unavailable() => PyConnectionError::new_err(e.to_string()),
        EndfRetrievalError::Io(e) => PyOSError::new_err(e.to_string()),
        e => PyValueError::new_err(e.to_string()),
    }
}

fn read_evaluation<T: Send>(
    py: Python<'_>,
    read: impl FnOnce(&mut Vec<String>) -> Result<T, EndfRetrievalError> + Send,
) -> PyResult<T> {
    let mut warnings = Vec::new();
    let data = py.detach(|| read(&mut warnings));
    for warning in warnings {
        let emitted = py
            .import("warnings")
            .and_then(|m| m.call_method1("warn", (warning,)));
        if data.is_ok() {
            emitted?;
        }
    }
    data.map_err(endf_error)
}

/// Isotopes sharing one areal density in specified fractional proportions.
///
/// An isotope group binds multiple isotopes with specified fractional ratios
/// to a single fitted density parameter. The effective cross-section
/// `σ_eff(E) = Σ fᵢ · σᵢ(E)` reduces the group to a virtual isotope.
#[pyclass(name = "IsotopeGroup", from_py_object)]
#[derive(Clone)]
pub(super) struct PyIsotopeGroup {
    pub(super) inner: IsotopeGroup,
    /// Loaded ENDF resonance data for each member (indexed by position).
    resonance_data: Vec<Option<PyResonanceData>>,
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

    /// Select isotopes at their natural shares or renormalize them to the entire material.
    #[staticmethod]
    fn subset(z: u32, mass_numbers: Vec<u32>, mode: &str) -> PyResult<Self> {
        let mode = match mode {
            "natural" => SubsetMode::Natural,
            "renormalized" => SubsetMode::Renormalized,
            _ => {
                return Err(PyValueError::new_err(
                    "Choose 'natural' or 'renormalized' for mode.",
                ));
            }
        };
        let group = IsotopeGroup::subset(z, &mass_numbers, mode)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        let n = group.n_members();
        Ok(Self {
            inner: group,
            resonance_data: vec![None; n],
        })
    }

    /// Create a group with arbitrary isotope/ratio pairs.
    ///
    /// # Arguments
    /// - `name` — Display name for the group.
    /// - `members` — List of (z, a, ratio) tuples.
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

    /// Build a group from loaded isotope evaluations and their specified fractions.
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
            resonance_data: members.into_iter().map(|(data, _)| Some(data)).collect(),
        })
    }

    /// Fetch and validate ENDF data for all members.
    ///
    /// Raises ConnectionError for an unavailable service, OSError for cache access, and ValueError for an invalid isotope or evaluation.
    ///
    /// # Arguments
    /// - `library` — ENDF library name (default "endf8.1").
    #[pyo3(signature = (library=None))]
    fn load_endf(&mut self, py: Python<'_>, library: Option<&str>) -> PyResult<()> {
        let lib = parse_library_name(library)?;

        let members = self.inner.members();
        let data = read_evaluation(py, |warnings| {
            let retriever = endf::EndfRetriever::new();
            members
                .iter()
                .map(|(iso, _)| {
                    retriever
                        .load_with_warnings(iso, lib, None, |w| warnings.push(w))
                        .map(|data| {
                            Some(PyResonanceData {
                                inner: Arc::new(data),
                                library: Some(lib),
                            })
                        })
                })
                .collect::<Result<Vec<_>, _>>()
        })?;
        self.resonance_data = data;
        Ok(())
    }

    /// Subset mode, omitted (Z, A) pairs and retained natural fraction.
    #[getter]
    fn subset_info<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Option<Bound<'py, pyo3::types::PyDict>>> {
        self.inner
            .subset_info()
            .map(|info| super::analysis::record(py, info))
            .transpose()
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
    pub(super) fn is_loaded(&self) -> bool {
        self.resonance_data.iter().all(|d| d.is_some())
    }

    /// Get loaded resonance data for all members.
    ///
    /// Returns a list of ResonanceData objects, one per member.
    ///
    /// # Errors
    /// - `ValueError` — If not all members have loaded ENDF data.
    #[getter]
    fn resonance_data(&self) -> PyResult<Vec<PyResonanceData>> {
        self.resonance_data
            .iter()
            .cloned()
            .collect::<Option<_>>()
            .ok_or_else(|| {
                PyValueError::new_err(
                    "Not all group members have loaded ENDF data. Call load_endf() first.",
                )
            })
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

/// Convert time-of-flight (μs) to energy (eV).
///
/// # Arguments
/// - `tof_us` — Time-of-flight in microseconds (must be positive and finite).
/// - `flight_path_m` — Flight path in meters (must be positive and finite).
///
/// # Returns
///     Energy in eV.
///
/// # Errors
/// - `ValueError` — The path must be positive and finite. The time must be finite and exceed L/c.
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
    let scale = nereids_core::units::EnergyScale::nominal(flight_path_m);
    if tof_us <= scale.light_time_us() {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "tof_us {tof_us} µs must exceed the light transit time {} µs",
            scale.light_time_us()
        )));
    }
    Ok(scale.energy_ev(tof_us))
}

/// Convert energy (eV) to time-of-flight (μs).
///
/// # Arguments
/// - `energy_ev` — Energy in eV (must be positive and finite).
/// - `flight_path_m` — Flight path in meters (must be positive and finite).
///
/// # Returns
///     Time-of-flight in microseconds.
///
/// # Errors
/// - `ValueError` — The inputs must be positive and finite and the time must be representable above L/c.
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
    let scale = nereids_core::units::EnergyScale::nominal(flight_path_m);
    let tof = scale.tof_us(energy_ev);
    if !tof.is_finite() {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "flight time for {energy_ev} eV cannot be represented above the light transit time {} µs",
            scale.light_time_us()
        )));
    }
    Ok(tof)
}

/// Load the selected library evaluation and verify its isotope.
///
/// Raises ConnectionError for an unavailable service, OSError for cache access, and ValueError for an invalid isotope or evaluation.
///
/// # Arguments
///     z: Atomic number (e.g. 92 for uranium).
///     a: Mass number (e.g. 238).
/// - `library` — ENDF library name. One of "endf8.0", "endf8.1" (default),
///              "jeff3.3", "jendl5", "tendl2023", "cendl3.2".
/// - `mat` — ENDF material number. The library table supplies the default.
///
/// # Returns
///     ResonanceData parsed from the ENDF file.
#[pyfunction]
#[pyo3(signature = (z, a, library=None, mat=None))]
fn load_endf(
    py: Python<'_>,
    z: u32,
    a: u32,
    library: Option<&str>,
    mat: Option<u32>,
) -> PyResult<PyResonanceData> {
    let lib = parse_library_name(library)?;

    let isotope = Isotope::new(z, a)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("Invalid isotope: {}", e)))?;

    let data = read_evaluation(py, |warnings| {
        endf::EndfRetriever::new().load_with_warnings(&isotope, lib, mat, |w| warnings.push(w))
    })?;

    Ok(PyResonanceData {
        inner: Arc::new(data),
        library: Some(lib),
    })
}

/// Load a local ENDF text file or ZIP archive.
///
/// Raises OSError if the file cannot be read and ValueError if the evaluation is invalid.
///
/// # Arguments
/// - `path` — Path to an ENDF-format file on disk.
///
/// # Returns
///     ResonanceData parsed from the file.
#[pyfunction]
fn load_endf_file(py: Python<'_>, path: &str) -> PyResult<PyResonanceData> {
    let (data, _) = read_evaluation(py, |warnings| {
        endf::EndfRetriever::read_local_with_warnings(std::path::Path::new(path), |w| {
            warnings.push(w)
        })
    })?;
    Ok(PyResonanceData {
        inner: Arc::new(data),
        library: None,
    })
}

/// Create ResonanceData from parameters (for testing/custom isotopes).
///
/// # Arguments
///     z: Atomic number.
///     a: Mass number.
/// - `awr` — Atomic weight ratio.
/// - `scattering_radius` — Scattering radius in fm.
/// - `resonances` — List of (energy_eV, j, gn, gg) tuples for L=0.
/// - `target_spin` — Target nuclear spin (default 0.0).
/// - `l_groups` — Optional list of (l_value, [(energy, j, gn, gg), ...]) tuples
///               for multiple L-groups. If provided, the ``resonances`` parameter
///               is ignored.
/// - `formalism` — Resonance formalism to use. Accepted values:
///                - ``None`` or ``"reich_moore"`` (also ``"ReichMoore"``, ``"rm"``,
///                  ``"RM"``, ``"reich-moore"``) — Reich-Moore R-matrix (default).
///                - ``"slbw"`` or ``"SLBW"`` — Single-Level Breit-Wigner.
///
/// # Returns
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
        library: None,
        inner: Arc::new(ResonanceData {
            evaluation: nereids_analysis::Evaluation {
                source: nereids_analysis::EvaluationSource::Synthetic,
                ..Default::default()
            },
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

/// Get the element symbol for a given atomic number Z.
///
/// # Arguments
///     z: Atomic number (e.g. 92 for uranium).
///
/// # Returns
///     Element symbol (e.g. "U"), or None if Z is out of range.
#[pyfunction]
#[pyo3(name = "element_symbol")]
fn py_element_symbol(z: u32) -> Option<String> {
    endf_mat::element_symbol(z).map(|s| s.to_string())
}

/// Get the element name for a given atomic number Z.
///
/// # Arguments
///     z: Atomic number (e.g. 92 for uranium).
///
/// # Returns
///     Element name (e.g. "Uranium"), or None if Z is out of range.
#[pyfunction]
#[pyo3(name = "element_name")]
fn py_element_name(z: u32) -> Option<String> {
    endf_mat::element_name(z).map(|s| s.to_string())
}

/// Parse an isotope string like "U-238" into (Z, A).
///
/// # Arguments
///     s: Isotope string in "Symbol-A" format (e.g. "U-238", "Fe-56").
///
/// # Returns
///     Tuple (z, a) or None if the string cannot be parsed.
#[pyfunction]
#[pyo3(name = "parse_isotope_str")]
fn py_parse_isotope_str(s: &str) -> Option<(u32, u32)> {
    Isotope::parse(s).map(|iso| (iso.z(), iso.a()))
}

/// Get the natural isotopic abundance for a specific isotope.
///
/// # Arguments
///     z: Atomic number.
///     a: Mass number.
///
/// # Returns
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
/// # Arguments
///     z: Atomic number (e.g. 74 for tungsten).
///
/// # Returns
///     List of ((z, a), abundance) tuples for all stable isotopes.
#[pyfunction]
#[pyo3(name = "natural_isotopes")]
fn py_natural_isotopes(z: u32) -> Vec<((u32, u32), f64)> {
    nereids_core::types::Isotope::natural_isotopes(z)
        .into_iter()
        .map(|(iso, frac)| ((iso.z(), iso.a()), frac))
        .collect()
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyResonanceData>()?;
    m.add_function(wrap_pyfunction!(tof_to_energy, m)?)?;
    m.add_function(wrap_pyfunction!(energy_to_tof, m)?)?;
    m.add_function(wrap_pyfunction!(load_endf, m)?)?;
    m.add_function(wrap_pyfunction!(load_endf_file, m)?)?;
    m.add_function(wrap_pyfunction!(create_resonance_data, m)?)?;
    m.add_function(wrap_pyfunction!(py_element_symbol, m)?)?;
    m.add_function(wrap_pyfunction!(py_element_name, m)?)?;
    m.add_function(wrap_pyfunction!(py_parse_isotope_str, m)?)?;
    m.add_function(wrap_pyfunction!(py_natural_abundance, m)?)?;
    m.add_function(wrap_pyfunction!(py_natural_isotopes, m)?)?;
    m.add_class::<PyIsotopeGroup>()?;
    Ok(())
}

pub(super) type Group = Vec<(Arc<ResonanceData>, f64)>;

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
                            })?
                            .inner,
                            *f,
                        ))
                    })
                    .collect()
            })
            .collect(),
        _ => Err(PyValueError::new_err("provide isotopes or groups")),
    }
}

pub(super) fn with_progress<T>(
    callback: Option<&Py<PyAny>>,
    run: impl FnOnce(&nereids_analysis::Progress<'_>) -> T,
) -> PyResult<T> {
    let failure = std::cell::RefCell::new(None);
    let cancel = |done, total, statistic| {
        let result = Python::attach(|py| {
            py.check_signals()?;
            match callback {
                Some(cb) => cb.call1(py, (done, total, statistic))?.is_truthy(py),
                None => Ok(false),
            }
        });
        result.unwrap_or_else(|err| {
            *failure.borrow_mut() = Some(err);
            true
        })
    };
    let result = run(&cancel);
    match failure.into_inner() {
        Some(err) => Err(err),
        None => Ok(result),
    }
}

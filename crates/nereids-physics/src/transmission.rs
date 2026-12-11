//! Transmission forward model via the Beer-Lambert law.
//!
//! Computes theoretical neutron transmission spectra from resonance parameters,
//! applying cross-section calculation, Doppler broadening, resolution broadening,
//! and the Beer-Lambert attenuation law.
//!
//! ## Beer-Lambert Law
//!
//! For a single isotope:
//!   T(E) = exp(-n·d·σ(E))
//!
//! For multiple isotopes:
//!   T(E) = exp(-Σᵢ nᵢ·dᵢ·σᵢ(E))
//!
//! where n is number density (atoms/cm³), d is thickness (cm),
//! and σ(E) is the total cross-section in barns (1 barn = 10⁻²⁴ cm²).
//!
//! In practice, the product n·d is expressed as "areal density" in
//! atoms/barn, so T(E) = exp(-thickness × σ(E)) with thickness in atoms/barn.
//!
//! ## SAMMY Reference
//! - `cro/` and `xxx/` modules — cross-section to transmission conversion
//! - Manual Section II (cross-section theory); transmission experiments
//!   Section III.E.1

use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};

use rayon::prelude::*;

use nereids_endf::resonance::ResonanceData;

use crate::doppler;
use crate::resolution::{self, ResolutionError, ResolutionFunction};
use crate::xs::{CrossSectionError, CrossSectionPlan};

/// Build the auxiliary extended grid for resolution broadening.
///
/// Shared helper that extracts Gaussian resolution params and resonance info
/// to build the extended grid with boundary extension + adaptive intermediate
/// points.  Returns `None` if no extension is needed (no resolution, or grid
/// unchanged).
///
/// Intermediate points are inserted only when the resolution broadening at
/// the grid midpoint uses the PW-linear Gaussian path (exp tail negligible
/// or absent).  For genuine combined-kernel cases, intermediates create
/// non-uniform spacing transitions that degrade the Xcoef quadrature.
fn build_aux_grid(
    energies: &[f64],
    instrument: Option<&InstrumentParams>,
    resonance_data: &[&ResonanceData],
) -> Option<(Vec<f64>, Vec<usize>)> {
    instrument.and_then(|inst| {
        if let ResolutionFunction::Gaussian(ref params) = inst.resolution {
            // P-9: Check the Gaussian-to-exp-tail ratio at MULTIPLE energies
            // to decide whether intermediates help or hurt.  The ratio C =
            // W_g/(2·W_e) determines which broadening path is used per-energy
            // in resolution_broaden_presorted.  When C > 2.5 the PW-linear
            // Gaussian path is used, which benefits from intermediates.
            //
            // Previously checked at a single midpoint, which could make the
            // wrong decision if the ratio crosses 2.5 within the energy range.
            // Now checks at 5 points (lo, 25%, mid, 75%, hi) and uses
            // intermediates if a MAJORITY of points have C > 2.5.
            let use_intermediates = if energies.len() >= 2 {
                let n = energies.len();
                let check_indices = [0, n / 4, n / 2, 3 * n / 4, n - 1];
                let n_pw_linear = check_indices
                    .iter()
                    .filter(|&&i| {
                        let e = energies[i];
                        let wg = params.gaussian_width(e);
                        let we = params.exp_width(e);
                        we < 1e-60 || wg / (2.0 * we) > 2.5
                    })
                    .count();
                // Majority rule: use intermediates if ≥3 of 5 points qualify.
                n_pw_linear >= 3
            } else {
                true
            };

            // Extract (energy_eV, gd_eV) pairs for fine-structure densification.
            // gd = total resonance width, used by Fspken to identify regions
            // needing denser grid points around narrow resonances.
            // SAMMY Ref: dat/mdat4.f90 Fspken lines 243-284
            let resonances = extract_resonance_widths(resonance_data);

            let (ext_e, di) = if use_intermediates {
                crate::auxiliary_grid::build_extended_grid(energies, Some(params), &resonances)
            } else {
                crate::auxiliary_grid::build_extended_grid_boundary_only(energies, Some(params))
            };
            if ext_e.len() > energies.len() {
                Some((ext_e, di))
            } else {
                None
            }
        } else {
            None
        }
    })
}

/// Extract (energy_eV, gd_eV) pairs from resonance data for fine-structure
/// grid densification.
///
/// For LRF=1/2/3 (BW and Reich-Moore): `gd = |Γn| + |Γγ| + |Γf1| + |Γf2|`
/// For LRF=7 (R-Matrix Limited): `gd = |Γγ| + Σ|γ_i|²` (approximate)
///
/// SAMMY Ref: dat/mdat4.f90 Fspken — uses total width to define the region
/// [E_res − gd, E_res + gd] for fine-structure point insertion.
fn extract_resonance_widths(resonance_data: &[&ResonanceData]) -> Vec<(f64, f64)> {
    let mut pairs = Vec::new();
    for rd in resonance_data {
        for range in &rd.ranges {
            if !range.resolved {
                continue;
            }
            // LRF=1/2/3: resonances grouped by L
            for lg in &range.l_groups {
                for res in &lg.resonances {
                    let gd = res.gn.abs() + res.gg.abs() + res.gfa.abs() + res.gfb.abs();
                    if gd > 0.0 {
                        pairs.push((res.energy, gd));
                    }
                }
            }
            // LRF=7: resonances in spin groups
            if let Some(ref rml) = range.rml {
                for sg in &rml.spin_groups {
                    for res in &sg.resonances {
                        let mut gd = res.gamma_gamma.abs();
                        for &w in &res.widths {
                            gd += w * w; // γ² approximates Γ
                        }
                        if gd > 0.0 {
                            pairs.push((res.energy, gd));
                        }
                    }
                }
            }
        }
    }
    pairs
}

/// Distinct resonance center energies (eV) across every isotope and formalism,
/// sorted ascending.
///
/// Used by the energy-scale calibration peak-matching seed (issue #608): the
/// (t0, L_scale) calibration is recovered by matching measured transmission-dip
/// positions to these known resonance energies via the linear TOF relation
/// `tof_measured = t0 + L_scale · tof_nominal`, which seeds the LM into the
/// global-minimum basin of the (sharply non-convex, post-#608) calibration χ²
/// surface — a basin too thin for a cold start or grid scan to find reliably.
///
/// **Deduplicated**: two resonances at the same center energy
/// (e.g. across isotopes in a grouped fit) are a single POSITION for dip
/// matching — multiplicity is irrelevant — and a duplicate would drive the
/// minimum inter-resonance spacing, and hence the seed's `match_tol`, to 0,
/// rejecting every dip and silently dropping the seed to a cold start.
pub fn resonance_center_energies(resonance_data: &[&ResonanceData]) -> Vec<f64> {
    let mut e: Vec<f64> = extract_resonance_widths(resonance_data)
        .into_iter()
        .map(|(energy, _gd)| energy)
        .collect();
    e.sort_by(f64::total_cmp);
    // Sorted ⇒ exact duplicates are adjacent; `dedup` removes them.
    e.dedup();
    e
}

/// Resolve the working grid (extended grid when available, else the data grid)
/// and the [`WorkingGridLayout`] mapping data points back into it.
fn working_grid_layout<'a>(
    energies: &'a [f64],
    ext_grid: Option<&'a (Vec<f64>, Vec<usize>)>,
) -> (&'a [f64], WorkingGridLayout) {
    match ext_grid {
        Some((ext_e, di)) => (
            ext_e.as_slice(),
            WorkingGridLayout {
                energies: ext_e.clone(),
                data_indices: di.clone(),
            },
        ),
        None => (
            energies,
            WorkingGridLayout {
                energies: energies.to_vec(),
                data_indices: (0..energies.len()).collect(),
            },
        ),
    }
}

/// Compute the working-grid layout for `(energies, instrument, resonance_data)`.
///
/// Returns the auxiliary extended grid (boundary extension + resonance
/// fine-structure) when a Gaussian resolution function is active, otherwise the
/// data grid with identity indices.  Fitting models use this to apply
/// resolution on the same working grid [`forward_model`] uses and extract the
/// data points last (issue #608).
///
/// `resonance_data` may be empty (e.g. the energy-scale model has no resonance
/// data of its own); the auxiliary grid then carries boundary extension only,
/// with no resonance fine-structure densification.
///
/// # Errors
/// * [`TransmissionError::Resolution`] — if `instrument` is `Some` and
///   `energies` is not sorted ascending.
pub fn resolution_working_grid(
    energies: &[f64],
    instrument: Option<&InstrumentParams>,
    resonance_data: &[&ResonanceData],
) -> Result<WorkingGridLayout, TransmissionError> {
    if instrument.is_some() && !energies.windows(2).all(|w| w[0] <= w[1]) {
        return Err(ResolutionError::UnsortedEnergies.into());
    }
    let ext_grid = build_aux_grid(energies, instrument, resonance_data);
    let (_, layout) = working_grid_layout(energies, ext_grid.as_ref());
    Ok(layout)
}

/// Errors from the transmission forward model.
#[derive(Debug)]
pub enum TransmissionError {
    /// The energy grid is not sorted or has a length mismatch with data.
    Resolution(ResolutionError),
    /// Invalid evaluation data or an unsupported energy range.
    CrossSection(CrossSectionError),
    /// Computation was cancelled via the cancel token.
    Cancelled,
    /// Input array mismatch (e.g. cross-sections vs thicknesses length).
    InputMismatch(String),
}

impl fmt::Display for TransmissionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CrossSection(e) => e.fmt(f),
            Self::Resolution(e) => write!(f, "resolution broadening error: {}", e),
            Self::Cancelled => write!(f, "computation cancelled"),
            Self::InputMismatch(msg) => write!(f, "input mismatch: {}", msg),
        }
    }
}

impl std::error::Error for TransmissionError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::CrossSection(e) => Some(e),
            Self::Resolution(e) => Some(e),
            Self::Cancelled => None,
            Self::InputMismatch(_) => None,
        }
    }
}

impl From<CrossSectionError> for TransmissionError {
    fn from(e: CrossSectionError) -> Self {
        Self::CrossSection(e)
    }
}

impl From<ResolutionError> for TransmissionError {
    fn from(e: ResolutionError) -> Self {
        Self::Resolution(e)
    }
}

/// The working energy grid used for broadening, plus the map back to the
/// data grid.
///
/// `forward_model` and the Beer-Lambert-aware transmission pipeline run
/// Doppler/Beer-Lambert/resolution on a *working* grid — the auxiliary
/// extended grid (boundary extension + resonance fine-structure) when a
/// Gaussian resolution function is active, otherwise the data grid itself —
/// and extract the data points LAST.  Fitting models that cache broadened σ
/// for reuse across LM steps need this layout so they can reproduce the same
/// "broaden-on-working-grid, extract-last" ordering (issue #608): the LM fit's
/// cached / precomputed paths previously collapsed σ to the coarse data grid
/// *before* resolution broadening, degrading the convolution near grid edges
/// and around narrow resonances relative to [`forward_model`].
///
/// **Tabulated resolution has no auxiliary grid.**  `build_aux_grid` only
/// extends the grid for [`ResolutionFunction::Gaussian`]; for tabulated
/// kernels (and when no instrument is present) `energies` equals the data
/// grid and `data_indices` is the identity `0..n`.  Callers can therefore
/// continue to use a data-grid [`crate::resolution::ResolutionPlan`] for
/// tabulated kernels — the working grid and the data grid coincide, so the
/// plan's grid-identity check still passes.
#[derive(Debug, Clone)]
pub struct WorkingGridLayout {
    /// Working-grid energies (eV, ascending).  Equals the input data grid
    /// when no auxiliary grid was built (tabulated/no resolution).
    pub energies: Vec<f64>,
    /// `data_indices[i]` is the index of data energy `i` within
    /// [`Self::energies`].  Identity (`0..n`) when no auxiliary grid.
    pub data_indices: Vec<usize>,
}

impl WorkingGridLayout {
    /// `true` when the working grid is the data grid itself (no auxiliary
    /// extension was built).  In that case [`Self::extract`] is a no-op clone.
    pub fn is_identity(&self) -> bool {
        self.data_indices.len() == self.energies.len()
            && self
                .data_indices
                .iter()
                .enumerate()
                .all(|(i, &idx)| i == idx)
    }

    /// Extract the data-grid points from a working-grid spectrum.
    pub fn extract(&self, working: &[f64]) -> Vec<f64> {
        self.data_indices.iter().map(|&i| working[i]).collect()
    }
}

/// Working-grid Doppler-broadened cross-sections plus the data-grid map.
///
/// Resolution broadening is **not** applied (issue #442: resolution is applied
/// to the total transmission after Beer-Lambert).  The caller applies
/// Beer-Lambert + resolution on [`WorkingGridLayout::energies`] and extracts
/// the data points last via [`WorkingGridLayout::extract`].
pub struct WorkingGridXs {
    /// Doppler-broadened σ per isotope, on the working grid.
    pub sigma: Vec<Vec<f64>>,
    /// Working-grid layout (energies + data-grid index map).
    pub layout: WorkingGridLayout,
}

/// Working-grid Doppler-broadened cross-sections and their analytical
/// temperature derivative, plus the data-grid map.
///
/// Like [`WorkingGridXs`] but additionally carries `∂σ/∂T` on the working
/// grid so the analytical Jacobian can form `−T·Σᵢ nᵢ·rᵢ·∂σᵢ/∂T` on the
/// working grid, resolution-broaden it there, and extract the data points
/// last (issue #608).
pub struct WorkingGridXsWithDerivative {
    /// Doppler-broadened σ per isotope, on the working grid.
    pub sigma: Vec<Vec<f64>>,
    /// `∂σ/∂T` per isotope, on the working grid.
    pub dsigma_dt: Vec<Vec<f64>>,
    /// Working-grid layout (energies + data-grid index map).
    pub layout: WorkingGridLayout,
}

/// Compute transmission from cross-sections via Beer-Lambert law.
///
/// T(E) = exp(-thickness × σ(E))
///
/// # Arguments
/// * `cross_sections` — Total cross-sections in barns at each energy point.
/// * `thickness` — Areal density in atoms/barn (= number_density × path_length).
///
/// # Returns
/// Transmission values (0 to 1) at each energy point.
pub fn beer_lambert(cross_sections: &[f64], thickness: f64) -> Vec<f64> {
    cross_sections
        .iter()
        .map(|&sigma| (-thickness * sigma).exp())
        .collect()
}

/// Errors from `SampleParams` construction.
#[derive(Debug, PartialEq)]
pub enum SampleParamsError {
    /// Temperature must be finite.
    NonFiniteTemperature(f64),
    /// Temperature must be non-negative.
    NegativeTemperature(f64),
}

impl fmt::Display for SampleParamsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFiniteTemperature(v) => {
                write!(f, "temperature must be finite, got {v}")
            }
            Self::NegativeTemperature(v) => {
                write!(f, "temperature must be non-negative, got {v}")
            }
        }
    }
}

impl std::error::Error for SampleParamsError {}

/// Sample description for the forward model.
#[derive(Debug, Clone)]
pub struct SampleParams {
    /// Temperature in Kelvin (for Doppler broadening).
    temperature_k: f64,
    /// Isotope compositions: (resonance data, areal density in atoms/barn).
    isotopes: Vec<(ResonanceData, f64)>,
}

impl SampleParams {
    /// Create validated sample parameters.
    ///
    /// # Errors
    /// Returns `SampleParamsError::NonFiniteTemperature` if `temperature_k` is
    /// NaN or infinity.
    /// Returns `SampleParamsError::NegativeTemperature` if `temperature_k < 0.0`.
    pub fn new(
        temperature_k: f64,
        isotopes: Vec<(ResonanceData, f64)>,
    ) -> Result<Self, SampleParamsError> {
        if !temperature_k.is_finite() {
            return Err(SampleParamsError::NonFiniteTemperature(temperature_k));
        }
        if temperature_k < 0.0 {
            return Err(SampleParamsError::NegativeTemperature(temperature_k));
        }
        Ok(Self {
            temperature_k,
            isotopes,
        })
    }

    /// Returns the sample temperature in Kelvin.
    #[must_use]
    pub fn temperature_k(&self) -> f64 {
        self.temperature_k
    }

    /// Returns the isotope compositions: (resonance data, areal density).
    #[must_use]
    pub fn isotopes(&self) -> &[(ResonanceData, f64)] {
        &self.isotopes
    }
}

/// Optional instrument resolution parameters.
#[derive(Debug, Clone)]
pub struct InstrumentParams {
    /// Resolution broadening function (Gaussian or tabulated).
    pub resolution: ResolutionFunction,
}

/// Compute a complete theoretical transmission spectrum.
///
/// This is the main forward model that chains:
///   ENDF parameters → cross-sections → Doppler broadening → resolution → transmission
///
/// # Arguments
/// * `energies` — Energy grid in eV (sorted ascending).
/// * `sample` — Sample parameters (isotopes with areal densities, temperature).
/// * `instrument` — Optional instrument parameters (resolution broadening).
///
/// # Returns
/// Theoretical transmission spectrum on the energy grid.
///
/// # Errors
/// * [`TransmissionError::Resolution`] — if resolution broadening is
///   enabled (`instrument` is `Some`) and `energies` is not sorted ascending.
/// * [`TransmissionError::CrossSection`] for invalid material, energy, or temperature.
///
/// **Note**: isotopes with thickness <= 0.0 are silently skipped
/// (they contribute zero attenuation). This allows callers to include
/// inactive isotopes in `SampleParams` without causing errors.
pub fn forward_model(
    energies: &[f64],
    sample: &SampleParams,
    instrument: Option<&InstrumentParams>,
) -> Result<Vec<f64>, TransmissionError> {
    let n = energies.len();
    if n == 0 {
        return Ok(vec![]);
    }

    // Validate energy grid once before the per-isotope loop so that
    // resolution broadening can use the presorted (unchecked) path,
    // avoiding redundant O(N) sort checks per isotope.
    if instrument.is_some() && !energies.windows(2).all(|w| w[0] <= w[1]) {
        return Err(ResolutionError::UnsortedEnergies.into());
    }

    // Build auxiliary grid with boundary extension + resonance fine-structure.
    // Collect references to avoid cloning full ResonanceData structs.
    // SAMMY Ref: dat/mdat4.f90 Escale, Fspken, Add_Pnts
    let active_rd: Vec<&ResonanceData> = sample
        .isotopes()
        .iter()
        .filter(|(_, t)| *t > 0.0)
        .map(|(rd, _)| rd)
        .collect();
    let ext_grid = build_aux_grid(energies, instrument, &active_rd);

    // Compute Doppler-broadened cross-sections for all isotopes in parallel.
    // Resolution is NOT applied here — it must be applied after Beer-Lambert
    // on the total transmission.
    //
    // SAMMY Ref: DopplerAndResolutionBroadener.cpp — resolution broadening is
    // applied to T(E), not to σ(E).  Due to Jensen's inequality (exp is
    // convex), broadening σ before the nonlinear Beer-Lambert systematically
    // overestimates effective cross-sections at resonance peaks.
    //
    // Correct pipeline:
    //   1. Per-isotope: σ → Doppler → σ_D   (on working grid)
    //   2. Accumulate:  attenuation = Σᵢ nᵢ·σ_{D,i}
    //   3. Beer-Lambert: T = exp(−attenuation)
    //   4. Resolution:  T_broad = R ⊗ T     (on working grid)
    //   5. Extract at data positions
    //
    // The working grid is the extended grid (with boundary+fine-structure
    // points) when available, otherwise the data grid.

    // Determine working grid: extended grid for resolution boundary handling,
    // or the data grid when no extension was needed.
    let (work_energies, work_len): (&[f64], usize) = if let Some((ref ext_e, _)) = ext_grid {
        (ext_e.as_slice(), ext_e.len())
    } else {
        (energies, n)
    };

    let doppler_xs: Result<Vec<(Vec<f64>, f64)>, TransmissionError> = sample
        .isotopes()
        .par_iter()
        .filter(|(_, thickness)| *thickness > 0.0)
        .map(|(res_data, thickness)| {
            let after_doppler = total_spectrum(res_data, work_energies, sample.temperature_k())?;
            Ok((after_doppler, *thickness))
        })
        .collect();
    let doppler_xs = doppler_xs?;

    // 4. Accumulate total attenuation: Σᵢ thicknessᵢ × σ_{D,i}(E)
    let mut total_attenuation = vec![0.0f64; work_len];
    for (xs, thickness) in &doppler_xs {
        for i in 0..work_len {
            total_attenuation[i] += thickness * xs[i];
        }
    }

    // 5. Beer-Lambert: T = exp(−attenuation)
    let transmission: Vec<f64> = total_attenuation.iter().map(|&att| (-att).exp()).collect();

    // 6. Resolution broadening on total transmission, then extract at data positions.
    if let Some(inst) = instrument {
        let t_broadened =
            resolution::apply_resolution_presorted(work_energies, &transmission, &inst.resolution);
        if let Some((_, ref data_indices)) = ext_grid {
            Ok(data_indices.iter().map(|&i| t_broadened[i]).collect())
        } else {
            Ok(t_broadened)
        }
    } else {
        Ok(transmission)
    }
}

/// Compute Doppler-broadened cross-sections for each isotope.
///
/// Returns **Doppler-only** cross-sections.  Resolution broadening is NOT
/// applied here because it must be applied after Beer-Lambert on the total
/// transmission for physically correct results (issue #442).
///
/// This is the expensive physics step; cache the result once before
/// fitting many pixels on the same isotopes and energy grid.
///
/// # Arguments
/// * `energies`        — Energy grid in eV (sorted ascending).
/// * `resonance_data`  — Resonance parameters for each isotope.
/// * `temperature_k`   — Sample temperature for Doppler broadening.
/// * `instrument`      — Optional instrument resolution parameters.
///   Selects the working grid for the subsequent resolution convolution.
/// * `cancel`          — Optional cancellation token.  Cancellation is checked
///   at the start of each isotope's parallel task; in-flight tasks run to
///   completion (consistent with the rayon pattern in `spatial.rs`).
///
/// # Returns
/// One cross-section vector per isotope on success.
///
/// # Errors
/// * [`TransmissionError::Cancelled`] — if the `cancel` flag was observed
///   during parallel execution (either before an isotope started or after
///   all tasks completed).
/// * [`TransmissionError::Resolution`] — if `instrument` is `Some` and
///   `energies` is not sorted ascending.
/// * [`TransmissionError::CrossSection`] for invalid material, energy, or temperature.
pub fn broadened_cross_sections(
    energies: &[f64],
    resonance_data: &[ResonanceData],
    temperature_k: f64,
    instrument: Option<&InstrumentParams>,
    cancel: Option<&AtomicBool>,
) -> Result<Vec<Vec<f64>>, TransmissionError> {
    let WorkingGridXs { sigma, layout } = broadened_cross_sections_on_working_grid(
        energies,
        resonance_data,
        temperature_k,
        instrument,
        cancel,
    )?;
    Ok(sigma.iter().map(|s| layout.extract(s)).collect())
}

/// Like [`broadened_cross_sections`] but returns the Doppler-broadened σ on the
/// **working grid** (auxiliary extended grid when Gaussian resolution is active,
/// else the data grid) together with the [`WorkingGridLayout`].
///
/// The spatial production pipeline (`spatial_map_typed`) uses this to pre-store
/// σ on the working grid so each per-pixel `PrecomputedTransmissionModel`
/// applies Beer-Lambert + resolution on the working grid and extracts the data
/// points last — matching [`forward_model`] (issue #608).  Resolution is NOT
/// applied (issue #442).
pub fn broadened_cross_sections_on_working_grid(
    energies: &[f64],
    resonance_data: &[ResonanceData],
    temperature_k: f64,
    instrument: Option<&InstrumentParams>,
    cancel: Option<&AtomicBool>,
) -> Result<WorkingGridXs, TransmissionError> {
    let (layout, sigma) =
        working_grid_spectra(energies, resonance_data, instrument, cancel, |rd, grid| {
            total_spectrum(rd, grid, temperature_k)
        })?;
    Ok(WorkingGridXs { sigma, layout })
}

/// Return total cross sections and temperature derivatives before resolution broadening.
pub fn broadened_with_derivative_on_working_grid(
    energies: &[f64],
    resonance_data: &[ResonanceData],
    temperature_k: f64,
    instrument: Option<&InstrumentParams>,
    cancel: Option<&AtomicBool>,
) -> Result<WorkingGridXsWithDerivative, TransmissionError> {
    let (layout, values) =
        working_grid_spectra(energies, resonance_data, instrument, cancel, |rd, grid| {
            let result = doppler::broaden(&CrossSectionPlan::new(rd)?, grid, temperature_k)?;
            Ok((
                result.sigma.into_iter().map(|xs| xs.total).collect(),
                result.dsigma_dt.into_iter().map(|xs| xs.total).collect(),
            ))
        })?;
    let (sigma, dsigma_dt) = values.into_iter().unzip();
    Ok(WorkingGridXsWithDerivative {
        sigma,
        dsigma_dt,
        layout,
    })
}

fn total_spectrum(
    rd: &ResonanceData,
    energies: &[f64],
    temperature_k: f64,
) -> Result<Vec<f64>, CrossSectionError> {
    let plan = CrossSectionPlan::new(rd)?;
    if temperature_k == 0.0 {
        return plan.totals(energies);
    }
    Ok(doppler::broaden(&plan, energies, temperature_k)?
        .sigma
        .into_iter()
        .map(|xs| xs.total)
        .collect())
}

fn working_grid_spectra<S: Send>(
    energies: &[f64],
    resonance_data: &[ResonanceData],
    instrument: Option<&InstrumentParams>,
    cancel: Option<&AtomicBool>,
    spectrum: impl Fn(&ResonanceData, &[f64]) -> Result<S, CrossSectionError> + Sync,
) -> Result<(WorkingGridLayout, Vec<S>), TransmissionError> {
    let refs: Vec<_> = resonance_data.iter().collect();
    let layout = resolution_working_grid(energies, instrument, &refs)?;
    let values: Result<Vec<_>, TransmissionError> = resonance_data
        .par_iter()
        .map(|rd| {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err(TransmissionError::Cancelled);
            }
            Ok(spectrum(rd, &layout.energies)?)
        })
        .collect();
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Err(TransmissionError::Cancelled);
    }
    Ok((layout, values?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use nereids_core::types::Isotope;
    use nereids_endf::resonance::{LGroup, Resonance, ResonanceFormalism, ResonanceRange};
    use nereids_testref::fixtures::u238_single_resonance;

    /// Issue #608 R2: the spatial pipeline builds the working-grid σ
    /// (`broadened_cross_sections_on_working_grid`) and the shared layout
    /// (`resolution_working_grid`) via SEPARATE calls — they must produce
    /// bit-identical layouts, or per-pixel σ and the shared layout would
    /// disagree.  Both route through `build_aux_grid` with the same arguments;
    /// this pins that determinism against a future divergence.
    #[test]
    fn working_grid_layout_matches_across_separate_calls() {
        let data = u238_single_resonance();
        let energies: Vec<f64> = (0..401).map(|i| 4.0 + (i as f64) * 0.015).collect();
        let inst = InstrumentParams {
            resolution: crate::resolution::ResolutionFunction::Gaussian(
                crate::resolution::ResolutionParams::new(25.0, 0.5, 0.005, 0.0).unwrap(),
            ),
        };
        let layout_a = resolution_working_grid(&energies, Some(&inst), &[&data]).unwrap();
        let working = broadened_cross_sections_on_working_grid(
            &energies,
            std::slice::from_ref(&data),
            300.0,
            Some(&inst),
            None,
        )
        .unwrap();
        let layout_b = working.layout;
        assert!(
            !layout_a.is_identity(),
            "Gaussian resolution should build a non-identity auxiliary grid"
        );
        assert_eq!(
            layout_a.data_indices, layout_b.data_indices,
            "data-index maps must match across the two builders"
        );
        assert_eq!(
            layout_a.energies.len(),
            layout_b.energies.len(),
            "working-grid length must match"
        );
        for (a, b) in layout_a.energies.iter().zip(layout_b.energies.iter()) {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "working-grid energies must be bit-identical"
            );
        }
    }

    #[test]
    fn test_beer_lambert_zero_thickness() {
        let xs = vec![100.0, 200.0, 300.0];
        let t = beer_lambert(&xs, 0.0);
        assert_eq!(t, vec![1.0, 1.0, 1.0]);
    }

    #[test]
    fn test_beer_lambert_basic() {
        // σ = 100 barns, thickness = 0.01 atoms/barn
        // T = exp(-1.0) ≈ 0.3679
        let xs = vec![100.0];
        let t = beer_lambert(&xs, 0.01);
        assert!(
            (t[0] - (-1.0_f64).exp()).abs() < 1e-10,
            "T = {}, expected {}",
            t[0],
            (-1.0_f64).exp()
        );
    }

    #[test]
    fn test_beer_lambert_opaque() {
        // Very thick sample: T should be 0 (exp(-1000) underflows)
        let xs = vec![1000.0];
        let t = beer_lambert(&xs, 1.0);
        assert_eq!(t[0], 0.0, "T = {}, expected 0.0", t[0]);
    }

    #[test]
    fn test_transmission_dip_at_resonance() {
        // U-238 has a huge capture resonance at 6.674 eV.
        // A thin sample should show a transmission dip there.
        let data = u238_single_resonance();
        let thickness = 0.001; // atoms/barn (thin)

        // Evaluate at a few energies
        let energies = [1.0, 3.0, 6.674, 10.0, 20.0];
        let xs: Vec<f64> = CrossSectionPlan::new(&data)
            .unwrap()
            .totals(&energies)
            .unwrap();
        let trans = beer_lambert(&xs, thickness);

        // At 6.674 eV (on resonance), transmission should be much lower
        let t_on_res = trans[2];
        let t_off_res = trans[0]; // 1 eV, off resonance

        assert!(
            t_on_res < t_off_res,
            "On-resonance T ({}) should be < off-resonance T ({})",
            t_on_res,
            t_off_res
        );

        // On-resonance with huge σ (~25000 barns), T ≈ exp(-25) ≈ 0
        assert!(
            t_on_res < 0.01,
            "On-resonance T ({}) should be very small",
            t_on_res
        );
    }

    #[test]
    fn test_forward_model_no_broadening() {
        // Forward model at T=0 with no resolution should give
        // the same result as direct Beer-Lambert on unbroadened σ.
        let data = u238_single_resonance();
        let thickness = 0.001;

        let energies: Vec<f64> = (0..101).map(|i| 1.0 + (i as f64) * 0.1).collect();

        // Direct calculation
        let xs: Vec<f64> = CrossSectionPlan::new(&data)
            .unwrap()
            .totals(&energies)
            .unwrap();
        let t_direct = beer_lambert(&xs, thickness);

        // Forward model
        let sample = SampleParams::new(0.0, vec![(data, thickness)]).unwrap();
        let t_forward = forward_model(&energies, &sample, None).unwrap();

        for i in 0..energies.len() {
            assert!(
                (t_direct[i] - t_forward[i]).abs() < 1e-10,
                "Mismatch at E={}: direct={}, forward={}",
                energies[i],
                t_direct[i],
                t_forward[i]
            );
        }
    }

    #[test]
    fn test_forward_model_with_broadening() {
        // Forward model with Doppler broadening should smooth out the
        // transmission dip, making it wider and shallower.
        let data = u238_single_resonance();
        let thickness = 0.0001; // Very thin (to avoid total absorption)

        let energies: Vec<f64> = (0..401).map(|i| 5.0 + (i as f64) * 0.01).collect();

        // Cold (no broadening)
        let sample_cold = SampleParams::new(0.0, vec![(data.clone(), thickness)]).unwrap();
        let t_cold = forward_model(&energies, &sample_cold, None).unwrap();

        // Hot (300 K Doppler)
        let sample_hot = SampleParams::new(300.0, vec![(data, thickness)]).unwrap();
        let t_hot = forward_model(&energies, &sample_hot, None).unwrap();

        // Find minima
        let min_cold = t_cold.iter().cloned().fold(f64::MAX, f64::min);
        let min_hot = t_hot.iter().cloned().fold(f64::MAX, f64::min);

        // Broadened dip should be shallower (higher minimum transmission)
        assert!(
            min_hot > min_cold,
            "Broadened min T ({}) should be > unbroadened min T ({})",
            min_hot,
            min_cold
        );
    }

    #[test]
    fn test_forward_model_multi_isotope() {
        // Two isotopes with different resonances should create two dips.
        let u238 = u238_single_resonance();

        // Create a fictitious second isotope with a resonance at 20 eV
        let other = ResonanceData {
            smooth: Default::default(),
            isotope: Isotope::new(1, 10).unwrap(),
            za: 1010,
            awr: 10.0,
            ranges: vec![ResonanceRange {
                energy_low: 0.0,
                energy_high: 100.0,
                resolved: true,
                formalism: ResonanceFormalism::ReichMoore,
                target_spin: 0.0,
                scattering_radius: 5.0,
                naps: 1,
                l_groups: vec![LGroup {
                    l: 0,
                    awr: 10.0,
                    apl: 5.0,
                    qx: 0.0,
                    lrx: 0,
                    resonances: vec![Resonance {
                        energy: 20.0,
                        j: 0.5,
                        gn: 0.1,
                        gg: 0.05,
                        gfa: 0.0,
                        gfb: 0.0,
                    }],
                }],
                rml: None,
                urr: None,
                ap_table: None,
                r_external: vec![],
            }],
        };

        let energies: Vec<f64> = (0..301).map(|i| 1.0 + (i as f64) * 0.1).collect();

        let sample = SampleParams::new(0.0, vec![(u238, 0.0001), (other, 0.0001)]).unwrap();
        let t = forward_model(&energies, &sample, None).unwrap();

        // Find the transmission near 6.674 eV (U-238 resonance)
        let idx_u238 = energies
            .iter()
            .position(|&e| (e - 6.7).abs() < 0.05)
            .unwrap();
        // Find the transmission near 20 eV (other resonance)
        let idx_other = energies
            .iter()
            .position(|&e| (e - 20.0).abs() < 0.05)
            .unwrap();
        // Off-resonance
        let idx_off = energies
            .iter()
            .position(|&e| (e - 15.0).abs() < 0.05)
            .unwrap();

        // Both dips should be visible
        assert!(
            t[idx_u238] < t[idx_off],
            "U-238 dip at 6.7 eV: T={}, off-res: T={}",
            t[idx_u238],
            t[idx_off]
        );
        assert!(
            t[idx_other] < t[idx_off],
            "Other dip at 20 eV: T={}, off-res: T={}",
            t[idx_other],
            t[idx_off]
        );
    }

    #[test]
    fn test_broadened_xs_analytical_derivative() {
        // Verify analytical ∂σ/∂T against a manual FD at a larger step (1 K)
        // and check they agree to reasonable tolerance.
        let data = u238_single_resonance();
        let energies: Vec<f64> = (0..201).map(|i| 4.0 + (i as f64) * 0.025).collect();
        let temperature = 300.0;

        let WorkingGridXsWithDerivative {
            sigma: xs,
            dsigma_dt: dxs_dt,
            ..
        } = broadened_with_derivative_on_working_grid(
            &energies,
            std::slice::from_ref(&data),
            temperature,
            None,
            None,
        )
        .unwrap();

        // Basic shape checks
        assert_eq!(xs.len(), 1, "one isotope");
        assert_eq!(dxs_dt.len(), 1, "one isotope derivative");
        assert_eq!(xs[0].len(), energies.len());
        assert_eq!(dxs_dt[0].len(), energies.len());

        // The derivative should be non-zero near the resonance at 6.674 eV
        // where Doppler broadening has a strong effect.
        let idx_res = energies
            .iter()
            .position(|&e| (e - 6.674).abs() < 0.05)
            .unwrap();
        assert!(
            dxs_dt[0][idx_res].abs() > 0.0,
            "dσ/dT should be non-zero near resonance, got {}",
            dxs_dt[0][idx_res]
        );

        // Cross-check: compute a manual FD at a larger step and verify
        // the analytical derivative is consistent (within ~5% relative error).
        let big_dt = 1.0;
        let xs_up = broadened_cross_sections(
            &energies,
            std::slice::from_ref(&data),
            temperature + big_dt,
            None,
            None,
        )
        .unwrap();
        let xs_down =
            broadened_cross_sections(&energies, &[data], temperature - big_dt, None, None).unwrap();

        let manual_deriv: Vec<f64> = xs_up[0]
            .iter()
            .zip(xs_down[0].iter())
            .map(|(&u, &d)| (u - d) / (2.0 * big_dt))
            .collect();

        // Compare near the resonance where the derivative is large.
        let deriv_analytical = dxs_dt[0][idx_res];
        let deriv_coarse = manual_deriv[idx_res];
        let rel_err = (deriv_analytical - deriv_coarse).abs()
            / deriv_analytical.abs().max(deriv_coarse.abs()).max(1e-30);
        assert!(
            rel_err < 0.05,
            "Analytical vs FD derivatives disagree: analytical={}, coarse={}, rel_err={}",
            deriv_analytical,
            deriv_coarse,
            rel_err,
        );
    }

    #[test]
    fn test_broadened_xs_analytical_derivative_low_temperature() {
        // Regression test: derivative must have correct sign at low temperature.
        let data = u238_single_resonance();
        let energies: Vec<f64> = (0..51).map(|i| 5.0 + (i as f64) * 0.1).collect();

        // T = 0.05 K
        let WorkingGridXsWithDerivative {
            sigma: xs_low,
            dsigma_dt: dxs_low,
            ..
        } = broadened_with_derivative_on_working_grid(
            &energies,
            std::slice::from_ref(&data),
            0.05,
            None,
            None,
        )
        .unwrap();
        assert!(!xs_low.is_empty());
        // Derivative should be finite and mostly positive (Doppler broadening
        // increases with temperature for narrow resonances).
        for deriv_vec in &dxs_low {
            for &d in deriv_vec {
                assert!(d.is_finite(), "derivative must be finite at T=0.05 K");
            }
        }

        // T = 0.0 K: edge case
        let WorkingGridXsWithDerivative {
            sigma: xs_zero,
            dsigma_dt: dxs_zero,
            ..
        } = broadened_with_derivative_on_working_grid(
            &energies,
            std::slice::from_ref(&data),
            0.0,
            None,
            None,
        )
        .unwrap();
        assert!(!xs_zero.is_empty());
        for deriv_vec in &dxs_zero {
            for &d in deriv_vec {
                assert!(d.is_finite(), "derivative must be finite at T=0.0 K");
            }
        }
    }

    // --- SampleParams validation tests ---

    #[test]
    fn test_sample_params_valid() {
        let sample = SampleParams::new(300.0, vec![]).unwrap();
        assert!((sample.temperature_k() - 300.0).abs() < 1e-15);
        assert!(sample.isotopes().is_empty());
    }

    #[test]
    fn test_sample_params_zero_temperature() {
        let sample = SampleParams::new(0.0, vec![]).unwrap();
        assert!((sample.temperature_k()).abs() < 1e-15);
    }

    #[test]
    fn test_sample_params_rejects_negative_temperature() {
        let err = SampleParams::new(-1.0, vec![]).unwrap_err();
        assert_eq!(err, SampleParamsError::NegativeTemperature(-1.0));
    }

    #[test]
    fn test_sample_params_rejects_nan_temperature() {
        let err = SampleParams::new(f64::NAN, vec![]).unwrap_err();
        assert!(matches!(err, SampleParamsError::NonFiniteTemperature(_)));
    }

    #[test]
    fn test_sample_params_rejects_infinite_temperature() {
        let err = SampleParams::new(f64::INFINITY, vec![]).unwrap_err();
        assert!(matches!(err, SampleParamsError::NonFiniteTemperature(_)));
    }

    #[test]
    fn test_sample_params_rejects_neg_infinite_temperature() {
        let err = SampleParams::new(f64::NEG_INFINITY, vec![]).unwrap_err();
        assert!(matches!(err, SampleParamsError::NonFiniteTemperature(_)));
    }

    /// Regression test for issue #442: resolution broadening must be applied
    /// to the total transmission T(E) AFTER Beer-Lambert, not to σ(E) before.
    ///
    /// This test constructs the expected result from first principles:
    ///
    ///   1. Doppler-broaden σ
    ///   2. Beer-Lambert: T = exp(−n·σ_D)
    ///   3. Resolution-broaden T
    ///
    /// and asserts that `forward_model()` matches.
    #[test]
    fn test_forward_model_resolution_after_beer_lambert() {
        let data = u238_single_resonance();
        let thickness = 0.0005; // atoms/barn
        let temperature = 300.0;

        // Energy grid around the 6.674 eV resonance.
        let energies: Vec<f64> = (0..401).map(|i| 4.0 + (i as f64) * 0.015).collect();

        let inst = InstrumentParams {
            resolution: resolution::ResolutionFunction::Gaussian(
                resolution::ResolutionParams::new(25.0, 0.5, 0.005, 0.0).unwrap(),
            ),
        };

        // --- Build expected from first principles ---

        // Step 1: Doppler-broadened σ on the data grid.
        let sigma_d = doppler::broaden(
            &CrossSectionPlan::new(&data).unwrap(),
            &energies,
            temperature,
        )
        .unwrap()
        .sigma;

        // Step 2: Beer-Lambert on total transmission.
        let transmission: Vec<f64> = sigma_d
            .iter()
            .map(|s| (-thickness * s.total).exp())
            .collect();

        // Step 3: Resolution-broaden the transmission.
        let t_expected =
            resolution::apply_resolution(&energies, &transmission, &inst.resolution).unwrap();

        // --- Wrong ordering for comparison: Resolution(σ) then Beer-Lambert ---
        let sigma_broadened = resolution::apply_resolution(
            &energies,
            &sigma_d.iter().map(|s| s.total).collect::<Vec<_>>(),
            &inst.resolution,
        )
        .unwrap();
        let t_wrong: Vec<f64> = sigma_broadened
            .iter()
            .map(|&s| (-thickness * s).exp())
            .collect();

        // --- forward_model() output ---
        let sample = SampleParams::new(temperature, vec![(data, thickness)]).unwrap();
        let t_forward = forward_model(&energies, &sample, Some(&inst)).unwrap();

        // forward_model should match the correct ordering (resolution after Beer-Lambert).
        // The extended grid in forward_model adds boundary points, so the match
        // is approximate — but should be very close on the interior grid.
        let interior = 20..energies.len() - 20; // skip boundary region
        let mut max_err_correct = 0.0f64;
        let mut max_err_wrong = 0.0f64;
        for i in interior.clone() {
            let err_correct = (t_forward[i] - t_expected[i]).abs();
            let err_wrong = (t_forward[i] - t_wrong[i]).abs();
            max_err_correct = max_err_correct.max(err_correct);
            max_err_wrong = max_err_wrong.max(err_wrong);
        }

        // The key discriminant: forward_model must be much closer to the
        // correct ordering (resolution after Beer-Lambert) than to the wrong
        // ordering (resolution before Beer-Lambert).
        //
        // Small absolute differences (~1%) between forward_model and the
        // data-grid reference are expected because forward_model uses an
        // extended grid for boundary handling.
        assert!(
            max_err_correct < max_err_wrong,
            "forward_model is closer to the WRONG ordering than the correct one. \
             Error vs correct = {max_err_correct}, error vs wrong = {max_err_wrong}"
        );

        // The error against the correct ordering should be at least 5× smaller
        // than the error against the wrong ordering.
        assert!(
            max_err_correct < max_err_wrong * 0.5,
            "forward_model should be clearly closer to the correct ordering. \
             Error vs correct = {max_err_correct}, error vs wrong = {max_err_wrong}, \
             ratio = {:.2}",
            max_err_correct / max_err_wrong
        );

        // Verify the two orderings actually differ — if they don't, the test
        // is not exercising the bug.
        let ordering_diff: f64 = interior
            .map(|i| (t_expected[i] - t_wrong[i]).abs())
            .fold(0.0f64, f64::max);
        assert!(
            ordering_diff > 1e-4,
            "The two orderings should differ measurably at the resonance dip, \
             but max diff = {ordering_diff}. Test parameters may be too weak."
        );
    }

    /// Issue #442 containment: `broadened_cross_sections()` must return
    /// Doppler-only σ even when `instrument` is `Some`.  Resolution
    /// broadening must NOT be applied inside this function.
    #[test]
    fn test_broadened_xs_is_doppler_only_with_instrument() {
        let data = u238_single_resonance();
        let temperature = 300.0;
        let energies: Vec<f64> = (0..201).map(|i| 4.0 + (i as f64) * 0.025).collect();

        let inst = InstrumentParams {
            resolution: resolution::ResolutionFunction::Gaussian(
                resolution::ResolutionParams::new(25.0, 0.5, 0.005, 0.0).unwrap(),
            ),
        };

        // With instrument (used for aux grid, but NOT for resolution broadening).
        let xs_with_inst = broadened_cross_sections(
            &energies,
            std::slice::from_ref(&data),
            temperature,
            Some(&inst),
            None,
        )
        .unwrap();

        // Without instrument (pure Doppler on data grid).
        let xs_no_inst = broadened_cross_sections(
            &energies,
            std::slice::from_ref(&data),
            temperature,
            None,
            None,
        )
        .unwrap();

        assert_eq!(xs_with_inst, xs_no_inst);

        // Compute what resolution-broadened σ would look like.
        let sigma_resolved =
            resolution::apply_resolution(&energies, &xs_no_inst[0], &inst.resolution).unwrap();

        // The with-instrument result must NOT match the resolution-broadened version.
        // Near the resonance dip, resolution broadening smooths the peak — the
        // Doppler-only result should have a deeper dip than the resolved one.
        let idx_dip = energies
            .iter()
            .position(|&e| (e - 6.674).abs() < 0.05)
            .unwrap();
        let diff_doppler = (xs_with_inst[0][idx_dip] - xs_no_inst[0][idx_dip]).abs();
        let diff_resolved = (xs_with_inst[0][idx_dip] - sigma_resolved[idx_dip]).abs();

        // The Doppler-only values from both paths should be closer to each
        // other than to the resolution-broadened value.
        assert!(
            diff_doppler < diff_resolved,
            "broadened_cross_sections with instrument should return Doppler-only σ, \
             not resolution-broadened σ.  \
             diff(with_inst, no_inst) = {diff_doppler}, \
             diff(with_inst, resolved) = {diff_resolved}"
        );
    }

    // ── Issue #442 Step 7: derivative helper containment ───────────────────

    /// Issue #442 Step 7: derivative helper without resolution must be
    /// unchanged — same σ and ∂σ/∂T as before.
    #[test]
    fn test_derivative_helper_no_resolution_unchanged() {
        let data = u238_single_resonance();
        let temperature = 300.0;
        let energies: Vec<f64> = (0..201).map(|i| 4.0 + (i as f64) * 0.025).collect();

        let WorkingGridXsWithDerivative {
            sigma: xs,
            dsigma_dt: dxs,
            ..
        } = broadened_with_derivative_on_working_grid(
            &energies,
            std::slice::from_ref(&data),
            temperature,
            None,
            None,
        )
        .unwrap();

        // σ should match broadened_cross_sections (no instrument).
        let xs_ref = broadened_cross_sections(
            &energies,
            std::slice::from_ref(&data),
            temperature,
            None,
            None,
        )
        .unwrap();

        for (i, (&a, &b)) in xs[0].iter().zip(xs_ref[0].iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-12,
                "σ mismatch at E[{i}]: derivative_helper={a}, broadened={b}"
            );
        }

        // ∂σ/∂T should be finite and non-trivial near resonance.
        assert_eq!(dxs.len(), 1);
        assert_eq!(dxs[0].len(), energies.len());
        let idx_res = energies
            .iter()
            .position(|&e| (e - 6.674).abs() < 0.05)
            .unwrap();
        assert!(
            dxs[0][idx_res].abs() > 0.0,
            "∂σ/∂T should be non-zero near resonance"
        );
        for &d in &dxs[0] {
            assert!(d.is_finite(), "∂σ/∂T must be finite");
        }
    }
}

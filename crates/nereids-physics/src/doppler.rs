//! Doppler broadening via the Free Gas Model (FGM).
//!
//! The FGM treats target atoms as a free ideal gas at temperature T.
//! The Doppler-broadened cross-section is obtained by averaging the
//! unbroadened cross-section over the Maxwell-Boltzmann velocity
//! distribution of the target atoms.
//!
//! ## SAMMY Reference
//! - Manual Section III.B.1 (Free-Gas Model of Doppler Broadening)
//! - `fgm/mfgm1.f90` subroutine `Dopfgm` (quadrature in `mfgm2.f90`
//!   Modsmp/Modfpl)
//!
//! ## Method
//!
//! We implement the exact FGM integral in velocity space (SAMMY
//! Eq. III B1.7), including its w/v integrand weight:
//!
//!   v²·σ_D(v²) = (1/(u√π)) ∫ exp(-(v-w)²/u²) · w² · s(w) dw
//!
//! where v = √E, u = √(k_B·T / AWR), and:
//!   s(w) =  σ(w²)  for w > 0
//!   s(w) = -σ(w²)  for w < 0
//!
//! The Gaussian is weighted by w² and the integral divided by E = v².
//! NEREIDS integrates the Gaussian exactly over piecewise-linear segments
//! of Y. Two analytic consequences, pinned by
//! `kernel_error_scales_pinned_vs_full_fgm_reference`: a constant σ is
//! broadened to σ·(1 + u²/2v²), the physical low-energy upturn, and a
//! 1/v cross-section is preserved exactly. Without the w/v weight,
//! broadened resonance flanks skew by a first-order ~u/v.
//!
//! The key advantage of the velocity-space formulation is that u is
//! independent of energy, making it a true convolution.
//!
//! ## Doppler Width
//!
//! The SAMMY Doppler width at energy E is:
//!   Δ_D(E) = √(4·k_B·T·E / AWR)

use std::fmt;

use nereids_core::constants::{self, DIVISION_FLOOR, NEAR_ZERO_FLOOR};

use crate::resolution::erfc;

/// Number of standard deviations beyond the velocity range for the FGM
/// integration window.  The Gaussian kernel exp(-arg²) contributes less
/// than exp(-36) ≈ 2.3e-16 outside this window, which is below f64
/// machine epsilon.
const DOPPLER_N_SIGMA: f64 = 6.0;

/// Floor for distinguishing negative-velocity grid points from zero.
///
/// When building the extended velocity grid for the FGM integral, we
/// generate points starting at `v_neg_limit` up to (but not including) zero.
/// This threshold prevents the last negative-velocity point from being
/// so close to zero that it is numerically indistinguishable, which would
/// create a near-duplicate of the explicit v = 0 anchor point.
const NEGATIVE_VELOCITY_FLOOR: f64 = 1e-15;

/// Magnitude (barn·eV) below which a negative broadened value is noise and
/// is set to zero.
///
/// The tested quantity is the kernel-weighted mean of `E′·σ(E′)`, in
/// barn·eV, before the division by `E` that makes it a cross-section.
/// Expressed in barn the cutoff would be `1e-15/E`.
pub(crate) const NEGATIVE_VALUE_FLOOR_BARN_EV: f64 = 1e-15;

/// SAMMY's rule for a negative broadened cross-section (`fgm/mfgm4.f90`
/// lines 83-101, `Dopfgm`).
///
/// An energy-weighted value `E·σ_D` above `−1e-15` barn·eV is noise and is
/// set to zero. Below it, the value is zeroed when no contributing
/// unbroadened point was positive — the source is negative throughout the
/// kernel window, so the convolution cannot mean anything else — and kept
/// otherwise, which is where SAMMY prints "Negative cross section". A kept
/// negative is physical: an SLBW total whose same-J interference terms
/// outweigh the shared potential term really is negative there.
///
/// `weighted` is `E·σ_D`, SAMMY's `Sigma` before `/Em`, and must be
/// negative. `any_source_positive` is consulted only when the magnitude
/// test does not decide. `true` means zero it.
pub(crate) fn zero_negative_value(
    weighted: f64,
    any_source_positive: impl FnOnce() -> bool,
) -> bool {
    debug_assert!(
        weighted < 0.0,
        "the rule applies to negative values only, got {weighted}"
    );
    weighted > -NEGATIVE_VALUE_FLOOR_BARN_EV || !any_source_positive()
}

/// Errors in `DopplerParams` construction.
#[derive(Debug, PartialEq)]
pub enum DopplerParamsError {
    /// AWR must be strictly positive.
    InvalidAwr(f64),
    /// Temperature must be finite (may be zero for "no broadening").
    NonFiniteTemperature(f64),
    /// Temperature must be non-negative (negative Kelvin is physically meaningless).
    NegativeTemperature(f64),
}

impl fmt::Display for DopplerParamsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidAwr(v) => write!(f, "AWR must be positive, got {v}"),
            Self::NonFiniteTemperature(v) => write!(f, "temperature must be finite, got {v}"),
            Self::NegativeTemperature(v) => {
                write!(f, "temperature must be non-negative, got {v}")
            }
        }
    }
}

impl std::error::Error for DopplerParamsError {}

/// Errors from Doppler broadening computation (not parameter construction).
///
/// Marked `#[non_exhaustive]` because this enum is publicly exported from
/// `nereids-physics` and may grow new validation variants over time (e.g. if
/// future contracts add bounds on AWR/energy combinations). Without the
/// attribute, adding a variant would be a SemVer-breaking change for any
/// downstream crate that exhaustively matches on `DopplerError`.
#[derive(Debug)]
#[non_exhaustive]
pub enum DopplerError {
    /// Energy and cross-section arrays have different lengths.
    LengthMismatch {
        /// Number of energy points.
        energies: usize,
        /// Number of cross-section values.
        cross_sections: usize,
    },
    /// The broadening parameters themselves are invalid.
    InvalidParams(DopplerParamsError),
    /// The energy grid is empty, so there is nothing to answer about.
    EmptyGrid,
    /// A converged tier-1 value or temperature derivative is non-finite.
    /// A negative value is not an error: a genuinely negative broadened
    /// cross-section is kept, not clamped. A NaN or infinity is.
    NonFiniteIntegral {
        /// Target energy (eV).
        energy_ev: f64,
        /// The offending value.
        value: f64,
        /// Whether the offending value is the derivative.
        derivative: bool,
    },
    /// Tier-1 refinement would exceed the active-panel limit.
    PanelLimit {
        /// Target energy (eV).
        energy_ev: f64,
        /// The limit that was hit.
        limit: usize,
    },
    /// Tier-1 refinement would exceed the bisection depth limit.
    DepthLimit {
        /// Target energy (eV).
        energy_ev: f64,
        /// The limit that was hit.
        depth: usize,
    },
    /// A tier-1 panel is too narrow to bisect in floating point: its
    /// midpoint equals one of its own edges, so refinement cannot progress.
    MidpointStagnation {
        /// Target energy (eV).
        energy_ev: f64,
        /// Panel left edge in kernel coordinate `x`.
        left: f64,
        /// Panel right edge in kernel coordinate `x`.
        right: f64,
    },
    /// An energy value is non-finite (NaN/±∞) or non-positive (≤ 0).
    ///
    /// The FGM velocity transform computes `v = √E`, so non-positive or
    /// non-finite energies produce NaN velocities that silently propagate
    /// through the convolution. Per-point guards in the convolution loop
    /// rely on `v < FLOOR` comparisons which evaluate to `false` for NaN
    /// (see "NaN bypasses guards" project convention), so the function
    /// would return wrong outputs without an error. The contract is
    /// "every energy is finite and strictly positive."
    InvalidEnergy {
        /// Position in the energy array where the bad value was found.
        index: usize,
        /// The offending energy value.
        value: f64,
    },
    /// The energy grid is not strictly increasing at `index`.
    ///
    /// `doppler_broaden` uses `partition_point` over the extended velocity
    /// grid (`v = √E` of `energies`), which has an unspecified
    /// return value on an unsorted slice and therefore would silently
    /// produce garbage indices in release builds. The contract is
    /// "energies are strictly ascending"; duplicate points are also rejected.
    UnsortedEnergies {
        /// Position where the strict-ascending invariant was first violated.
        index: usize,
        /// The previous (smaller-index) energy value.
        previous: f64,
        /// The current (larger-index) energy value that broke the invariant.
        current: f64,
    },
}

impl fmt::Display for DopplerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch {
                energies,
                cross_sections,
            } => write!(
                f,
                "energies length ({energies}) must match cross_sections length ({cross_sections})"
            ),
            Self::InvalidParams(e) => write!(f, "invalid broadening parameters: {e}"),
            Self::EmptyGrid => write!(f, "the energy grid is empty"),
            Self::NonFiniteIntegral {
                energy_ev,
                value,
                derivative,
            } => write!(
                f,
                "the tier-1 {} at {energy_ev:.2e} eV converged to {value}, which is not finite",
                if *derivative {
                    "derivative"
                } else {
                    "integral"
                }
            ),
            Self::PanelLimit { energy_ev, limit } => write!(
                f,
                "tier-1 quadrature at {energy_ev:.2e} eV would exceed {limit} active panels"
            ),
            Self::DepthLimit { energy_ev, depth } => write!(
                f,
                "tier-1 quadrature at {energy_ev:.2e} eV would exceed bisection depth {depth}"
            ),
            Self::MidpointStagnation {
                energy_ev,
                left,
                right,
            } => write!(
                f,
                "tier-1 panel [{left}, {right}] at {energy_ev:.2e} eV cannot be bisected further"
            ),
            Self::InvalidEnergy { index, value } => write!(
                f,
                "energies[{index}] = {value} is not finite or not strictly positive (Doppler broadening requires every energy to satisfy is_finite() && > 0)"
            ),
            Self::UnsortedEnergies {
                index,
                previous,
                current,
            } => write!(
                f,
                "energies[{index}] = {current} is not strictly greater than energies[{}] = {previous} (Doppler broadening requires the energy grid to be strictly ascending)",
                index.saturating_sub(1)
            ),
        }
    }
}

impl std::error::Error for DopplerError {}

impl From<DopplerParamsError> for DopplerError {
    fn from(e: DopplerParamsError) -> Self {
        Self::InvalidParams(e)
    }
}

/// Validate that `energies` satisfies the Doppler-broadening grid contract:
/// every entry is finite, strictly positive, and strictly greater than the
/// previous entry. An empty slice is permitted (the caller has its own
/// length-handling fast path).
///
/// The check is O(n) and is run unconditionally on every entry to
/// `doppler_broaden` and `doppler_broaden_with_derivative` so that
/// malformed grids surface as a typed `Err`, not as silent NaN
/// propagation or unspecified `partition_point` behaviour.
pub(crate) fn validate_doppler_grid(energies: &[f64]) -> Result<(), DopplerError> {
    for (i, &e) in energies.iter().enumerate() {
        if !e.is_finite() || e <= 0.0 {
            return Err(DopplerError::InvalidEnergy { index: i, value: e });
        }
        if i > 0 {
            // `is_finite()` above rejected NaN, so this comparison is total.
            let prev = energies[i - 1];
            if e <= prev {
                return Err(DopplerError::UnsortedEnergies {
                    index: i,
                    previous: prev,
                    current: e,
                });
            }
        }
    }
    Ok(())
}

/// Doppler broadening parameters.
#[derive(Debug, Clone, Copy)]
pub struct DopplerParams {
    /// Effective sample temperature in Kelvin.
    temperature_k: f64,
    /// Atomic weight ratio (target mass / neutron mass) from ENDF.
    awr: f64,
}

impl DopplerParams {
    /// Create validated Doppler parameters.
    ///
    /// # Errors
    /// Returns `DopplerParamsError::InvalidAwr` if `awr <= 0.0` or is NaN.
    /// Returns `DopplerParamsError::NonFiniteTemperature` if `temperature_k`
    /// is NaN or infinity.
    /// Returns `DopplerParamsError::NegativeTemperature` if `temperature_k < 0.0`.
    /// Zero temperature is allowed — it means "no broadening".
    pub fn new(temperature_k: f64, awr: f64) -> Result<Self, DopplerParamsError> {
        if !awr.is_finite() || awr <= 0.0 {
            return Err(DopplerParamsError::InvalidAwr(awr));
        }
        if !temperature_k.is_finite() {
            return Err(DopplerParamsError::NonFiniteTemperature(temperature_k));
        }
        if temperature_k < 0.0 {
            return Err(DopplerParamsError::NegativeTemperature(temperature_k));
        }
        Ok(Self { temperature_k, awr })
    }

    /// Returns the effective sample temperature in Kelvin.
    #[must_use]
    pub fn temperature_k(&self) -> f64 {
        self.temperature_k
    }

    /// Returns the atomic weight ratio (target mass / neutron mass).
    #[must_use]
    pub fn awr(&self) -> f64 {
        self.awr
    }

    /// Velocity-space Doppler width u = √(k_B·T / AWR).
    ///
    /// The standard deviation of the Gaussian kernel in √eV units.
    #[must_use]
    pub fn u(&self) -> f64 {
        (constants::BOLTZMANN_EV_PER_K * self.temperature_k / self.awr).sqrt()
    }

    /// Energy-dependent Doppler width Δ_D(E) = √(4·k_B·T·E / AWR).
    ///
    /// The width SAMMY reports in its .lpt file.
    #[must_use]
    pub fn doppler_width(&self, energy_ev: f64) -> f64 {
        (4.0 * constants::BOLTZMANN_EV_PER_K * self.temperature_k * energy_ev / self.awr).sqrt()
    }
}

/// √π.
const SQRT_PI: f64 = 1.772_453_850_905_516;

/// Build the extended velocity grid and the FGM integrand Y(w) = w²·s(w)
/// shared by [`doppler_broaden`] and [`doppler_broaden_with_derivative`] —
/// one implementation so the forward and derivative paths cannot diverge.
///
/// From Eq. III B1.6: s(w) = σ(w²) for w > 0 and −σ(w²) for w < 0, so Y is
/// an ODD function passing smoothly through Y(0) = 0.  The grid is the
/// caller's velocity nodes plus:
///
/// - the negative-velocity image branch (Y(w) = −w²·σ(w²)) and the v = 0
///   anchor, when the Doppler window crosses zero;
/// - a low-side positive extension over (max(v_min − 6u, 0), v_min) with
///   any dv_lo-spaced nodes that fit, so the lowest output windows are not
///   truncated at the data edge.  SAMMY's FGM grid is likewise padded
///   below the data range (manual Sec. III.B.1: "Negative velocities are
///   included as needed, in order to properly evaluate the integral at low
///   values of E"; `dat/mdat4.f90` Escale — the bType==2 velocity-spaced
///   grid — with `Vstart` building the negative-velocity nodes);
/// - a high-side extension up to v_max + 6u.
///
/// σ beyond the data grid follows `interpolate_cross_section`'s 1/v
/// extrapolation, which keeps physical 1/v-like edges exact
/// (Y(w) = w²·(c/w) = c·w stays linear).  On grids so sparse that no
/// padding node fits (dv ≥ 6u), the convolution loops pass the affected
/// points through unbroadened instead — see the sparse-grid guard there.
fn build_extended_fgm_grid(
    energies: &[f64],
    cross_sections: &[f64],
    velocities: &[f64],
    u: f64,
) -> (Vec<f64>, Vec<f64>) {
    let n = velocities.len();
    let v_min = velocities[0];
    let v_neg_limit = v_min - DOPPLER_N_SIGMA * u;

    let dv_lo = if n > 1 {
        (velocities[1] - velocities[0]).max(u * 0.1)
    } else {
        u * 0.5
    };
    let dv_hi = if n > 1 {
        (velocities[n - 1] - velocities[n - 2]).max(u * 0.1)
    } else {
        u * 0.5
    };
    let n_neg = if v_neg_limit < 0.0 {
        // Points from v_neg_limit to just below zero, plus the v=0 anchor.
        (((-v_neg_limit - NEGATIVE_VELOCITY_FLOOR) / dv_lo).ceil() as usize).saturating_add(1)
    } else {
        0
    };
    let v_max = velocities[n - 1];
    let v_max_limit = v_max + DOPPLER_N_SIGMA * u;
    let n_hi = if v_max < v_max_limit {
        ((v_max_limit - v_max) / dv_hi).ceil() as usize
    } else {
        0
    };
    let n_low = (((v_min - v_neg_limit.max(0.0)).max(0.0) / dv_lo).ceil() as usize) + 1;
    let capacity = n_neg + n_low + n + n_hi;
    let mut ext_v: Vec<f64> = Vec::with_capacity(capacity);
    let mut ext_y: Vec<f64> = Vec::with_capacity(capacity);

    if v_neg_limit < 0.0 {
        // Negative-velocity image branch, in the same spacing as the
        // low-energy end of the positive grid (uniform dv in velocity).
        let mut v = v_neg_limit;
        while v < -NEGATIVE_VELOCITY_FLOOR {
            ext_v.push(v);
            // Y(w) = -w² * σ(w²) for negative w (odd integrand);
            // σ at E = w² — interpolate from the positive grid.
            let e = v * v;
            let sigma = interpolate_cross_section(energies, cross_sections, e);
            ext_y.push(-(v * v) * sigma);
            v += dv_lo;
        }

        // Add v = 0 point
        ext_v.push(0.0);
        ext_y.push(0.0);
    }

    // Low-side positive extension (see the fn doc).
    {
        let lower_bound = v_neg_limit.max(NEGATIVE_VELOCITY_FLOOR);
        let mut low_nodes: Vec<f64> = Vec::new();
        let mut k = 1usize;
        loop {
            let v = v_min - (k as f64) * dv_lo;
            if v <= lower_bound {
                break;
            }
            low_nodes.push(v);
            k += 1;
        }
        for &v in low_nodes.iter().rev() {
            let e = v * v;
            let sigma = interpolate_cross_section(energies, cross_sections, e);
            ext_v.push(v);
            ext_y.push(v * v * sigma);
        }
    }

    // The caller's positive velocity points.
    for i in 0..n {
        ext_v.push(velocities[i]);
        ext_y.push(velocities[i] * velocities[i] * cross_sections[i]);
    }

    // High-side extension beyond the highest velocity.
    if v_max < v_max_limit {
        let mut v = v_max + dv_hi;
        while v <= v_max_limit {
            ext_v.push(v);
            let e = v * v;
            let sigma = interpolate_cross_section(energies, cross_sections, e);
            ext_y.push(v * v * sigma);
            v += dv_hi;
        }
    }

    (ext_v, ext_y)
}

/// Apply FGM Doppler broadening to cross-section data.
///
/// The cross-sections are broadened in velocity space using the exact
/// Free Gas Model integral from SAMMY manual Eq. III B1.7 (w²-weighted
/// integrand; see the module docs).
///
/// # Edge behavior
/// Within ~6u (in velocity, u = √(k_B·T/AWR)) of either end of the grid,
/// the convolution depends on σ beyond the supplied grid, which is
/// extrapolated by the 1/v law — exact for physical 1/v-like tails; a
/// constant σ deviates by the extrapolation mismatch (≲ u/v relative) at
/// the outermost points.  Edge points whose window is both truncated by
/// the grid AND under-resolved (fewer than 3 nodes inside the 6u window)
/// are returned unbroadened, matching SAMMY (`fgm/mfgm1.f90`: "IF too few
/// points, do not broaden"); interior under-resolved points broaden
/// normally (the kernel degenerates smoothly toward a delta).
///
/// # Arguments
/// * `energies` — Energy grid in eV. Every entry must satisfy
///   `is_finite() && > 0.0`, and the grid must be **strictly ascending**
///   (duplicates are rejected). The contract is enforced at the public
///   boundary by `validate_doppler_grid`.
/// * `cross_sections` — Unbroadened cross-sections in barns at each energy point.
/// * `params` — Doppler broadening parameters (temperature and AWR).
///
/// # Returns
/// Doppler-broadened cross-sections in barns on the same energy grid.
///
/// # Errors
/// * `DopplerError::LengthMismatch` if `energies.len() != cross_sections.len()`.
/// * `DopplerError::InvalidEnergy` if any energy is non-finite or ≤ 0.
/// * `DopplerError::UnsortedEnergies` if the grid is not strictly ascending.
///
/// # Algorithm
/// 1. Convert energy grid to velocity space (v = √E).
/// 2. Build extended grid including negative velocities for the FGM integral.
/// 3. Compute the integrand Y(w) = w² · s(w) on the extended grid.
/// 4. For each output velocity, evaluate the Gaussian convolution integral.
/// 5. Transform back: σ_D(E) = result / E.
pub fn doppler_broaden(
    energies: &[f64],
    cross_sections: &[f64],
    params: &DopplerParams,
) -> Result<Vec<f64>, DopplerError> {
    if energies.len() != cross_sections.len() {
        return Err(DopplerError::LengthMismatch {
            energies: energies.len(),
            cross_sections: cross_sections.len(),
        });
    }

    // NaN energies would pass the per-point `v < FLOOR` checks, and unsorted
    // grids give unspecified `partition_point` indices.
    validate_doppler_grid(energies)?;

    if params.temperature_k() <= 0.0 || energies.is_empty() {
        return Ok(cross_sections.to_vec());
    }

    let u = params.u();
    if u < NEAR_ZERO_FLOOR {
        return Ok(cross_sections.to_vec());
    }

    let n = energies.len();

    // Convert to velocity grid: v_i = sqrt(E_i)
    let velocities: Vec<f64> = energies.iter().map(|&e| e.sqrt()).collect();

    // Integrand Y(w) = w² · s(w) (Eq. III B1.7 with the w/v weight folded
    // in; the 1/v is applied at the end as the 1/E division) on the shared
    // extended grid.
    let (ext_v, ext_y) = build_extended_fgm_grid(energies, cross_sections, &velocities, u);

    let n_ext = ext_v.len();
    let mut n_passthrough = 0usize;

    // The extended velocity grid must be sorted ascending (negative → 0 → positive)
    // for the partition_point binary searches below to work correctly.
    debug_assert!(
        ext_v.windows(2).all(|w| w[0] <= w[1]),
        "ext_v must be sorted ascending for partition_point"
    );

    // For each output energy point, compute the broadened cross-section
    // using piecewise-linear interpolation of Y(w) = w²·s(w) combined
    // with exact Gaussian integration over each segment.
    //
    // SAMMY Ref: `fgm/mfgm2.f90` Modsmp (linear), Modfpl (4-point Lagrange).
    // Our PW-linear approach matches Modsmp's 2-point interpolation with
    // analytical Gaussian integration via Abcerf/Abcexp.
    //
    // For each segment [w_j, w_{j+1}], the integrand Y is approximated as:
    //   Y(w) ≈ Y_j + slope × (w − w_j)
    //
    // The exact integral of G(v,w) × Y_linear(w) dw over the segment is:
    //   u × [C_j × J₀ − u × slope × J₁]
    //
    // where C_j = Y_j + slope × (v − w_j), and:
    //   J₀ = ∫ exp(−t²) dt = (√π/2)(erfc(b_{j+1}) − erfc(b_j))
    //   J₁ = ∫ t·exp(−t²) dt = [exp(−b_{j+1}²) − exp(−b_j²)] / 2
    //   b_j = (v − w_j) / u
    //
    // This provides second-order accuracy (error ∝ h²) compared to the
    // zeroth-order Voronoi cell approach (error ∝ h).

    let mut broadened = vec![0.0f64; n];

    for i in 0..n {
        let v = velocities[i];
        let e = energies[i];
        if v < NEAR_ZERO_FLOOR || e < NEAR_ZERO_FLOOR {
            broadened[i] = cross_sections[i];
            continue;
        }

        // O(N×W) optimisation: binary search restricts the inner loop to the
        // Gaussian window [v − n_sigma·u, v + n_sigma·u].
        let v_lo = v - DOPPLER_N_SIGMA * u;
        let v_hi = v + DOPPLER_N_SIGMA * u;
        let j_lo = ext_v.partition_point(|&w| w < v_lo);
        let j_hi = ext_v.partition_point(|&w| w <= v_hi);

        // Sparse EDGE passthrough (SAMMY `fgm/mfgm1.f90`: "IF too few
        // points, do not broaden"): when the Gaussian window is truncated
        // by the end of the extended grid AND holds fewer than 3 nodes,
        // the one-sided J₁ slope term integrates a single coarse chord of
        // w²·σ with no cancellation — up to ~2× error at a sparse low
        // edge — so transfer the unbroadened value instead.  INTERIOR
        // under-resolved windows (kernel narrower than the grid, u ≪ dv)
        // must keep broadening: there the output sits on a node where
        // C_j = Y_j exactly and the two-sided J₁ contributions cancel, so
        // the result smoothly approaches the unbroadened value as u → 0 —
        // and the temperature derivative stays well-defined for T-fits.
        let window_truncated = v_lo < ext_v[0] || v_hi > ext_v[n_ext - 1];
        if window_truncated && j_hi - j_lo < 3 {
            broadened[i] = cross_sections[i];
            n_passthrough += 1;
            continue;
        }

        // PW-linear FGM integral: segment-by-segment exact integration.
        //
        // v² × σ_D(v²) = Σ [C_j × J₀_j − u × slope_j × J₁_j] / Σ J₀_j
        // σ_D(E) = Σ[…] / (Σ J₀ × E)        (E = v²)
        //
        // SAMMY Ref: `fgm/mfgm2.f90` Modsmp lines 80-87 (linear weights
        // with Abcerf B-coefficient = first moment correction; final
        // weights carry the w² factor, lines 101/203) and `mfgm4.f90`
        // (division by Em).
        let mut sum_y = 0.0f64; // Numerator: Σ [C × J₀ − u × slope × J₁]
        let mut sum_g = 0.0f64; // Denominator: Σ J₀

        // Process segments [j, j+1] that overlap the Gaussian window.
        let seg_lo = if j_lo > 0 { j_lo - 1 } else { j_lo };
        let seg_hi = j_hi.min(n_ext - 1);

        for j in seg_lo..seg_hi {
            let w_j = ext_v[j];
            let w_j1 = ext_v[j + 1];
            let h_w = w_j1 - w_j;
            if h_w < NEAR_ZERO_FLOOR {
                continue;
            }

            // Scaled distances from target velocity.
            let b_j = (v - w_j) / u;
            let b_j1 = (v - w_j1) / u;

            // J₀ = ∫_{b_{j+1}}^{b_j} exp(−t²) dt
            //     = (√π/2)(erfc(b_{j+1}) − erfc(b_j))
            let erfc_bj = erfc(b_j);
            let erfc_bj1 = erfc(b_j1);
            let j0 = SQRT_PI * 0.5 * (erfc_bj1 - erfc_bj);

            if j0 < NEAR_ZERO_FLOOR {
                continue;
            }

            // J₁ = ∫_{b_{j+1}}^{b_j} t·exp(−t²) dt
            //     = [exp(−b_{j+1}²) − exp(−b_j²)] / 2
            let j1 = ((-b_j1 * b_j1).exp() - (-b_j * b_j).exp()) * 0.5;

            let y_j = ext_y[j];
            let y_j1 = ext_y[j + 1];
            let slope = (y_j1 - y_j) / h_w;

            // C_j = Y_j + slope × (v − w_j) = Y_j + slope × u × b_j
            let c_j = y_j + slope * u * b_j;

            // Contribution: C × J₀ − u × slope × J₁
            sum_y += c_j * j0 - u * slope * j1;
            sum_g += j0;
        }

        if sum_g < DIVISION_FLOOR {
            broadened[i] = cross_sections[i];
            continue;
        }

        // σ_D(E) = Σ(C × J₀ − u × slope × J₁) / (Σ J₀ × E)
        broadened[i] = sum_y / (sum_g * e);

        // Negative-value rule on `sum_y / sum_g` (barn·eV), as in the continuous tier.
        // `ext_y` is `−w²·σ` for w < 0, so `ext_y·ext_v > 0` means `σ > 0` on both branches.
        if broadened[i] < 0.0
            && zero_negative_value(sum_y / sum_g, || {
                ext_y[seg_lo..=seg_hi]
                    .iter()
                    .zip(&ext_v[seg_lo..=seg_hi])
                    .any(|(&integrand, &velocity)| integrand * velocity > 0.0)
            })
        {
            broadened[i] = 0.0;
        }
    }

    // Notify once per process when the sparse-edge passthrough fired: this function
    // is hot under per-pixel fits, so a per-call notice would flood stderr.
    if n_passthrough > 0 {
        static SPARSE_PASSTHROUGH_NOTICE: std::sync::Once = std::sync::Once::new();
        SPARSE_PASSTHROUGH_NOTICE.call_once(|| {
            eprintln!(
                "note: Doppler sparse-edge passthrough — {n_passthrough} of {n} point(s) \
                 returned unbroadened (grid coarser than the Doppler window at the edge; \
                 further occurrences in this process are not repeated)"
            );
        });
    }

    Ok(broadened)
}

/// Doppler-broaden cross-sections AND compute the analytical temperature
/// derivative ∂σ_D/∂T in a single pass.
///
/// This computes the exact derivative by differentiating the FGM integral
/// with respect to the Doppler width parameter u = √(k_B·T / AWR), then
/// applying the chain rule: ∂σ_D/∂T = (∂σ_D/∂u) · u/(2T).
///
/// The derivative uses intermediate quantities already computed in the
/// forward pass (b_k, exp(-b_k²), J₀, J₁, C_j, slope), adding only
/// ~10 FLOPs per segment with NO extra broadening evaluations.
///
/// ## Mathematical Derivation
///
/// Per segment [w_j, w_{j+1}]:
///   M₀_j = b_{j+1}·exp(-b_{j+1}²) - b_j·exp(-b_j²)
///   M₁_j = b_{j+1}²·exp(-b_{j+1}²) - b_j²·exp(-b_j²)
///   ∂I_j/∂u = (C_j/u)·M₀_j - slope_j·J₁_j - slope_j·M₁_j
///
/// Full result (quotient rule on sum_y / (sum_g · E), E = v² being
/// temperature-independent):
///   ∂σ_D/∂T = u/(2T·E) · (dsum_y·sum_g - sum_y·dsum_g) / sum_g²
///
/// SAMMY uses finite differences for this (mfgm4.f90 Xdofgm, Del=0.02).
/// Our analytical approach is exact and avoids the 3× broadening cost.
///
/// # Arguments
/// * `energies` — Energy grid in eV. Same contract as [`doppler_broaden`]:
///   every entry must be finite and strictly positive, and the grid must
///   be strictly ascending. The first `doppler_broaden` call below
///   propagates the validation error through the `?` operator.
/// * `cross_sections` — Unbroadened cross-sections in barns at each energy point.
/// * `params` — Doppler broadening parameters (temperature and AWR).
///
/// # Errors
/// Returns the same `DopplerError` variants as [`doppler_broaden`].
pub fn doppler_broaden_with_derivative(
    energies: &[f64],
    cross_sections: &[f64],
    params: &DopplerParams,
) -> Result<(Vec<f64>, Vec<f64>), DopplerError> {
    // First, compute the broadened values using the SAME code path as
    // doppler_broaden to guarantee identical forward-pass results.
    let broadened = doppler_broaden(energies, cross_sections, params)?;

    let n = energies.len();
    if n == 0 {
        return Ok((broadened, vec![]));
    }
    if params.temperature_k < NEAR_ZERO_FLOOR {
        return Ok((broadened, vec![0.0; n]));
    }

    let u = params.u();
    let temperature_k = params.temperature_k;

    // Same extended grid as doppler_broaden, from the shared helper.
    let velocities: Vec<f64> = energies.iter().map(|&e| e.sqrt()).collect();
    let (ext_v, ext_y) = build_extended_fgm_grid(energies, cross_sections, &velocities, u);

    let n_ext = ext_v.len();

    // Compute the derivative in a second pass over the same grid.
    let mut derivative = vec![0.0f64; n];

    for i in 0..n {
        let v = velocities[i];
        let e = energies[i];
        if v < NEAR_ZERO_FLOOR || e < NEAR_ZERO_FLOOR {
            derivative[i] = 0.0;
            continue;
        }

        let v_lo = v - DOPPLER_N_SIGMA * u;
        let v_hi = v + DOPPLER_N_SIGMA * u;
        let j_lo = ext_v.partition_point(|&w| w < v_lo);
        let j_hi = ext_v.partition_point(|&w| w <= v_hi);

        // Sparse EDGE passthrough — same guard as doppler_broaden: points
        // returned unbroadened are temperature-independent, so their
        // derivative is exactly zero.
        let window_truncated = v_lo < ext_v[0] || v_hi > ext_v[n_ext - 1];
        if window_truncated && j_hi - j_lo < 3 {
            derivative[i] = 0.0;
            continue;
        }

        // A value the negative-value rule zeroed has zero derivative; reading
        // the forward result keeps one decision in one place.
        if broadened[i] == 0.0 {
            derivative[i] = 0.0;
            continue;
        }

        // Re-integrate to get sum_y and sum_g (needed for quotient rule).
        // Also accumulate derivative terms in the same loop.
        let mut sum_y = 0.0f64;
        let mut sum_g = 0.0f64;
        let mut dsum_y = 0.0f64;
        let mut sum_m0 = 0.0f64;

        let seg_lo = if j_lo > 0 { j_lo - 1 } else { j_lo };
        let seg_hi = j_hi.min(n_ext - 1);

        for j in seg_lo..seg_hi {
            let w_j = ext_v[j];
            let w_j1 = ext_v[j + 1];
            let h_w = w_j1 - w_j;
            if h_w < NEAR_ZERO_FLOOR {
                continue;
            }

            let b_j = (v - w_j) / u;
            let b_j1 = (v - w_j1) / u;

            let erfc_bj = erfc(b_j);
            let erfc_bj1 = erfc(b_j1);
            let j0 = SQRT_PI * 0.5 * (erfc_bj1 - erfc_bj);

            if j0 < NEAR_ZERO_FLOOR {
                continue;
            }

            let exp_bj = (-b_j * b_j).exp();
            let exp_bj1 = (-b_j1 * b_j1).exp();
            let j1 = (exp_bj1 - exp_bj) * 0.5;

            let y_j = ext_y[j];
            let y_j1 = ext_y[j + 1];
            let slope = (y_j1 - y_j) / h_w;
            let c_j = y_j + slope * (v - w_j);

            // Forward accumulators (for quotient rule denominator).
            sum_y += c_j * j0 - u * slope * j1;
            sum_g += j0;

            // Derivative terms.
            let m0 = b_j1 * exp_bj1 - b_j * exp_bj;
            let m1 = b_j1 * b_j1 * exp_bj1 - b_j * b_j * exp_bj;
            dsum_y += (c_j / u) * m0 - slope * j1 - slope * m1;
            sum_m0 += m0;
        }

        if sum_g < DIVISION_FLOOR {
            derivative[i] = 0.0;
            continue;
        }

        // ∂σ_D/∂T = (u · dsum_y · sum_g - sum_y · sum_m0) / (2T · E · sum_g²)
        let numerator = u * dsum_y * sum_g - sum_y * sum_m0;
        let denominator = 2.0 * temperature_k * e * sum_g * sum_g;
        if denominator.abs() > NEAR_ZERO_FLOOR {
            derivative[i] = numerator / denominator;
        } else {
            derivative[i] = 0.0;
        }
    }

    Ok((broadened, derivative))
}

/// Linear interpolation of cross-section at an arbitrary energy.
///
/// Unlike `resolution::interp_spectrum` (which returns `None` for off-grid
/// queries), this function extrapolates using the 1/v law.
fn interpolate_cross_section(energies: &[f64], cross_sections: &[f64], energy: f64) -> f64 {
    if energies.is_empty() {
        return 0.0;
    }

    // NaN skips both boundary checks below and would reach the binary search.
    if energy.is_nan() {
        return 0.0;
    }

    if energy <= energies[0] {
        // 1/v law: σ ∝ 1/√E. For energy <= 0 the square root would be NaN.
        if energy <= 0.0 {
            return cross_sections[0];
        }
        if energies[0] > NEAR_ZERO_FLOOR {
            return cross_sections[0] * (energies[0] / energy).sqrt();
        }
        return cross_sections[0];
    }

    if energy >= energies[energies.len() - 1] {
        // Extrapolate using 1/v law
        let last = energies.len() - 1;
        if energy > NEAR_ZERO_FLOOR {
            return cross_sections[last] * (energies[last] / energy).sqrt();
        }
        return cross_sections[last];
    }

    // Binary search for the interval; NaN grid entries compare as Less. The Err(0)
    // arm avoids `0 - 1` underflow should a NaN `energy` ever reach here.
    let idx = match energies
        .binary_search_by(|e| e.partial_cmp(&energy).unwrap_or(std::cmp::Ordering::Less))
    {
        Ok(i) => return cross_sections[i],
        Err(0) => return cross_sections[0],
        Err(i) => i - 1,
    };

    // Linear interpolation. Near-duplicate points return s0; the threshold is relative
    // for large energies and absolute near zero.
    let e0 = energies[idx];
    let e1 = energies[idx + 1];
    let s0 = cross_sections[idx];
    let s1 = cross_sections[idx + 1];
    let de = e1 - e0;
    if de.abs() < e0.abs() * f64::EPSILON + NEAR_ZERO_FLOOR {
        return s0;
    }
    let t = (energy - e0) / de;
    s0 + t * (s1 - s0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn doppler_params_new_rejects_invalid_inputs() {
        type Check = fn(&DopplerParamsError) -> bool;
        let cases: [(&str, f64, f64, Check); 6] = [
            ("negative T", -1.0, 238.0, |e| {
                *e == DopplerParamsError::NegativeTemperature(-1.0)
            }),
            (
                "NaN T",
                f64::NAN,
                238.0,
                |e| matches!(e, DopplerParamsError::NonFiniteTemperature(v) if v.is_nan()),
            ),
            ("infinite T", f64::INFINITY, 238.0, |e| {
                *e == DopplerParamsError::NonFiniteTemperature(f64::INFINITY)
            }),
            ("negative AWR", 300.0, -1.0, |e| {
                *e == DopplerParamsError::InvalidAwr(-1.0)
            }),
            ("zero AWR", 300.0, 0.0, |e| {
                *e == DopplerParamsError::InvalidAwr(0.0)
            }),
            (
                "NaN AWR",
                300.0,
                f64::NAN,
                |e| matches!(e, DopplerParamsError::InvalidAwr(v) if v.is_nan()),
            ),
        ];
        for (label, temperature, awr, expected) in cases {
            let err = DopplerParams::new(temperature, awr).unwrap_err();
            assert!(expected(&err), "{label}: unexpected error {err:?}");
        }
    }

    /// SAMMY's negative-value rule on the sampled tier: a negative is zeroed
    /// unless it is below the floor and its window holds a positive σ.
    #[test]
    fn the_sammy_negative_value_rule() {
        // Above the floor: noise, zero it, whatever the source did.
        assert!(zero_negative_value(-1e-16, || true));
        assert!(zero_negative_value(-1e-16, || false));
        // Below the floor with no positive contributing point: the source
        // is negative throughout the window, so the convolution cannot mean
        // anything else.
        assert!(zero_negative_value(-1.0, || false));
        // Below the floor WITH a positive contributing point: keep it.
        // SAMMY prints "Negative cross section" in this case.
        assert!(!zero_negative_value(-1.0, || true));
        // The floor is exactly 1e-15 barn·eV and the comparison is strict.
        assert!(zero_negative_value(
            -NEGATIVE_VALUE_FLOOR_BARN_EV * 0.5,
            || true
        ));
        assert!(!zero_negative_value(
            -NEGATIVE_VALUE_FLOOR_BARN_EV * 2.0,
            || true
        ));

        let params = DopplerParams::new(293.6, 55.45).unwrap();
        let energies: Vec<f64> = (0..=200).map(|i| 100.0 + f64::from(i) * 0.5).collect();

        // A dip that goes negative in the middle of a positive curve: the
        // window around it still contains positive samples, so SAMMY keeps
        // the negative.
        let mut kept: Vec<f64> = energies.iter().map(|_| 5.0).collect();
        for value in kept.iter_mut().skip(98).take(5) {
            *value = -4.0;
        }
        let broadened = doppler_broaden(&energies, &kept, &params).unwrap();
        assert!(
            broadened.iter().any(|&v| v < 0.0),
            "a negative with positive neighbours must survive, got min {:?}",
            broadened.iter().copied().fold(f64::MAX, f64::min)
        );

        // A curve that is negative everywhere has no positive contributing
        // point anywhere, so every output is zeroed.
        let dead: Vec<f64> = energies.iter().map(|_| -5.0).collect();
        let broadened = doppler_broaden(&energies, &dead, &params).unwrap();
        assert!(
            broadened.iter().all(|&v| v == 0.0),
            "an all-negative window must zero, got {:?}",
            broadened.iter().copied().fold(f64::MIN, f64::max)
        );

        // A zeroed value is flat, so its temperature derivative is zero.
        let (values, derivatives) =
            doppler_broaden_with_derivative(&energies, &dead, &params).unwrap();
        assert!(values.iter().all(|&v| v == 0.0), "the rule must zero these");
        for (i, (&value, &derivative)) in values.iter().zip(&derivatives).enumerate() {
            assert!(
                value != 0.0 || derivative == 0.0,
                "E={} eV reports value {value} with derivative {derivative}",
                energies[i]
            );
        }

        // Control: a positive source is untouched by the rule and DOES
        // have a nonzero derivative, so the assertion above is not vacuous.
        let live: Vec<f64> = energies
            .iter()
            .map(|&e| 100.0 / (1.0 + (e - 150.0).powi(2)))
            .collect();
        let (_, derivatives) = doppler_broaden_with_derivative(&energies, &live, &params).unwrap();
        assert!(derivatives.iter().any(|&d| d != 0.0));

        // AWR 1 at 300 K reaches √E − 6u < 0 at 0.02 eV, where the stored
        // integrand is −w²·σ; the rule must read the sign of σ there.
        let params = DopplerParams::new(300.0, 1.0).unwrap();
        let energies: Vec<f64> = (1..=200).map(|i| f64::from(i) * 2.0e-4).collect();
        assert!(
            energies[0].sqrt() - 6.0 * params.u() < 0.0,
            "the fixture must reach below zero velocity, or it cannot see this"
        );

        // Negative everywhere, so the rule zeroes. The raw integrand is positive
        // in the mirror region and would wrongly keep these.
        let dead: Vec<f64> = energies.iter().map(|_| -3.0).collect();
        let broadened = doppler_broaden(&energies, &dead, &params).unwrap();
        assert!(
            broadened.iter().all(|&v| v <= 0.0),
            "an all-negative source must never broaden positive"
        );
        assert!(
            broadened.iter().all(|&v| v == 0.0),
            "an all-negative source has no positive contributing point, so it zeroes;              got min {:?} max {:?}",
            broadened.iter().copied().fold(f64::MAX, f64::min),
            broadened.iter().copied().fold(f64::MIN, f64::max)
        );
    }

    /// Doppler widths SAMMY reports, with AWR as mass over the neutron mass.
    #[test]
    fn doppler_width_matches_sammy_reported_values() {
        // U-238 (238.050972 amu, AWR 236.006) at 300 K: 0.05159437 eV at 6.075 eV.
        // The amu figure gives 0.43 % low; the tolerance sits above the 3.1e-5 residual.
        let params = DopplerParams::new(300.0, 236.006).unwrap();
        let dw = params.doppler_width(6.075);
        assert!(
            (dw - 0.05159437).abs() < 2e-6,
            "Doppler width = {dw}, expected ~0.0515928"
        );

        // ex001: AWR = 10/1.008665 = 9.9141, so Δ_D(10 eV) = 0.322961 eV and the
        // FWHM 2√(ln2)·Δ_D = 0.537766 eV matches SAMMY's reported 0.5378.
        let data = nereids_endf::resonance::test_support::ex001_hydrogen_single_resonance();
        let params = DopplerParams::new(300.0, data.awr).unwrap();
        let dw = params.doppler_width(10.0);
        assert!(
            (dw - 0.322961).abs() < 1e-5,
            "Doppler width = {dw}, expected ~0.322961"
        );
        let fwhm = 2.0 * 2.0_f64.ln().sqrt() * dw;
        assert!(
            (fwhm - 0.5378).abs() < 5e-5,
            "FWHM = {fwhm}, SAMMY lpt reports 0.5378"
        );
    }

    /// T = 0, u below `NEAR_ZERO_FLOOR`, and 6u below one ulp all return the
    /// input, with a zero temperature derivative where reported.
    #[test]
    fn vanishing_temperature_returns_the_input() {
        let energies = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let xs = vec![10.0, 20.0, 30.0, 20.0, 10.0];
        let params = DopplerParams::new(0.0, 238.0).unwrap();
        let broadened = doppler_broaden(&energies, &xs, &params).unwrap();
        assert_eq!(broadened, xs);

        // u below NEAR_ZERO_FLOOR: exact passthrough and ∂σ_D/∂T = 0.
        let energies = vec![1.0, 2.0, 3.0];
        let xs = vec![10.0, 20.0, 15.0];
        let params = DopplerParams::new(1e-118, 238.0).unwrap();
        assert!(
            params.u() < NEAR_ZERO_FLOOR,
            "precondition: u = {:e} must be below NEAR_ZERO_FLOOR = {NEAR_ZERO_FLOOR:e}",
            params.u()
        );

        let broadened = doppler_broaden(&energies, &xs, &params).unwrap();
        assert_eq!(broadened, xs);

        let (broadened, derivative) =
            doppler_broaden_with_derivative(&energies, &xs, &params).unwrap();
        assert_eq!(broadened, xs);
        assert_eq!(derivative, vec![0.0; xs.len()]);

        // Empty input is equally degenerate: both APIs return empty
        // vectors without an error or panic.
        let params_300 = DopplerParams::new(300.0, 238.0).unwrap();
        let (broadened, derivative) =
            doppler_broaden_with_derivative(&[], &[], &params_300).unwrap();
        assert!(broadened.is_empty());
        assert!(derivative.is_empty());

        // u above the floor but 6u below one ulp: the integration path runs
        // with no grid padding and must stay continuous with the u → 0 limit.
        let energies = vec![1.0, 4.0];
        let xs = vec![10.0, 20.0];
        let params = DopplerParams::new(1e-110, 238.0).unwrap();
        let u = params.u();
        assert!(
            u >= NEAR_ZERO_FLOOR && DOPPLER_N_SIGMA * u < f64::EPSILON,
            "precondition: u = {u:e} must be ≥ NEAR_ZERO_FLOOR with 6u below one ulp"
        );

        let broadened = doppler_broaden(&energies, &xs, &params).unwrap();
        for (i, (&b, &x)) in broadened.iter().zip(xs.iter()).enumerate() {
            let rel = (b - x).abs() / x;
            assert!(
                rel < 1e-12,
                "point {i}: σ_D = {b} vs σ = {x}, rel err {rel:e}"
            );
        }
    }

    #[test]
    fn test_length_mismatch_error() {
        // Mismatched lengths are rejected with both lengths echoed back, by the
        // forward API and by the derivative twin.
        let energies = vec![1.0, 2.0, 3.0];
        let xs = vec![10.0, 20.0];
        let params = DopplerParams::new(300.0, 238.0).unwrap();

        let err = doppler_broaden(&energies, &xs, &params).unwrap_err();
        assert!(
            matches!(
                err,
                DopplerError::LengthMismatch {
                    energies: 3,
                    cross_sections: 2,
                }
            ),
            "unexpected error: {err:?}"
        );

        let err = doppler_broaden_with_derivative(&energies, &xs, &params).unwrap_err();
        assert!(
            matches!(
                err,
                DopplerError::LengthMismatch {
                    energies: 3,
                    cross_sections: 2,
                }
            ),
            "unexpected error: {err:?}"
        );
    }

    /// Sparse grids: an edge window truncated by the grid end with fewer than
    /// 3 nodes passes through unbroadened, as SAMMY does; interior points and
    /// a single-point grid still broaden.
    #[test]
    fn sparse_grids_pass_through_at_edges_and_preserve_one_over_v() {
        // Two-point grid: both output windows are edge-truncated with a
        // single node each → passthrough.
        let energies = vec![1.0, 100.0];
        let xs = vec![1.0, 1.0];
        let params = DopplerParams::new(300.0, 1.0).unwrap();
        let b = doppler_broaden(&energies, &xs, &params).unwrap();
        assert_eq!(b, xs, "sparse two-point grid must pass through unbroadened");

        // Moderately coarse grid (AWR = 238): velocity spacing ≈ 0.22 √eV
        // ≫ 6u ≈ 0.063 √eV.  The two EDGE points are truncated+sparse →
        // passthrough; the three INTERIOR points broaden sub-resolution
        // (exact at the node up to the chord-curvature term, measured
        // ≤ 9.8e-4 here).
        let energies2 = vec![1.0, 1.5, 2.25, 3.375, 5.0];
        let xs2 = vec![1.0f64; 5];
        let params2 = DopplerParams::new(300.0, 238.0).unwrap();
        let b2 = doppler_broaden(&energies2, &xs2, &params2).unwrap();
        assert_eq!(b2[0], 1.0, "low edge must pass through");
        assert_eq!(b2[4], 1.0, "high edge must pass through");
        for (i, &v) in b2.iter().enumerate().take(4).skip(1) {
            assert!(
                (v - 1.0).abs() < 2.0e-3,
                "interior sub-resolution point {i} must stay near σ \
                 (chord-curvature scale): got {v}"
            );
        }

        // Derivative twin shares the guard; passthrough points are
        // temperature-independent, so their derivative is exactly zero.
        let (b3, d3) = doppler_broaden_with_derivative(&energies, &xs, &params).unwrap();
        assert_eq!(b3, xs);
        assert_eq!(d3, vec![0.0, 0.0]);

        // Single-point grid: a 1/v source makes Y(w) = w²·σ(w²) linear, which
        // the FGM preserves (Eq. III B1.7) with ∂σ_D/∂T = 0.
        let energies = vec![1.0];
        let xs = vec![10.0];
        let params = DopplerParams::new(300.0, 10.0).unwrap();

        let broadened = doppler_broaden(&energies, &xs, &params).unwrap();
        let rel = (broadened[0] - xs[0]).abs() / xs[0];
        assert!(
            rel < 1e-12,
            "1/v not preserved on a single-point grid: σ_D = {}, rel err {rel:e}",
            broadened[0]
        );

        let (_broadened, derivative) =
            doppler_broaden_with_derivative(&energies, &xs, &params).unwrap();
        assert!(
            derivative[0].abs() < 1e-10,
            "∂σ_D/∂T must vanish for a 1/v cross-section, got {:e}",
            derivative[0]
        );
    }

    /// SAMMY ex001 validation: single resonance, A=10, T=300K, FGM Doppler.
    ///
    /// Reference: ex001a.lst (column 4 = theoretical Doppler-broadened capture σ)
    /// Par file: E₀ = 10 eV, Γγ = 1.0 meV, Γn = 0.5 meV
    /// SAMMY par file widths are in meV; we convert to eV (×0.001) for our code.
    /// mass = 10 amu so AWR = 10/1.008665 = 9.9141, radius = 2.908 fm, T = 300 K
    #[test]
    fn test_sammy_ex001_fgm_doppler() {
        // ex001: single SLBW resonance at 10 eV, ZA=1010, AP=2.908 fm. Broadening uses
        // the fixture's own awr, so the kernel's mass ratio is the cross-section's.
        let data = nereids_endf::resonance::test_support::ex001_hydrogen_single_resonance();

        // Generate unbroadened cross-sections on a non-uniform grid.
        // The resonance is very narrow (Γ ≈ 1.5 meV) — we need fine spacing
        // near E₀ = 10 eV and coarser spacing in the wings.
        let mut energies: Vec<f64> = Vec::new();
        // Wings: 6.0 to 9.95 and 10.05 to 14.0 with 0.005 eV spacing
        let mut e = 6.0;
        while e < 9.95 {
            energies.push(e);
            e += 0.005;
        }
        // Core: 9.95 to 10.05 with 0.00005 eV spacing (resolves 1.5 meV resonance)
        while e < 10.05 {
            energies.push(e);
            e += 0.00005;
        }
        // Upper wing: 10.05 to 14.0
        while e <= 14.0 {
            energies.push(e);
            e += 0.005;
        }
        energies.sort_by(|a, b| a.partial_cmp(b).unwrap());
        energies.dedup();
        let unbroadened: Vec<f64> = energies
            .iter()
            .map(|&e| crate::slbw::slbw_cross_sections(&data, e).capture)
            .collect();

        // Apply FGM Doppler broadening.
        let params = DopplerParams::new(300.0, data.awr).unwrap();
        let broadened = doppler_broaden(&energies, &unbroadened, &params).unwrap();

        // SAMMY ex001a.lst reference points: (energy, broadened capture σ in barns).
        // Focus on the core region where our grid has good coverage.
        let sammy_ref = [
            (9.3594, 5.4125807788),    // lower shoulder
            (9.8572, 238.1729827317),  // near peak
            (9.9869, 285.6111456228),  // peak
            (10.0092, 285.2175881633), // just past peak
            (10.1282, 241.3304410052), // upper shoulder
            (10.3430, 91.4783098707),  // falling slope
            (10.5382, 18.3744223751),  // upper wing
        ];

        // Interpolate our broadened result onto SAMMY energy points and compare.
        let mut max_rel_err = 0.0f64;
        for &(e_ref, sigma_ref) in &sammy_ref {
            let sigma_us = interpolate_cross_section(&energies, &broadened, e_ref);
            let rel_err = (sigma_us - sigma_ref).abs() / sigma_ref;
            max_rel_err = max_rel_err.max(rel_err);
        }
        eprintln!("ex001 FGM: max_rel_err={max_rel_err:.6}");
        // PW-linear integration differs from SAMMY's quadrature at grid-spacing
        // transitions: measured 0.80%; the amu mass gives 2.37% and fails here.
        assert!(
            max_rel_err < 0.016,
            "Max relative error = {:.2}% (exceeds 1.6%)",
            max_rel_err * 100.0
        );

        // Check peak height specifically (should be close to 285.6 barns).
        let peak_idx = broadened
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
            .unwrap()
            .0;
        let peak_energy = energies[peak_idx];
        let peak_sigma = broadened[peak_idx];

        // Peak should be near 10 eV (slight shift to lower E due to 1/v weighting).
        assert!(
            (peak_energy - 9.99).abs() < 0.1,
            "Peak energy = {:.4}, expected near 9.99",
            peak_energy
        );
        assert!(
            (peak_sigma - 285.6).abs() < 30.0,
            "Peak σ = {:.2}, expected ~285.6",
            peak_sigma
        );
    }

    /// `interpolate_cross_section` guards: NaN query, 1/v below the grid,
    /// duplicate and near-zero adjacent nodes, and a NaN node.
    #[test]
    fn interpolate_cross_section_guards() {
        let xs = vec![10.0, 20.0, 30.0];
        let clean_grid = vec![1.0, 2.0, 3.0];
        let result = interpolate_cross_section(&clean_grid, &xs, f64::NAN);
        assert_eq!(result, 0.0, "NaN query should return 0.0 via the guard");

        // NaN node at position 0 must not underflow the bracket index.
        let nan_grid = vec![f64::NAN, 2.0, 3.0];
        let _ = interpolate_cross_section(&nan_grid, &xs, 1.5);

        let energies = vec![5.0, 10.0, 15.0];
        let xs = vec![50.0, 100.0, 150.0];
        let result = interpolate_cross_section(&energies, &xs, 2.0);
        assert!(
            result.is_finite() && result > 0.0,
            "Below-grid query should return a finite positive value via 1/v extrapolation, got {result}"
        );
        // Check 1/v scaling: σ(2) ≈ σ(5) × √(5/2)
        let expected = 50.0 * (5.0 / 2.0_f64).sqrt();
        assert!(
            (result - expected).abs() < 1e-10,
            "Expected 1/v extrapolation: {expected}, got {result}"
        );

        let energies = vec![1.0, 2.0, 2.0, 3.0];
        let xs = vec![10.0, 20.0, 25.0, 30.0];
        // Query at exactly 2.0 should hit the Ok(i) branch.
        let result = interpolate_cross_section(&energies, &xs, 2.0);
        assert!(
            (result - 20.0).abs() < 1e-10 || (result - 25.0).abs() < 1e-10,
            "At duplicate point 2.0, should return one of the boundary values, got {result}"
        );
        // Query at 2.0 + tiny epsilon should trigger the duplicate guard.
        let result2 = interpolate_cross_section(&energies, &xs, 2.0 + 1e-16);
        assert!(
            result2.is_finite(),
            "Near-duplicate query should return finite result, got {result2}"
        );

        // With e0 = 1e-50 the absolute floor NEAR_ZERO_FLOOR (1e-60) binds,
        // not the relative term |e0|·EPS ≈ 2e-66.
        let tiny_energies = vec![1e-50, 1e-50 + 1e-105, 1.0];
        let tiny_xs = vec![100.0, 200.0, 300.0];
        let result3 = interpolate_cross_section(&tiny_energies, &tiny_xs, 1e-50 + 5e-106);
        assert!(
            result3.is_finite(),
            "Near-zero de should be caught by the absolute threshold, got {result3}"
        );
        // Should return s0 (100.0) since the guard short-circuits.
        assert!(
            (result3 - 100.0).abs() < 1e-10,
            "Expected s0=100.0 from the de threshold guard, got {result3}"
        );
    }

    /// Helper: generate a simple resonance-like cross-section for testing.
    fn test_resonance_xs(energies: &[f64], e_res: f64, gamma: f64, peak: f64) -> Vec<f64> {
        energies
            .iter()
            .map(|&e| {
                let x = (e - e_res) / gamma;
                peak / (1.0 + x * x) + 10.0 // Breit-Wigner + constant
            })
            .collect()
    }

    /// Analytical ∂σ_D/∂T against a central difference of the forward pass.
    #[test]
    fn analytical_derivative_matches_central_difference() {
        let energies: Vec<f64> = (0..200).map(|i| 1.0 + i as f64 * 0.05).collect();
        let xs = test_resonance_xs(&energies, 6.67, 0.025, 5000.0);
        let params = DopplerParams::new(293.6, 238.051).unwrap();

        // Analytical derivative
        let (broadened, dxs_dt) = doppler_broaden_with_derivative(&energies, &xs, &params).unwrap();

        // Central FD derivative
        let dt = 1e-4 * (1.0 + params.temperature_k);
        let params_up = DopplerParams::new(params.temperature_k + dt, params.awr).unwrap();
        let params_down =
            DopplerParams::new((params.temperature_k - dt).max(0.1), params.awr).unwrap();
        let actual_2dt = (params.temperature_k + dt) - (params.temperature_k - dt).max(0.1);

        let xs_up = doppler_broaden(&energies, &xs, &params_up).unwrap();
        let xs_down = doppler_broaden(&energies, &xs, &params_down).unwrap();

        // Relative error where the derivative is significant, absolute where it is
        // small: the quotient rule cancels in flat regions far from resonances.
        let max_deriv: f64 = (0..energies.len())
            .map(|i| ((xs_up[i] - xs_down[i]) / actual_2dt).abs())
            .fold(0.0f64, f64::max);
        let abs_tol = max_deriv * 1e-4;

        let mut max_rel_err = 0.0f64;
        let mut n_significant = 0;
        for i in 0..energies.len() {
            let fd = (xs_up[i] - xs_down[i]) / actual_2dt;
            if fd.abs() < 1e-15 {
                continue;
            }
            // For significant derivatives (> 1% of peak), check relative error.
            if fd.abs() > max_deriv * 0.01 {
                let rel_err = ((dxs_dt[i] - fd) / fd).abs();
                max_rel_err = max_rel_err.max(rel_err);
                n_significant += 1;
            } else {
                // For small derivatives, check absolute error.
                let abs_err = (dxs_dt[i] - fd).abs();
                assert!(
                    abs_err < abs_tol,
                    "E={:.3}: abs error {:.2e} exceeds tol {:.2e} (analytical={:.2e}, FD={:.2e})",
                    energies[i],
                    abs_err,
                    abs_tol,
                    dxs_dt[i],
                    fd
                );
            }
        }
        assert!(
            n_significant > 5,
            "need at least 5 significant derivative points, got {n_significant}"
        );
        assert!(
            max_rel_err < 1e-6,
            "analytical vs FD relative error (significant bins) = {max_rel_err:.2e}, expected < 1e-6"
        );

        // Verify forward pass matches standalone doppler_broaden
        let broadened_ref = doppler_broaden(&energies, &xs, &params).unwrap();
        for i in 0..energies.len() {
            assert!(
                (broadened[i] - broadened_ref[i]).abs() < 1e-14,
                "forward pass mismatch at bin {i}: {} vs {}",
                broadened[i],
                broadened_ref[i]
            );
        }

        // Other temperatures and a second AWR (Hf-178), gated on bins
        // above 1% of the peak derivative.
        let hf_energies: Vec<f64> = (0..100).map(|i| 1.0 + i as f64 * 0.1).collect();
        let hf_xs = test_resonance_xs(&hf_energies, 7.8, 0.05, 3000.0);
        let cases = [
            ("U-238 100 K", &energies, &xs, 100.0, 238.051),
            ("U-238 500 K", &energies, &xs, 500.0, 238.051),
            ("U-238 1000 K", &energies, &xs, 1000.0, 238.051),
            ("Hf-178 293.6 K", &hf_energies, &hf_xs, 293.6, 177.95),
        ];
        for (label, energies, xs, temp, awr) in cases {
            let params = DopplerParams::new(temp, awr).unwrap();
            let (_broadened, dxs_dt) =
                doppler_broaden_with_derivative(energies, xs, &params).unwrap();

            let dt = 1e-4 * (1.0 + temp);
            let p_up = DopplerParams::new(temp + dt, awr).unwrap();
            let p_down = DopplerParams::new((temp - dt).max(0.1), awr).unwrap();
            let actual_2dt = (temp + dt) - (temp - dt).max(0.1);
            let xs_up = doppler_broaden(energies, xs, &p_up).unwrap();
            let xs_down = doppler_broaden(energies, xs, &p_down).unwrap();

            let max_deriv: f64 = (0..energies.len())
                .map(|i| ((xs_up[i] - xs_down[i]) / actual_2dt).abs())
                .fold(0.0f64, f64::max);
            let mut max_rel_err = 0.0f64;
            for i in 0..energies.len() {
                let fd = (xs_up[i] - xs_down[i]) / actual_2dt;
                if fd.abs() < max_deriv * 0.01 {
                    continue; // skip small derivatives
                }
                max_rel_err = max_rel_err.max(((dxs_dt[i] - fd) / fd).abs());
            }
            assert!(
                max_rel_err < 1e-6,
                "{label}: analytical vs FD max rel error = {max_rel_err:.2e}"
            );
        }
    }

    /// Kernel-discrimination pin: the production kernel must be the FULL
    /// FGM kernel (Eq. III B1.7, w²-weighted), verified against in-test
    /// Simpson references for BOTH kernels.  The SAMMY ex001 oracle alone
    /// is too loose (grid artifacts dominate) to detect a kernel-form
    /// regression; this test fails loudly on one.
    ///
    /// (a) Smooth limit: the w¹ (legacy) kernel preserves a constant σ
    ///     (quadrature-noise level), while the full kernel yields
    ///     σ·(1 + u²/2v²) — the kT/(2·AWR·E) physical low-energy upturn.
    /// (b) Resonance line shape (U-238-like Lorentzian: E_r = 6.674 eV,
    ///     Γ = 0.027 eV, AWR = 236.0058, 300 K): the w¹-vs-full deviation
    ///     at the ±Δ_D flanks is FIRST order — antisymmetric, within
    ///     [0.1%, 1%] — and second-order small at the peak.  These two
    ///     reference-vs-reference pins are kernel-independent analytics.
    /// (c) The production `doppler_broaden` agrees with the FULL-kernel
    ///     reference at those points (< 5e-4) AND differs from the legacy
    ///     w¹ reference by the first-order flank skew with the correct
    ///     signs — so a silent regression to the legacy kernel fails this
    ///     test in the discrimination direction.
    #[test]
    fn kernel_error_scales_pinned_vs_full_fgm_reference() {
        use std::f64::consts::PI;

        let awr = 236.0058;
        let t_k = 300.0;
        let e_r = 6.674; // eV
        let gamma = 0.027; // eV (total width scale; Lorentzian discriminator)
        let params = DopplerParams::new(t_k, awr).unwrap();
        let u = params.u();

        // Simpson reference on [v−12u, v+12u], image branch omitted (v/u ≈ 247). `full`
        // selects the w² kernel divided by v² (production), else w¹ divided by v.
        let broadened_ref = |sigma: &dyn Fn(f64) -> f64, e: f64, full: bool| -> f64 {
            let v = e.sqrt();
            let (lo, hi) = (v - 12.0 * u, v + 12.0 * u);
            // A window in w > 0 bounds the omitted image term at ≤ exp(−144).
            assert!(
                lo > 0.0,
                "reference quadrature window crosses w = 0 (v/u = {:.1} < 12); \
                 the omitted image branch is no longer negligible",
                v / u
            );
            let n = 4800usize; // even (Simpson); h = 0.005·u
            let h = (hi - lo) / n as f64;
            let f = |w: f64| -> f64 {
                let g = (-((v - w) / u).powi(2)).exp();
                let wp = if full { w * w } else { w };
                g * wp * sigma(w * w)
            };
            let mut s = f(lo) + f(hi);
            for i in 1..n {
                let w = lo + i as f64 * h;
                s += f(w) * if i % 2 == 1 { 4.0 } else { 2.0 };
            }
            let integral = s * h / 3.0;
            let norm = u * PI.sqrt() * if full { v * v } else { v };
            integral / norm
        };

        // (a) Constant cross-section.
        let const_sigma = |_e: f64| 1.0_f64;
        let apx_const = broadened_ref(&const_sigma, e_r, false);
        let full_const = broadened_ref(&const_sigma, e_r, true);
        let u2_over_2v2 = u * u / (2.0 * e_r); // v² = E
        assert!(
            (apx_const - 1.0).abs() < 1e-8,
            "legacy w¹ kernel reference must preserve constant σ (got dev {:.3e})",
            apx_const - 1.0
        );
        assert!(
            ((full_const - 1.0) - u2_over_2v2).abs() < 0.05 * u2_over_2v2,
            "full kernel on constant σ must give 1 + u²/2v² = 1 + {:.3e} (got 1 + {:.3e})",
            u2_over_2v2,
            full_const - 1.0
        );

        // (b) Lorentzian line shape: first-order antisymmetric flank skew.
        let lorentzian = |e: f64| {
            let x = (e - e_r) / (gamma / 2.0);
            1.0 / (1.0 + x * x)
        };
        let delta_d = params.doppler_width(e_r);
        let dev_at = |e: f64| -> f64 {
            let apx = broadened_ref(&lorentzian, e, false);
            let full = broadened_ref(&lorentzian, e, true);
            (full - apx) / full
        };
        let dev_lo = dev_at(e_r - delta_d);
        let dev_hi = dev_at(e_r + delta_d);
        let dev_peak = dev_at(e_r);
        assert!(
            dev_lo > 1.0e-3 && dev_lo < 1.0e-2,
            "low-flank deviation must be first-order positive (~0.3%), got {dev_lo:.3e}"
        );
        assert!(
            dev_hi < -1.0e-3 && dev_hi > -1.0e-2,
            "high-flank deviation must be first-order negative (~−0.3%), got {dev_hi:.3e}"
        );
        assert!(
            dev_peak.abs() < 5.0e-5,
            "peak deviation must be second-order small, got {dev_peak:.3e}"
        );

        // (c) Production matches the full-kernel reference and differs from the w¹
        // reference by the first-order flank skew, with the correct signs.
        let n_grid = 3001usize;
        let (e_lo, e_hi) = (e_r - 1.2, e_r + 1.2);
        let energies: Vec<f64> = (0..n_grid)
            .map(|i| e_lo + (e_hi - e_lo) * i as f64 / (n_grid - 1) as f64)
            .collect();
        let xs: Vec<f64> = energies.iter().map(|&e| lorentzian(e)).collect();
        let broadened = doppler_broaden(&energies, &xs, &params).unwrap();
        // expect_skew: Some(true) = low flank (production above the legacy
        // kernel), Some(false) = high flank (below), None = peak (no
        // first-order term).
        for (target, expect_skew) in [
            (e_r - delta_d, Some(true)),
            (e_r, None),
            (e_r + delta_d, Some(false)),
        ] {
            let idx = energies
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| (*a - target).abs().total_cmp(&(*b - target).abs()))
                .map(|(i, _)| i)
                .unwrap();
            let e_eval = energies[idx];
            let ref_full = broadened_ref(&lorentzian, e_eval, true);
            let rel_full = (broadened[idx] - ref_full).abs() / ref_full;
            assert!(
                rel_full < 5.0e-4,
                "production doppler_broaden vs FULL-kernel reference at \
                 E = {e_eval:.4} eV: rel dev {rel_full:.3e} (must be ≪ the 3e-3 flank signal)"
            );
            let ref_legacy = broadened_ref(&lorentzian, e_eval, false);
            let dev_legacy = (broadened[idx] - ref_legacy) / ref_legacy;
            match expect_skew {
                Some(true) => assert!(
                    dev_legacy > 1.0e-3 && dev_legacy < 1.0e-2,
                    "low flank: production must sit first-order ABOVE the \
                     legacy w¹ kernel (got {dev_legacy:.3e})"
                ),
                Some(false) => assert!(
                    dev_legacy < -1.0e-3 && dev_legacy > -1.0e-2,
                    "high flank: production must sit first-order BELOW the \
                     legacy w¹ kernel (got {dev_legacy:.3e})"
                ),
                None => assert!(
                    dev_legacy.abs() < 1.0e-3,
                    "peak: production-vs-legacy must have no first-order term \
                     (got {dev_legacy:.3e})"
                ),
            }
        }

        // (d) Full-grid pins, edges included. 1/v: Y₂ = c·w is linear in w, so the
        // quadrature and the 1/v grid extensions are exact.
        let inv_v_xs: Vec<f64> = energies.iter().map(|&e| 3.0 / e.sqrt()).collect();
        let inv_v_broad = doppler_broaden(&energies, &inv_v_xs, &params).unwrap();
        let mut inv_v_max_rel = 0.0f64;
        for i in 0..n_grid {
            let rel = (inv_v_broad[i] - inv_v_xs[i]).abs() / inv_v_xs[i];
            inv_v_max_rel = inv_v_max_rel.max(rel);
        }
        eprintln!(
            "pin(d) 1/v: edge0 rel={:.3e}, max rel={inv_v_max_rel:.3e}",
            (inv_v_broad[0] - inv_v_xs[0]).abs() / inv_v_xs[0]
        );
        assert!(
            inv_v_max_rel < 1.0e-9,
            "1/v cross-section must be preserved exactly over the FULL grid \
             including edges (got max rel dev {inv_v_max_rel:.3e})"
        );
        // Constant σ: interior points match σ·(1 + u²/2v²) (u²/2E ≈ 8.2e-6); the edges
        // extrapolate by 1/v and deviate. Both are pinned at measured values.
        let const_xs = vec![2.0f64; n_grid];
        let const_broad = doppler_broaden(&energies, &const_xs, &params).unwrap();
        for i in (n_grid / 10)..(9 * n_grid / 10) {
            let e_i = energies[i];
            let expected = 2.0 * (1.0 + u * u / (2.0 * e_i));
            let rel = (const_broad[i] - expected).abs() / expected;
            assert!(
                rel < 1.0e-7,
                "constant σ must broaden to σ·(1 + u²/2v²) at E = {:.4} eV \
                 (got rel dev {rel:.3e} from the expected upturn)",
                e_i
            );
        }
        let edge_dev = |i: usize| -> f64 {
            let expected = 2.0 * (1.0 + u * u / (2.0 * energies[i]));
            (const_broad[i] - expected).abs() / expected
        };
        let (lo_dev, hi_dev) = (edge_dev(0), edge_dev(n_grid - 1));
        eprintln!("pin(d) const: edge devs lo={lo_dev:.3e}, hi={hi_dev:.3e}");
        assert!(
            lo_dev < 2.0e-3 && hi_dev < 2.0e-3,
            "constant-σ edge deviations must stay at the 1/v-extrapolation \
             mismatch scale (got lo {lo_dev:.3e}, hi {hi_dev:.3e})"
        );
    }

    /// Low-energy / light-target derivative check that EXERCISES the
    /// negative-velocity image branch through the DERIVATIVE path (every
    /// other derivative test runs at E ≥ 1 eV with AWR ≥ 177, where the
    /// branch is unreachable).  Both entry points now share
    /// `build_extended_fgm_grid`, so this test pins the odd image-branch
    /// integrand (Y = −w²·σ) end-to-end through the derivative machinery —
    /// the M₀/M₁ quotient-rule terms over negative-w segments, which no
    /// other test reaches.  The FD side anchors to `doppler_broaden`
    /// (whose image branch the tr165 SAMMY baseline validates at its
    /// lowest energies), so an integrand or normalization defect specific
    /// to the derivative assembly breaks the FD agreement here.
    #[test]
    fn test_analytical_derivative_vs_fd_low_energy_image_branch() {
        // AWR = 1, 300 K: u ≈ 0.161 √eV, so 6u ≈ 0.965 √eV and grids
        // starting below E = (6u)² ≈ 0.93 eV enter the image branch.
        let energies: Vec<f64> = (0..400).map(|i| 0.05 + i as f64 * 0.005).collect();
        let xs = test_resonance_xs(&energies, 1.0, 0.05, 100.0);
        let params = DopplerParams::new(300.0, 1.0).unwrap();

        // Precondition: the extended grid must actually reach w < 0.
        assert!(
            energies[0].sqrt() < DOPPLER_N_SIGMA * params.u(),
            "grid must enter the negative-velocity image branch \
             (v_min = {:.4}, 6u = {:.4})",
            energies[0].sqrt(),
            DOPPLER_N_SIGMA * params.u()
        );

        let (_broadened, dxs_dt) =
            doppler_broaden_with_derivative(&energies, &xs, &params).unwrap();

        let dt = 1e-4 * (1.0 + params.temperature_k());
        let params_up = DopplerParams::new(params.temperature_k() + dt, params.awr()).unwrap();
        let params_down =
            DopplerParams::new((params.temperature_k() - dt).max(0.1), params.awr()).unwrap();
        let actual_2dt = (params.temperature_k() + dt) - (params.temperature_k() - dt).max(0.1);

        let xs_up = doppler_broaden(&energies, &xs, &params_up).unwrap();
        let xs_down = doppler_broaden(&energies, &xs, &params_down).unwrap();

        let max_deriv: f64 = (0..energies.len())
            .map(|i| ((xs_up[i] - xs_down[i]) / actual_2dt).abs())
            .fold(0.0f64, f64::max);
        let abs_tol = max_deriv * 1e-4;

        let mut max_rel_err = 0.0f64;
        let mut n_significant = 0;
        for i in 0..energies.len() {
            let fd = (xs_up[i] - xs_down[i]) / actual_2dt;
            if fd.abs() < 1e-15 {
                continue;
            }
            if fd.abs() > max_deriv * 0.01 {
                let rel_err = ((dxs_dt[i] - fd) / fd).abs();
                max_rel_err = max_rel_err.max(rel_err);
                n_significant += 1;
            } else {
                let abs_err = (dxs_dt[i] - fd).abs();
                assert!(
                    abs_err < abs_tol,
                    "E={:.3}: abs error {:.2e} exceeds tol {:.2e}",
                    energies[i],
                    abs_err,
                    abs_tol
                );
            }
        }
        assert!(n_significant > 50, "too few significant-derivative points");
        // FD noise on this u-dependent grid is 4.0e-5 (u/v ≈ 0.7); an image-branch
        // sign or weight defect would appear at ≥ 1e-3.
        assert!(
            max_rel_err < 1e-4,
            "analytical vs FD max rel error = {max_rel_err:.2e} on the \
             image-branch grid, expected < 1e-4"
        );
    }
}

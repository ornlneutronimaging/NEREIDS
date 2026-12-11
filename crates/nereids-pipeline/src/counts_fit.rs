//! The areal densities and temperatures of the materials in one or more
//! regions of the detector, each region's background and gamma transmission,
//! the sample run's normalization, the time background, the timing offset,
//! the flight path and the pulse's numbers, fitted to the counts of an
//! open-beam run and a sample run recorded in the same time bins.

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::ops::{Range, RangeInclusive};
use std::sync::Arc;

use crate::first_hit::{self, FirstHit};
use faer::{Mat, Side};
use nereids_endf::resonance::{ResonanceCovariance, ResonanceData, RmlRange};
use nereids_endf::retrieval::EndfLibrary;
use nereids_fitting::error::FittingError;
use nereids_fitting::likelihood::CountObservation;
use nereids_fitting::lm::{FitModel, FlatMatrix};
use nereids_fitting::parameters::{FitParameter, ParameterSet};
use nereids_fitting::poisson::{
    NEWTON_DECREMENT_TOL, PoissonConfig, Prior, Unbounded, information_inverse,
};
use nereids_fitting::statistics::{Consistency, consistency};
use nereids_physics::continuous_doppler::{
    Channel, QuadratureBudget, SUPPORT_X, TierOneBroadening, broaden_with_budget,
};
use nereids_physics::detector_spread::region_shares;
use nereids_physics::doppler::DopplerParams;
use nereids_physics::flight_time_grid::{FlightTimeGrid, FlightTimeGridError, MAX_POINTS, Rows};
use nereids_physics::forward_scatter::{ForwardYield, forward_yield, lowest_exit_ratio};
use nereids_physics::ikeda_carpenter::{EnergyLaw, IkedaCarpenterParams};
use nereids_physics::lattice_doppler::{PhononSpectrum, broaden_in_lattice};
use nereids_physics::resolution::TOF_FACTOR;
use nereids_physics::thickness::{interacting_per_depth, uneven_transmission};
use nereids_physics::transmission::resonance_center_energies;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::beam::{BEAM_ORIGIN_US, BeamSpline};
use crate::error::PipelineError;
use crate::open_beam::{
    Acquisition, AtCap, BOUND, COUNTS_TO_MEASURE_NOISE, Calibration, GridStart, LadderEnd,
    OpenBeamStart, PULSE_NUMBERS, Pulse, Recorded, Rungs, beam_columns, combined, counted,
    fit_on_halved_grids_with, laws, open_beam_with_intervals, overdispersion, validate_counts,
    validate_live,
};

mod expected;

pub use expected::{ExpectedCounts, expected_counts};

/// A count in a bin predicted fewer counts than this has a chance below it
/// under the model.
pub const NEGLIGIBLE_PREDICTION: f64 = 1e-10;

const SETTLED_OVERDISPERSION: f64 = 0.01;
/// Two predictions of a count are the same when they differ by at most this share of it.
const SAME_COUNT: f64 = 1e-12;
/// The most cells a spread's grid holds.
const MOST_SPREAD_CELLS: usize = 1 << 20;

pub(crate) const MOST_PASSES: usize = 20;

/// The `(low, high)` temperature bounds in K that a fit with a free
/// temperature uses.
pub(crate) const TEMPERATURE_BOUNDS_K: (f64, f64) = (1.0, 5000.0);

/// The start in K of a fitted temperature's second fit.
const SECOND_START_K: f64 = TEMPERATURE_BOUNDS_K.1 / 2.0;

/// The standard deviations under Poisson counts by which a sample run's
/// overdispersion exceeds 1 when its counts reject a fit.
const REJECTING_SDS: f64 = 3.0;

/// The prompt and storage terms' delays at the bounds of their rates, as a fraction of the finest
/// step a grid of [`MAX_POINTS`] points over the bins can take.
const DELAY_FRACTION: f64 = 1e-3;

/// A quantity the fit holds at a known value, fits from a starting value
/// over the quantity's range, fits starting at `start` within `lower..=upper` inside
/// that range, or fits over the range from a `value` measured elsewhere with
/// standard deviation `sd`, a Gaussian prior on it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Value {
    Known(f64),
    Fitted(f64),
    Within { start: f64, lower: f64, upper: f64 },
    Measured { value: f64, sd: f64 },
}

impl Value {
    pub(crate) fn parameter(
        self,
        name: impl Into<Cow<'static, str>>,
        range: RangeInclusive<f64>,
        allowed: &str,
    ) -> Result<FitParameter, PipelineError> {
        let name = name.into();
        let (value, lower, upper) = match self {
            Self::Known(v) | Self::Fitted(v) | Self::Measured { value: v, .. } => {
                (v, *range.start(), *range.end())
            }
            Self::Within {
                start,
                lower,
                upper,
            } => (start, lower, upper),
        };
        if !(value.is_finite()
            && range.contains(&lower)
            && lower < upper
            && range.contains(&upper)
            && (lower..=upper).contains(&value)
            && !matches!(self, Self::Measured { sd, .. } if !(sd.is_finite() && sd > 0.0)))
        {
            return Err(PipelineError::InvalidParameter(match self {
                Self::Within { .. } => format!(
                    "{name} must be {allowed}, with bounds lower < upper and a finite start \
                     between them; got {self:?}"
                ),
                Self::Measured { .. } => format!(
                    "{name} must be finite and {allowed}, with a finite positive sd; got {self:?}"
                ),
                _ => format!("{name} must be finite and {allowed}; got {self:?}"),
            }));
        }
        Ok(FitParameter {
            name,
            value,
            lower,
            upper,
            fixed: matches!(self, Self::Known(_)),
        })
    }
}

/// An open-beam run and a sample run recorded in the same time bins, read in
/// one or more regions of the detector.
#[derive(Debug, Clone)]
pub struct Measurement {
    /// Time-bin edges in µs.
    pub time_edges_us: Vec<f64>,
    /// `c_q`, the sample run's proton charge over the open-beam run's.
    pub charge_ratio: f64,
    /// `a`, the normalization of the sample run, positive, the same in every
    /// region.
    pub normalization: Value,
    /// `[C, A, τ, D]` of the time background
    /// `C + D·(t − t₁)/W + A·exp(−(t − t₁)/τ)`, the counts per µs and per pixel
    /// at the open-beam run's proton charge that reach the detector without
    /// passing through the moderator pulse, at time `t` of the time edges'
    /// clock, `t₁` the first edge and `W` the edges' span: `C` and `A` 0 or
    /// more, `τ` in µs positive and, unless known, at least the first bin's
    /// width, since far below it only `A·τ` shows in the counts, `D` the rise
    /// over the span, any real number.
    /// A `D` not known needs `τ` known or within an upper bound of at most
    /// `W/2`. [`NO_TIME_BACKGROUND`] gives none.
    pub time_background: [Value; 4],
    /// Counts that follow each run's duration, not its proton charge; `None`
    /// for none.
    pub room_background: Option<RoomBackground>,
    /// Counts the detector records in another region than the one they
    /// arrive in; `None` for none.
    pub spread: Option<Spread>,
    /// Neutrons the sample environment scatters evenly over the detector;
    /// `None` for none.
    pub environment_scatter: Option<EnvironmentScatter>,
    /// A filter the beam crosses ahead of every region in both runs; `None`
    /// for none.
    pub filter: Option<Filter>,
    /// The regions, separate sets of pixels timed by one clock.
    pub regions: Vec<Region>,
}

/// A filter in the beam, such as a cadmium sheet, crossed by the neutrons of
/// both runs before they reach any region.
///
/// Each run's arriving beam is `φ·exp(−N·Σ_i x_i σ_i)` at every flight time
/// before the pulse, `σ_i` each isotope's total cross section broadened by the
/// free gas at the filter's temperature.  The open-beam fits that start a
/// counts fit hold `N` at its start.
#[derive(Debug, Clone)]
pub struct Filter {
    /// Each isotope with its share `x_i` of the filter's atoms, finite and
    /// positive.
    pub isotopes: Vec<(ResonanceData, f64)>,
    /// `N`, the filter's areal density in atoms/barn, known, fitted or
    /// measured, at least 0.
    pub areal_density: Value,
    /// The filter's temperature in K, within 1–5000 K.
    pub temperature_k: f64,
}

impl Filter {
    /// `Σ_i x_i σ_i` in barns at `energies_ev`, ascending.
    pub(crate) fn cross_section(&self, energies_ev: &[f64]) -> Result<Vec<f64>, PipelineError> {
        let (low, high) = TEMPERATURE_BOUNDS_K;
        if !(low..=high).contains(&self.temperature_k)
            || self.isotopes.is_empty()
            || !(self.isotopes.iter()).all(|(_, x)| x.is_finite() && *x > 0.0)
        {
            return Err(PipelineError::InvalidParameter(format!(
                "a filter needs isotopes of finite, positive shares and a temperature within \
                 {low}–{high} K, got shares {:?} at {} K",
                self.isotopes.iter().map(|(_, x)| x).collect::<Vec<_>>(),
                self.temperature_k
            )));
        }
        let mut total = vec![0.0; energies_ev.len()];
        let (Some(&first), Some(&last)) = (energies_ev.first(), energies_ev.last()) else {
            return Ok(total);
        };
        for (isotope, share) in &self.isotopes {
            let doppler = DopplerParams::new(self.temperature_k, isotope.awr)
                .map_err(|e| PipelineError::InvalidParameter(e.to_string()))?;
            let read = (
                (first.sqrt() - SUPPORT_X * doppler.u()).max(0.0).powi(2),
                (last.sqrt() + SUPPORT_X * doppler.u()).powi(2),
            );
            if !isotope.ranges.iter().any(|range| {
                range.is_evaluable() && range.energy_low <= read.0 && read.1 <= range.energy_high
            }) {
                return Err(PipelineError::InvalidParameter(format!(
                    "the Doppler-broadened cross section of the filter's {} reads {:.6e}–{:.6e} \
                     eV, which no single one of its evaluated resolved ranges holds",
                    isotope.isotope, read.0, read.1
                )));
            }
            let sigma = broadened(
                energies_ev,
                isotope,
                self.temperature_k,
                Channel::Total,
                None,
            )
            .map_err(PipelineError::InvalidParameter)?;
            for (t, s) in total.iter_mut().zip(&sigma.values) {
                *t += share * s;
            }
        }
        Ok(total)
    }

    /// The filter's cross section at `grid`'s points, in their order.
    pub(crate) fn on_grid(&self, grid: &FlightTimeGrid) -> Result<Vec<f64>, PipelineError> {
        let mut energies = grid.energies_ev();
        energies.reverse();
        let mut sigma = self.cross_section(&energies)?;
        sigma.reverse();
        Ok(sigma)
    }
}

/// A [`Measurement::time_background`] of no counts.
pub const NO_TIME_BACKGROUND: [Value; 4] = [
    Value::Known(0.0),
    Value::Known(0.0),
    Value::Known(1.0),
    Value::Known(0.0),
];

/// Counts that arrive at the same rate at every time of every frame, in
/// both runs alike, whatever the proton charge and whatever is in front of
/// the pixels, such as the detector's dark counts: `ρ` per µs per pixel per
/// frame, `ρ · w_k · F` per pixel in a bin of width `w_k` of a run of `F`
/// frames.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoomBackground {
    /// `ρ`, 0 or more.
    pub rate: Value,
    /// The frames each run recorded, the open-beam run's then the sample
    /// run's, finite and positive.
    pub frames: [f64; 2],
}

/// A share `h` of the counts arriving in each cell of a detector grid that
/// the detector records elsewhere, spread by the radial kernel
/// `Σ_c w_c·exp(−r/s_c)/(2π s_c²)`
/// ([`transfer`](nereids_physics::detector_spread::transfer)): region `r`
/// records `(1 − h)·μ_r + h·Σ_q F_rq·μ_q` of the counts `μ` arriving in the
/// regions in each bin of both runs, `F_rq` the share of the spread counts
/// arriving evenly over region `q`'s cells that lands in region `r`'s cells
/// ([`region_shares`]).  Cells in no region neither send nor record counts.
#[derive(Debug, Clone, PartialEq)]
pub struct Spread {
    /// `h`, within 0–1.
    pub share: Value,
    /// `(w_c, s_c)`: each term's weight, finite and positive, normalized by
    /// their sum, and length in cells, finite and positive.
    pub kernel: Vec<(f64, f64)>,
    /// The grid's rows and columns, at most 2^20 cells in all.
    pub grid: [usize; 2],
    /// Each region's cells as `[row, column]`, in the order of
    /// [`Measurement::regions`]; a cell is in one region at most.
    pub cells: Vec<Vec<[usize; 2]>>,
}

/// The fraction `s` of the neutrons leaving the sample position that the
/// sample environment, such as a furnace, scatters evenly over the detector.
///
/// A region of `P` pixels gains `s(P·m − N)` neutron counts per bin, with local
/// neutron counts `N` and detector mean `m` per pixel. Photons keep their local
/// counts. An open-beam run does not cancel the sample run's scatter.
///
/// # References
/// P. Boillat et al., Opt. Express 26, 15769 (2018).
#[derive(Debug, Clone, PartialEq)]
pub struct EnvironmentScatter {
    /// Fraction of the neutrons redistributed, within 0–1.
    pub fraction: Value,
    /// Source of the detector-wide mean in each bin.
    pub source: ScatterSource,
}

/// Detector coverage for the environment's scattered neutrons.
#[derive(Debug, Clone, PartialEq)]
pub enum ScatterSource {
    /// The regions partition all illuminated detector pixels on the same clock.
    FullDetector,
    /// Detector-wide mean counts per pixel before live losses on the regions’ clock, open then sample.
    Measured {
        /// Total counts per pixel in each bin of each run.
        total: [Vec<f64>; 2],
        /// Independently measured photon counts per pixel on the same exposure scale.
        photons: Option<[Vec<f64>; 2]>,
    },
}

/// The counts of a set of pixels in both runs, its background and the
/// material the beam crosses there.
#[derive(Debug, Clone)]
pub struct Region {
    /// Explicit first-hit acquisition for open-beam and sample runs. Each requires
    /// one pixel and no live array. None selects the ordinary Poisson law.
    pub first_hit: [Option<FirstHit>; 2],
    /// Raw counts of the open-beam run, one per bin.
    pub open_counts: Vec<f64>,
    /// Raw counts of the sample run, one per bin.
    pub sample_counts: Vec<f64>,
    /// The fraction of the open-beam run's counts arriving in each bin that
    /// the detector records, in (0, 1]; `None` records every one.
    pub open_live: Option<Vec<f64>>,
    /// The fraction of the sample run's counts arriving in each bin that the
    /// detector records, in (0, 1]; `None` records every one.
    pub sample_live: Option<Vec<f64>>,
    /// `[b0, b1, b2, d, f]` of the background
    /// `b(E) = b0 + b1/√E + b2·√E + d·exp(−f/√E)`: `b0` and `d`
    /// dimensionless, `b1` in √eV, `b2` in 1/√eV and `f` in √eV, `f` 0 or
    /// more and the others any real number.
    pub background: [Value; 5],
    /// The region's area in pixels, finite and positive.
    pub pixels: f64,
    /// The fraction of the time background that reaches the region's pixels in
    /// the sample run through what is in front of them, within 0–1.
    pub gamma_transmission: Value,
    /// `ε`, the share of the neutrons captured in the region's sample whose
    /// gammas its pixels record, 0 or more: the sample run gains
    /// `c_q·a·ε·φ·(1 − T)·Σ_m n_m σ_γm/D`, the captures at the neutrons' first
    /// collision, `σ_γm` each isotope's capture cross section broadened like
    /// its total one, at the neutrons' flight times.
    pub capture_gammas: Value,
    /// `Ω`, the share of the neutrons scattered once in the region's sample
    /// and leaving through its back face that its pixels record, 0 or more:
    /// the sample run gains `c_q·a·Ω·φ·Σ_m n_m σ_sm·G_m`, `σ_sm` each isotope's
    /// elastic cross section broadened like its total one and `G_m` its share
    /// leaving through the back face ([`forward_yield`]), at the mean areal
    /// density and the neutrons' flight times.
    pub in_scatter: Value,
    /// `δt` in µs, any real number: the region's pixels record every count
    /// `δt` later than `t0`'s clock, a neutron of flight time `u` at
    /// `t0 + δt + u` and the time background `δt` late.
    pub timing_offset_us: Value,
    /// The material the beam crosses in the region; `None` for nothing, which
    /// transmits every neutron.
    pub material: Option<Material>,
}

/// An energy range a fit leaves out of a material's sample run.
///
/// The fit leaves out the sample run's bins that the mean arrival time of a
/// neutron of an energy in the range can fall in, at the fitted clock offsets,
/// flight path and pulse.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExcludedRange {
    /// The range's ends in eV, the lower first, both positive.
    pub energy_ev: (f64, f64),
    /// The evidence that the evaluated cross section is wrong there; not blank.
    pub reason: String,
}

impl ExcludedRange {
    pub(crate) fn check(&self) -> Result<(), PipelineError> {
        let (low, high) = self.energy_ev;
        if low > 0.0 && low < high && high.is_finite() && !self.reason.trim().is_empty() {
            return Ok(());
        }
        Err(PipelineError::InvalidParameter(format!(
            "an excluded range needs positive ends in eV, the lower first, and the reason the \
             evaluation is wrong there, got {self:?}"
        )))
    }
}

/// A material's isotopes and temperature.
#[derive(Debug, Clone)]
pub struct Material {
    /// Each isotope with its areal density in atoms/barn, known, fitted or
    /// measured, at least 0.
    pub isotopes: Vec<(ResonanceData, Value)>,
    /// The temperature in K, within 1–5000 K: the thermodynamic one with a
    /// [`Self::lattice`], an effective one for the free gas.
    pub temperature_k: Value,
    /// `v`, the relative variance of the areal density over the region's
    /// pixels, weighted by the beam that reaches them, 0 or more: 0 for a
    /// uniform sample.  The region transmits `(1 + v·D)^(−1/v)`, the mean for a
    /// Gamma-distributed areal density, `D` the optical depth at the mean density
    /// ([`uneven_transmission`]).
    pub thickness_variance: Value,
    /// The library the isotopes' resonance data were read from.
    pub library: EndfLibrary,
    /// Energy ranges where an isotope's evaluated cross section is wrong.
    pub excluded_ranges: Vec<ExcludedRange>,
    /// The covariance of the resonance parameters of the isotopes listed, each
    /// with its index in `isotopes`, which [`CountsFit::covariance`] carries;
    /// an isotope not listed has its resonance parameters taken as exact.
    pub covariances: Vec<(usize, ResonanceCovariance)>,
    /// The phonon density of states the material's nuclei vibrate with, which
    /// broadens its cross sections by the harmonic lattice
    /// ([`broaden_in_lattice`]); `None` broadens them by the free gas.
    pub lattice: Option<PhononSpectrum>,
}

/// The fitted quantities of every region, and the normalization, time
/// background, timing offset, flight path and pulse numbers the regions share.
#[derive(Debug, Clone)]
pub struct CountsFit {
    /// Each region's fitted quantities and counts, in the order given.
    pub regions: Vec<RegionFit>,
    /// The normalization `a`: the known one, or the fitted one.
    pub normalization: f64,
    /// The timing offset `t0` in µs: the known one, or the fitted one.
    pub t0_us: f64,
    /// The flight path in m: the known one, or the fitted one.
    pub flight_path_m: f64,
    /// The pulse's `[α₀, α₁]`, each the known or the fitted one.
    pub alpha: [f64; 2],
    /// The pulse's `[β₀, β₁]`, each the known or the fitted one.
    pub beta: [f64; 2],
    /// The pulse's `[p_α, p_β]`, each the known or the fitted one.
    pub exponents: [f64; 2],
    /// The pulse's `R`: the known one, or the fitted one.
    pub r: f64,
    /// The square of the pulse's triangle FWHM, `h²` in µs²: the known one, or
    /// the fitted one.
    pub fwhm_squared_us2: f64,
    /// The pulse's `R_high`, the known or the fitted one; `None` without one.
    pub r_high: Option<f64>,
    /// The detector tail's `[f, τ_D]`, each the known or the fitted one;
    /// `None` without one.
    pub detector_tail: Option<[f64; 2]>,
    /// The time background's `[C, A, τ, D]`, each the known or the fitted one;
    /// a fitted `τ` is undetermined when `A` ends at 0.
    pub time_background: [f64; 4],
    /// The room background's `ρ`: the known one, the fitted one, or 0 without
    /// one.
    pub room_background: f64,
    /// The spread's `h`: the known one, the fitted one, or 0 without one.
    pub spread_share: f64,
    /// The environment scatter's `s`: the known one, the fitted one, or 0
    /// without one.
    pub scatter_fraction: f64,
    /// The filter's areal density `N` in atoms/barn: the known one, or the
    /// fitted one; 0 without a filter.
    pub filter_density: f64,
    /// Covariance of the fitted quantities among, in this order, each region's
    /// densities, in the order given, temperature and thickness variance,
    /// region by region; the
    /// normalization; each region's `b0`, `b1`, `b2`, `d` and `f`, region by region;
    /// each region's gamma transmission, region by region; each region's
    /// capture gammas' `ε`, region by region; each region's in-scatter's `Ω`,
    /// region by region; each region's timing offset `δt`, region by region;
    /// the time background's `C`, `A`, `τ` and `D`; the room
    /// background's `ρ`; the spread's `h`; the environment scatter's `s`; the
    /// filter's `N`; `t0`; the
    /// flight path; `α₀`, `α₁`,
    /// `β₀`, `β₁`, `R`, `h²`, `R_high`, `f` and `τ_D`: the inverse of the information at the fit, each run's expected information over its
    /// overdispersion plus `1/sd²` for each measured quantity and `C⁻¹` over
    /// the pulse numbers a calibration's
    /// [`Pulse::prior`](crate::open_beam::Pulse::prior) covers.  The row and
    /// column of a quantity on one of its bounds, or that neither the counts
    /// nor a measurement determine, are NaN, and the other entries are
    /// conditional on every quantity that ended on a bound being held there;
    /// every entry is NaN when the fitted temperature of any region ends at
    /// 1 K or 5000 K.  `None` when the fit did not converge.
    ///
    /// Each covariance in a material's [`Material::covariances`] adds `S M Sᵀ`,
    /// first order in the resonance parameters it lists, so valid while a
    /// standard deviation of each moves the fit little: `M` that covariance,
    /// `S = −C Jᵀ W c`, `C` this covariance without the term, `J` and `c` the
    /// counts' slopes with respect to the fitted quantities and to those
    /// parameters, the latter by central differences at a tenth of each
    /// standard deviation, and `W` the counts' weights.  Every other known
    /// quantity is taken as exact.
    /// They are not reliable where the counts barely determine a fitted
    /// temperature or barely separate it from a density, as at few counts or
    /// for a thin sample at modest counts.
    pub covariance: Option<FlatMatrix>,
    /// The fitted quantities' Gaussian without their bounds, in the
    /// covariance's order (see [`Unbounded`]), with the resonance parameters
    /// taken as exact, NaN where `covariance` is at a temperature edge.  `None` when `covariance` is, or when the fitter
    /// reports none.
    pub unbounded: Option<Unbounded>,
    /// The resonance-parameter term `S M Sᵀ` that `covariance` adds, in its
    /// order and with its NaN entries.  `None` when `covariance` is, or when
    /// no material carries a covariance.
    pub nuclear_covariance: Option<FlatMatrix>,
    /// Whether each fitted quantity, in the covariance's order, ended on one
    /// of its bounds.
    pub on_bound: Vec<bool>,
    /// Each run's half count deviance over the dispersion it was
    /// weighted with, summed over both runs of every region at the fit, outside
    /// the sample runs' [`RegionFit::excluded_bins`].
    pub deviance: f64,
    /// Whether the fitter converged, the open-beam fits' time background
    /// settled at the fitted one, every sample run's overdispersion settled,
    /// the grid met its rule at the fitted temperatures, its flight times
    /// cover the fitted `t0`, flight path and pulse, the bins left out at
    /// those are the ones the fit left out, no quantity was still to be put
    /// back at its start, and no region's open-beam ladder ended early at the
    /// beam kept ([`RegionFit::beam_ladder_end`]).
    pub converged: bool,
    /// The rule that ended the fit unconverged, with the quantities the
    /// fitter was still moving, the decrease still predicted and the impossible or
    /// refused trial steps at its step limit or with no step; `None` when it converged.
    pub unconverged: Option<String>,
    /// For each measured quantity, in the covariance's order, its value
    /// without the fit's bounds ([`Self::unbounded`]) less its measurement
    /// over the standard deviation of that difference, `√(sd² − variance + N)`,
    /// the variance also without the bounds and `N` the term resonance
    /// covariances add to it: near 0 ± 1 when the counts agree
    /// with the measurement.  NaN for a quantity the counts and measurements
    /// do not determine, and for every quantity when a fitted temperature ends
    /// at 1 K or 5000 K; it loses precision as the counts' information on the
    /// quantity vanishes beside the measurement's.  `None` when `unbounded`
    /// is.
    pub measured_pulls: Option<Vec<f64>>,
    /// Whether the counts accept the pulse's calibration on the numbers it
    /// covers, by [`consistency`] with the fit's numbers and covariance
    /// without their bounds ([`Self::unbounded`]).  The counts' information is
    /// divided by each run's overdispersion, so the test weakens as the
    /// overdispersion grows.  The
    /// overdispersion is at least 1, so with Poisson counts its estimate
    /// inflates the covariances the test uses, and `p` rejects a right
    /// calibration less often than its value says, the more so the fewer bins
    /// each run counts.  A calibration fitted to the same open-beam run is not
    /// independent of the fit, which the test does not account for.  `None`
    /// without a calibration, when `unbounded` is `None` or withheld, or when
    /// [`consistency`] gives none.
    pub pulse_consistency: Option<Consistency>,
    /// Step, in µs, of the fit's grid.
    pub step_us: f64,
    /// Number of points of that grid.
    pub points: usize,
    /// How many times the grid of
    /// [`FlightTimeGrid::new`](nereids_physics::flight_time_grid::FlightTimeGrid::new)
    /// is halved to reach it; that grid is built at the starting `t0`,
    /// flight path and pulse, or at fitted ones when the fit rebuilt it.
    pub halvings: usize,
}

/// One region's fitted quantities and counts.
#[derive(Debug, Clone)]
pub struct RegionFit {
    /// Objective weights of the open-beam and sample runs, before bin exclusions.
    /// One for the exact first-hit law; inverse dispersion for Poisson counts.
    pub likelihood_weights: [f64; 2],
    /// Expected counts before the first-hit response (after any Poisson live efficiency).
    pub arrivals: [Vec<f64>; 2],
    /// Validated count laws, without dispersion or exclusion weights.
    pub observations: [Vec<CountObservation>; 2],
    /// Areal density of each isotope of the region's material in atoms/barn,
    /// in the order given: the known one, or the fitted one; empty without a
    /// material.
    pub densities: Vec<f64>,
    /// The material's temperature in K: the known one, or the fitted one;
    /// `None` without a material.
    pub temperature_k: Option<f64>,
    /// The material's thickness variance `v`: the known one, or the fitted
    /// one; `None` without a material.
    pub thickness_variance: Option<f64>,
    /// `[b0, b1, b2, d, f]` of [`Region::background`], each the known or the
    /// fitted one.
    pub background: [f64; 5],
    /// The gamma transmission: the known one, or the fitted one.
    pub gamma_transmission: f64,
    /// The capture gammas' `ε`: the known one, or the fitted one.
    pub capture_gammas: f64,
    /// The in-scatter's `Ω`: the known one, or the fitted one.
    pub in_scatter: f64,
    /// The timing offset `δt` in µs: the known one, or the fitted one.
    pub timing_offset_us: f64,
    /// The region's beam per µs, as a function of the arrival time on the
    /// edges' clock without the pulse's delay, fitted to both runs, with the
    /// intervals the region's open-beam fit chose.
    pub beam: BeamSpline,
    /// Whether the region's open-beam fit chose its richest beam; see
    /// [`OpenBeamFit::at_limit`](crate::open_beam::OpenBeamFit::at_limit).
    pub beam_at_limit: bool,
    /// Why the region's open-beam fit fitted no richer beam; see
    /// [`OpenBeamFit::ladder_end`](crate::open_beam::OpenBeamFit::ladder_end).
    pub beam_ladder_end: LadderEnd,
    /// The open-beam and sample counts the fit predicts in each bin at its
    /// answer, with its recording efficiency or conditional first-hit response,
    /// on the grid it accepted: the counts
    /// [`CountsFit::deviance`] compares with the measured ones.
    pub predicted: [Vec<f64>; 2],
    /// Variance of the counts of the open-beam run, then of the sample run,
    /// over their Poisson variance: the value each run's counts are divided by
    /// in the returned fit.  The open-beam run's is the region's open-beam
    /// fit's [`OpenBeamFit::overdispersion`](crate::open_beam::OpenBeamFit::overdispersion); the sample run's is measured the
    /// same way, on the bins outside `excluded_bins` the first fit predicts at
    /// least one count, by the
    /// previous fit, and within 1% by the returned one when the fit converged.
    /// `None` when the run's counts have not measured it; the open-beam run is
    /// then weighted with 1, and the sample run as the open-beam run.
    pub overdispersion: [Option<f64>; 2],
    /// Indices, ascending, of the sample run's bins its material's
    /// [`Material::excluded_ranges`] leave out, and, under a spread whose share
    /// is not known 0, those of every region that spreads counts into it: they
    /// add nothing to the deviance, the information or the sample run's
    /// overdispersion.
    pub excluded_bins: Vec<usize>,
}

/// Fit the areal densities and temperatures of the regions' materials, each
/// region's background terms and gamma transmission, the normalization, the
/// time background, and the timing offset, flight path and pulse numbers of
/// `calibration`, that are not known, to the
/// raw counts of both runs in every region.  On a uniform grid of flight
/// times `u_i`, energies `E_i` and step `w`, the counts of region `r` in bin
/// `k` are
///
/// ```text
/// O_rk   = ℓ^O_rk · [w Σ_i φ_ri P_ki + p_r G_k + p_r ρ F^O w_k]
/// S_rk   = ℓ^S_rk · [c_q · a · (w Σ_i φ_ri [T_ri + b_r(E_i)] P_ki + γ_r p_r G_k)
///                    + p_r ρ F^S w_k]
/// T_ri   = (1 + v_r D_ri)^(−1/v_r), D_ri = Σ_m n_rm σ_m(E_i; T_r), or 1 without a material
/// b_r(E) = b0_r + b1_r/√E + b2_r·√E + d_r·exp(−f_r/√E)
/// G_k    = ∫ over bin k of (C + D·(t − t₁)/W + A·exp(−(t − t₁)/τ)) dt
/// ```
///
/// with `φ_r` the region's beam per µs, `P_ki` the chance of a neutron at
/// `u_i` arriving in bin `k`, `n_rm` and `σ_m` each isotope's density and
/// total cross section Doppler-broadened at the material's temperature `T_r`,
/// `c_q` the charge ratio, `a` the normalization and `ℓ^O_rk`, `ℓ^S_rk` each
/// run's live fraction.  The background is beam neutrons that reach the
/// detector another way, so it passes through the pulse and scales with the
/// normalization; SAMMY's `BackA`, `BackB`, `BackC`, `BackD` and `BackF`
/// (`cro/mnrm1.f90`) are `a·b0`, `a·b1`, `a·b2`, `a·d` and `f`, to within the
/// background's change over the pulse's delay.  The time
/// background `G` is counts that follow the proton charge but reach the
/// detector without passing through the moderator pulse, such as the prompt
/// gammas of each proton pulse and their tail and earlier pulses' slow
/// neutrons, at the time `t` of the edges' clock, `t₁` the first edge, `W` the
/// edges' span and `D` its rise over it: it is not folded with the pulse, and the sample
/// run scales it with `c_q·a`, which correct the charge ratio and an
/// efficiency change alike in every pixel, and the fraction `γ_r` that reaches
/// the region's pixels, `p_r` the region's pixels.  It turns
/// the ratio `R` of the neutrons alone into `R + g·(γ_r − R)`, `g` its share of
/// the open-beam counts; SAMMY's backgrounds in time (`Bgfrpi`) are added to
/// the transmission instead.  The room background `ρ` ([`RoomBackground`])
/// follows each run's duration instead, `F^O` and `F^S` its frames and `w_k`
/// bin `k`'s width: it is neither folded with the pulse nor scaled by the
/// charge ratio, the normalization or the gamma transmission, so it separates
/// from the time background's `C` only where `c_q·a·γ_r` differs from
/// `F^S/F^O`.
///
/// The regions share the normalization, the run pair's scale; and `t0`, the
/// flight path and the pulse, which one clock, flight path and moderator set
/// for every pixel, and with them the grid and `P_ki`.  Each region has its
/// own beam, from its own open-beam counts, with the intervals its
/// [`fit_open_beam`](crate::open_beam::fit_open_beam) chooses, fitted with
/// the rest to both runs; and its own
/// background, which depends on what surrounds its pixels.  A region without
/// a material counts `c_q·a·(1 + b_r)` of its beam in the sample run, so it
/// pins the normalization when its `b0` is known, as zero in the open-region
/// normalization of imaging, and nothing about it when its `b0` is fitted.
/// A measurement whose regions hold no material is fitted for an
/// [`EnvironmentScatter`]'s fraction: open pixels alone measure it, with no
/// cross section or temperature, where the ratio of the two runs' detector
/// means changes from bin to bin.
/// The regions must be separate pixels: the covariance takes every bin as
/// independent.
///
/// The [`Calibration`]'s `t0` and flight path `L` are fitted unless known.
/// The grid is built at a `t0₀` and `L₀`, at first the starting ones.  Grid
/// point `i` keeps its energy and arrives at `t0 + (L/L₀)·u_i`, with `u_i`
/// its flight time at `t0₀` and `L₀`, standing for `(L/L₀)·w` of flight time;
/// the beams are functions of the arrival time on the edges' clock, with
/// knots that do not move with the starting `t0`.  A trial `t0`, timing
/// offset and `L` that put a region's earliest grid point at or before 0 µs
/// on that clock are outside the model and rejected.  This
/// is SAMMY's energy scale: its `Tzero` is `t0`, and its `Elzero` times its
/// flight path is `L` (`dat/mdat0.f90`, `Mtzero`).
///
/// The pulse's numbers are fitted unless known, each point's `P_ki` taken at
/// the pulse's laws at its energy `E_i`.  A trial pulse whose `α` or `β` is 0
/// at some energy is outside the model and rejected; a fit driven there ends
/// unconverged.  Fitted `α₀` and `α₁` are bounded above where the prompt
/// term's mean delay `3/α` is a thousandth of the bins' span over the grid's
/// point cap, `α₀` at the low end of the pulse's energy span, where `α₀·E^p_α`
/// is least over `p_α`'s range: past that rate the counts no longer follow
/// `α`.  `β₀` and `β₁` are bounded the same way by the storage term's added
/// delay `1/β`.  A start above a bound raises it to the start.  The open-beam fits that start the beams and weight the
/// open-beam runs use the starting pulse and, at first, the time background's
/// starting numbers; the fit is repeated with them at its fitted numbers, up
/// to twenty times, until the fitted numbers change the counts they took as
/// known by the selected count-law change metric at most [`BOUND`] over every region's
/// open-beam bins, and from the third time on each region keeps the beam
/// intervals its second open-beam fit chose.
///
/// The grid's first step is at most half the narrowest Doppler full width at
/// half maximum, in flight time, of any resonance of any region inside its
/// energy span, at that region's starting temperature; it is then halved
/// until the counts of every run of every region, together, meet
/// [`BOUND`].  The step is uniform and shared, so a
/// wide window whose span holds a narrow resonance at high energy, or a low
/// fitted temperature in any region, can exceed the grid's point cap, which
/// refuses the fit at the starting quantities; a temperature a region's counts
/// barely determine can run to 1 K, where a pass's grid at the fitted
/// quantities needs more points than the cap allows.
///
/// Explicit first-hit runs use the conditional binomial law in [`FirstHit`],
/// with weight one and no fitted dispersion. Their counts must remain per
/// pixel. The objective, score, covariance and numerical checks use that law.
///
/// For ordinary Poisson runs, the fit minimizes each run's half deviance over its
/// overdispersion, plus `½((x − value)/sd)²` for each [`Value::Measured`]
/// quantity `x`, and `½(θ − m)ᵀC⁻¹(θ − m)` over the pulse numbers `θ` a
/// calibration's [`Pulse::prior`](crate::open_beam::Pulse::prior) covers,
/// with `m` and `C` that prior's mean, which may lie past a number's bound,
/// and covariance.  Each region's open-beam run is weighted with its
/// open-beam fit's overdispersion, and its sample run first with the same.
/// The fit is repeated from its answer while any sample run's
/// overdispersion, measured on the bins outside those left out that the first
/// fit predicts at least one count, changes by more than 1%, the coarser grid
/// of the accepted pair is
/// wider than the rule at the fitted temperatures, its flight times miss
/// some that the fitted `t0`, `L` and pulse need, the bins left out at
/// those differ from the ones it left out, which for the first fit are those
/// at the starting ones, or a quantity ends on a bound beside a fitted one
/// with no variance and no prior whose start gives the same counts, as `β₀`
/// at `R = 0`: the next fit has it at its start.  The next first grid is the
/// finer of that pair's coarser grid and the rule's grid at the fitted
/// temperatures, or, when the flight times miss, the rule's grid of a grid
/// built at the fitted `t0`, `L` and pulse.  After twenty fits it is reported
/// unconverged, and so is a fit whose next first grid would need more points
/// than the grid's point cap allows, at the pass before;
/// [`CountsFit::unconverged`] names the rule that ended a fit.
/// The fit [`fit_counts`] returns is also reported unconverged when a
/// region's beam is the last its open-beam fit fitted and that fit ended
/// early ([`LadderEnd::is_early`]): the beam is not shown to describe the
/// open-beam run.
///
/// The fitter finds a local minimum.  Where a temperature is fitted and the
/// counts reject the fit, some region's sample-run overdispersion exceeding 1
/// by more than three of its standard deviations under Poisson counts,
/// `√(2/ν)` over the run's `ν` bins outside those left out, the fit is made
/// again with each fitted temperature started at 2,500 K, or at the bound
/// nearest it.  The second fit is returned when it converged and the first
/// did not, or when both or neither converged and its half count deviance
/// of every run's counts, outside the sample bins either fit leaves out, is
/// lower by more than [`NEWTON_DECREMENT_TOL`]; a second fit that fails is
/// set aside.  Where a black resonance
/// empties bins and the background is near zero, a fitted background with no
/// lower bound can drive a black bin's prediction to zero, and the fit ends
/// unconverged; with `b1` and `b2` known, `b0` bounded below by 0 ends on
/// that bound, converged.
///
/// # Errors
/// [`PipelineError::ShapeMismatch`] unless each run of each region has one
/// count, and one live fraction when given, per bin;
/// [`PipelineError::InvalidParameter`] if a count is not a whole non-negative
/// number, a run has no counts, a live fraction is not in (0, 1], the charge
/// ratio or a room background's frames are not finite and positive, a
/// region's pixels are not finite and
/// positive, a region without a material has capture gammas or in-scatter
/// other than known 0, a spread's kernel has a term whose weight or length is
/// not finite and positive, its grid holds no cell or more than 2^20, it does
/// not give each region one or more cells on the grid, or a cell is in two
/// regions, an environment scatter's detector means do not each hold one
/// finite count of 0 or more per bin or it comes with a spread, a known,
/// starting or measured value is
/// not finite and in its quantity's range, a measured value's sd is not finite
/// and positive, bounds are not `lower < upper` in that range
/// with the start between them, the pulse's calibration covers a number that
/// is not fitted or is measured, no region holds a material and no environment
/// scatter's fraction is fitted, a material has
/// no isotopes or lists one twice, an isotope's resonance data are not
/// finite, an isotope not known to be absent has a resonance between the
/// energies of the last and first time edges, at the starting `t0` and flight
/// path or a converged fit's, outside the pulse's
/// [`line_span_ev`](crate::open_beam::Pulse::line_span_ev), or the energies
/// its broadened cross section reads on the grid at the starting `t0`, flight
/// path and pulse, or at the fitted ones of any pass that rebuilds it, at the
/// region's known temperature or at the upper bound of a fitted one, down to
/// zero for a window within the thermal spread of zero energy, are not inside
/// a single one of its evaluated resolved ranges,
/// or, in a region with in-scatter, an isotope has a resonance below that
/// grid's lowest energy and above the lowest energy a neutron scattered forward
/// leaves with;
/// [`PipelineError::UnmodelledCounts`] if at the fit, converged or not, a bin
/// is predicted negative or non-finite counts, recorded or, under a spread
/// or an environment scatter, arriving, or, outside the bins left
/// out, holds counts predicted below [`NEGLIGIBLE_PREDICTION`]: starting or known values the fitter cannot
/// leave;
/// [`PipelineError::InvalidParameter`] if a material's covariance names no
/// isotope of it, or one twice, lists no resonance, one twice or one the
/// isotope does not have, or is not a finite symmetric positive
/// semi-definite matrix over their energies and widths, or if it is given for
/// an isotope another region also holds or with a pulse calibration's prior;
/// everything [`fit_open_beam`](crate::open_beam::fit_open_beam) refuses for
/// any region;
/// [`PipelineError::FlightTimeGrid`] for the grid's refusals at the starting
/// `t0`, flight path and pulse, including more points than it allows, or at
/// the fitted ones of any pass for any other reason (a pass whose grid would
/// need more points than allowed is not made: the fit ends unconverged on the
/// pass before, its rule naming the step); [`PipelineError::Fitting`] if the
/// fitter fails, a region's open-beam fit does not converge with the beam
/// intervals it keeps, the cross sections fail at the start or, for a listed
/// resonance parameter shifted, at the fit, or a decomposition of the pulse's
/// consistency test fails; a failure at a trial temperature is a rejected
/// step.
pub fn fit_counts(
    measurement: &Measurement,
    calibration: &Calibration,
) -> Result<CountsFit, PipelineError> {
    fit_counts_with_beam_limit(measurement, calibration, None)
}

/// [`fit_counts`] with each region's open-beam ladder fitting beams of at most `most_intervals` intervals.
///
/// # Errors
/// As [`fit_counts`]; [`PipelineError::InvalidParameter`] if `most_intervals` is 0.
pub fn fit_counts_with_beam_at_most(
    measurement: &Measurement,
    calibration: &Calibration,
    most_intervals: usize,
) -> Result<CountsFit, PipelineError> {
    if most_intervals == 0 {
        return Err(PipelineError::InvalidParameter(
            "the open-beam ladder needs at least one interval".into(),
        ));
    }
    fit_counts_with_beam_limit(measurement, calibration, Some(most_intervals))
}

fn fit_counts_with_beam_limit(
    measurement: &Measurement,
    calibration: &Calibration,
    most_intervals: Option<usize>,
) -> Result<CountsFit, PipelineError> {
    let scatter_fitted = measurement
        .environment_scatter
        .as_ref()
        .is_some_and(|scatter| !matches!(scatter.fraction, Value::Known(_)));
    if !scatter_fitted
        && measurement
            .regions
            .iter()
            .all(|region| region.material.is_none())
    {
        return Err(PipelineError::InvalidParameter(
            "no region of the measurement holds a material to fit".into(),
        ));
    }
    let first = fit_settled(measurement, calibration, MOST_PASSES, most_intervals)?;
    let Some(started_hot) = rejected(measurement, &first)
        .then(|| started_hot(measurement))
        .flatten()
    else {
        return Ok(with_fitted_beams(first));
    };
    let second = fit_settled(&started_hot, calibration, MOST_PASSES, most_intervals).ok();
    Ok(chosen(first, second))
}

/// `second` when it beats `first`, else `first`, each compared as
/// [`with_fitted_beams`] reports it.
fn chosen(first: CountsFit, second: Option<CountsFit>) -> CountsFit {
    let first = with_fitted_beams(first);
    match second.map(with_fitted_beams) {
        Some(second) if better(&second, &first) => second,
        _ => first,
    }
}

/// `fit`, reported unconverged when it converged with a region's beam the
/// richest fitted only because a richer one was not.
fn with_fitted_beams(mut fit: CountsFit) -> CountsFit {
    let kept = |region: &&RegionFit| region.beam_at_limit && region.beam_ladder_end.is_early();
    let unfitted = (fit.regions.iter().enumerate()).find(|(_, region)| kept(region));
    if let (true, Some((r, region))) = (fit.converged, unfitted) {
        let rule = format!(
            "the beam of region {r} has {} intervals because {}; it may not describe the \
             open-beam run",
            region.beam.intervals(),
            region.beam_ladder_end
        );
        report_unconverged(&mut fit, rule);
    }
    fit
}

/// Reports `fit` unconverged by `rule` unless it names a rule, without the
/// results only a converged fit has.
fn report_unconverged(fit: &mut CountsFit, rule: String) {
    fit.converged = false;
    fit.unconverged.get_or_insert(rule);
    fit.covariance = None;
    fit.unbounded = None;
    fit.nuclear_covariance = None;
    fit.measured_pulls = None;
    fit.pulse_consistency = None;
}

/// Whether some region's sample-run overdispersion at `fit` exceeds 1 by more
/// than [`REJECTING_SDS`] of its standard deviations under Poisson counts,
/// `√(2/ν)` over the run's `ν` bins outside those left out.
fn rejected(measurement: &Measurement, fit: &CountsFit) -> bool {
    measurement
        .regions
        .iter()
        .zip(&fit.regions)
        .any(|(region, at)| {
            let bins = (region.sample_counts.len() - at.excluded_bins.len()) as f64;
            at.overdispersion[1].is_some_and(|phi| phi > 1.0 + REJECTING_SDS * (2.0 / bins).sqrt())
        })
}

/// `measurement` with each fitted temperature started at [`SECOND_START_K`],
/// or at the bound nearest it; `None` when no start moves.
fn started_hot(measurement: &Measurement) -> Option<Measurement> {
    let mut hot = measurement.clone();
    let mut moved = false;
    for material in hot.regions.iter_mut().filter_map(|r| r.material.as_mut()) {
        let start = match material.temperature_k {
            Value::Fitted(_) => SECOND_START_K,
            Value::Within { lower, upper, .. } => SECOND_START_K.max(lower).min(upper),
            Value::Known(_) | Value::Measured { .. } => continue,
        };
        if let Value::Fitted(old) | Value::Within { start: old, .. } = &mut material.temperature_k {
            moved |= *old != start;
            *old = start;
        }
    }
    moved.then_some(hot)
}

/// Whether `fit` beats `other` on their counts, as [`fit_counts`] chooses.
fn better(fit: &CountsFit, other: &CountsFit) -> bool {
    if fit.converged != other.converged {
        return fit.converged;
    }
    counts_deviance(fit, other) + NEWTON_DECREMENT_TOL < counts_deviance(other, fit)
}

/// The half count deviance of every run's counts at `fit`, outside the
/// sample bins `fit` or `other` leaves out.
fn counts_deviance(fit: &CountsFit, other: &CountsFit) -> f64 {
    fit.half_deviances(other)
        .iter()
        .map(|[open, sample]| open + sample)
        .sum()
}

impl CountsFit {
    /// Each region's half count deviances of its open-beam and sample runs at
    /// this fit, with each run's count law and no dispersion weight, outside
    /// the sample bins this fit or `other` leaves out.
    ///
    /// # Panics
    /// If `other` does not hold one region per region of this fit.
    pub fn half_deviances(&self, other: &CountsFit) -> Vec<[f64; 2]> {
        assert_eq!(
            self.regions.len(),
            other.regions.len(),
            "fits of different measurements"
        );
        (self.regions.iter().zip(&other.regions))
            .map(|(at, beside)| {
                let kept = |k: &usize| {
                    at.excluded_bins.binary_search(k).is_err()
                        && beside.excluded_bins.binary_search(k).is_err()
                };
                let open: f64 = (at.observations[0].iter().zip(&at.arrivals[0]))
                    .map(|(&o, &mu)| o.half_deviance(mu))
                    .sum();
                let sample: f64 = (at.observations[1].iter().zip(&at.arrivals[1]).enumerate())
                    .filter(|(k, _)| kept(k))
                    .map(|(_, (&o, &mu))| o.half_deviance(mu))
                    .sum();
                [open, sample]
            })
            .collect()
    }
}

fn fit_settled(
    measurement: &Measurement,
    calibration: &Calibration,
    most_passes: usize,
    most_intervals: Option<usize>,
) -> Result<CountsFit, PipelineError> {
    let bins = starts_and_widths_us(&measurement.time_edges_us);
    let frames = open_frames(measurement.room_background.as_ref());
    let mut open = starting_bypass(measurement)?;
    let mut offsets = (0..measurement.regions.len())
        .map(|region| starting(measurement, Role::TimingOffset { region }))
        .collect::<Result<Vec<f64>, PipelineError>>()?;
    let mut intervals: Option<Vec<usize>> = None;
    let shares = spread_shares(measurement)?;
    for passes in 1.. {
        let (mut fit, _) = fit_counts_answer(
            measurement,
            calibration,
            BeamStarts::OpenFitsAt(open, intervals.clone(), offsets.clone(), most_intervals),
            shares.clone(),
        )?;
        let fitted = Bypass {
            time: fit.time_background,
            room: fit.room_background,
        };
        let fitted_offsets: Vec<f64> = fit.regions.iter().map(|r| r.timing_offset_us).collect();
        let mut spread = 0.0;
        for (q, (r, region)) in fit.regions.iter().zip(&measurement.regions).enumerate() {
            let used = open.open_counts_per_pixel(&bins, offsets[q], frames);
            let now = fitted.open_counts_per_pixel(&bins, fitted_offsets[q], frames);
            spread += background_change_spread(
                &r.arrivals,
                &r.observations,
                region.open_live.as_deref(),
                region.pixels,
                &used,
                &now,
            );
        }
        if !fit.converged || spread <= BOUND || passes == most_passes {
            if spread > BOUND {
                let rule = format!(
                    "the open-beam fits' time and room backgrounds did not settle in \
                     {most_passes} fits"
                );
                report_unconverged(&mut fit, rule);
            }
            return Ok(fit);
        }
        if passes >= 2 {
            intervals
                .get_or_insert_with(|| fit.regions.iter().map(|r| r.beam.intervals()).collect());
        }
        open = fitted;
        offsets = fitted_offsets;
    }
    unreachable!("the passes end at most_passes")
}

/// The time background's `[C, A, τ, D]` and the room background's `ρ`, which
/// together give the counts per pixel of a run that bypass the pulse.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Bypass {
    pub(crate) time: [f64; 4],
    pub(crate) room: f64,
}

impl Bypass {
    /// The counts per pixel these numbers put in each bin of the open-beam run
    /// of `frames` frames, `bins` recorded `late_us` late.
    pub(crate) fn open_counts_per_pixel(
        &self,
        bins: &[(f64, f64)],
        late_us: f64,
        frames: f64,
    ) -> Vec<f64> {
        let (time, _) = time_counts_per_pixel(&late(bins, late_us), self.time, span_us(bins));
        time.iter()
            .zip(bins)
            .map(|(g, (_, width))| g + self.room * frames * width)
            .collect()
    }
}

/// The open-beam run's frames, 0 without a room background.
pub(crate) fn open_frames(room: Option<&RoomBackground>) -> f64 {
    room.map_or(0.0, |room| room.frames[0])
}

/// The starting value of the measurement's quantity `role`.
fn starting(measurement: &Measurement, role: Role) -> Result<f64, PipelineError> {
    let (value, name, range, allowed) = quantity(measurement, role).expect("a quantity");
    Ok(value.parameter(name, range, &allowed)?.value)
}

/// `bins` recorded `late_us` late, their starts on the clock they arrive by.
fn late(bins: &[(f64, f64)], late_us: f64) -> Vec<(f64, f64)> {
    bins.iter()
        .map(|&(start, width)| (start - late_us, width))
        .collect()
}

pub(crate) fn starting_bypass(measurement: &Measurement) -> Result<Bypass, PipelineError> {
    let start = |role| starting(measurement, role);
    Ok(Bypass {
        time: [
            start(Role::TimeBackground(0))?,
            start(Role::TimeBackground(1))?,
            start(Role::TimeBackground(2))?,
            start(Role::TimeBackground(3))?,
        ],
        room: start(Role::RoomBackground)?,
    })
}

pub(crate) struct Starts {
    pub(crate) beams: Vec<BeamStart>,
    pub(crate) origin_us: f64,
    pub(crate) shared_leverage: Option<Vec<f64>>,
    pub(crate) bound: f64,
    /// What a fit whose grid reaches the point cap above `bound` does.
    pub(crate) at_cap: AtCap,
    pub(crate) excluded: Vec<Vec<usize>>,
    /// The weights and grid of a single fit that measures neither.
    pub(crate) held: Option<Held>,
}

/// What a single fit takes from its regions' last fit.
pub(crate) struct Held {
    /// Each region's `[open-beam, sample]` overdispersion.
    pub(crate) overdispersions: Vec<[Option<f64>; 2]>,
    /// The grid that fit halved last, and its halvings, used where it covers the start.
    pub(crate) grid: (Arc<FlightTimeGrid>, usize),
}

#[derive(Debug, Clone)]
pub(crate) struct BeamStart {
    pub(crate) beam: BeamSpline,
    pub(crate) log_level: f64,
    pub(crate) overdispersion: Option<f64>,
    pub(crate) at_limit: bool,
    pub(crate) ladder_end: LadderEnd,
}

/// The starting beams a counts fit uses, each with its curvature before the
/// first knot held.
fn held_before_knots(opens: Vec<BeamStart>) -> Vec<BeamStart> {
    opens
        .into_iter()
        .map(|open| BeamStart {
            beam: open.beam.with_held_curvature(),
            ..open
        })
        .collect()
}

impl From<OpenBeamStart> for BeamStart {
    fn from(open: OpenBeamStart) -> Self {
        Self {
            beam: open.fit.beam,
            log_level: open.log_level,
            overdispersion: open.fit.overdispersion,
            at_limit: open.fit.at_limit,
            ladder_end: open.fit.ladder_end,
        }
    }
}

pub(crate) struct Checked<'a> {
    shape: Vec<Option<usize>>,
    sample_parameters: Vec<FitParameter>,
    measured: Vec<(usize, f64, f64)>,
    lines: Vec<Lines<'a>>,
    instrument: Vec<FitParameter>,
    offsets: Vec<f64>,
    base: FlightTimeGrid,
    resonances_in_span: Vec<Vec<Vec<f64>>>,
}

pub(crate) fn checked<'a>(
    measurement: &'a Measurement,
    calibration: &Calibration,
) -> Result<Checked<'a>, PipelineError> {
    let Measurement {
        time_edges_us,
        charge_ratio,
        regions,
        ..
    } = measurement;
    let invalid = |message: String| Err(PipelineError::InvalidParameter(message));
    let materials = || {
        regions
            .iter()
            .enumerate()
            .filter_map(|(r, region)| Some((r, region.material.as_ref()?)))
    };
    if !(charge_ratio.is_finite() && *charge_ratio > 0.0) {
        return invalid(format!(
            "the charge ratio must be finite and positive, got {charge_ratio}"
        ));
    }
    for range in materials().flat_map(|(_, m)| &m.excluded_ranges) {
        range.check()?;
    }
    // An exponential far slower than the span is nearly a line, which C and D already give.
    let [_, _, tau, d] = &measurement.time_background;
    let span_us = time_edges_us
        .last()
        .zip(time_edges_us.first())
        .map_or(0.0, |(l, f)| l - f);
    let short = match tau {
        Value::Known(_) => true,
        Value::Within { upper, .. } => *upper <= 0.5 * span_us,
        _ => false,
    };
    if !matches!(d, Value::Known(_)) && !short {
        return invalid(format!(
            "a fitted time background D needs τ known or within an upper bound of at most half \
             the edges' span, {:.6e} µs, or a slow exponential and D trade",
            0.5 * span_us
        ));
    }
    if let Some(room) = &measurement.room_background
        && !room.frames.iter().all(|f| f.is_finite() && *f > 0.0)
    {
        return invalid(format!(
            "the room background's frames must be finite and positive, got {:?}",
            room.frames
        ));
    }
    if let Some(spread) = &measurement.spread {
        spread_checked(spread, regions.len())?;
        if spread.share != Value::Known(0.0)
            && !regions.iter().all(|region| {
                matches!(region.timing_offset_us, Value::Known(_))
                    && region.timing_offset_us == regions[0].timing_offset_us
            })
        {
            return invalid(
                "a detector spread needs every region's timing offset known and the same".into(),
            );
        }
    }
    let free = |value: &Value| matches!(value, Value::Fitted(_) | Value::Within { .. });
    if let Some(scatter) = &measurement.environment_scatter {
        if measurement.spread.is_some() {
            return invalid(
                "an environment scatter with a detector spread is not supported".into(),
            );
        }
        let active = scatter.fraction != Value::Known(0.0);
        if active
            && regions.len() > 1
            && !regions.iter().all(|r| {
                matches!(r.timing_offset_us, Value::Known(_))
                    && r.timing_offset_us == regions[0].timing_offset_us
            })
        {
            return invalid(
                "environment scatter needs one common known region timing offset".into(),
            );
        }
        match &scatter.source {
            ScatterSource::FullDetector if active => {
                if regions.len() == 1 && free(&scatter.fraction) {
                    return invalid(
                        "one full-detector region cannot measure the scatter fraction".into(),
                    );
                }
                if !regions.iter().map(|r| r.pixels).sum::<f64>().is_finite() {
                    return invalid("the full detector area must be finite".into());
                }
            }
            ScatterSource::Measured { total, photons } => {
                let bins = time_edges_us.len().saturating_sub(1);
                for mean in total.iter().chain(photons.iter().flatten()) {
                    if mean.len() != bins || !mean.iter().all(|v| v.is_finite() && *v >= 0.0) {
                        return invalid(format!(
                            "an environment scatter mean needs {bins} finite counts per pixel of 0 or more"
                        ));
                    }
                }
                if let Some(photons) = photons {
                    if photons
                        .iter()
                        .flatten()
                        .zip(total.iter().flatten())
                        .any(|(p, t)| p > t)
                    {
                        return invalid(
                            "the detector mean photon counts exceed its total counts".into(),
                        );
                    }
                } else if active && measurement_has_photons(measurement) {
                    return invalid("partial-detector environment scatter with a photon background needs detector-wide mean photon counts".into());
                }
            }
            ScatterSource::FullDetector => {}
        }
    }
    if free(&calibration.t0_us)
        && !regions.is_empty()
        && regions.iter().all(|region| free(&region.timing_offset_us))
    {
        return invalid(
            "t0 and every region's timing offset are fitted, and they move together: know or \
             measure t0 or one region's offset"
                .into(),
        );
    }
    if let Some((r, region)) = regions
        .iter()
        .enumerate()
        .find(|(_, region)| !(region.pixels.is_finite() && region.pixels > 0.0))
    {
        return invalid(format!(
            "the pixels of region {r} must be finite and positive, got {}",
            region.pixels
        ));
    }
    if let Some(r) = regions.iter().position(|region| {
        region.material.is_none()
            && [region.capture_gammas, region.in_scatter] != [Value::Known(0.0); 2]
    }) {
        return invalid(format!(
            "region {r} holds no material to capture or scatter neutrons, so its capture gammas \
             and in-scatter must be known 0"
        ));
    }
    for (r, material) in materials() {
        if material.isotopes.is_empty() {
            return invalid(format!("the material of region {r} has no isotopes"));
        }
        for (i, (isotope, _)) in material.isotopes.iter().enumerate() {
            if material.isotopes[..i]
                .iter()
                .any(|(other, _)| other.za == isotope.za)
            {
                return invalid(format!(
                    "{} is listed twice in region {r}; its densities cannot be told apart",
                    isotope.isotope
                ));
            }
            if !finite(isotope) {
                return invalid(format!(
                    "the resonance data of {} in region {r} are not finite",
                    isotope.isotope
                ));
            }
        }
        for (k, (i, covariance)) in material.covariances.iter().enumerate() {
            let n = 3 * covariance.resonances.len();
            let listed = &covariance.resonances;
            let placed = material.isotopes.get(*i).is_some_and(|(data, _)| {
                !listed.is_empty()
                    && listed.iter().enumerate().all(|(x, &[a, b, c])| {
                        !listed[..x].contains(&[a, b, c])
                            && data
                                .ranges
                                .get(a)
                                .and_then(|range| range.l_groups.get(b))
                                .is_some_and(|group| c < group.resonances.len())
                    })
            });
            let matrix = &covariance.covariance;
            let sd = |p: usize| matrix[p * n + p].abs().sqrt();
            let symmetric = matrix.len() == n * n
                && (0..n).all(|p| {
                    (0..n).all(|q| {
                        let scale = sd(p) * sd(q);
                        matrix[p * n + q].is_finite()
                            && (matrix[p * n + q] - matrix[q * n + p]).abs() <= 1e-12 * scale
                            && (p == q || scale > 0.0 || matrix[p * n + q] == 0.0)
                    })
                });
            let semidefinite = placed
                && symmetric
                && Mat::<f64>::from_fn(n, n, |p, q| {
                    let scale = sd(p) * sd(q);
                    if scale > 0.0 {
                        matrix[p * n + q] / scale
                    } else {
                        matrix[p * n + q]
                    }
                })
                .self_adjoint_eigenvalues(Side::Lower)
                .is_ok_and(|e| e[0] >= -f64::EPSILON * n as f64 * e[n - 1].max(1.0));
            if material.covariances[..k].iter().any(|(j, _)| j == i) || !semidefinite {
                return invalid(format!(
                    "covariance {k} of region {r} must name an isotope of its material once and \
                     distinct resonances it has, with a finite symmetric positive semi-definite \
                     matrix over their energies and widths"
                ));
            }
        }
    }
    let carried: Vec<(usize, u32)> = materials()
        .flat_map(|(r, m)| {
            m.covariances
                .iter()
                .map(move |(i, _)| (r, m.isotopes[*i].0.za))
        })
        .collect();
    if materials().any(|(s, m)| {
        m.isotopes
            .iter()
            .any(|(d, _)| carried.iter().any(|&(r, za)| r != s && za == d.za))
    }) {
        return invalid(
            "a resonance covariance is carried for an isotope another region also holds, whose \
             counts it would leave out"
                .into(),
        );
    }
    if let Some(filter) = &measurement.filter
        && filter
            .isotopes
            .iter()
            .any(|(d, _)| carried.iter().any(|&(_, za)| za == d.za))
    {
        return invalid(
            "a resonance covariance is carried for an isotope the filter also holds, whose \
             counts it would leave out"
                .into(),
        );
    }
    if calibration.pulse.prior.is_some() && materials().any(|(_, m)| !m.covariances.is_empty()) {
        return invalid(
            "a pulse calibration's prior records no sensitivity to the resonance parameters, so a \
             fit under it cannot carry their covariance"
                .into(),
        );
    }
    let shape = shape(measurement);
    let quantity_roles = roles(&vec![0; regions.len()], &shape);
    let sample_parameters = quantity_roles
        .iter()
        .filter_map(|&role| {
            let (value, name, range, allowed) = quantity(measurement, role)?;
            Some(value.parameter(name, range, &allowed))
        })
        .collect::<Result<Vec<FitParameter>, PipelineError>>()?;
    let measured: Vec<(usize, f64, f64)> = quantities(measurement, calibration)
        .enumerate()
        .filter_map(|(offset, (_, value))| match *value {
            Value::Measured { value, sd } => Some((offset, value, sd)),
            _ => None,
        })
        .collect();
    let lines: Vec<Lines<'_>> = materials()
        .map(|(region, material)| {
            let temperature = &sample_parameters[quantity_roles
                .iter()
                .position(|&role| role == Role::Temperature { region })
                .expect("a material has a temperature")];
            let reach_k = if temperature.fixed {
                temperature.value
            } else {
                temperature.upper
            };
            let dopplers = material
                .isotopes
                .iter()
                .map(|(isotope, _)| {
                    DopplerParams::new(reach_k, isotope.awr).map_err(|e| {
                        in_region(region, PipelineError::InvalidParameter(e.to_string()))
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            Ok(Lines {
                region,
                isotopes: &material.isotopes,
                dopplers,
                reach_k,
                lattice: material.lattice.as_ref(),
                scatters: measurement.regions[region].in_scatter != Value::Known(0.0),
            })
        })
        .collect::<Result<_, PipelineError>>()?;
    let mut instrument = calibration.instrument()?;
    pulse_rates_bounded(
        &mut instrument,
        &measurement.time_edges_us,
        &calibration.pulse,
    );
    validate_pulse_prior(calibration)?;
    let start: Vec<f64> = instrument.iter().map(|parameter| parameter.value).collect();
    let offsets: Vec<f64> = (0..regions.len())
        .map(|region| {
            let at = quantity_roles
                .iter()
                .position(|&role| role == Role::TimingOffset { region })
                .expect("every region has a timing offset");
            sample_parameters[at].value
        })
        .collect();
    let starts: Vec<f64> = offsets.iter().map(|offset| start[0] + offset).collect();
    let base = FlightTimeGrid::spanning(
        time_edges_us,
        span(&starts),
        start[1],
        &calibration.pulse.at(&start[2..])?,
    )?;
    calibrated_lines(&lines, &calibration.pulse, time_edges_us, &starts, start[1])?;
    let resonances_in_span = in_span(&lines, &base)?;
    Ok(Checked {
        shape,
        sample_parameters,
        measured,
        lines,
        instrument,
        offsets,
        base,
        resonances_in_span,
    })
}

/// The most pieces an excluded range is split into to bound its arrival times.
const MOST_RANGE_PIECES: u32 = 4096;

pub(crate) fn excluded_bins(
    time_edges_us: &[f64],
    material: Option<&Material>,
    numbers: &[f64],
    storage_span: Option<(f64, f64)>,
) -> Vec<usize> {
    let laws = laws(&numbers[2..], storage_span);
    let tail = laws
        .detector_tail
        .map_or(0.0, |tail| tail.fraction * tail.decay_us);
    let flight = |e: f64| numbers[0] + TOF_FACTOR * numbers[1] / e.sqrt() + tail;
    let arrival =
        |e: f64| flight(e) + 3.0 / laws.alpha.eval(e) + laws.r.eval(e) / laws.beta.eval(e);
    // Each term of the arrival time is monotonic in the energy, so its values at two
    // energies bound it between them, and the sums of the bounds hold every arrival.
    let bound = |low: f64, high: f64| {
        let ends = |f: &dyn Fn(f64) -> f64| {
            let (a, b) = (f(low), f(high));
            (a.min(b), a.max(b))
        };
        let rise = ends(&|e| 3.0 / laws.alpha.eval(e));
        let (r, beta) = (ends(&|e| laws.r.eval(e)), ends(&|e| laws.beta.eval(e)));
        (
            flight(high) + rise.0 + (r.0 / beta.0).min(r.0 / beta.1),
            flight(low) + rise.1 + (r.1 / beta.0).max(r.1 / beta.1),
        )
    };
    let reached = |(first, last): (f64, f64)| -> Vec<usize> {
        (0..time_edges_us.len() - 1)
            .filter(|&k| time_edges_us[k] < last && first < time_edges_us[k + 1])
            .collect()
    };
    let widest = |spans: &mut dyn Iterator<Item = (f64, f64)>| {
        spans.fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), (lo, hi)| {
            (a.min(lo), b.max(hi))
        })
    };
    let mut bins: Vec<usize> = material
        .into_iter()
        .flat_map(|m| &m.excluded_ranges)
        .flat_map(|range| {
            let (low, high) = range.energy_ev;
            // The arrivals fill the interval between their extrema.  The pieces halve until their
            // bounds and end arrivals agree on the bins; at the limit the bounds decide.
            let mut pieces = 1;
            loop {
                let knot = |i: u32| low + (high - low) * f64::from(i) / f64::from(pieces);
                let sampled = widest(&mut (0..=pieces).map(|i| {
                    let t = arrival(knot(i));
                    (t, t)
                }));
                let bounded = widest(&mut (0..pieces).map(|i| bound(knot(i), knot(i + 1))));
                let out = reached(bounded);
                if out == reached(sampled) || pieces == MOST_RANGE_PIECES {
                    break out;
                }
                pieces *= 2;
            }
        })
        .collect();
    bins.sort_unstable();
    bins.dedup();
    bins
}

type Slopes = (Vec<Vec<f64>>, FlatMatrix);

fn nuclear_slopes(
    regions: &[Region],
    model: &Recorded<'_, RegionsModel>,
    observations: &[CountObservation],
    parameters: &ParameterSet,
) -> Result<Option<Slopes>, PipelineError> {
    let (params, free) = (parameters.all_values(), parameters.free_indices());
    let mu = model.evaluate(&params)?;
    let jacobian = model
        .analytical_jacobian(&params, &free, &mu)
        .expect("the counts model has an analytical Jacobian");
    let mut picked: Vec<(&ResonanceCovariance, usize, Vec<f64>)> = Vec::new();
    for (r, material) in regions
        .iter()
        .enumerate()
        .filter_map(|(r, region)| Some((r, region.material.as_ref()?)))
    {
        for (i, covariance) in &material.covariances {
            let data = &material.isotopes[*i].0;
            let n = 3 * covariance.resonances.len();
            for p in (0..n).filter(|p| covariance.covariance[p * n + p] > 0.0) {
                let [a, b, c] = covariance.resonances[p / 3];
                let h = 0.1 * covariance.covariance[p * n + p].sqrt();
                let shifted = |by: f64| {
                    let mut copy = data.clone();
                    let resonance = &mut copy.ranges[a].l_groups[b].resonances[c];
                    *[&mut resonance.energy, &mut resonance.gn, &mut resonance.gg][p % 3] += by;
                    copy
                };
                let slope =
                    model
                        .model
                        .resonance_slope(&params, r, *i, [&shifted(h), &shifted(-h)], h)?;
                let cross = (0..free.len())
                    .map(|j| {
                        slope
                            .iter()
                            .enumerate()
                            .filter(|(k, _)| mu[*k] > 0.0)
                            .map(|(k, c)| {
                                jacobian.get(k, j)
                                    * c
                                    * model.live[k]
                                    * observations[k].information(mu[k])
                            })
                            .sum()
                    })
                    .collect();
                picked.push((covariance, p, cross));
            }
        }
    }
    let width = picked.len();
    if width == 0 {
        return Ok(None);
    }
    let mut prior = FlatMatrix::zeros(width, width);
    for (a, (first, p, _)) in picked.iter().enumerate() {
        for (b, (second, q, _)) in picked.iter().enumerate() {
            if std::ptr::eq(*first, *second) {
                *prior.get_mut(a, b) = first.covariance[p * 3 * first.resonances.len() + q];
            }
        }
    }
    Ok(Some((
        picked.into_iter().map(|(_, _, cross)| cross).collect(),
        prior,
    )))
}

fn sandwich(conditional: &FlatMatrix, slopes: &Slopes) -> FlatMatrix {
    let (crosses, prior) = slopes;
    let (free, width) = (conditional.nrows, crosses.len());
    let resolved: Vec<bool> = (0..free)
        .map(|i| conditional.get(i, i).is_finite())
        .collect();
    let sensitivity: Vec<Vec<f64>> = (0..free)
        .map(|i| {
            crosses
                .iter()
                .map(|cross| {
                    if !resolved[i] {
                        return f64::NAN;
                    }
                    -(0..free)
                        .filter(|&j| resolved[j])
                        .map(|j| conditional.get(i, j) * cross[j])
                        .sum::<f64>()
                })
                .collect()
        })
        .collect();
    let weighted: Vec<Vec<f64>> = sensitivity
        .iter()
        .map(|sx| {
            (0..width)
                .map(|b| (0..width).map(|a| sx[a] * prior.get(a, b)).sum())
                .collect()
        })
        .collect();
    let mut term = FlatMatrix::zeros(free, free);
    for (x, wx) in weighted.iter().enumerate() {
        for (y, sy) in sensitivity.iter().enumerate() {
            *term.get_mut(x, y) = wx.iter().zip(sy).map(|(w, s)| w * s).sum();
        }
    }
    term
}

/// The earliest and the latest of `starts`.
fn span(starts: &[f64]) -> (f64, f64) {
    starts
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), &t| {
            (low.min(t), high.max(t))
        })
}

fn calibrated_lines(
    lines: &[Lines<'_>],
    pulse: &Pulse,
    time_edges_us: &[f64],
    starts: &[f64],
    flight_path_m: f64,
) -> Result<(), PipelineError> {
    for lines in lines {
        if let Some(((low, high), line)) = pulse.line_span_ev.zip(pulse.uncalibrated_line(
            lines.isotopes,
            time_edges_us,
            starts[lines.region],
            flight_path_m,
        )) {
            return Err(PipelineError::InvalidParameter(format!(
                "region {} has a resonance at {line} eV, outside the {low}–{high} eV of the \
                 resonances the pulse was calibrated on",
                lines.region
            )));
        }
    }
    Ok(())
}

fn in_span(
    lines: &[Lines<'_>],
    grid: &FlightTimeGrid,
) -> Result<Vec<Vec<Vec<f64>>>, PipelineError> {
    let energies = grid.energies_ev();
    let span_ev = (energies[energies.len() - 1], energies[0]);
    lines
        .iter()
        .map(|lines| {
            if lines.scatters {
                let lowest = span_ev.0
                    * lines
                        .isotopes
                        .iter()
                        .map(|(isotope, _)| lowest_exit_ratio(isotope.awr))
                        .fold(1.0, f64::min);
                if let Some((isotope, e)) = lines.isotopes.iter().find_map(|(isotope, _)| {
                    resonance_center_energies(&[isotope])
                        .into_iter()
                        .find(|e| (lowest..span_ev.0).contains(e))
                        .map(|e| (isotope, e))
                }) {
                    return Err(PipelineError::InvalidParameter(format!(
                        "the in-scatter of region {} leaves with energies down to {lowest:.6e} \
                         eV, below the flight-time grid's lowest {:.6e} eV, and {} has a \
                         resonance at {e:.6e} eV there",
                        lines.region, span_ev.0, isotope.isotope
                    )));
                }
            }
            lines
                .isotopes
                .iter()
                .zip(&lines.dopplers)
                .map(|((isotope, _), doppler)| {
                    let read = match lines.lattice {
                        Some(spectrum) => {
                            let reach = |e: f64| spectrum.reach_ev(e, lines.reach_k, isotope.awr);
                            (span_ev.0 - reach(span_ev.0), span_ev.1 + reach(span_ev.1))
                        }
                        None => (
                            (span_ev.0.sqrt() - SUPPORT_X * doppler.u())
                                .max(0.0)
                                .powi(2),
                            (span_ev.1.sqrt() + SUPPORT_X * doppler.u()).powi(2),
                        ),
                    };
                    if !isotope.ranges.iter().any(|range| {
                        range.is_evaluable()
                            && range.energy_low <= read.0
                            && read.1 <= range.energy_high
                    }) {
                        return Err(PipelineError::InvalidParameter(format!(
                            "the Doppler-broadened cross section of {} in region {} reads \
                             {:.6e}–{:.6e} eV, which no single one of its evaluated resolved \
                             ranges holds",
                            isotope.isotope, lines.region, read.0, read.1
                        )));
                    }
                    Ok(resonance_center_energies(&[isotope])
                        .into_iter()
                        .filter(|e| (span_ev.0..=span_ev.1).contains(e))
                        .collect())
                })
                .collect()
        })
        .collect()
}

pub(crate) enum BeamStarts<'a> {
    Given(&'a Starts),
    OpenFitsAt(Bypass, Option<Vec<usize>>, Vec<f64>, Option<usize>),
}

/// The spread's shares `F_rq` between the measurement's regions, or `None`
/// without a spread.
pub(crate) fn spread_shares(
    measurement: &Measurement,
) -> Result<Option<Arc<Vec<Vec<f64>>>>, PipelineError> {
    let Some(spread) = &measurement.spread else {
        return Ok(None);
    };
    spread_checked(spread, measurement.regions.len())?;
    Ok(Some(Arc::new(region_shares(
        &spread.kernel,
        spread.grid,
        &spread.cells,
    ))))
}

fn measurement_has_photons(m: &Measurement) -> bool {
    m.time_background
        .iter()
        .enumerate()
        .any(|(i, value)| Role::TimeBackground(i).photon_amplitude() && *value != Value::Known(0.0))
        || m.regions
            .iter()
            .any(|r| r.capture_gammas != Value::Known(0.0))
}

struct Furnace {
    source: NeutronSource,
    local_photons: bool,
}

enum NeutronSource {
    AreaFractions(Vec<f64>),
    Measured(Vec<f64>),
}

impl Furnace {
    fn new(m: &Measurement) -> Option<Arc<Self>> {
        let scatter = m.environment_scatter.as_ref()?;
        if scatter.fraction == Value::Known(0.0) {
            return None;
        }
        let source = match &scatter.source {
            ScatterSource::FullDetector => {
                let area: f64 = m.regions.iter().map(|r| r.pixels).sum();
                NeutronSource::AreaFractions(m.regions.iter().map(|r| r.pixels / area).collect())
            }
            ScatterSource::Measured { total, photons } => {
                let mean: Vec<_> = total
                    .iter()
                    .enumerate()
                    .flat_map(|(run, bins)| {
                        bins.iter()
                            .enumerate()
                            .map(move |(k, t)| t - photons.as_ref().map_or(0.0, |p| p[run][k]))
                    })
                    .collect();
                NeutronSource::Measured(mean)
            }
        };
        Some(Arc::new(Self {
            source,
            local_photons: measurement_has_photons(m),
        }))
    }

    /// Gain minus loss for a unit scattered fraction, or its slope for a fixed measured mean.
    fn change(&self, local: &[f64], derivative: bool, regions: &[Place]) -> Vec<f64> {
        match &self.source {
            NeutronSource::AreaFractions(areas) => {
                let bins = local.len() / areas.len();
                let mut total = vec![0.0; bins];
                for region in local.chunks_exact(bins) {
                    for (sum, v) in total.iter_mut().zip(region) {
                        *sum += v;
                    }
                }
                areas
                    .iter()
                    .zip(local.chunks_exact(bins))
                    .flat_map(|(area, region)| {
                        total.iter().zip(region).map(move |(t, v)| area * t - v)
                    })
                    .collect()
            }
            NeutronSource::Measured(mean) if !derivative => regions
                .iter()
                .zip(local.chunks_exact(mean.len()))
                .flat_map(|(region, bins)| {
                    mean.iter()
                        .zip(bins)
                        .map(move |(m, v)| region.pixels * m - v)
                })
                .collect(),
            NeutronSource::Measured(_) => local.iter().map(|v| -v).collect(),
        }
    }
}

/// The narrowest Doppler full width at half maximum, in µs of flight time on
/// `grid`'s flight path.
///
/// Taken among the regions' resonances in the span at the temperatures in
/// `params` and the filter's resonances on the grid.
fn narrowest_width_us(
    lines: &[Lines<'_>],
    layout: &Layout,
    filter: Option<&Filter>,
    grid: &FlightTimeGrid,
    resonances_in_span: &[Vec<Vec<f64>>],
    params: &[f64],
) -> Result<f64, PipelineError> {
    let half_maximum = 2.0 * std::f64::consts::LN_2.sqrt();
    let clock = TOF_FACTOR * grid.flight_path_m();
    let mut narrowest = f64::INFINITY;
    for (lines, energies) in lines.iter().zip(resonances_in_span) {
        let temperature_k = params[layout.regions[lines.region]
            .temperature
            .expect("a material has a temperature")];
        for ((isotope, _), energies) in lines.isotopes.iter().zip(energies) {
            let effective_k = lines
                .lattice
                .map_or(temperature_k, |s| s.effective_temperature_k(temperature_k));
            let doppler = DopplerParams::new(effective_k, isotope.awr)
                .map_err(|e| PipelineError::InvalidParameter(e.to_string()))?;
            for &energy in energies {
                let width_ev = half_maximum * doppler.doppler_width(energy);
                narrowest = narrowest.min(clock / energy.sqrt() * width_ev / (2.0 * energy));
            }
        }
    }
    if let Some(filter) = filter {
        let energies = grid.energies_ev();
        let span_ev = energies[energies.len() - 1]..=energies[0];
        for (isotope, _) in &filter.isotopes {
            let doppler = DopplerParams::new(filter.temperature_k, isotope.awr)
                .map_err(|e| PipelineError::InvalidParameter(e.to_string()))?;
            for energy in resonance_center_energies(&[isotope]) {
                if span_ev.contains(&energy) {
                    let width_ev = half_maximum * doppler.doppler_width(energy);
                    narrowest = narrowest.min(clock / energy.sqrt() * width_ev / (2.0 * energy));
                }
            }
        }
    }
    Ok(narrowest)
}

/// `grid` halved until its step is at most half [`narrowest_width_us`], and
/// the number of halvings.
fn rule_grid(
    lines: &[Lines<'_>],
    layout: &Layout,
    filter: Option<&Filter>,
    grid: &FlightTimeGrid,
    resonances_in_span: &[Vec<Vec<f64>>],
    params: &[f64],
) -> Result<(Arc<FlightTimeGrid>, usize), PipelineError> {
    let rule_us =
        0.5 * narrowest_width_us(lines, layout, filter, grid, resonances_in_span, params)?;
    let mut first: Option<Arc<FlightTimeGrid>> = None;
    let mut halvings = 0;
    while first.as_deref().unwrap_or(grid).step_us() > rule_us {
        first = Some(first.as_deref().unwrap_or(grid).halved_shared()?);
        halvings += 1;
    }
    Ok((first.unwrap_or_else(|| Arc::new(grid.clone())), halvings))
}

/// The fit of `measurement` starting at `beam_starts`, with the spread's shares
/// `mixing` from [`spread_shares`].
pub(crate) fn fit_counts_answer(
    measurement: &Measurement,
    calibration: &Calibration,
    beam_starts: BeamStarts<'_>,
    mixing: Option<Arc<Vec<Vec<f64>>>>,
) -> Result<(CountsFit, Answer), PipelineError> {
    let starts = match beam_starts {
        BeamStarts::Given(starts) => Some(starts),
        BeamStarts::OpenFitsAt(..) => None,
    };
    let Measurement {
        time_edges_us,
        charge_ratio,
        regions,
        ..
    } = measurement;
    let Checked {
        shape,
        sample_parameters,
        measured,
        lines,
        instrument,
        offsets,
        mut base,
        mut resonances_in_span,
    } = checked(measurement, calibration)?;
    let scattered = Furnace::new(measurement);
    let pulse = &calibration.pulse;
    let start: Vec<f64> = instrument.iter().map(|parameter| parameter.value).collect();
    let beam_origin_us = starts.map_or(BEAM_ORIGIN_US, |starts| starts.origin_us);
    let frames = measurement
        .room_background
        .map_or([0.0; 2], |room| room.frames);
    let spreading = measurement
        .spread
        .as_ref()
        .is_some_and(|spread| spread.share != Value::Known(0.0));
    let bins = time_edges_us.len() - 1;
    if let Some(starts) = starts {
        assert_eq!(starts.beams.len(), regions.len(), "one beam per region");
        if let Some(leverage) = &starts.shared_leverage {
            assert_eq!(leverage.len(), regions.len(), "one leverage per region");
        }
    }
    let excluded_at = |numbers: &[f64], offsets: &[f64]| -> Vec<Vec<usize>> {
        let own: Vec<Vec<usize>> = regions
            .iter()
            .zip(offsets)
            .map(|(region, offset)| {
                let mut numbers = numbers.to_vec();
                numbers[0] += offset;
                excluded_bins(
                    time_edges_us,
                    region.material.as_ref(),
                    &numbers,
                    calibration.pulse.storage_span(),
                )
            })
            .collect();
        match &mixing {
            Some(shares) if spreading => shares
                .iter()
                .enumerate()
                .map(|(r, from)| {
                    let mut out: Vec<usize> = own
                        .iter()
                        .enumerate()
                        .filter(|&(q, _)| q == r || from[q] > 0.0)
                        .flat_map(|(_, out)| out.iter().copied())
                        .collect();
                    out.sort_unstable();
                    out.dedup();
                    out
                })
                .collect(),
            _ if scattered
                .as_ref()
                .is_some_and(|f| matches!(f.source, NeutronSource::AreaFractions(_))) =>
            {
                let mut all: Vec<_> = own.into_iter().flatten().collect();
                all.sort_unstable();
                all.dedup();
                vec![all; regions.len()]
            }
            _ => own,
        }
    };
    let dispersion_of = |excluded: &[Vec<usize>], weights: &[f64]| -> Vec<f64> {
        let mut dispersion: Vec<f64> = (0..2 * regions.len() * bins)
            .map(|k| weights[k / bins])
            .collect();
        for (r, out) in excluded.iter().enumerate() {
            for &k in out {
                dispersion[(2 * r + 1) * bins + k] = f64::INFINITY;
            }
        }
        dispersion
    };
    let mut excluded = starts.map_or_else(|| excluded_at(&start, &offsets), |s| s.excluded.clone());
    let mut observations = Vec::with_capacity(2 * regions.len() * bins);
    let mut live = Vec::with_capacity(2 * regions.len() * bins);
    for (r, region) in regions.iter().enumerate() {
        let checked = || -> Result<[Vec<f64>; 2], PipelineError> {
            validate_counts("open-beam", &region.open_counts, bins)?;
            validate_counts("sample", &region.sample_counts, bins)?;
            Ok([
                validate_live("open-beam", region.open_live.as_deref(), bins)?,
                validate_live("sample", region.sample_live.as_deref(), bins)?,
            ])
        };
        live.extend(checked().map_err(|e| in_region(r, e))?.concat());
        for (run, (counts, efficiency)) in [
            (&region.open_counts, &region.open_live),
            (&region.sample_counts, &region.sample_live),
        ]
        .into_iter()
        .enumerate()
        {
            if region.first_hit[run].is_some() && (region.pixels != 1.0 || efficiency.is_some()) {
                return Err(in_region(
                    r,
                    PipelineError::InvalidParameter(
                        "first-hit data require one pixel per region and no live efficiency array"
                            .into(),
                    ),
                ));
            }
            observations.extend(
                first_hit::observations(region.first_hit[run].as_ref(), time_edges_us, counts)
                    .map_err(|e| in_region(r, e))?,
            );
        }
    }

    let filter_start = starting(measurement, Role::Filter)?;
    let filter = measurement.filter.as_ref().map(|f| (f, filter_start));
    let opens: Vec<BeamStart> = match beam_starts {
        BeamStarts::Given(starts) => starts.beams.clone(),
        BeamStarts::OpenFitsAt(numbers, ref intervals, ref offsets, most_intervals) => regions
            .iter()
            .enumerate()
            .map(|(r, region)| {
                let per_pixel = numbers.open_counts_per_pixel(
                    &starts_and_widths_us(time_edges_us),
                    offsets[r],
                    open_frames(measurement.room_background.as_ref()),
                );
                let known: Vec<f64> = per_pixel.iter().map(|g| region.pixels * g).collect();
                let open = open_beam_with_intervals(
                    time_edges_us,
                    &region.open_counts,
                    calibration,
                    region.first_hit[0].as_ref().map_or(
                        Acquisition::Poisson(region.open_live.as_deref()),
                        Acquisition::FirstHit,
                    ),
                    Some(&known),
                    Rungs {
                        kept: intervals.as_ref().map(|chosen| chosen[r]),
                        at_most: most_intervals,
                    },
                    filter,
                )
                .map_err(|e| in_region(r, e))?;
                Ok(BeamStart::from(open))
            })
            .collect::<Result<_, PipelineError>>()?,
    };
    let opens = held_before_knots(opens);
    let beams: Vec<BeamSpline> = opens.iter().map(|open| open.beam.clone()).collect();
    let sizes: Vec<usize> = beams.iter().map(|beam| beam.coefficients().len()).collect();
    let pixels: Vec<f64> = regions.iter().map(|region| region.pixels).collect();
    let switches: Vec<[bool; 2]> = regions
        .iter()
        .map(|region| {
            [region.capture_gammas, region.in_scatter].map(|value| value != Value::Known(0.0))
        })
        .collect();
    let mut layout = Layout::new(roles(&sizes, &shape), &pixels, &switches);
    layout.storage_span = calibration.pulse.storage_span();
    let layout = Arc::new(layout);
    let mut parameters = ParameterSet::new(
        beams
            .iter()
            .enumerate()
            .flat_map(|(r, beam)| {
                beam.coefficients()
                    .iter()
                    .enumerate()
                    .map(move |(i, &c)| FitParameter {
                        lower: beam.floor(),
                        ..FitParameter::unbounded(format!("beam {i} of region {r}"), c)
                    })
            })
            .chain(sample_parameters)
            .chain(instrument)
            .collect(),
    );
    let lattices: Vec<Option<PhononSpectrum>> = regions
        .iter()
        .map(|region| region.material.as_ref().and_then(|m| m.lattice.clone()))
        .collect();
    let resonances: Vec<Arc<[ResonanceData]>> = regions
        .iter()
        .map(|region| {
            region
                .material
                .iter()
                .flat_map(|material| material.isotopes.iter().map(|(data, _)| data.clone()))
                .collect()
        })
        .collect();
    let observed: Vec<f64> = regions
        .iter()
        .flat_map(|region| region.open_counts.iter().chain(&region.sample_counts))
        .copied()
        .collect();
    let calibrated_parameters: Vec<usize> = pulse
        .prior
        .iter()
        .flat_map(|prior| prior.numbers.iter().map(|n| layout.pulse + n))
        .collect();
    let pulse_prior = pulse
        .prior
        .as_ref()
        .map(|prior| Prior::correlated(&calibrated_parameters, &prior.mean, &prior.covariance))
        .transpose()?;
    let priors: Vec<Prior> = measured
        .iter()
        .map(|&(offset, mean, sd)| Prior::measured(layout.quantities + offset, mean, sd))
        .chain(pulse_prior.clone())
        .collect();
    let narrowest_us = |grid: &FlightTimeGrid,
                        resonances_in_span: &[Vec<Vec<f64>>],
                        params: &[f64]|
     -> Result<f64, PipelineError> {
        let filter = measurement.filter.as_ref();
        narrowest_width_us(&lines, &layout, filter, grid, resonances_in_span, params)
    };
    let first_grid = |grid: &FlightTimeGrid,
                      resonances_in_span: &[Vec<Vec<f64>>],
                      params: &[f64]|
     -> Result<(Arc<FlightTimeGrid>, usize), PipelineError> {
        let filter = measurement.filter.as_ref();
        rule_grid(&lines, &layout, filter, grid, resonances_in_span, params)
    };
    let covering = |grid: &FlightTimeGrid, params: &[f64]| -> Result<bool, PipelineError> {
        let pulse = laws(&params[layout.pulse..], layout.storage_span);
        let (first, last) = span(&layout.starts(params));
        let covers = |t0_us: f64| grid.covers(t0_us, params[layout.flight_path], &pulse);
        Ok(covers(first)? && covers(last)?)
    };
    let starting: Vec<f64> = parameters.params.iter().map(|p| p.value).collect();
    let held = starts.and_then(|starts| starts.held.as_ref());
    let mut first = match held {
        Some(held) => {
            let weights = held.overdispersions.len();
            assert_eq!(weights, regions.len(), "one pair of weights per region");
            // A held fit keeps its grid at every start, so held objectives share one model;
            // neutrons from flight times outside it are not counted, which changes smoothly.
            let (grid, halvings) = &held.grid;
            (Arc::clone(grid), *halvings)
        }
        None => first_grid(&base, &resonances_in_span, &starting)?,
    };
    let mut weights: Vec<f64> = match held {
        Some(held) => held
            .overdispersions
            .iter()
            .zip(regions)
            .flat_map(|([open, sample], region)| {
                let kept = [open.unwrap_or(1.0), sample.or(*open).unwrap_or(1.0)];
                std::array::from_fn::<_, 2, _>(|run| {
                    if region.first_hit[run].is_some() {
                        1.0
                    } else {
                        kept[run]
                    }
                })
            })
            .collect(),
        None => opens
            .iter()
            .zip(regions)
            .flat_map(|(open, region)| {
                std::array::from_fn::<_, 2, _>(|run| {
                    if region.first_hit[run].is_some() {
                        1.0
                    } else {
                        open.overdispersion.unwrap_or(1.0)
                    }
                })
            })
            .collect(),
    };
    let fallback: Vec<(usize, f64)> = layout
        .regions
        .iter()
        .zip(&opens)
        .flat_map(|(place, open)| place.beam.clone().map(move |i| (i, open.log_level)))
        .collect();
    let mut sample_measured = vec![false; regions.len()];
    let mut noise_bins: Option<Vec<Vec<usize>>> = None;
    let mut passes = 0;
    let with_prior: Vec<usize> = (measured.iter())
        .map(|&(offset, _, _)| layout.quantities + offset)
        .chain(calibrated_parameters.iter().copied())
        .collect();
    let recorded_on = |grid: &Arc<FlightTimeGrid>| -> Result<_, PipelineError> {
        Ok(Recorded {
            model: RegionsModel::new(
                grid,
                &beams,
                &resonances,
                (*charge_ratio, frames),
                beam_origin_us,
                &layout,
            )
            .lattices(&lattices)
            .spread(mixing.clone())
            .environment(scattered.clone())
            .filtered(measurement.filter.as_ref())?,
            live: &live,
        })
    };
    let (fit, rule_halvings, overdispersions, unsettled) = loop {
        passes += 1;
        let dispersion = dispersion_of(&excluded, &weights);
        let bound = starts.map_or(BOUND, |starts| starts.bound);
        // A held fit starts from its region's last fit at moved shared quantities; one own step
        // makes its objective follow them to the profiled slope `region_terms` reports.
        let config = PoissonConfig {
            min_steps: usize::from(held.is_some()),
            ..PoissonConfig::default()
        };
        let fit = fit_on_halved_grids_with(
            &config,
            &first.0,
            GridStart {
                parameters: &mut parameters,
                fallback: &fallback,
            },
            &observations,
            &dispersion,
            &priors,
            bound,
            starts.map_or(AtCap::Unconverged, |starts| starts.at_cap),
            recorded_on,
            |spread, grid, params| {
                Ok(held.is_some() || spread <= bound || !covering(grid, params)?)
            },
        )?;
        if let Some(held) = held {
            break (fit, first.1, held.overdispersions.clone(), None);
        }
        let fitted = |index: usize| fit.result.params[index];
        let noise_bins = noise_bins.get_or_insert_with(|| {
            (0..regions.len())
                .map(|r| counted(&fit, (2 * r + 1) * bins..(2 * r + 2) * bins))
                .collect()
        });
        let samples: Vec<Option<f64>> = noise_bins
            .iter()
            .enumerate()
            .map(|(r, counted)| {
                if regions[r].first_hit[1].is_some() {
                    return None;
                }
                let weighted: Vec<usize> = counted
                    .iter()
                    .copied()
                    .filter(|&k| dispersion[k].is_finite())
                    .collect();
                overdispersion(
                    &observed,
                    &fit,
                    &weighted,
                    starts
                        .and_then(|starts| starts.shared_leverage.as_ref())
                        .map_or(0.0, |extra| extra[r]),
                )
            })
            .collect();
        let next: Vec<f64> = samples
            .iter()
            .enumerate()
            .map(|(r, sample)| {
                if regions[r].first_hit[1].is_some() {
                    1.0
                } else {
                    sample.unwrap_or(weights[2 * r])
                }
            })
            .collect();
        let each_settled: Vec<bool> = next
            .iter()
            .enumerate()
            .map(|(r, next)| (next / weights[2 * r + 1] - 1.0).abs() <= SETTLED_OVERDISPERSION)
            .collect();
        let at_fit = starts.map_or_else(
            || {
                excluded_at(
                    &[fitted(layout.t0), fitted(layout.flight_path)]
                        .into_iter()
                        .chain(fit.result.params[layout.pulse..].iter().copied())
                        .collect::<Vec<f64>>(),
                    &layout
                        .regions
                        .iter()
                        .map(|place| fitted(place.offset))
                        .collect::<Vec<f64>>(),
                )
            },
            |s| s.excluded.clone(),
        );
        let resolved = 2.0 * fit.step_us
            <= 0.5 * narrowest_us(&base, &resonances_in_span, &fit.result.params)?;
        let covered = fit.converged && covering(&fit.coarse, &fit.result.params)?;
        // The next pass resumes on this fit's grids, where the counts below are evaluated.
        let resumes = each_settled.iter().all(|&s| s) && at_fit == excluded && resolved && covered;
        // The slope that holds a quantity on its bound can depend on one the counts leave free.
        let displaced: Vec<usize> = (fit.result.covariance.as_ref())
            .filter(|_| starts.is_none() && fit.converged && resumes)
            .map_or_else(Vec::new, |covariance| {
                let free = parameters.free_indices();
                let quantities = || (0..free.len()).filter(|&p| free[p] >= layout.quantities);
                // Whether the counts stay the same with these quantities at their starts,
                // on both grids, which still meet their rule and cover the flight times there.
                let same_counts = |indices: &[usize]| {
                    let mut values = fit.result.params.clone();
                    for &index in indices {
                        values[index] = starting[index];
                    }
                    let same_on = |grid: &Arc<FlightTimeGrid>| {
                        let model = recorded_on(grid).ok();
                        let at = |values: &[f64]| model.as_ref()?.evaluate(values).ok();
                        at(&fit.result.params)
                            .zip(at(&values))
                            .is_some_and(|(fitted, put_back)| {
                                (put_back.iter().zip(&fitted))
                                    .all(|(a, b)| (a - b).abs() <= SAME_COUNT * b.abs())
                            })
                    };
                    same_on(&fit.fine)
                        && same_on(&fit.coarse)
                        && covering(&fit.coarse, &values).is_ok_and(|covers| covers)
                        && narrowest_us(&base, &resonances_in_span, &values)
                            .is_ok_and(|narrowest_us| 2.0 * fit.step_us <= 0.5 * narrowest_us)
                };
                if !quantities().any(|p| fit.result.on_bound[p]) {
                    return Vec::new();
                }
                let flat: Vec<usize> = quantities()
                    .filter(|&p| !fit.result.on_bound[p] && covariance.get(p, p).is_nan())
                    .map(|p| free[p])
                    .filter(|index| !with_prior.contains(index))
                    .filter(|&index| fit.result.params[index] != starting[index])
                    .filter(|&index| same_counts(&[index]))
                    .collect();
                if flat.len() > 1 && !same_counts(&flat) {
                    return Vec::new();
                }
                flat
            });
        let unsettled = [
            (
                each_settled.iter().all(|&s| s),
                "a sample run's overdispersion still changes by more than 1%",
            ),
            (
                at_fit == excluded,
                "the bins left out at the fit are not the ones the fit left out",
            ),
            (
                resolved,
                "the grid is wider than its rule at the fitted temperatures",
            ),
            (
                covered,
                "the grid's flight times miss some that the fitted t0, flight path and pulse need",
            ),
            (
                displaced.is_empty(),
                "a quantity ends on a bound beside one whose start gives the same counts",
            ),
        ]
        .into_iter()
        .find_map(|(met, rule)| (!met).then_some(rule));
        let weighted = || -> Vec<[Option<f64>; 2]> {
            (0..regions.len())
                .map(|r| {
                    [
                        opens[r].overdispersion,
                        (sample_measured[r] || (each_settled[r] && samples[r].is_some()))
                            .then_some(weights[2 * r + 1]),
                    ]
                })
                .collect()
        };
        if !fit.converged || unsettled.is_none() || passes == MOST_PASSES {
            let rule = unsettled.map(|rule| format!("after {MOST_PASSES} fits {rule}"));
            break (fit, first.1, weighted(), rule);
        }
        // The next fit starts by halving its first grid, so that halving is built here.
        let grids = if covered {
            first_grid(&base, &resonances_in_span, &fit.result.params).map(|ruled| {
                let resumed = (Arc::clone(&fit.coarse), first.1 + fit.halvings - 1);
                let first = [ruled, resumed]
                    .into_iter()
                    .min_by(|a, b| a.0.step_us().total_cmp(&b.0.step_us()))
                    .expect("two grids");
                (None, first)
            })
        } else {
            calibration
                .pulse
                .at(&fit.result.params[layout.pulse..])
                .and_then(|pulse| {
                    let spanned = FlightTimeGrid::spanning(
                        time_edges_us,
                        span(&layout.starts(&fit.result.params)),
                        fitted(layout.flight_path),
                        &pulse,
                    )?;
                    let in_spanned = in_span(&lines, &spanned)?;
                    let first = first_grid(&spanned, &in_spanned, &fit.result.params)?;
                    Ok((Some((spanned, in_spanned)), first))
                })
        }
        .and_then(|grids| {
            grids.1.0.halved_shared()?;
            Ok(grids)
        });
        match grids {
            Ok((spanned, next_first)) => {
                if let Some((spanned, in_spanned)) = spanned {
                    base = spanned;
                    resonances_in_span = in_spanned;
                }
                first = next_first;
            }
            Err(PipelineError::FlightTimeGrid(FlightTimeGridError::TooManyPoints { step_us })) => {
                let rule = unsettled.expect("another pass is needed");
                let rule = format!(
                    "after pass {passes} {rule}, and the next pass's flight-time grid at the \
                     fitted quantities needs a step of {step_us:.3e} µs, more than {MAX_POINTS} \
                     points"
                );
                break (fit, first.1, weighted(), Some(rule));
            }
            Err(error) => return Err(error),
        }
        for (r, sample) in samples.iter().enumerate() {
            weights[2 * r + 1] = next[r];
            sample_measured[r] = sample.is_some();
        }
        excluded = at_fit;
        for index in displaced {
            parameters.params[index].value = starting[index];
        }
    };
    let dispersion = dispersion_of(&excluded, &weights);
    let weighted = observations
        .iter()
        .zip(&dispersion)
        .map(|(&o, &d)| o.with_weight(1.0 / d))
        .collect::<Result<Vec<_>, _>>()?;
    let recorded: Vec<_> = observations
        .iter()
        .zip(&fit.predicted)
        .map(|(&o, &m)| if m < 0.0 { m } else { o.recorded_mean(m) })
        .collect();
    let unconverged = fit.unconverged.clone().or(unsettled);
    let converged = unconverged.is_none();
    if converged {
        calibrated_lines(
            &lines,
            pulse,
            time_edges_us,
            &layout.starts(&fit.result.params),
            fit.result.params[layout.flight_path],
        )?;
    }

    if let Some((k, (&counts, &predicted))) =
        observed
            .iter()
            .zip(&recorded)
            .enumerate()
            .find(|(k, (y, mu))| {
                !mu.is_finite()
                    || **mu < 0.0
                    || (dispersion[*k].is_finite() && **y > 0.0 && **mu < NEGLIGIBLE_PREDICTION)
            })
    {
        return Err(PipelineError::UnmodelledCounts {
            region: k / (2 * bins),
            run: ["open-beam", "sample"][(k / bins) % 2],
            bin: k % bins,
            counts,
            predicted,
        });
    }

    let carried = regions
        .iter()
        .flat_map(|region| &region.material)
        .any(|m| !m.covariances.is_empty());
    let slopes = if converged && carried && fit.result.covariance.is_some() {
        let model = Recorded {
            model: RegionsModel::new(
                &fit.fine,
                &beams,
                &resonances,
                (*charge_ratio, frames),
                beam_origin_us,
                &layout,
            )
            .lattices(&lattices)
            .spread(mixing.clone())
            .environment(scattered.clone())
            .filtered(measurement.filter.as_ref())?,
            live: &live,
        };
        nuclear_slopes(regions, &model, &weighted, &parameters)?
    } else {
        None
    };
    let carried_with = |c: Option<&FlatMatrix>| Some(sandwich(c?, slopes.as_ref()?));
    let nuclear = carried_with(fit.result.covariance.as_ref());
    let unbounded_nuclear = carried_with(fit.result.unbounded.as_ref().map(|u| &u.covariance));
    let (t_low, t_high) = TEMPERATURE_BOUNDS_K;
    let free = parameters.free_indices();
    let on_edge = layout
        .regions
        .iter()
        .filter_map(|region| region.temperature)
        .any(|t| free.contains(&t) && [t_low, t_high].contains(&fit.result.params[t]));
    let sample_quantities: Vec<usize> = (0..free.len())
        .filter(|&p| free[p] >= layout.quantities)
        .collect();
    let block = |full: &FlatMatrix| {
        let size = sample_quantities.len();
        let mut block = FlatMatrix::zeros(size, size);
        for (a, &p) in sample_quantities.iter().enumerate() {
            for (b, &q) in sample_quantities.iter().enumerate() {
                *block.get_mut(a, b) = if on_edge { f64::NAN } else { full.get(p, q) };
            }
        }
        block
    };
    let covariance = fit
        .result
        .covariance
        .as_ref()
        .filter(|_| converged)
        .map(|conditional| {
            let mut full = conditional.clone();
            for (entry, added) in full
                .data
                .iter_mut()
                .zip(nuclear.iter().flat_map(|n| &n.data))
            {
                *entry += added;
            }
            block(&full)
        });
    let nuclear_covariance = nuclear
        .as_ref()
        .filter(|_| converged && covariance.is_some())
        .map(block);
    let unbounded = fit
        .result
        .unbounded
        .as_ref()
        .filter(|_| converged)
        .map(|full| Unbounded {
            mean: sample_quantities
                .iter()
                .map(|&p| if on_edge { f64::NAN } else { full.mean[p] })
                .collect(),
            covariance: block(&full.covariance),
        });
    let params = &fit.result.params;
    let on_bound: Vec<bool> = sample_quantities
        .iter()
        .map(|&p| fit.result.on_bound[p])
        .collect();
    let position = |parameter: usize| {
        sample_quantities
            .iter()
            .position(|&p| free[p] == parameter)
            .expect("a measured or calibrated quantity is fitted")
    };
    let pulse_consistency = match (&pulse_prior, &unbounded) {
        (Some(prior), Some(unbounded)) => {
            let at: Vec<usize> = calibrated_parameters
                .iter()
                .map(|&parameter| position(parameter))
                .collect();
            let mut posterior = FlatMatrix::zeros(at.len(), at.len());
            for (a, &i) in at.iter().enumerate() {
                for (b, &j) in at.iter().enumerate() {
                    *posterior.get_mut(a, b) = unbounded.covariance.get(i, j);
                }
            }
            let estimate: Vec<f64> = at.iter().map(|&i| unbounded.mean[i]).collect();
            consistency(prior, &estimate, &posterior)?
        }
        _ => None,
    };
    let measured_pulls = unbounded.as_ref().map(|unbounded| {
        measured
            .iter()
            .map(|&(offset, mean, sd)| {
                let a = position(layout.quantities + offset);
                let p = sample_quantities[a];
                let nuclear = unbounded_nuclear.as_ref().map_or(0.0, |n| n.get(p, p));
                (unbounded.mean[a] - mean)
                    / (sd * sd - unbounded.covariance.get(a, a) + nuclear).sqrt()
            })
            .collect()
    });
    let region_fits = layout
        .regions
        .iter()
        .zip(&opens)
        .zip(overdispersions)
        .enumerate()
        .map(|(r, ((place, open), overdispersion))| RegionFit {
            likelihood_weights: [1.0 / weights[2 * r], 1.0 / weights[2 * r + 1]],
            densities: params[place.densities.clone()].to_vec(),
            temperature_k: place.temperature.map(|t| params[t]),
            thickness_variance: place.thickness.map(|v| params[v]),
            background: std::array::from_fn(|i| params[place.background + i]),
            gamma_transmission: params[place.gamma],
            capture_gammas: params[place.capture],
            in_scatter: params[place.scatter],
            timing_offset_us: params[place.offset],
            beam: open.beam.with_coefficients(&params[place.beam.clone()]),
            beam_at_limit: open.at_limit,
            beam_ladder_end: open.ladder_end.clone(),
            observations: std::array::from_fn(|run| {
                observations[(2 * r + run) * bins..(2 * r + run + 1) * bins].to_vec()
            }),
            predicted: std::array::from_fn(|run| {
                recorded[(2 * r + run) * bins..(2 * r + run + 1) * bins].to_vec()
            }),
            arrivals: [
                fit.predicted[2 * r * bins..(2 * r + 1) * bins].to_vec(),
                fit.predicted[(2 * r + 1) * bins..(2 * r + 2) * bins].to_vec(),
            ],
            overdispersion,
            excluded_bins: excluded[r].clone(),
        })
        .collect();
    let mut fitted = vec![false; params.len()];
    let mut at_bound = vec![false; params.len()];
    for (&index, &bound) in free.iter().zip(&fit.result.on_bound) {
        fitted[index] = true;
        at_bound[index] = bound;
    }
    let answer = Answer {
        spread: fit.spread,
        grid: Arc::clone(&fit.fine),
        halved: (Arc::clone(&fit.coarse), rule_halvings + fit.halvings - 1),
        observations: weighted,
        params: params.clone(),
        fitted,
        at_bound,
        beams,
        resonances,
        lattices,
        filter: measurement.filter.clone(),
        charge_ratio: *charge_ratio,
        frames,
        beam_origin_us,
        layout: Arc::clone(&layout),
        live,
    };
    let fit = CountsFit {
        regions: region_fits,
        normalization: params[layout.normalization],
        t0_us: params[layout.t0],
        flight_path_m: params[layout.flight_path],
        alpha: [params[layout.pulse], params[layout.pulse + 1]],
        beta: [params[layout.pulse + 2], params[layout.pulse + 3]],
        exponents: [params[layout.pulse + 9], params[layout.pulse + 10]],
        r: params[layout.pulse + 4],
        fwhm_squared_us2: params[layout.pulse + 5],
        r_high: calibration.pulse.r_high.map(|_| params[layout.pulse + 6]),
        detector_tail: calibration
            .pulse
            .detector_tail
            .map(|_| [params[layout.pulse + 7], params[layout.pulse + 8]]),
        time_background: [0, 1, 2, 3].map(|i| params[layout.time_background + i]),
        room_background: params[layout.room_background],
        spread_share: params[layout.spread],
        scatter_fraction: params[layout.environment],
        filter_density: params[layout.filter],
        covariance,
        unbounded,
        nuclear_covariance,
        on_bound,
        deviance: fit.result.deviance,
        converged,
        unconverged,
        measured_pulls,
        pulse_consistency,
        step_us: fit.step_us,
        points: fit.points,
        halvings: rule_halvings + fit.halvings,
    };
    Ok((fit, answer))
}

pub(crate) struct Answer {
    spread: f64,
    grid: Arc<FlightTimeGrid>,
    halved: (Arc<FlightTimeGrid>, usize),
    beams: Vec<BeamSpline>,
    resonances: Vec<Arc<[ResonanceData]>>,
    lattices: Vec<Option<PhononSpectrum>>,
    filter: Option<Filter>,
    charge_ratio: f64,
    frames: [f64; 2],
    beam_origin_us: f64,
    layout: Arc<Layout>,
    live: Vec<f64>,
    observations: Vec<CountObservation>,
    params: Vec<f64>,
    fitted: Vec<bool>,
    at_bound: Vec<bool>,
}

pub(crate) struct RegionTerms {
    pub(crate) quantities: Vec<Role>,
    pub(crate) gradient: Vec<f64>,
    pub(crate) information: FlatMatrix,
    pub(crate) diagonal: Vec<f64>,
    pub(crate) unbounded: Option<(FlatMatrix, Vec<f64>)>,
    pub(crate) sensitivity: FlatMatrix,
    pub(crate) covariance: FlatMatrix,
    pub(crate) counted_information: FlatMatrix,
}

impl Answer {
    /// The grid the fit halved last, with its halvings, for [`Held::grid`].
    pub(crate) fn halved(&self) -> (Arc<FlightTimeGrid>, usize) {
        (Arc::clone(&self.halved.0), self.halved.1)
    }

    /// The grid-change spread of the fit's last halving.
    pub(crate) fn spread(&self) -> f64 {
        self.spread
    }

    pub(crate) fn region_terms(
        &self,
        region: usize,
        shared: &[Role],
    ) -> Result<RegionTerms, PipelineError> {
        let roles = &self.layout.roles;
        let own: Vec<usize> = (0..roles.len())
            .filter(|&i| {
                self.fitted[i]
                    && matches!(
                        roles[i],
                        Role::Beam { region: r, .. }
                            | Role::Density { region: r, .. }
                            | Role::Temperature { region: r }
                            | Role::ThicknessVariance { region: r }
                            | Role::Background { region: r, .. }
                            | Role::GammaTransmission { region: r }
                            | Role::CaptureGammas { region: r }
                            | Role::InScatter { region: r }
                            | Role::TimingOffset { region: r }
                            if r == region
                    )
            })
            .collect();
        let shared: Vec<usize> = shared
            .iter()
            .map(|&role| {
                roles
                    .iter()
                    .position(|&r| r == role)
                    .expect("a shared role is in the layout")
            })
            .collect();
        let columns: Vec<usize> = own.iter().chain(&shared).copied().collect();
        let model = Recorded {
            model: RegionsModel::new(
                &self.grid,
                &self.beams,
                &self.resonances,
                (self.charge_ratio, self.frames),
                self.beam_origin_us,
                &self.layout,
            )
            .lattices(&self.lattices)
            .filtered(self.filter.as_ref())?,
            live: &self.live,
        };
        let predicted = model.evaluate(&self.params)?;
        let jacobian = model
            .analytical_jacobian(&self.params, &columns, &predicted)
            .expect("the counts model has an analytical Jacobian");
        let n = columns.len();
        let mut full = Mat::<f64>::zeros(n, n);
        let mut gradient = vec![0.0; n];
        let bins = self.observations.len() / (2 * self.layout.regions.len());
        let rows = 2 * region * bins..2 * (region + 1) * bins;
        let mut weights = vec![0.0; rows.len()];
        for (((k, &mu), &observation), weight) in rows
            .clone()
            .zip(&predicted[rows.clone()])
            .zip(&self.observations[rows.clone()])
            .zip(weights.iter_mut())
        {
            if mu > 0.0 {
                *weight = observation.information(mu);
                for a in 0..n {
                    let slope = jacobian.get(k, a);
                    gradient[a] += slope * observation.score(mu);
                    for b in 0..n {
                        full[(a, b)] += *weight * slope * jacobian.get(k, b);
                    }
                }
            } else {
                for (a, g) in gradient.iter_mut().enumerate() {
                    *g += jacobian.get(k, a) * observation.score(mu);
                }
            }
        }
        let (o, s) = (own.len(), shared.len());
        let counted = rows.len();
        let profile = |set: Vec<usize>| -> Result<Profile, PipelineError> {
            let m = set.len();
            let mut block = FlatMatrix::zeros(m, m);
            for (a, &i) in set.iter().enumerate() {
                for (b, &j) in set.iter().enumerate() {
                    *block.get_mut(a, b) = full[(i, j)];
                }
            }
            let diagonal: Vec<f64> = set.iter().map(|&i| full[(i, i)]).collect();
            let inverse = information_inverse(&block, &diagonal, counted)?;
            let mut moved = FlatMatrix::zeros(m, s);
            for a in 0..m {
                for j in 0..s {
                    *moved.get_mut(a, j) = -(0..m)
                        .map(|b| inverse.spanned.get(a, b) * full[(set[b], o + j)])
                        .sum::<f64>();
                }
            }
            let profiled = |i: usize, j: usize| {
                full[(o + i, o + j)]
                    + (0..m)
                        .map(|a| full[(o + i, set[a])] * moved.get(a, j))
                        .sum::<f64>()
            };
            let mut information = FlatMatrix::zeros(s, s);
            for i in 0..s {
                for j in 0..s {
                    *information.get_mut(i, j) = 0.5 * (profiled(i, j) + profiled(j, i));
                }
            }
            let slope = (0..s)
                .map(|j| {
                    gradient[o + j]
                        + (0..m)
                            .map(|a| moved.get(a, j) * gradient[set[a]])
                            .sum::<f64>()
                })
                .collect();
            Ok(Profile {
                set,
                inverse: inverse.determined,
                resolved: inverse.resolved,
                moved,
                information,
                gradient: slope,
            })
        };
        let bounded = profile((0..o).filter(|&a| !self.at_bound[own[a]]).collect())?;
        let unbounded = profile((0..o).collect())?;
        let Profile {
            set,
            inverse,
            resolved,
            moved,
            information,
            gradient,
        } = bounded;
        let quantities: Vec<usize> = (0..set.len())
            .filter(|&a| !matches!(roles[own[set[a]]], Role::Beam { .. }))
            .collect();
        let mut sensitivity = FlatMatrix::zeros(quantities.len(), s);
        let mut covariance = FlatMatrix::zeros(quantities.len(), quantities.len());
        for (row, &a) in quantities.iter().enumerate() {
            for j in 0..s {
                *sensitivity.get_mut(row, j) = if resolved[a] {
                    moved.get(a, j)
                } else {
                    f64::NAN
                };
            }
            for (col, &b) in quantities.iter().enumerate() {
                *covariance.get_mut(row, col) = if resolved[a] && resolved[b] {
                    inverse.get(a, b)
                } else {
                    f64::NAN
                };
            }
        }
        let mut counted_information = FlatMatrix::zeros(s, s);
        let sample = rows.start + counted / 2..rows.end;
        for (k, &weight) in sample.clone().zip(&weights[counted / 2..]) {
            if self.observations[k].recorded_mean(predicted[k]) < COUNTS_TO_MEASURE_NOISE {
                continue;
            }
            let slope: Vec<f64> = (0..s)
                .map(|j| {
                    jacobian.get(k, o + j)
                        + (0..set.len())
                            .map(|a| jacobian.get(k, set[a]) * moved.get(a, j))
                            .sum::<f64>()
                })
                .collect();
            for i in 0..s {
                for j in 0..s {
                    *counted_information.get_mut(i, j) += weight * slope[i] * slope[j];
                }
            }
        }
        Ok(RegionTerms {
            quantities: quantities.iter().map(|&a| roles[own[set[a]]]).collect(),
            gradient,
            information,
            diagonal: (0..s).map(|j| full[(o + j, o + j)]).collect(),
            unbounded: Some((unbounded.information, unbounded.gradient)),
            sensitivity,
            covariance,
            counted_information,
        })
    }
}

struct Profile {
    set: Vec<usize>,
    inverse: FlatMatrix,
    resolved: Vec<bool>,
    moved: FlatMatrix,
    information: FlatMatrix,
    gradient: Vec<f64>,
}

pub(crate) const BACKGROUND_TERMS: [&str; 5] = ["b0", "b1", "b2", "d", "f"];

pub(crate) const SHARED: [Role; 19] = [
    Role::Normalization,
    Role::TimeBackground(0),
    Role::TimeBackground(1),
    Role::TimeBackground(2),
    Role::TimeBackground(3),
    Role::RoomBackground,
    Role::T0,
    Role::FlightPath,
    Role::Pulse(0),
    Role::Pulse(1),
    Role::Pulse(2),
    Role::Pulse(3),
    Role::Pulse(4),
    Role::Pulse(5),
    Role::Pulse(6),
    Role::Pulse(7),
    Role::Pulse(8),
    Role::Pulse(9),
    Role::Pulse(10),
];

/// Bounds `α₀`, `α₁`, `β₀` and `β₁` above where the prompt term's mean delay `3/α` and the
/// storage term's added delay `1/β` are at most [`DELAY_FRACTION`] of the finest grid step at
/// every energy of the pulse's span.
///
/// Past those rates the counts no longer follow `α` or `β`. The bounds are fixed for one fit: the
/// step is the bins' span over [`MAX_POINTS`], finer than any pass's grid; the energy is the span's
/// low end, where `α₀·E^p_α` and `β₀·E^p_β` are least over their exponents' ranges. A start above a
/// bound raises it to the start.
///
/// # References
/// S. Ikeda and J. M. Carpenter, Nucl. Instrum. Methods A 239 (1985) 536, Eq. 10′: the prompt
/// term `t² e^(−αt)`, of mean delay `3/α`, and the storage term, its convolution with `e^(−βt)`.
fn pulse_rates_bounded(instrument: &mut [FitParameter], time_edges_us: &[f64], pulse: &Pulse) {
    let (Some(first), Some(last)) = (time_edges_us.first(), time_edges_us.last()) else {
        return;
    };
    let finest_us = (last - first) / MAX_POINTS as f64;
    let low_ev = pulse.energy_span_ev.0;
    if !(finest_us > 0.0 && low_ev > 0.0) {
        return;
    }
    for (names, delays) in [(["α₀", "α₁", "p_α"], 3.0), (["β₀", "β₁", "p_β"], 1.0)] {
        let [Some(rate_0), Some(rate_1), Some(power)] = names.map(|name| {
            instrument
                .iter()
                .position(|parameter| parameter.name == name)
        }) else {
            continue;
        };
        let rate = delays / (DELAY_FRACTION * finest_us);
        let exponent = &instrument[power];
        let (p_low, p_high) = if exponent.fixed {
            (exponent.value, exponent.value)
        } else {
            (exponent.lower, exponent.upper)
        };
        let least_power = low_ev.powf(p_low).min(low_ev.powf(p_high));
        for (index, bound) in [(rate_0, rate / least_power), (rate_1, rate)] {
            let parameter = &mut instrument[index];
            if !parameter.fixed && bound.is_finite() {
                parameter.upper = parameter.upper.min(bound.max(parameter.value));
            }
        }
    }
}

pub(crate) fn shared_parameters(
    measurement: &Measurement,
    calibration: &Calibration,
) -> Result<Vec<(Value, FitParameter)>, PipelineError> {
    validate_pulse_prior(calibration)?;
    let mut parameters = Vec::with_capacity(SHARED.len());
    for (value, name, range, allowed) in SHARED
        .iter()
        .filter_map(|&role| quantity(measurement, role))
    {
        parameters.push(value.parameter(name, range, &allowed)?);
    }
    let mut instrument = calibration.instrument()?;
    pulse_rates_bounded(
        &mut instrument,
        &measurement.time_edges_us,
        &calibration.pulse,
    );
    parameters.extend(instrument);
    let values = quantities(measurement, calibration)
        .filter(|(role, _)| SHARED.contains(role))
        .map(|(_, value)| *value);
    Ok(values.zip(parameters).collect())
}

fn validate_pulse_prior(calibration: &Calibration) -> Result<(), PipelineError> {
    let pulse = &calibration.pulse;
    let numbers = pulse.numbers();
    match pulse
        .prior
        .iter()
        .flat_map(|prior| &prior.numbers)
        .find(|&&n| !matches!(numbers[n], Value::Fitted(_) | Value::Within { .. }))
    {
        Some(&number) => Err(PipelineError::InvalidParameter(format!(
            "the pulse's calibration covers {}, which must be fitted, without a measurement; \
             got {:?}",
            PULSE_NUMBERS[number], numbers[number]
        ))),
        None => Ok(()),
    }
}

pub(crate) fn quantities<'a>(
    measurement: &'a Measurement,
    calibration: &'a Calibration,
) -> impl Iterator<Item = (Role, &'a Value)> {
    let shape = shape(measurement);
    let numbers = calibration.pulse.numbers();
    roles(&vec![0; shape.len()], &shape)
        .into_iter()
        .filter_map(move |role| {
            let value = match role {
                Role::T0 => &calibration.t0_us,
                Role::FlightPath => &calibration.flight_path_m,
                Role::Pulse(number) => numbers[number],
                _ => quantity(measurement, role)?.0,
            };
            Some((role, value))
        })
}

fn shape(measurement: &Measurement) -> Vec<Option<usize>> {
    measurement
        .regions
        .iter()
        .map(|region| region.material.as_ref().map(|m| m.isotopes.len()))
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Role {
    Beam { region: usize, coefficient: usize },
    Density { region: usize, isotope: usize },
    Temperature { region: usize },
    ThicknessVariance { region: usize },
    Normalization,
    Background { region: usize, term: usize },
    GammaTransmission { region: usize },
    CaptureGammas { region: usize },
    InScatter { region: usize },
    TimingOffset { region: usize },
    TimeBackground(usize),
    RoomBackground,
    SpreadShare,
    ScatterFraction,
    Filter,
    T0,
    FlightPath,
    Pulse(usize),
}

fn roles(beams: &[usize], isotopes: &[Option<usize>]) -> Vec<Role> {
    let beam = beams.iter().enumerate().flat_map(|(region, &n)| {
        (0..n).map(move |coefficient| Role::Beam {
            region,
            coefficient,
        })
    });
    let materials = isotopes
        .iter()
        .enumerate()
        .filter_map(|(region, n)| Some((region, (*n)?)))
        .flat_map(|(region, n)| {
            (0..n)
                .map(move |isotope| Role::Density { region, isotope })
                .chain([
                    Role::Temperature { region },
                    Role::ThicknessVariance { region },
                ])
        });
    let backgrounds = (0..isotopes.len())
        .flat_map(|region| (0..5).map(move |term| Role::Background { region, term }));
    let gammas = (0..isotopes.len()).map(|region| Role::GammaTransmission { region });
    let captures = (0..isotopes.len()).map(|region| Role::CaptureGammas { region });
    let scatters = (0..isotopes.len()).map(|region| Role::InScatter { region });
    let offsets = (0..isotopes.len()).map(|region| Role::TimingOffset { region });
    beam.chain(materials)
        .chain([Role::Normalization])
        .chain(backgrounds)
        .chain(gammas)
        .chain(captures)
        .chain(scatters)
        .chain(offsets)
        .chain((0..4).map(Role::TimeBackground))
        .chain([
            Role::RoomBackground,
            Role::SpreadShare,
            Role::ScatterFraction,
            Role::Filter,
            Role::T0,
            Role::FlightPath,
        ])
        .chain((0..11).map(Role::Pulse))
        .collect()
}

fn material(measurement: &Measurement, region: usize) -> &Material {
    measurement.regions[region]
        .material
        .as_ref()
        .expect("a density or temperature names a region with a material")
}

fn quantity(
    measurement: &Measurement,
    role: Role,
) -> Option<(&Value, String, RangeInclusive<f64>, String)> {
    let (t_low, t_high) = TEMPERATURE_BOUNDS_K;
    Some(match role {
        Role::Density { region, isotope } => {
            let (data, density) = &material(measurement, region).isotopes[isotope];
            (
                density,
                format!("density of {} in region {region}", data.isotope),
                0.0..=f64::INFINITY,
                "0 or more".into(),
            )
        }
        Role::Temperature { region } => (
            &material(measurement, region).temperature_k,
            format!("temperature of region {region}"),
            t_low..=t_high,
            format!("within {t_low}–{t_high} K"),
        ),
        Role::ThicknessVariance { region } => (
            &material(measurement, region).thickness_variance,
            format!("thickness variance of region {region}"),
            0.0..=f64::INFINITY,
            "0 or more".into(),
        ),
        Role::Normalization => (
            &measurement.normalization,
            "normalization".into(),
            f64::MIN_POSITIVE..=f64::INFINITY,
            "positive".into(),
        ),
        Role::Background { region, term } => (
            &measurement.regions[region].background[term],
            format!("{} of region {region}", BACKGROUND_TERMS[term]),
            if term == 4 { 0.0 } else { f64::NEG_INFINITY }..=f64::INFINITY,
            if term == 4 {
                "0 or more"
            } else {
                "of any sign"
            }
            .into(),
        ),
        Role::CaptureGammas { region } => (
            &measurement.regions[region].capture_gammas,
            format!("capture gammas of region {region}"),
            0.0..=f64::INFINITY,
            "0 or more".into(),
        ),
        Role::InScatter { region } => (
            &measurement.regions[region].in_scatter,
            format!("in-scatter of region {region}"),
            0.0..=f64::INFINITY,
            "0 or more".into(),
        ),
        Role::TimingOffset { region } => (
            &measurement.regions[region].timing_offset_us,
            format!("timing offset of region {region}"),
            f64::NEG_INFINITY..=f64::INFINITY,
            "any real number".into(),
        ),
        Role::GammaTransmission { region } => (
            &measurement.regions[region].gamma_transmission,
            format!("gamma transmission of region {region}"),
            0.0..=1.0,
            "within 0–1".into(),
        ),
        Role::TimeBackground(term) => {
            let value = &measurement.time_background[term];
            let first_bin = match measurement.time_edges_us.as_slice() {
                [first, second, ..] if second > first => Some(second - first),
                _ => None,
            };
            let (name, low, allowed) = match term {
                0 => ("C", 0.0, "0 or more".to_string()),
                1 => ("A", 0.0, "0 or more".to_string()),
                // Far below the first bin's width only A·τ shows in the counts.
                2 => match first_bin.filter(|_| !matches!(value, Value::Known(_))) {
                    Some(width) => (
                        "τ",
                        width,
                        format!("at least the first bin's width of {width} µs"),
                    ),
                    None => ("τ", f64::MIN_POSITIVE, "positive".to_string()),
                },
                _ => ("D", f64::NEG_INFINITY, "any real number".to_string()),
            };
            (
                value,
                format!("time background {name}"),
                low..=f64::INFINITY,
                allowed,
            )
        }
        Role::RoomBackground => (
            measurement
                .room_background
                .as_ref()
                .map_or(&Value::Known(0.0), |room| &room.rate),
            "room background ρ".into(),
            0.0..=f64::INFINITY,
            "0 or more".into(),
        ),
        Role::SpreadShare => (
            measurement
                .spread
                .as_ref()
                .map_or(&Value::Known(0.0), |spread| &spread.share),
            "detector spread h".into(),
            0.0..=1.0,
            "within 0–1".into(),
        ),
        Role::ScatterFraction => (
            measurement
                .environment_scatter
                .as_ref()
                .map_or(&Value::Known(0.0), |scatter| &scatter.fraction),
            "environment scatter fraction".into(),
            0.0..=1.0,
            "within 0–1".into(),
        ),
        Role::Filter => (
            measurement
                .filter
                .as_ref()
                .map_or(&Value::Known(0.0), |filter| &filter.areal_density),
            "filter areal density".into(),
            0.0..=f64::INFINITY,
            "0 or more".into(),
        ),
        Role::Beam { .. } | Role::T0 | Role::FlightPath | Role::Pulse(_) => return None,
    })
}

fn spread_checked(spread: &Spread, regions: usize) -> Result<(), PipelineError> {
    let invalid = |message: String| Err(PipelineError::InvalidParameter(message));
    let [rows, columns] = spread.grid;
    if !rows
        .checked_mul(columns)
        .is_some_and(|cells| (1..=MOST_SPREAD_CELLS).contains(&cells))
    {
        return invalid(format!(
            "the spread's {rows}×{columns} grid must hold 1 to {MOST_SPREAD_CELLS} cells"
        ));
    }
    if spread.kernel.is_empty()
        || !spread
            .kernel
            .iter()
            .all(|&(w, s)| w.is_finite() && w > 0.0 && s.is_finite() && s > 0.0)
    {
        return invalid(format!(
            "the spread kernel needs terms of finite, positive weight and length, got {:?}",
            spread.kernel
        ));
    }
    if spread.cells.len() != regions {
        return invalid(format!(
            "the spread gives the cells of {} regions for {regions} regions",
            spread.cells.len()
        ));
    }
    let mut taken = vec![false; rows * columns];
    for (r, cells) in spread.cells.iter().enumerate() {
        if cells.is_empty() {
            return invalid(format!("the spread gives region {r} no cells"));
        }
        for &[row, column] in cells {
            if row >= rows || column >= columns {
                return invalid(format!(
                    "cell [{row}, {column}] of region {r} is off the {rows}×{columns} grid"
                ));
            }
            if std::mem::replace(&mut taken[row * columns + column], true) {
                return invalid(format!("cell [{row}, {column}] is in two regions"));
            }
        }
    }
    Ok(())
}

fn in_region(region: usize, error: PipelineError) -> PipelineError {
    labelled(&format!("region {region}"), error)
}

pub(crate) fn labelled(label: &str, error: PipelineError) -> PipelineError {
    match error {
        PipelineError::InvalidParameter(message) => {
            PipelineError::InvalidParameter(format!("{label}: {message}"))
        }
        PipelineError::ShapeMismatch(message) => {
            PipelineError::ShapeMismatch(format!("{label}: {message}"))
        }
        other => other,
    }
}

fn finite(isotope: &ResonanceData) -> bool {
    isotope.awr.is_finite()
        && isotope.ranges.iter().all(|range| {
            let radii = range
                .ap_table
                .iter()
                .flat_map(|table| table.points.iter().flat_map(|&(e, r)| [e, r]));
            let external = range.r_external.iter().flat_map(|r| {
                [
                    r.j, r.e_low, r.e_up, r.r_con, r.r_lin, r.s_con, r.s_lin, r.r_quad,
                ]
            });
            let groups = range.l_groups.iter().flat_map(|group| {
                [group.awr, group.apl, group.qx].into_iter().chain(
                    group
                        .resonances
                        .iter()
                        .flat_map(|r| [r.energy, r.j, r.gn, r.gg, r.gfa, r.gfb]),
                )
            });
            let rml = range.r_matrix_limited.iter().flat_map(rml_values);
            [
                range.energy_low,
                range.energy_high,
                range.target_spin,
                range.scattering_radius,
            ]
            .into_iter()
            .chain(radii)
            .chain(external)
            .chain(groups)
            .chain(rml)
            .all(f64::is_finite)
        })
}

/// Every floating-point parameter of an LRF=7 range.
fn rml_values(rml: &RmlRange) -> impl Iterator<Item = f64> + '_ {
    let pairs = rml.pairs.iter().flat_map(|p| {
        [
            p.mass_a, p.mass_b, p.charge_a, p.charge_b, p.spin_a, p.spin_b, p.q_value,
        ]
    });
    let groups = rml.spin_groups.iter().flat_map(|g| {
        let channels = g
            .channels
            .iter()
            .flat_map(|c| [c.channel_spin, c.boundary, c.radius_phase, c.radius_true]);
        let levels = g
            .resonances
            .iter()
            .flat_map(|r| std::iter::once(r.energy).chain(r.widths.iter().copied()));
        let background = g.background.iter().flat_map(|b| {
            [
                b.e_down, b.e_up, b.r_con, b.r_lin, b.r_quad, b.s_con, b.s_lin,
            ]
        });
        std::iter::once(g.j)
            .chain(channels)
            .chain(levels)
            .chain(background)
    });
    pairs.chain(groups)
}

struct Lines<'a> {
    region: usize,
    isotopes: &'a [(ResonanceData, Value)],
    dopplers: Vec<DopplerParams>,
    reach_k: f64,
    lattice: Option<&'a PhononSpectrum>,
    scatters: bool,
}

struct Layout {
    roles: Vec<Role>,
    regions: Vec<Place>,
    quantities: usize,
    normalization: usize,
    time_background: usize,
    room_background: usize,
    spread: usize,
    environment: usize,
    filter: usize,
    t0: usize,
    flight_path: usize,
    pulse: usize,
    storage_span: Option<(f64, f64)>,
}

struct Place {
    beam: Range<usize>,
    densities: Range<usize>,
    temperature: Option<usize>,
    thickness: Option<usize>,
    background: usize,
    gamma: usize,
    capture: usize,
    capture_on: bool,
    scatter: usize,
    scatter_on: bool,
    offset: usize,
    pixels: f64,
}

impl Layout {
    /// Each region's `t0 + δt`.
    fn starts(&self, params: &[f64]) -> Vec<f64> {
        self.regions
            .iter()
            .map(|place| params[self.t0] + params[place.offset])
            .collect()
    }

    fn new(roles: Vec<Role>, pixels: &[f64], switches: &[[bool; 2]]) -> Self {
        let at = |wanted: Role| {
            roles
                .iter()
                .position(|&role| role == wanted)
                .expect("every region has a background and the instrument its numbers")
        };
        let span = |of: &dyn Fn(Role) -> bool| {
            let first = roles.iter().position(|&role| of(role));
            let last = roles.iter().rposition(|&role| of(role));
            first
                .zip(last)
                .map_or(0..0, |(first, last)| first..last + 1)
        };
        let places = (0..pixels.len())
            .map(|r| Place {
                beam: span(&|role| matches!(role, Role::Beam { region, .. } if region == r)),
                densities: span(
                    &|role| matches!(role, Role::Density { region, .. } if region == r),
                ),
                temperature: roles
                    .iter()
                    .position(|&role| role == Role::Temperature { region: r }),
                thickness: roles
                    .iter()
                    .position(|&role| role == Role::ThicknessVariance { region: r }),
                background: at(Role::Background { region: r, term: 0 }),
                gamma: at(Role::GammaTransmission { region: r }),
                capture: at(Role::CaptureGammas { region: r }),
                capture_on: switches[r][0],
                scatter: at(Role::InScatter { region: r }),
                scatter_on: switches[r][1],
                offset: at(Role::TimingOffset { region: r }),
                pixels: pixels[r],
            })
            .collect();
        Self {
            quantities: roles
                .iter()
                .position(|role| !matches!(role, Role::Beam { .. }))
                .expect("the instrument's numbers follow the beams"),
            normalization: at(Role::Normalization),
            time_background: at(Role::TimeBackground(0)),
            room_background: at(Role::RoomBackground),
            spread: at(Role::SpreadShare),
            environment: at(Role::ScatterFraction),
            filter: at(Role::Filter),
            t0: at(Role::T0),
            flight_path: at(Role::FlightPath),
            pulse: at(Role::Pulse(0)),
            storage_span: None,
            regions: places,
            roles,
        }
    }
}

struct RegionsModel {
    grid: Arc<FlightTimeGrid>,
    bins: Vec<(f64, f64)>,
    splines: Vec<BeamSpline>,
    beam_origin_us: f64,
    absorbers: Vec<Absorber>,
    energies: Vec<f64>,
    flight_energies: Vec<f64>,
    shapes: [Vec<f64>; 3],
    charge_ratio: f64,
    frames: [f64; 2],
    layout: Arc<Layout>,
    clocks: RefCell<Option<Clocks>>,
    mixing: Option<Arc<Vec<Vec<f64>>>>,
    scattered: Option<Arc<Furnace>>,
    filter: Option<Vec<f64>>,
}

/// One [`Scale`] for each distinct `t0 + δt` of the regions, and each
/// region's beam basis and its slope at the grid's points.
struct Clocks {
    scales: Vec<Scale>,
    of_region: Vec<usize>,
    basis: Vec<Vec<[(usize, f64); 5]>>,
    basis_slope: Vec<Vec<[(usize, f64); 5]>>,
    offset: Vec<Vec<f64>>,
    offset_slope: Vec<Vec<f64>>,
}

impl Clocks {
    fn of(&self, region: usize) -> &Scale {
        &self.scales[self.of_region[region]]
    }
}

struct Absorber {
    isotopes: Arc<[ResonanceData]>,
    lattice: Option<PhononSpectrum>,
    cross_sections: [RefCell<Option<CrossSections>>; 3],
}

/// `channel` of `isotope` at `energies` broadened at `temperature_k` by
/// `lattice`, or by the free gas without one.
fn broadened(
    energies: &[f64],
    isotope: &ResonanceData,
    temperature_k: f64,
    channel: Channel,
    lattice: Option<&PhononSpectrum>,
) -> Result<TierOneBroadening, String> {
    match lattice {
        Some(spectrum) => broaden_in_lattice(energies, isotope, temperature_k, spectrum, channel)
            .map_err(|e| e.to_string()),
        None => broaden_with_budget(
            energies,
            isotope,
            temperature_k,
            channel,
            QuadratureBudget::default(),
        )
        .map_err(|e| e.to_string()),
    }
}

const CHANNELS: [Channel; 3] = [Channel::Total, Channel::Capture, Channel::Elastic];
const TOTAL: usize = 0;
const CAPTURE: usize = 1;
const ELASTIC: usize = 2;

struct Beams {
    open: Vec<f64>,
    normalized: Vec<f64>,
    sample: Vec<f64>,
    per_depth: Vec<f64>,
    per_variance: Vec<f64>,
    capture: Option<Captured>,
    scatter: Option<Scattered>,
}

/// The capture gammas' counts per grid point before the pulse, as slopes:
/// in `ε`, in the optical depth through the interacting fraction, per unit
/// capture cross section, and in the thickness variance.
struct Captured {
    per_efficiency: Vec<f64>,
    per_depth: Vec<f64>,
    share: Vec<f64>,
    per_variance: Vec<f64>,
}

/// The in-scatter's counts per grid point before the pulse per unit `Ω`, and
/// each isotope's share leaving through the back face with its slopes.
struct Scattered {
    per_acceptance: Vec<f64>,
    shares: Vec<ForwardYield>,
}

struct CrossSections {
    temperature_k: f64,
    values: Vec<Vec<f64>>,
    slopes: Vec<Vec<f64>>,
}

struct Scale {
    t0_us: f64,
    flight_path_m: f64,
    pulse: IkedaCarpenterParams,
    rows: Rows,
}

impl Clocks {
    /// The clocks `scales`, region `r` on `scales[of_region[r]]`, with each
    /// region's beam `splines[r]` read at the arrival times of its own.
    fn new(
        scales: Vec<Scale>,
        of_region: Vec<usize>,
        grid: &FlightTimeGrid,
        splines: &[BeamSpline],
        beam_origin_us: f64,
    ) -> Self {
        let abscissae: Vec<Vec<f64>> = (of_region.iter())
            .map(|&group| {
                let scale = &scales[group];
                let (shift, stretch) = (
                    scale.t0_us - beam_origin_us,
                    scale.flight_path_m / grid.flight_path_m(),
                );
                (grid.flight_times_us().iter())
                    .map(|u| shift + stretch * u)
                    .collect()
            })
            .collect();
        let read = |at: &dyn Fn(&BeamSpline, f64) -> f64| -> Vec<Vec<f64>> {
            (splines.iter().zip(&abscissae))
                .map(|(spline, times)| times.iter().map(|&a| at(spline, a)).collect())
                .collect()
        };
        let (basis, basis_slope) = splines
            .iter()
            .zip(&abscissae)
            .map(|(spline, times)| {
                let basis: Vec<_> = times.iter().map(|&a| spline.basis(a)).collect();
                let slope: Vec<_> = times.iter().map(|&a| spline.basis_slope(a)).collect();
                (basis, slope)
            })
            .unzip();
        Self {
            offset: read(&|spline, a| spline.log_offset(a)),
            offset_slope: read(&|spline, a| spline.log_offset_slope(a)),
            scales,
            of_region,
            basis,
            basis_slope,
        }
    }
}

fn predicted(rows: &Rows, values: &[f64]) -> Result<Vec<f64>, FittingError> {
    rows.predict(values)
        .map_err(|e| FittingError::EvaluationFailed(e.to_string()))
}

pub(crate) fn starts_and_widths_us(time_edges_us: &[f64]) -> Vec<(f64, f64)> {
    time_edges_us
        .windows(2)
        .map(|edges| (edges[0] - time_edges_us[0], edges[1] - edges[0]))
        .collect()
}

/// The span `W` of bins given as starts from the first edge and widths, in µs.
pub(crate) fn span_us(starts_and_widths_us: &[(f64, f64)]) -> f64 {
    starts_and_widths_us
        .last()
        .map_or(1.0, |&(start, width)| start + width)
}

/// The time background's counts per pixel in each bin and their slopes in
/// `[C, A, τ, D]`, the linear term rising by `D` over `span_us`.
pub(crate) fn time_counts_per_pixel(
    starts_and_widths_us: &[(f64, f64)],
    [c, a, tau, d]: [f64; 4],
    span_us: f64,
) -> (Vec<f64>, [Vec<f64>; 4]) {
    let bins = starts_and_widths_us.len();
    let mut counts = Vec::with_capacity(bins);
    let mut slopes: [Vec<f64>; 4] = std::array::from_fn(|_| Vec::with_capacity(bins));
    for &(start, width) in starts_and_widths_us {
        let decay = (-start / tau).exp();
        let after = (-(start + width) / tau).exp();
        let fraction = -(-width / tau).exp_m1();
        let integral = decay * (tau * fraction);
        let ramp = width * (start + 0.5 * width) / span_us;
        counts.push(c * width + a * integral + d * ramp);
        slopes[0].push(width);
        slopes[1].push(integral);
        slopes[2].push(a * (decay * fraction + (decay * start * fraction - after * width) / tau));
        slopes[3].push(ramp);
    }
    (counts, slopes)
}

impl RegionsModel {
    fn new(
        grid: &Arc<FlightTimeGrid>,
        beams: &[BeamSpline],
        isotopes: &[Arc<[ResonanceData]>],
        (charge_ratio, frames): (f64, [f64; 2]),
        beam_origin_us: f64,
        layout: &Arc<Layout>,
    ) -> Self {
        let flight_energies = grid.energies_ev();
        let mut energies = flight_energies.clone();
        let shapes = [
            vec![1.0; energies.len()],
            energies.iter().map(|e| 1.0 / e.sqrt()).collect(),
            energies.iter().map(|e| e.sqrt()).collect(),
        ];
        energies.reverse();
        Self {
            grid: Arc::clone(grid),
            bins: starts_and_widths_us(grid.time_edges_us()),
            splines: beams.to_vec(),
            beam_origin_us,
            absorbers: isotopes
                .iter()
                .map(|isotopes| Absorber {
                    isotopes: Arc::clone(isotopes),
                    lattice: None,
                    cross_sections: [RefCell::new(None), RefCell::new(None), RefCell::new(None)],
                })
                .collect(),
            energies,
            flight_energies,
            shapes,
            charge_ratio,
            frames,
            layout: Arc::clone(layout),
            clocks: RefCell::new(Some(Clocks::new(
                vec![Scale {
                    t0_us: grid.t0_us(),
                    flight_path_m: grid.flight_path_m(),
                    pulse: grid.pulse().params().clone(),
                    rows: grid.rows().clone(),
                }],
                vec![0; layout.regions.len()],
                grid,
                beams,
                beam_origin_us,
            ))),
            mixing: None,
            scattered: None,
            filter: None,
        }
    }

    /// The model with the beam crossing `filter` ahead of every region.
    fn filtered(mut self, filter: Option<&Filter>) -> Result<Self, PipelineError> {
        self.filter = filter.map(|f| f.on_grid(&self.grid)).transpose()?;
        Ok(self)
    }

    /// The model with each region's material broadened by its lattice, or by
    /// the free gas without one.
    fn lattices(mut self, lattices: &[Option<PhononSpectrum>]) -> Self {
        for (absorber, lattice) in self.absorbers.iter_mut().zip(lattices) {
            absorber.lattice = lattice.clone();
        }
        self
    }

    /// The model with the spread's shares `F_rq` between the regions.
    fn spread(mut self, mixing: Option<Arc<Vec<Vec<f64>>>>) -> Self {
        self.mixing = mixing;
        self
    }

    fn environment(mut self, scattered: Option<Arc<Furnace>>) -> Self {
        self.scattered = scattered;
        self
    }

    fn at(
        &self,
        region: usize,
        temperature_k: f64,
        channel: usize,
    ) -> Result<std::cell::Ref<'_, CrossSections>, FittingError> {
        let absorber = &self.absorbers[region];
        let current = absorber.cross_sections[channel]
            .borrow()
            .as_ref()
            .is_some_and(|c| c.temperature_k.to_bits() == temperature_k.to_bits());
        if !current {
            let energies = &self.energies;
            let lattice = absorber.lattice.as_ref();
            let (values, slopes) = absorber
                .isotopes
                .par_iter()
                .map(|isotope| {
                    let broadened =
                        broadened(energies, isotope, temperature_k, CHANNELS[channel], lattice)
                            .map_err(FittingError::EvaluationFailed)?;
                    let (mut sigma, mut slope) = (broadened.values, broadened.derivatives);
                    sigma.reverse();
                    slope.reverse();
                    Ok((sigma, slope))
                })
                .collect::<Result<Vec<_>, FittingError>>()?
                .into_iter()
                .unzip();
            *absorber.cross_sections[channel].borrow_mut() = Some(CrossSections {
                temperature_k,
                values,
                slopes,
            });
        }
        Ok(std::cell::Ref::map(
            absorber.cross_sections[channel].borrow(),
            |c| c.as_ref().expect("computed above"),
        ))
    }

    fn clocks(&self, params: &[f64]) -> Result<std::cell::Ref<'_, Clocks>, FittingError> {
        let starts = self.layout.starts(params);
        let flight_path_m = params[self.layout.flight_path];
        // A beam is a spline in the logarithm of the time after its origin.
        let earliest_us = flight_path_m / self.grid.flight_path_m() * self.grid.range_us().0;
        if let Some(start) = (starts.iter()).find(|&&s| s + earliest_us <= self.beam_origin_us) {
            return Err(FittingError::EvaluationFailed(format!(
                "with t0 and a region's timing offset {start} µs and the flight path \
                 {flight_path_m} m, the beam is read at {} µs on the edges' clock, at or before \
                 its origin {} µs",
                start + earliest_us,
                self.beam_origin_us
            )));
        }
        let pulse = laws(&params[self.layout.pulse..], self.layout.storage_span);
        let at = |scale: &Scale, t0_us: f64| {
            (scale.t0_us.to_bits(), scale.flight_path_m.to_bits())
                == (t0_us.to_bits(), flight_path_m.to_bits())
                && scale.pulse == pulse
        };
        let current = self.clocks.borrow().as_ref().is_some_and(|clocks| {
            starts
                .iter()
                .enumerate()
                .all(|(r, &start)| at(clocks.of(r), start))
        });
        if !current {
            let mut scales: Vec<Scale> = Vec::new();
            let mut of_region = Vec::with_capacity(starts.len());
            for start in starts {
                if let Some(group) = scales.iter().position(|scale| at(scale, start)) {
                    of_region.push(group);
                    continue;
                }
                let rows = self
                    .grid
                    .rows_at(start, flight_path_m, &pulse)
                    .map_err(|e| FittingError::EvaluationFailed(e.to_string()))?;
                of_region.push(scales.len());
                scales.push(Scale {
                    t0_us: start,
                    flight_path_m,
                    pulse: pulse.clone(),
                    rows,
                });
            }
            *self.clocks.borrow_mut() = Some(Clocks::new(
                scales,
                of_region,
                &self.grid,
                &self.splines,
                self.beam_origin_us,
            ));
        }
        Ok(std::cell::Ref::map(self.clocks.borrow(), |c| {
            c.as_ref().expect("computed above")
        }))
    }

    fn beams(&self, params: &[f64], clocks: &Clocks, region: usize) -> Result<Beams, FittingError> {
        let place = &self.layout.regions[region];
        let densities = &params[place.densities.clone()];
        let sigma = place
            .temperature
            .map(|t| self.at(region, params[t], TOTAL))
            .transpose()?;
        let mut open: Vec<f64> = combined(&clocks.basis[region], &params[place.beam.clone()])
            .into_iter()
            .zip(&clocks.offset[region])
            .map(|(carried, offset)| (carried + offset).exp())
            .collect();
        if let Some(sigma) = &self.filter {
            let density = params[self.layout.filter];
            for (phi, s) in open.iter_mut().zip(sigma) {
                *phi *= (-density * s).exp();
            }
        }
        let normalized: Vec<f64> = open
            .iter()
            .map(|phi| self.charge_ratio * params[self.layout.normalization] * phi)
            .collect();
        let terms = &params[place.background..place.background + 5];
        let exponential = self.exponential(terms[4]);
        let variance = place.thickness.map_or(0.0, |v| params[v]);
        let capture_sigma = match place.temperature {
            Some(t) if place.capture_on => Some(self.at(region, params[t], CAPTURE)?),
            _ => None,
        };
        let efficiency = params[place.capture];
        let n = normalized.len();
        let depths: Vec<f64> = (0..n)
            .map(|j| {
                sigma
                    .iter()
                    .flat_map(|sigma| densities.iter().zip(&sigma.values))
                    .map(|(n, sigma)| n * sigma[j])
                    .sum()
            })
            .collect();
        let elastic = match place.temperature {
            Some(t) if place.scatter_on => Some(self.at(region, params[t], ELASTIC)?),
            _ => None,
        };
        let acceptance = params[place.scatter];
        let mut scatter = elastic
            .as_ref()
            .map(|_| {
                Ok::<_, FittingError>(Scattered {
                    per_acceptance: Vec::with_capacity(n),
                    shares: self.absorbers[region]
                        .isotopes
                        .iter()
                        .map(|isotope| {
                            forward_yield(&self.flight_energies, &depths, isotope.awr)
                                .map_err(|e| FittingError::EvaluationFailed(e.to_string()))
                        })
                        .collect::<Result<_, _>>()?,
                })
            })
            .transpose()?;
        let (mut sample, mut per_depth, mut per_variance) = (
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
        );
        let mut capture = capture_sigma.as_ref().map(|_| Captured {
            per_efficiency: Vec::with_capacity(n),
            per_depth: Vec::with_capacity(n),
            share: Vec::with_capacity(n),
            per_variance: Vec::with_capacity(n),
        });
        for (j, beam) in normalized.iter().enumerate() {
            let depth = depths[j];
            let mut captured = 0.0;
            if let (Some(capture), Some(capture_sigma)) = (capture.as_mut(), &capture_sigma) {
                let absorbing: f64 = densities
                    .iter()
                    .zip(&capture_sigma.values)
                    .map(|(n, sigma)| n * sigma[j])
                    .sum();
                let (fraction, along_depth, along_variance) =
                    interacting_per_depth(depth, variance);
                captured = efficiency * absorbing * fraction;
                capture.per_efficiency.push(beam * absorbing * fraction);
                capture
                    .per_depth
                    .push(beam * efficiency * absorbing * along_depth);
                capture.share.push(beam * efficiency * fraction);
                capture
                    .per_variance
                    .push(beam * efficiency * absorbing * along_variance);
            }
            let background: f64 = terms
                .iter()
                .zip(&self.shapes)
                .map(|(b, g)| b * g[j])
                .sum::<f64>()
                + terms[3] * exponential[j];
            let mut scattered = 0.0;
            if let (Some(scatter), Some(elastic)) = (scatter.as_mut(), &elastic) {
                let per_acceptance: f64 = densities
                    .iter()
                    .zip(&elastic.values)
                    .zip(&scatter.shares)
                    .map(|((n, sigma), share)| n * sigma[j] * share.share[j])
                    .sum();
                scattered = acceptance * per_acceptance;
                scatter.per_acceptance.push(beam * per_acceptance);
            }
            let (transmission, along_depth, along_variance) = uneven_transmission(depth, variance);
            sample.push(beam * (transmission + background + captured + scattered));
            per_depth.push(beam * along_depth);
            per_variance.push(beam * along_variance);
        }
        Ok(Beams {
            open,
            normalized,
            sample,
            per_depth,
            per_variance,
            capture,
            scatter,
        })
    }

    /// The slope of the counts of every bin of both runs of every region, in
    /// one resonance parameter of region `region`'s isotope `isotope`, from the
    /// isotope's data with the parameter moved by `+h` and by `−h`.
    fn resonance_slope(
        &self,
        params: &[f64],
        region: usize,
        isotope: usize,
        [up, down]: [&ResonanceData; 2],
        h: f64,
    ) -> Result<Vec<f64>, PipelineError> {
        let total = self.arriving_resonance_slope(params, region, isotope, [up, down], h)?;
        if let Some(shares) = &self.mixing {
            return Ok(mixed(shares, params[self.layout.spread], &total));
        }
        let Some(furnace) = &self.scattered else {
            return Ok(total);
        };
        let local = if furnace.local_photons {
            self.arriving_resonance_slope(
                &self.without_photons(params),
                region,
                isotope,
                [up, down],
                h,
            )?
        } else {
            total.clone()
        };
        Ok(add_scaled(
            total,
            params[self.layout.environment],
            furnace.change(&local, true, &self.layout.regions),
        ))
    }

    fn arriving_resonance_slope(
        &self,
        params: &[f64],
        region: usize,
        isotope: usize,
        [up, down]: [&ResonanceData; 2],
        h: f64,
    ) -> Result<Vec<f64>, PipelineError> {
        let place = &self.layout.regions[region];
        let temperature = params[place.temperature.expect("a material")];
        let density = params[place.densities.start + isotope];
        let clocks = self.clocks(params)?;
        let scale = clocks.of(region);
        let beams = self.beams(params, &clocks, region)?;
        let slope = |channel| -> Result<Vec<f64>, PipelineError> {
            let lattice = self.absorbers[region].lattice.as_ref();
            let sigma = |data| {
                broadened(&self.energies, data, temperature, channel, lattice)
                    .map(|b| b.values)
                    .map_err(|e| PipelineError::Fitting(FittingError::EvaluationFailed(e)))
            };
            let (up, down) = (sigma(up)?, sigma(down)?);
            Ok(up
                .iter()
                .zip(&down)
                .rev()
                .map(|(u, d)| density * (u - d) / (2.0 * h))
                .collect())
        };
        let total = slope(Channel::Total)?;
        let mut column: Vec<f64> = total
            .iter()
            .zip(&beams.per_depth)
            .map(|(s, t)| -t * s)
            .collect();
        if let Some(capture) = &beams.capture {
            let captured = slope(Channel::Capture)?;
            for (j, c) in column.iter_mut().enumerate() {
                *c += capture.per_depth[j] * total[j] + capture.share[j] * captured[j];
            }
        }
        if let Some(scatter) = &beams.scatter {
            let scattered = slope(Channel::Elastic)?;
            let elastic = self.at(region, temperature, ELASTIC)?;
            let densities = &params[place.densities.clone()];
            for (j, c) in column.iter_mut().enumerate() {
                let mut through = scattered[j] * scatter.shares[isotope].share[j];
                for (m, share) in scatter.shares.iter().enumerate() {
                    let entry = share.per_entry[j] * total[j]
                        + share.per_exit[j]
                            .iter()
                            .map(|&(l, w)| w * total[l])
                            .sum::<f64>();
                    through += densities[m] * elastic.values[m][j] * entry;
                }
                *c += beams.normalized[j] * params[place.scatter] * through;
            }
        }
        let folded = predicted(&scale.rows, &column)?;
        let bins = folded.len();
        let mut arriving = vec![0.0; 2 * bins * self.layout.regions.len()];
        arriving[(2 * region + 1) * bins..(2 * region + 2) * bins].copy_from_slice(&folded);
        Ok(arriving)
    }

    /// The time background per pixel that `region` records, and its slopes
    /// in `[C, A, τ, D]`.
    fn time_background(&self, params: &[f64], region: usize) -> (Vec<f64>, [Vec<f64>; 4]) {
        let at = self.layout.time_background;
        let bins = late(&self.bins, params[self.layout.regions[region].offset]);
        let terms = [params[at], params[at + 1], params[at + 2], params[at + 3]];
        time_counts_per_pixel(&bins, terms, span_us(&self.bins))
    }

    fn exponential(&self, f: f64) -> Vec<f64> {
        self.shapes[1]
            .iter()
            .map(|root| (-f * root).exp())
            .collect()
    }

    fn room_per_pixel(&self) -> [Vec<f64>; 2] {
        self.frames
            .map(|frames| self.bins.iter().map(|(_, width)| frames * width).collect())
    }

    fn sample_time_scale(&self, params: &[f64], region: usize) -> f64 {
        let place = &self.layout.regions[region];
        self.charge_ratio * params[self.layout.normalization] * params[place.gamma] * place.pixels
    }
}

impl RegionsModel {
    fn arriving(&self, params: &[f64], check_neutrons: bool) -> Result<Vec<f64>, FittingError> {
        let clocks = self.clocks(params)?;
        let [open_room, sample_room] = self.room_per_pixel();
        let rate = params[self.layout.room_background];
        if check_neutrons
            && let Some(NeutronSource::Measured(mean)) = self.scattered.as_ref().map(|f| &f.source)
            && let Some(k) = mean
                .iter()
                .zip(open_room.iter().chain(&sample_room))
                .position(|(m, exposure)| {
                    let neutrons = m - rate * exposure;
                    !neutrons.is_finite() || neutrons < 0.0
                })
        {
            let (run, bin) = (["open", "sample"][k / open_room.len()], k % open_room.len());
            return Err(FittingError::EvaluationFailed(format!(
                "invalid detector neutron counts after room subtraction in {run} bin {bin}"
            )));
        }
        let mut counts = Vec::new();
        for region in 0..self.absorbers.len() {
            let scale = clocks.of(region);
            let (background, _) = self.time_background(params, region);
            let Beams { open, sample, .. } = self.beams(params, &clocks, region)?;
            let pixels = self.layout.regions[region].pixels;
            let sample_scale = self.sample_time_scale(params, region);
            let open = predicted(&scale.rows, &open)?;
            let sample = predicted(&scale.rows, &sample)?;
            if check_neutrons {
                for (run, folded) in [("open", &open), ("sample", &sample)] {
                    if let Some(bin) = folded.iter().position(|v| !v.is_finite() || *v < 0.0) {
                        return Err(FittingError::EvaluationFailed(format!(
                            "invalid local neutron counts in region {region}, {run} bin {bin}"
                        )));
                    }
                }
            }
            counts.extend(
                open.iter()
                    .zip(&background)
                    .zip(&open_room)
                    .map(|((c, g), f)| c + pixels * (g + rate * f)),
            );
            counts.extend(
                sample
                    .iter()
                    .zip(&background)
                    .zip(&sample_room)
                    .map(|((c, g), f)| c + sample_scale * g + pixels * rate * f),
            );
        }
        Ok(counts)
    }
}

/// The counts each region records, `(1 − h)·μ_r + h·Σ_q F_rq·μ_q` in every
/// bin of both runs, from the counts `μ` arriving in the regions' blocks in
/// turn.
fn mixed(shares: &[Vec<f64>], h: f64, arriving: &[f64]) -> Vec<f64> {
    let block = arriving.len() / shares.len();
    (0..arriving.len())
        .map(|i| {
            let (r, k) = (i / block, i % block);
            (1.0 - h) * arriving[i]
                + h * shares[r]
                    .iter()
                    .enumerate()
                    .map(|(q, f)| f * arriving[q * block + k])
                    .sum::<f64>()
        })
        .collect()
}

fn add_scaled(mut total: Vec<f64>, scale: f64, delta: Vec<f64>) -> Vec<f64> {
    for (v, d) in total.iter_mut().zip(delta) {
        *v += scale * d;
    }
    total
}

impl RegionsModel {
    fn without_photons(&self, params: &[f64]) -> Vec<f64> {
        let mut values = params.to_vec();
        for (role, value) in self.layout.roles.iter().zip(&mut values) {
            if role.photon_amplitude() {
                *value = 0.0;
            }
        }
        values
    }
}

impl Role {
    fn photon_amplitude(&self) -> bool {
        matches!(
            self,
            Role::TimeBackground(0 | 1 | 3) | Role::CaptureGammas { .. }
        )
    }
}

impl FitModel for RegionsModel {
    /// The counts each region records; under a spread or an environment
    /// scatter, a bin whose arriving counts are negative or not a number
    /// records them instead.
    fn evaluate(&self, params: &[f64]) -> Result<Vec<f64>, FittingError> {
        let arriving = self.arriving(
            params,
            self.scattered.as_ref().is_some_and(|f| !f.local_photons),
        )?;
        let mut recorded = match (&self.mixing, &self.scattered) {
            (Some(shares), _) => mixed(shares, params[self.layout.spread], &arriving),
            (None, Some(furnace)) => {
                let local = if furnace.local_photons {
                    self.arriving(&self.without_photons(params), true)?
                } else {
                    arriving.clone()
                };
                add_scaled(
                    arriving.clone(),
                    params[self.layout.environment],
                    furnace.change(&local, false, &self.layout.regions),
                )
            }
            (None, None) => return Ok(arriving),
        };
        for (recorded, &arrived) in recorded.iter_mut().zip(&arriving) {
            if arrived.is_nan() || arrived < 0.0 {
                *recorded = arrived;
            }
        }
        Ok(recorded)
    }

    fn analytical_jacobian(
        &self,
        params: &[f64],
        free_param_indices: &[usize],
        y_current: &[f64],
    ) -> Option<FlatMatrix> {
        let mut jacobian = self.arrival_jacobian(params, free_param_indices, y_current)?;
        let Some(furnace) = &self.scattered else {
            if let Some(shares) = &self.mixing {
                let arriving = self.arriving(params, false).ok()?;
                for (col, &index) in free_param_indices.iter().enumerate() {
                    let values = if index == self.layout.spread {
                        mixed(shares, 1.0, &arriving)
                            .iter()
                            .zip(&arriving)
                            .map(|(m, a)| m - a)
                            .collect()
                    } else {
                        let slope: Vec<_> =
                            (0..y_current.len()).map(|i| jacobian.get(i, col)).collect();
                        mixed(shares, params[self.layout.spread], &slope)
                    };
                    for (i, v) in values.into_iter().enumerate() {
                        *jacobian.get_mut(i, col) = v;
                    }
                }
            }
            return Some(jacobian);
        };
        let local_params = furnace.local_photons.then(|| self.without_photons(params));
        let local_jacobian = if let Some(p) = &local_params {
            Some(self.arrival_jacobian(p, free_param_indices, y_current)?)
        } else {
            None
        };
        for (col, &index) in free_param_indices.iter().enumerate() {
            let delta = if index == self.layout.environment {
                let local = self
                    .arriving(local_params.as_deref().unwrap_or(params), true)
                    .ok()?;
                furnace.change(&local, false, &self.layout.regions)
            } else {
                if self.layout.roles[index].photon_amplitude() {
                    continue;
                }
                let source = local_jacobian.as_ref().unwrap_or(&jacobian);
                let local: Vec<_> = (0..y_current.len()).map(|i| source.get(i, col)).collect();
                furnace
                    .change(&local, true, &self.layout.regions)
                    .into_iter()
                    .map(|v| v * params[self.layout.environment])
                    .collect()
            };
            for (i, d) in delta.into_iter().enumerate() {
                *jacobian.get_mut(i, col) += d;
            }
        }
        Some(jacobian)
    }
}

impl RegionsModel {
    fn arrival_jacobian(
        &self,
        params: &[f64],
        free_param_indices: &[usize],
        y_current: &[f64],
    ) -> Option<FlatMatrix> {
        let layout = &*self.layout;
        let flight_path_m = params[layout.flight_path];
        let clocks = self.clocks(params).ok()?;
        let regions = self.absorbers.len();
        let beams: Vec<Beams> = (0..regions)
            .map(|region| self.beams(params, &clocks, region))
            .collect::<Result<_, _>>()
            .ok()?;
        let bins = y_current.len() / (2 * regions);
        let (open_rows, sample_rows) = (|r: usize| 2 * r * bins, |r: usize| (2 * r + 1) * bins);
        let counts = |r: usize, values: &[f64]| predicted(&clocks.of(r).rows, values).ok();
        let times = |beam: &[f64], slope: &[f64]| -> Vec<f64> {
            beam.iter().zip(slope).map(|(b, s)| b * s).collect()
        };
        let ones = vec![1.0; self.energies.len()];
        let root_energy = &self.shapes[2];
        let constant = || [ones.clone(), vec![0.0; ones.len()]];
        let [low, high] = self.layout.storage_span.map_or_else(constant, |span| {
            let [first, last] = [span.0, span.1].map(f64::sqrt);
            let share: Vec<f64> = root_energy
                .iter()
                .map(|root| (root - first) / (last - first))
                .collect();
            [share.iter().map(|s| 1.0 - s).collect(), share]
        });
        // ∂(a0·E^p + a1)/∂a0 = E^p and ∂/∂p = a0·E^p·ln E.
        let power = |a0: f64, exponent: f64| -> [Vec<f64>; 2] {
            let unit = EnergyLaw::PowerE {
                a0: 1.0,
                a1: 0.0,
                exponent,
            };
            let power: Vec<f64> = self.flight_energies.iter().map(|&e| unit.eval(e)).collect();
            let slope = power
                .iter()
                .zip(&self.flight_energies)
                .map(|(power, e)| a0 * power * e.ln())
                .collect();
            [power, slope]
        };
        let numbers = &params[layout.pulse..];
        let [alpha_power, alpha_exponent] = power(numbers[0], numbers[9]);
        let [beta_power, beta_exponent] = power(numbers[2], numbers[10]);
        let pulse_columns: [(usize, &[f64]); 11] = [
            (0, &alpha_power),
            (0, &ones),
            (1, &beta_power),
            (1, &ones),
            (2, &low),
            (3, &ones),
            (2, &high),
            (4, &ones),
            (5, &ones),
            (0, &alpha_exponent),
            (1, &beta_exponent),
        ];
        // Project each requested derivative while its point block is resident.
        // Store bin vectors by original free-column position and detector row.
        struct SlopeInput {
            column: usize,
            row: usize,
            values: Vec<f64>,
        }
        fn project<const N: usize>(
            requests: [Vec<SlopeInput>; N],
            evaluate: impl FnOnce([&[&[f64]]; N]) -> Result<[Vec<Vec<f64>>; N], FlightTimeGridError>,
            columns: &mut [BTreeMap<usize, Vec<f64>>],
        ) -> Option<()> {
            if requests.iter().all(Vec::is_empty) {
                return Some(());
            }
            let inputs = requests.each_ref().map(|channel| {
                channel
                    .iter()
                    .map(|r| r.values.as_slice())
                    .collect::<Vec<_>>()
            });
            let outputs = evaluate(inputs.each_ref().map(Vec::as_slice)).ok()?;
            for (channel, outputs) in requests.into_iter().zip(outputs) {
                for (request, values) in channel.into_iter().zip(outputs) {
                    columns[request.column].insert(request.row, values);
                }
            }
            Some(())
        }
        let mut projected: Vec<BTreeMap<usize, Vec<f64>>> = (0..free_param_indices.len())
            .map(|_| BTreeMap::new())
            .collect();
        let path_reach: Vec<_> = self
            .grid
            .flight_times_us()
            .iter()
            .map(|u| u / self.grid.flight_path_m())
            .collect();
        for (group, scale) in clocks.scales.iter().enumerate() {
            let mut pulse: [Vec<SlopeInput>; 4] = std::array::from_fn(|_| Vec::new());
            let mut tail: [Vec<SlopeInput>; 2] = std::array::from_fn(|_| Vec::new());
            let mut arrival = [Vec::new()];
            for (column, &index) in free_param_indices.iter().enumerate() {
                let role = &layout.roles[index];
                let (channel, weight) = match *role {
                    Role::Pulse(number) => {
                        let (law, weight) = pulse_columns[number];
                        (
                            if law < 4 {
                                &mut pulse[law]
                            } else {
                                &mut tail[law - 4]
                            },
                            weight,
                        )
                    }
                    Role::FlightPath => (&mut arrival[0], path_reach.as_slice()),
                    Role::T0 | Role::TimingOffset { .. } => (&mut arrival[0], ones.as_slice()),
                    _ => continue,
                };
                for (r, region) in beams.iter().enumerate() {
                    if clocks.of_region[r] != group
                        || matches!(*role, Role::TimingOffset { region } if region != r)
                    {
                        continue;
                    }
                    for (row, beam) in [
                        (open_rows(r), &region.open),
                        (sample_rows(r), &region.sample),
                    ] {
                        channel.push(SlopeInput {
                            column,
                            row,
                            values: times(beam, weight),
                        });
                    }
                }
            }
            if !arrival[0].is_empty() && pulse.iter().any(|channel| !channel.is_empty()) {
                let ([timing], [a, b, c, d]) = (arrival, pulse);
                arrival = [Vec::new()];
                pulse = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
                project(
                    [timing, a, b, c, d],
                    |inputs| {
                        self.grid.project_instrument_slopes_at(
                            scale.t0_us,
                            flight_path_m,
                            &scale.pulse,
                            inputs,
                        )
                    },
                    &mut projected,
                )?;
            }
            project(
                pulse,
                |inputs| {
                    self.grid.project_pulse_slopes_at(
                        scale.t0_us,
                        flight_path_m,
                        &scale.pulse,
                        inputs,
                    )
                },
                &mut projected,
            )?;
            project(
                tail,
                |inputs| {
                    self.grid.project_tail_slopes_at(
                        scale.t0_us,
                        flight_path_m,
                        &scale.pulse,
                        inputs,
                    )
                },
                &mut projected,
            )?;
            project(
                arrival,
                |[inputs]| {
                    self.grid
                        .project_arrival_slopes_at(scale.t0_us, flight_path_m, &scale.pulse, inputs)
                        .map(|output| [output])
                },
                &mut projected,
            )?;
        }
        let backgrounds: Vec<(Vec<f64>, [Vec<f64>; 4])> = (0..regions)
            .map(|r| self.time_background(params, r))
            .collect();
        let scaled = |factor: f64, values: &[f64]| -> Vec<f64> {
            values.iter().map(|v| factor * v).collect()
        };
        let mut jacobian = FlatMatrix::zeros(y_current.len(), free_param_indices.len());
        let mut beam_slopes: Vec<Option<Vec<Vec<Vec<f64>>>>> = vec![None; regions];
        for (col, &index) in free_param_indices.iter().enumerate() {
            let blocks: Vec<(usize, Vec<f64>)> = match layout.roles[index] {
                Role::Beam {
                    region,
                    coefficient,
                } => {
                    let Beams { open, sample, .. } = &beams[region];
                    let both = beam_slopes[region].get_or_insert_with(|| {
                        beam_columns(
                            &clocks.of(region).rows,
                            &clocks.basis[region],
                            layout.regions[region].beam.len(),
                            &[open, sample],
                        )
                    });
                    vec![
                        (open_rows(region), both[0][coefficient].clone()),
                        (sample_rows(region), both[1][coefficient].clone()),
                    ]
                }
                Role::Density { region, isotope } => {
                    let temperature = params[layout.regions[region].temperature?];
                    let sigma = self.at(region, temperature, TOTAL).ok()?;
                    let total = &sigma.values[isotope];
                    let mut column: Vec<f64> = beams[region]
                        .per_depth
                        .iter()
                        .zip(total)
                        .map(|(d, s)| -d * s)
                        .collect();
                    if let Some(capture) = &beams[region].capture {
                        let captures = self.at(region, temperature, CAPTURE).ok()?;
                        for (j, c) in column.iter_mut().enumerate() {
                            *c += capture.per_depth[j] * total[j]
                                + capture.share[j] * captures.values[isotope][j];
                        }
                    }
                    if let Some(scatter) = &beams[region].scatter {
                        let place = &layout.regions[region];
                        let elastic = self.at(region, temperature, ELASTIC).ok()?;
                        let densities = &params[place.densities.clone()];
                        for (j, c) in column.iter_mut().enumerate() {
                            let mut slope =
                                elastic.values[isotope][j] * scatter.shares[isotope].share[j];
                            for (m, share) in scatter.shares.iter().enumerate() {
                                let through = share.per_entry[j] * total[j]
                                    + share.per_exit[j]
                                        .iter()
                                        .map(|&(l, w)| w * total[l])
                                        .sum::<f64>();
                                slope += densities[m] * elastic.values[m][j] * through;
                            }
                            *c += beams[region].normalized[j] * params[place.scatter] * slope;
                        }
                    }
                    vec![(sample_rows(region), counts(region, &column)?)]
                }
                Role::Temperature { region } => {
                    let place = &layout.regions[region];
                    let sigma = self.at(region, params[index], TOTAL).ok()?;
                    let densities = &params[place.densities.clone()];
                    let along = |slopes: &[Vec<f64>], j: usize| -> f64 {
                        densities
                            .iter()
                            .zip(slopes)
                            .map(|(n, slope)| n * slope[j])
                            .sum()
                    };
                    let mut column: Vec<f64> = (0..self.energies.len())
                        .map(|j| -beams[region].per_depth[j] * along(&sigma.slopes, j))
                        .collect();
                    if let Some(capture) = &beams[region].capture {
                        let captures = self.at(region, params[index], CAPTURE).ok()?;
                        for (j, c) in column.iter_mut().enumerate() {
                            *c += capture.per_depth[j] * along(&sigma.slopes, j)
                                + capture.share[j] * along(&captures.slopes, j);
                        }
                    }
                    if let Some(scatter) = &beams[region].scatter {
                        let elastic = self.at(region, params[index], ELASTIC).ok()?;
                        let depth_slopes: Vec<f64> = (0..self.energies.len())
                            .map(|j| along(&sigma.slopes, j))
                            .collect();
                        for (j, c) in column.iter_mut().enumerate() {
                            let mut slope = 0.0;
                            for (m, share) in scatter.shares.iter().enumerate() {
                                let through = share.per_entry[j] * depth_slopes[j]
                                    + share.per_exit[j]
                                        .iter()
                                        .map(|&(l, w)| w * depth_slopes[l])
                                        .sum::<f64>();
                                slope += densities[m]
                                    * (elastic.slopes[m][j] * share.share[j]
                                        + elastic.values[m][j] * through);
                            }
                            *c += beams[region].normalized[j] * params[place.scatter] * slope;
                        }
                    }
                    vec![(sample_rows(region), counts(region, &column)?)]
                }
                Role::ThicknessVariance { region } => {
                    let mut column = beams[region].per_variance.clone();
                    if let Some(capture) = &beams[region].capture {
                        for (c, v) in column.iter_mut().zip(&capture.per_variance) {
                            *c += v;
                        }
                    }
                    vec![(sample_rows(region), counts(region, &column)?)]
                }
                Role::CaptureGammas { region } => vec![(
                    sample_rows(region),
                    match &beams[region].capture {
                        Some(capture) => counts(region, &capture.per_efficiency)?,
                        None => vec![0.0; bins],
                    },
                )],
                Role::InScatter { region } => vec![(
                    sample_rows(region),
                    match &beams[region].scatter {
                        Some(scatter) => counts(region, &scatter.per_acceptance)?,
                        None => vec![0.0; bins],
                    },
                )],
                Role::Normalization => {
                    let slope = vec![1.0 / params[index]; self.energies.len()];
                    (0..regions)
                        .map(|r| {
                            let place = &layout.regions[r];
                            let gamma = self.charge_ratio * params[place.gamma] * place.pixels;
                            let beam = counts(r, &times(&beams[r].sample, &slope))?;
                            let column = beam
                                .iter()
                                .zip(&backgrounds[r].0)
                                .map(|(b, g)| b + gamma * g)
                                .collect();
                            Some((sample_rows(r), column))
                        })
                        .collect::<Option<_>>()?
                }
                Role::Background { region, term } => {
                    let at = layout.regions[region].background;
                    let (d, f) = (params[at + 3], params[at + 4]);
                    let shape: Vec<f64> = match term {
                        3 => self.exponential(f),
                        4 => self
                            .exponential(f)
                            .iter()
                            .zip(&self.shapes[1])
                            .map(|(x, root)| -d * root * x)
                            .collect(),
                        _ => self.shapes[term].clone(),
                    };
                    vec![(
                        sample_rows(region),
                        counts(region, &times(&beams[region].normalized, &shape))?,
                    )]
                }
                Role::GammaTransmission { region } => vec![(
                    sample_rows(region),
                    scaled(
                        self.charge_ratio
                            * params[layout.normalization]
                            * layout.regions[region].pixels,
                        &backgrounds[region].0,
                    ),
                )],
                Role::TimeBackground(term) => (0..regions)
                    .flat_map(|r| {
                        let slope = &backgrounds[r].1[term];
                        [
                            (open_rows(r), scaled(layout.regions[r].pixels, slope)),
                            (
                                sample_rows(r),
                                scaled(self.sample_time_scale(params, r), slope),
                            ),
                        ]
                    })
                    .collect(),
                Role::SpreadShare | Role::ScatterFraction => vec![],
                Role::Filter => match &self.filter {
                    Some(sigma) => (0..regions)
                        .map(|r| {
                            let less = |beam: &[f64]| -> Vec<f64> {
                                beam.iter().zip(sigma).map(|(b, s)| -b * s).collect()
                            };
                            Some([
                                (open_rows(r), counts(r, &less(&beams[r].open))?),
                                (sample_rows(r), counts(r, &less(&beams[r].sample))?),
                            ])
                        })
                        .collect::<Option<Vec<_>>>()?
                        .concat(),
                    None => vec![],
                },
                Role::RoomBackground => {
                    let [open_room, sample_room] = self.room_per_pixel();
                    (0..regions)
                        .flat_map(|r| {
                            let pixels = layout.regions[r].pixels;
                            [
                                (open_rows(r), scaled(pixels, &open_room)),
                                (sample_rows(r), scaled(pixels, &sample_room)),
                            ]
                        })
                        .collect()
                }
                Role::Pulse(_) => (0..regions)
                    .flat_map(|r| [open_rows(r), sample_rows(r)])
                    .map(|row| Some((row, projected[col].remove(&row)?)))
                    .collect::<Option<_>>()?,
                Role::T0 | Role::FlightPath | Role::TimingOffset { .. } => {
                    let only = match layout.roles[index] {
                        Role::TimingOffset { region } => Some(region),
                        _ => None,
                    };
                    let (reach, per_metre): (Vec<f64>, Option<f64>) = match layout.roles[index] {
                        Role::FlightPath => (
                            self.grid
                                .flight_times_us()
                                .iter()
                                .map(|u| u / self.grid.flight_path_m())
                                .collect(),
                            Some(flight_path_m),
                        ),
                        _ => (ones.clone(), None),
                    };
                    let at = layout.time_background;
                    let per_late = params[at + 1] / params[at + 2];
                    let per_drift = params[at + 3] / span_us(&self.bins);
                    let mut blocks = Vec::with_capacity(2 * regions);
                    for r in (0..regions).filter(|&r| only.is_none_or(|region| region == r)) {
                        let mut log_beam_slope = combined(
                            &clocks.basis_slope[r],
                            &params[layout.regions[r].beam.clone()],
                        );
                        for (slope, held) in log_beam_slope.iter_mut().zip(&clocks.offset_slope[r])
                        {
                            *slope += held;
                        }
                        for (row, beam, background) in [
                            (open_rows(r), &beams[r].open, layout.regions[r].pixels),
                            (
                                sample_rows(r),
                                &beams[r].sample,
                                self.sample_time_scale(params, r),
                            ),
                        ] {
                            let reached = times(beam, &reach);
                            let beam_part = counts(r, &times(&reached, &log_beam_slope))?;
                            let pulse_part = projected[col].remove(&row)?;
                            let mut column: Vec<f64> = beam_part
                                .iter()
                                .zip(&pulse_part)
                                .map(|(b, p)| b + p)
                                .collect();
                            if let Some(flight_path_m) = per_metre {
                                for (c, x) in column.iter_mut().zip(counts(r, beam)?) {
                                    *c += x / flight_path_m;
                                }
                            }
                            if only.is_some() {
                                let [widths, integrals, ..] = &backgrounds[r].1;
                                for ((c, x), w) in column.iter_mut().zip(integrals).zip(widths) {
                                    *c += background * (per_late * x - per_drift * w);
                                }
                            }
                            blocks.push((row, column));
                        }
                    }
                    blocks
                }
            };
            for (row, column) in blocks {
                for (offset, value) in column.into_iter().enumerate() {
                    *jacobian.get_mut(row + offset, col) = value;
                }
            }
        }
        Some(jacobian)
    }
}

#[cfg(test)]
mod tests {
    use nereids_endf::resonance::test_support::synthetic_isotope;

    use faer::Side;
    use faer::linalg::solvers::DenseSolveCore;

    use super::*;
    use crate::open_beam::Pulse;
    use crate::open_beam::tests::{ALPHA, BETA, EDGES_US, FLIGHT_PATH_M, R, T0_US, grid};

    #[test]
    fn a_restart_starts_hot_and_is_compared_with_the_first_fit_as_it_is_reported() {
        {
            use crate::open_beam::LadderEnd;
            let counts = vec![100.0, 120.0, 90.0];
            let fit = |arrivals: Vec<f64>, ladder_end: LadderEnd| {
                let observed: Vec<CountObservation> = counts
                    .iter()
                    .map(|&n| CountObservation::poisson(n).expect("count"))
                    .collect();
                CountsFit {
                    regions: vec![RegionFit {
                        likelihood_weights: [1.0, 1.0],
                        arrivals: [arrivals.clone(), arrivals.clone()],
                        observations: [observed.clone(), observed],
                        densities: vec![],
                        temperature_k: None,
                        thickness_variance: None,
                        background: [0.0; 5],
                        gamma_transmission: 1.0,
                        capture_gammas: 0.0,
                        in_scatter: 0.0,
                        timing_offset_us: 0.0,
                        beam: BeamSpline::constant(280.0, 470.0, 1.0),
                        beam_at_limit: true,
                        beam_ladder_end: ladder_end,
                        predicted: [arrivals.clone(), arrivals],
                        overdispersion: [None, None],
                        excluded_bins: vec![],
                    }],
                    normalization: 1.0,
                    t0_us: 0.0,
                    flight_path_m: 25.0,
                    alpha: [1.0, 0.0],
                    beta: [0.05, 0.0],
                    exponents: [0.5, 0.5],
                    r: 0.2,
                    fwhm_squared_us2: 0.5,
                    r_high: None,
                    detector_tail: None,
                    time_background: [0.0; 4],
                    room_background: 0.0,
                    spread_share: 0.0,
                    scatter_fraction: 0.0,
                    filter_density: 0.0,
                    covariance: Some(FlatMatrix {
                        data: vec![1.0],
                        nrows: 1,
                        ncols: 1,
                    }),
                    unbounded: None,
                    nuclear_covariance: None,
                    on_bound: vec![false],
                    deviance: 0.0,
                    converged: true,
                    unconverged: None,
                    measured_pulls: None,
                    pulse_consistency: None,
                    step_us: 0.16,
                    points: 10,
                    halvings: 0,
                }
            };
            // The first fit matches the counts exactly but keeps a beam whose richer
            // successor did not fit; the restart's beam was refused only by admission.
            let first = fit(counts.clone(), LadderEnd::PointCap { intervals: 8 });
            let second = fit(
                counts.iter().map(|n| 1.01 * n).collect(),
                LadderEnd::Admission,
            );
            let kept = chosen(first, Some(second));
            assert!(kept.converged, "{:?}", kept.unconverged);
            assert!(kept.covariance.is_some());
            assert_eq!(kept.regions[0].beam_ladder_end, LadderEnd::Admission);
            // Alone, a fit whose richer beam stopped at the step limit is reported unconverged.
            let stopped = LadderEnd::Unconverged {
                intervals: 32,
                rule: "the fitter reached its step limit".into(),
            };
            let alone = chosen(fit(counts.clone(), stopped), None);
            let rule = alone.unconverged.as_deref().unwrap_or_default();
            assert!(
                !alone.converged
                    && alone.covariance.is_none()
                    && rule.starts_with("the beam of region 0 has")
                    && rule.contains(
                        "the open-beam fit with 32 intervals did not converge: \
                         the fitter reached its step limit"
                    ),
                "{rule}"
            );
        }
        {
            let region = |temperature_k| Region {
                open_counts: Vec::new(),
                sample_counts: Vec::new(),
                first_hit: [None, None],
                open_live: None,
                sample_live: None,
                background: [Value::Known(0.0); 5],
                pixels: 1.0,
                gamma_transmission: Value::Known(1.0),
                capture_gammas: Value::Known(0.0),
                in_scatter: Value::Known(0.0),
                timing_offset_us: Value::Known(0.0),
                material: Some(Material {
                    covariances: Vec::new(),
                    library: EndfLibrary::EndfB8_0,
                    excluded_ranges: Vec::new(),
                    isotopes: vec![(
                        synthetic_isotope(72, 180, 20.0, 0.01, 0.06),
                        Value::Fitted(1e-4),
                    )],
                    temperature_k,
                    thickness_variance: Value::Known(0.0),
                    lattice: None,
                }),
            };
            let started = |temperatures: &[Value]| {
                let measurement = Measurement {
                    time_edges_us: Vec::new(),
                    charge_ratio: 1.0,
                    normalization: Value::Known(1.0),
                    time_background: NO_TIME_BACKGROUND,
                    room_background: None,
                    spread: None,
                    environment_scatter: None,
                    filter: None,
                    regions: temperatures.iter().map(|&t| region(t)).collect(),
                };
                started_hot(&measurement).map(|hot| {
                    hot.regions
                        .iter()
                        .map(|r| r.material.as_ref().expect("material").temperature_k)
                        .collect::<Vec<_>>()
                })
            };
            let within = |start| Value::Within {
                start,
                lower: 250.0,
                upper: 400.0,
            };
            assert_eq!(
                started(&[Value::Fitted(300.0), Value::Known(300.0), within(300.0)]),
                Some(vec![
                    Value::Fitted(2500.0),
                    Value::Known(300.0),
                    within(400.0)
                ])
            );
            let measured = Value::Measured {
                value: 300.0,
                sd: 3.0,
            };
            assert_eq!(
                started(&[Value::Fitted(2500.0), within(400.0), measured]),
                None
            );
        }
    }

    #[test]
    fn the_jacobian_and_resonance_slopes_are_the_slopes_of_every_region_s_counts() {
        {
            for channel_fwhm_us in [None, Some(0.35)] {
                let lattice = channel_fwhm_us
                    .is_none()
                    .then(|| PhononSpectrum::debye(240.0, 200).expect("Debye"));
                let grid = grid(channel_fwhm_us);
                if channel_fwhm_us.is_some() {
                    let rows = 2 * (grid.time_edges_us().len() - 1);
                    let measured = (0..rows)
                        .map(|k| 1000.0 + 5.0 * (0.7 * k as f64).cos())
                        .collect();
                    for source in [
                        NeutronSource::Measured(measured),
                        NeutronSource::AreaFractions(vec![4.0 / 15.0, 9.0 / 15.0, 2.0 / 15.0]),
                    ] {
                        jacobian_against_central_differences(&grid, None, Some(source));
                    }
                } else {
                    jacobian_against_central_differences(&grid, lattice, None);
                }
            }
            let bins = starts_and_widths_us(&[350.0, 351.0, 400.0, 470.0]);
            let span = span_us(&bins);
            let ramp = Bypass {
                time: [0.0, 0.0, 1.0, 20.0],
                room: 0.0,
            };
            let shifted = ramp.open_counts_per_pixel(&bins, 2.0, 0.0);
            let (start, width) = bins[bins.len() - 1];
            let exact = 20.0 * width * (start - 2.0 + 0.5 * width) / span;
            assert!(
                (shifted[bins.len() - 1] / exact - 1.0).abs() <= 1e-12,
                "{shifted:?}"
            );
            let (_, slopes) =
                time_counts_per_pixel(&bins, [1.0, 2.0, f64::MIN_POSITIVE, 0.0], span);
            assert!(slopes.iter().flatten().all(|s| s.is_finite()), "{slopes:?}");
            let (counts, _) = time_counts_per_pixel(&bins, [1.0, 2.0, f64::MAX, 0.0], span);
            for (count, (_, width)) in counts.iter().zip(&bins) {
                assert!((count / (3.0 * width) - 1.0).abs() <= 1e-12, "{counts:?}");
            }
        }
        {
            let grid = grid(None);
            let (_, u_hi) = grid.range_us();
            let beams = [
                BeamSpline::constant(347.0, u_hi, 1.0e4),
                BeamSpline::constant(347.0, u_hi, 2.0e4),
            ];
            let layout = Arc::new(Layout::new(
                roles(&[beams[0].coefficients().len(); 2], &[Some(1), None]),
                &[4.0, 9.0],
                &[[true; 2], [false; 2]],
            ));
            let params: Vec<f64> = layout
                .roles
                .iter()
                .enumerate()
                .map(|(i, role)| match *role {
                    Role::Beam { .. } => 9.0 + 0.3 * (i as f64).sin(),
                    Role::Density { .. } => 3.0e-4,
                    Role::Temperature { .. } => 300.0,
                    Role::ThicknessVariance { .. } => 0.02,
                    Role::Normalization => 0.93,
                    Role::Background { term, .. } => [0.05, 0.5, -0.01, 0.03, 4.0][term],
                    Role::GammaTransmission { region } => [0.8, 1.0][region],
                    Role::CaptureGammas { region } => [0.05, 0.0][region],
                    Role::InScatter { region } => [0.3, 0.0][region],
                    Role::TimingOffset { .. } => 0.02,
                    Role::TimeBackground(term) => [50.0, 300.0, 40.0, -20.0][term],
                    Role::RoomBackground => 2.0e-3,
                    Role::SpreadShare => 0.15,
                    Role::ScatterFraction => 0.25,
                    Role::Filter => 0.0,
                    Role::T0 => T0_US + 0.05,
                    Role::FlightPath => FLIGHT_PATH_M + 0.003,
                    Role::Pulse(n) => {
                        [0.37, 0.06, 0.01, 0.24, 0.16, 0.3, 0.0, 0.0, 1.0, 0.5, 0.5][n]
                    }
                })
                .collect();
            let data = synthetic_isotope(72, 180, 20.0, 0.01, 0.06);
            let model = |data: &ResonanceData, furnace: Option<&Arc<Furnace>>| {
                let isotopes: [Arc<[ResonanceData]>; 2] = [Arc::new([data.clone()]), Arc::new([])];
                let model = RegionsModel::new(
                    &grid,
                    &beams,
                    &isotopes,
                    (1.2, [3.0e4, 2.5e4]),
                    T0_US,
                    &layout,
                );
                match furnace {
                    Some(f) => model.environment(Some(f.clone())),
                    None => model.spread(Some(Arc::new(vec![vec![0.9, 0.1], vec![0.2, 0.8]]))),
                }
            };
            let h = 1e-4 * data.ranges[0].l_groups[0].resonances[0].gg;
            let moved = |by: f64| {
                let mut copy = data.clone();
                copy.ranges[0].l_groups[0].resonances[0].gg += by;
                copy
            };
            let (up, down) = (moved(h), moved(-h));
            let bins = grid.time_edges_us().len() - 1;
            let measured = vec![2000.0; 2 * bins];
            for source in [
                None,
                Some(NeutronSource::AreaFractions(vec![4.0 / 13.0, 9.0 / 13.0])),
                Some(NeutronSource::Measured(measured)),
            ] {
                let furnace = source.map(|source| {
                    Arc::new(Furnace {
                        source,
                        local_photons: true,
                    })
                });
                let slope = model(&data, furnace.as_ref())
                    .resonance_slope(&params, 0, 0, [&up, &down], h)
                    .expect("slope");
                let counts = |data| {
                    model(data, furnace.as_ref())
                        .evaluate(&params)
                        .expect("counts")
                };
                let differences: Vec<f64> = counts(&up)
                    .iter()
                    .zip(&counts(&down))
                    .map(|(u, d)| (u - d) / (2.0 * h))
                    .collect();
                let column = differences.iter().fold(0.0_f64, |m, s| m.max(s.abs()));
                for (k, (&analytic, &difference)) in slope.iter().zip(&differences).enumerate() {
                    assert!(
                        (analytic - difference).abs() <= 1e-6 * column,
                        "{k}: {analytic} vs {difference}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_region_records_the_time_background_its_timing_offset_late() {
        let grid = grid(None);
        let (_, u_hi) = grid.range_us();
        let beams = [BeamSpline::constant(347.0, u_hi, 1.0e4)];
        let layout = Arc::new(Layout::new(
            roles(&[beams[0].coefficients().len()], &[None]),
            &[1.0],
            &[[false; 2]],
        ));
        let ([c, a, tau, d], late) = ([2000.0, 30000.0, 10.0, -300.0], 0.3);
        let params: Vec<f64> = layout
            .roles
            .iter()
            .map(|role| match *role {
                Role::TimingOffset { .. } => late,
                Role::TimeBackground(term) => [c, a, tau, d][term],
                Role::T0 => T0_US,
                Role::FlightPath => FLIGHT_PATH_M,
                _ => 0.0,
            })
            .collect();
        let model = RegionsModel::new(
            &grid,
            &beams,
            &[Arc::new([])],
            (1.2, [0.0; 2]),
            T0_US,
            &layout,
        );
        let (recorded, _) = model.time_background(&params, 0);
        let edges = grid.time_edges_us();
        let span = edges[edges.len() - 1] - edges[0];
        let rate = |t: f64| {
            c + d * (t - late - edges[0]) / span + a * (-(t - late - edges[0]) / tau).exp()
        };
        for (k, counts) in recorded.iter().enumerate() {
            let h = (edges[k + 1] - edges[k]) / 64.0;
            let simpson: f64 = (0..64)
                .map(|i| edges[k] + h * f64::from(i))
                .map(|t| h / 6.0 * (rate(t) + 4.0 * rate(t + 0.5 * h) + rate(t + h)))
                .sum();
            assert!(
                (counts / simpson - 1.0).abs() <= 1e-12,
                "{k}: {counts} {simpson}"
            );
        }
    }

    #[test]
    fn under_a_spread_a_negative_arriving_count_is_recorded_as_it_arrives() {
        let grid = grid(None);
        let (_, u_hi) = grid.range_us();
        let beams = [
            BeamSpline::constant(347.0, u_hi, 1.0e5),
            BeamSpline::constant(347.0, u_hi, 1.0e4),
        ];
        let layout = Arc::new(Layout::new(
            roles(&[beams[0].coefficients().len(); 2], &[None, None]),
            &[400.0, 1.0],
            &[[false; 2]; 2],
        ));
        let params: Vec<f64> = layout
            .roles
            .iter()
            .enumerate()
            .map(|(i, role)| match *role {
                Role::Beam { region, .. } => [12.0, 9.0][region] + 0.3 * (i as f64).sin(),
                Role::Background { region, term } => {
                    [[0.0; 5], [-1.5, 0.0, 0.0, 0.0, 4.0]][region][term]
                }
                Role::GammaTransmission { .. } => 1.0,
                Role::Normalization => 0.93,
                Role::TimeBackground(term) => [50.0, 300.0, 40.0, -20.0][term],
                Role::SpreadShare => 0.5,
                Role::T0 => T0_US,
                Role::FlightPath => FLIGHT_PATH_M,
                Role::Pulse(n) => [0.37, 0.06, 0.01, 0.24, 0.16, 0.3, 0.0, 0.0, 1.0, 0.5, 0.5][n],
                _ => 0.0,
            })
            .collect();
        let model = RegionsModel::new(
            &grid,
            &beams,
            &[Arc::new([]), Arc::new([])],
            (1.2, [3.0e4, 2.5e4]),
            T0_US,
            &layout,
        )
        .spread(Some(Arc::new(vec![vec![0.9, 0.1], vec![0.1, 0.9]])));
        let arriving = model.arriving(&params, false).expect("arriving");
        let recorded = model.evaluate(&params).expect("recorded");
        let negative: Vec<usize> = (0..arriving.len()).filter(|&k| arriving[k] < 0.0).collect();
        assert!(!negative.is_empty());
        for k in negative {
            assert_eq!(recorded[k], arriving[k], "{k}");
        }
    }

    fn jacobian_against_central_differences(
        grid: &Arc<FlightTimeGrid>,
        lattice: Option<PhononSpectrum>,
        source: Option<NeutronSource>,
    ) {
        let (_, u_hi) = grid.range_us();
        let coarse = BeamSpline::constant(347.0, u_hi, 1.0e4);
        let beams = [coarse.refined().refined(), coarse.clone(), coarse.refined()];
        let isotopes: [Arc<[ResonanceData]>; 3] = [
            Arc::new([
                synthetic_isotope(72, 180, 20.0, 0.01, 0.06),
                synthetic_isotope(74, 182, 20.3, 0.01, 0.06),
            ]),
            Arc::new([]),
            Arc::new([synthetic_isotope(74, 184, 20.6, 0.01, 0.06)]),
        ];
        let sizes: Vec<usize> = beams.iter().map(|b| b.coefficients().len()).collect();
        let mut layout = Layout::new(
            roles(&sizes, &[Some(2), None, Some(1)]),
            &[4.0, 9.0, 2.0],
            &[[true, true], [false, false], [true, true]],
        );
        layout.storage_span = Some(grid.pulse().energy_span_ev());
        let layout = Arc::new(layout);
        let params: Vec<f64> = layout
            .roles
            .iter()
            .enumerate()
            .map(|(i, role)| match *role {
                Role::Beam { .. } => 9.0 + 0.3 * (i as f64).sin(),
                Role::Density { region, isotope } => {
                    [[3.0e-4, 5.0e-4], [0.0; 2], [4.0e-4, 0.0]][region][isotope]
                }
                Role::Temperature { region } => [300.0, 0.0, 250.0][region],
                Role::ThicknessVariance { region } => [0.02, 0.0, 0.05][region],
                Role::Normalization => 0.93,
                Role::Background { region, term } => [
                    [0.05, 0.5, -0.01, 0.03, 4.0],
                    [0.02, 0.1, 0.003, -0.01, 2.0],
                    [0.04, -0.2, 0.005, 0.02, 6.0],
                ][region][term],
                Role::GammaTransmission { region } => [0.8, 1.0, 0.6][region],
                Role::CaptureGammas { region } => [0.05, 0.03, 0.02][region],
                Role::InScatter { region } => [0.3, 0.2, 0.4][region],
                Role::TimingOffset { region } => [0.03, 0.03, -0.02][region],
                Role::TimeBackground(term) => [50.0, 300.0, 40.0, -20.0][term],
                Role::RoomBackground => 2.0e-3,
                Role::SpreadShare => 0.15,
                Role::ScatterFraction => 0.12,
                Role::Filter => 2.0e-4,
                Role::T0 => T0_US + 0.05,
                Role::FlightPath => FLIGHT_PATH_M + 0.003,
                Role::Pulse(n) => [
                    0.37, 0.06, 0.01, 0.24, 0.16, 0.3, 0.25, 0.1, 1.5, 0.42, 0.58,
                ][n],
            })
            .collect();
        let model = RegionsModel::new(
            grid,
            &beams,
            &isotopes,
            (1.2, [3.0e4, 2.5e4]),
            T0_US,
            &layout,
        )
        .lattices(&[lattice, None, None])
        .filtered(Some(&Filter {
            isotopes: vec![(synthetic_isotope(48, 113, 19.8, 0.01, 0.06), 1.0)],
            areal_density: Value::Fitted(2.0e-4),
            temperature_k: 295.0,
        }))
        .expect("filter")
        .spread(source.is_none().then(|| {
            Arc::new(vec![
                vec![0.8, 0.1, 0.05],
                vec![0.1, 0.7, 0.1],
                vec![0.05, 0.15, 0.8],
            ])
        }))
        .environment(source.map(|source| {
            Arc::new(Furnace {
                source,
                local_photons: true,
            })
        }));
        let live: Vec<f64> = (0..model.evaluate(&params).expect("counts").len())
            .map(|k| 0.9 + 0.1 * (0.3 * k as f64).sin())
            .collect();
        let model = Recorded { model, live: &live };
        let mut elsewhere = params.clone();
        for t in layout
            .regions
            .iter()
            .filter_map(|region| region.temperature)
        {
            elsewhere[t] -= 50.0;
        }
        elsewhere[layout.t0] = T0_US - 0.05;
        elsewhere[layout.flight_path] = FLIGHT_PATH_M - 0.003;
        elsewhere[layout.pulse + 4] = 0.2;
        model.evaluate(&elsewhere).expect("counts");
        let counts = model.evaluate(&params).expect("counts");
        let indices: Vec<usize> = (0..params.len()).collect();
        let jacobian = model
            .analytical_jacobian(&params, &indices, &counts)
            .expect("jacobian");
        // Requested columns may repeat and need not follow parameter order.
        let selected: Vec<_> = indices
            .iter()
            .rev()
            .chain(indices.iter().step_by(3))
            .copied()
            .collect();
        let selected_jacobian = model
            .analytical_jacobian(&params, &selected, &counts)
            .unwrap();
        for (column, &index) in selected.iter().enumerate() {
            for row in 0..counts.len() {
                assert_eq!(
                    selected_jacobian.get(row, column).to_bits(),
                    jacobian.get(row, index).to_bits()
                );
            }
        }
        let middle_us = grid.flight_times_us()[grid.flight_times_us().len() / 2];
        for index in indices {
            let h = if index == layout.flight_path {
                params[index] * 1e-4 * params[layout.t0] / middle_us
            } else {
                1e-4 * params[index].abs()
            };
            let shifted = |d: f64| {
                let mut p = params.clone();
                p[index] += d;
                model.evaluate(&p).expect("counts")
            };
            let (up, down) = (shifted(h), shifted(-h));
            let slopes: Vec<f64> = up
                .iter()
                .zip(&down)
                .map(|(u, d)| (u - d) / (2.0 * h))
                .collect();
            let column = slopes.iter().fold(0.0_f64, |m, s| m.max(s.abs()));
            for (row, &slope) in slopes.iter().enumerate() {
                let analytic = jacobian.get(row, index);
                assert!(
                    (analytic - slope).abs() <= 1e-6 * column,
                    "{index} {row}: {analytic} vs {slope}"
                );
            }
        }
        // The beam's spline has no value at or before its origin.
        let mut before_the_origin = params.clone();
        before_the_origin[layout.t0] = T0_US - 2.0 * grid.range_us().0;
        assert!(model.evaluate(&before_the_origin).is_err());
    }

    #[test]
    fn each_region_s_terms_rebuild_the_joint_covariance() {
        let grid = Arc::new(grid(None).halved().expect("grid").halved().expect("grid"));
        let (_, u_hi) = grid.range_us();
        let beam = BeamSpline::constant(347.0, u_hi, 1.0e4).refined();
        let beams = [beam.clone(), beam.clone(), beam];
        let materials = [
            Some(synthetic_isotope(72, 180, 20.0, 0.01, 0.06)),
            Some(synthetic_isotope(74, 182, 24.0, 0.01, 0.06)),
            None,
        ];
        let isotopes: Vec<Arc<[ResonanceData]>> = materials
            .iter()
            .map(|m| m.iter().cloned().collect())
            .collect();
        let shape: Vec<Option<usize>> = materials.iter().map(|m| m.as_ref().map(|_| 1)).collect();
        let sizes: Vec<usize> = beams.iter().map(|b| b.coefficients().len()).collect();
        let layout = Arc::new(Layout::new(
            roles(&sizes, &shape),
            &[1.0; 3],
            &[[false; 2]; 3],
        ));
        let truth: Vec<f64> = layout
            .roles
            .iter()
            .map(|role| match *role {
                Role::Beam {
                    region,
                    coefficient,
                } => beams[region].coefficients()[coefficient],
                Role::Density { region, .. } => [5.0e-4, 4.0e-4, 0.0][region],
                Role::Temperature { .. } => 300.0,
                Role::ThicknessVariance { .. } => 0.0,
                Role::Normalization => 0.93,
                Role::Background { region, term } => [
                    [0.05, 0.0, 0.0, 0.0, 0.0],
                    [0.05, 0.0, 0.0, 0.0, 0.0],
                    [0.0; 5],
                ][region][term],
                Role::GammaTransmission { .. } => 1.0,
                Role::CaptureGammas { .. } => 0.0,
                Role::InScatter { .. } => 0.0,
                Role::TimingOffset { .. } => 0.0,
                Role::SpreadShare => 0.0,
                Role::ScatterFraction => 0.0,
                Role::Filter => 0.0,
                Role::TimeBackground(term) => [0.0, 0.0, 1.0, 0.0][term],
                Role::RoomBackground => 0.0,
                Role::T0 => T0_US,
                Role::FlightPath => FLIGHT_PATH_M,
                Role::Pulse(n) => [0.35, 0.05, 0.0, 0.25, 0.15, 0.0, 0.0, 0.0, 1.0, 0.5, 0.5][n],
            })
            .collect();
        let model = RegionsModel::new(&grid, &beams, &isotopes, (1.2, [0.0; 2]), T0_US, &layout);
        let bins = model.evaluate(&truth).expect("counts").len() / 6;
        let live: Vec<f64> = (0..6 * bins)
            .map(|k| 0.9 + 0.1 * (0.3 * k as f64).sin())
            .collect();
        let counts: Vec<f64> = Recorded { model, live: &live }
            .evaluate(&truth)
            .expect("counts")
            .iter()
            .enumerate()
            .map(|(k, mu)| (mu + 3.0 * mu.sqrt() * (1.7 * k as f64).sin()).round())
            .collect();
        let measurement = Measurement {
            time_edges_us: EDGES_US.map(f64::from).collect(),
            charge_ratio: 1.2,
            normalization: Value::Fitted(1.0),
            time_background: NO_TIME_BACKGROUND,
            room_background: None,
            spread: None,
            environment_scatter: None,
            filter: None,
            regions: materials
                .into_iter()
                .enumerate()
                .map(|(r, material)| Region {
                    open_counts: counts[2 * r * bins..(2 * r + 1) * bins].to_vec(),
                    sample_counts: counts[(2 * r + 1) * bins..(2 * r + 2) * bins].to_vec(),
                    first_hit: [None, None],
                    open_live: Some(live[2 * r * bins..(2 * r + 1) * bins].to_vec()),
                    sample_live: Some(live[(2 * r + 1) * bins..(2 * r + 2) * bins].to_vec()),
                    background: match material {
                        Some(_) => [
                            Value::Fitted(0.02),
                            Value::Known(0.0),
                            Value::Known(0.0),
                            Value::Known(0.0),
                            Value::Known(0.0),
                        ],
                        None => [Value::Known(0.0); 5],
                    },
                    pixels: 1.0,
                    gamma_transmission: Value::Known(1.0),
                    capture_gammas: Value::Known(0.0),
                    in_scatter: Value::Known(0.0),
                    timing_offset_us: Value::Known(0.0),
                    material: material.map(|data| Material {
                        covariances: Vec::new(),
                        library: EndfLibrary::EndfB8_0,
                        excluded_ranges: Vec::new(),
                        isotopes: vec![(data, Value::Fitted(3.0e-4))],
                        temperature_k: Value::Fitted(350.0),
                        thickness_variance: Value::Known(0.0),
                        lattice: None,
                    }),
                })
                .collect(),
        };
        let calibration = Calibration {
            t0_us: Value::Fitted(T0_US),
            flight_path_m: Value::Fitted(FLIGHT_PATH_M),
            pulse: Pulse {
                alpha: [Value::Known(0.35), Value::Known(0.05)],
                beta: [Value::Known(0.0), Value::Known(0.25)],
                exponents: [Value::Known(0.5); 2],
                r: Value::Known(0.15),
                fwhm_squared_us2: Value::Known(0.0),
                r_high: None,
                detector_tail: None,
                energy_span_ev: (1.0, 200.0),
                n_tau: 256,
                line_span_ev: None,
                prior: None,
            },
        };
        let open = starting_bypass(&measurement).expect("numbers");
        let (fit, answer) = fit_counts_answer(
            &measurement,
            &calibration,
            BeamStarts::OpenFitsAt(open, None, vec![0.0; measurement.regions.len()], None),
            None,
        )
        .expect("fit");
        assert!(fit.converged);
        let covariance = fit.covariance.as_ref().expect("covariance");
        let fitted: Vec<Role> = quantities(&measurement, &calibration)
            .filter(|(_, value)| !matches!(value, Value::Known(_)))
            .map(|(role, _)| role)
            .collect();
        let at = |role: Role| fitted.iter().position(|&r| r == role).expect("fitted");
        let close = |actual: f64, a: Role, b: Role| {
            let (i, j) = (at(a), at(b));
            let expected = covariance.get(i, j);
            let scale = (covariance.get(i, i) * covariance.get(j, j)).sqrt();
            assert!(
                (actual - expected).abs() <= 1e-8 * scale,
                "{a:?} {b:?}: {actual} vs {expected}"
            );
        };
        let shared = [Role::Normalization, Role::T0, Role::FlightPath];
        let terms: Vec<RegionTerms> = (0..3)
            .map(|r| answer.region_terms(r, &shared).expect("terms"))
            .collect();
        let k = shared.len();
        let joint = Mat::from_fn(k, k, |i, j| {
            terms.iter().map(|t| t.information.get(i, j)).sum::<f64>()
        })
        .llt(Side::Lower)
        .expect("positive definite")
        .inverse();
        for i in 0..k {
            for j in 0..k {
                close(joint[(i, j)], shared[i], shared[j]);
            }
        }
        let carried = |t: &RegionTerms, a: usize, j: usize| {
            (0..k)
                .map(|i| t.sensitivity.get(a, i) * joint[(i, j)])
                .sum::<f64>()
        };
        for (p, tp) in terms.iter().enumerate() {
            for (a, &ra) in tp.quantities.iter().enumerate() {
                for (j, &rs) in shared.iter().enumerate() {
                    close(carried(tp, a, j), ra, rs);
                }
                for (q, tq) in terms.iter().enumerate() {
                    for (b, &rb) in tq.quantities.iter().enumerate() {
                        let common: f64 = (0..k)
                            .map(|j| carried(tp, a, j) * tq.sensitivity.get(b, j))
                            .sum();
                        let own = if p == q { tp.covariance.get(a, b) } else { 0.0 };
                        close(own + common, ra, rb);
                    }
                }
            }
        }
        let leverage: f64 = (0..k)
            .flat_map(|i| (0..k).map(move |j| (i, j)))
            .map(|(i, j)| terms[0].counted_information.get(i, j) * joint[(i, j)])
            .sum();
        let value = |role: Role| {
            answer.params[answer
                .layout
                .roles
                .iter()
                .position(|&r| r == role)
                .expect("a shared role")]
        };
        let alone = Measurement {
            normalization: Value::Known(value(Role::Normalization)),
            regions: vec![measurement.regions[0].clone()],
            ..measurement.clone()
        };
        let held = Calibration {
            t0_us: Value::Known(value(Role::T0)),
            flight_path_m: Value::Known(value(Role::FlightPath)),
            ..calibration.clone()
        };
        let joined = &fit.regions[0];
        let starts = Starts {
            excluded: vec![joined.excluded_bins.clone()],
            beams: vec![BeamStart {
                beam: joined.beam.clone(),
                log_level: beams[0].coefficients()[0],
                overdispersion: joined.overdispersion[0],
                at_limit: joined.beam_at_limit,
                ladder_end: joined.beam_ladder_end.clone(),
            }],
            origin_us: answer.beam_origin_us,
            bound: BOUND,
            at_cap: AtCap::Unconverged,
            held: None,
            shared_leverage: Some(vec![leverage]),
        };
        let (region, _) =
            fit_counts_answer(&alone, &held, BeamStarts::Given(&starts), None).expect("fit");
        let [Some(phi), Some(expected)] =
            [&region.regions[0], joined].map(|fit| fit.overdispersion[1])
        else {
            panic!("a sample overdispersion");
        };
        assert!((phi / expected - 1.0).abs() <= 1e-4, "{phi} vs {expected}");
        let gradient: Vec<f64> = (0..k)
            .map(|i| terms.iter().map(|t| t.gradient[i]).sum())
            .collect();
        let decrement: f64 = (0..k)
            .flat_map(|i| (0..k).map(move |j| (i, j)))
            .map(|(i, j)| 0.5 * gradient[i] * joint[(i, j)] * gradient[j])
            .sum();
        assert!(decrement <= 1e-6, "{decrement}");
        let mut nudged = answer;
        let roles = nudged.layout.roles.clone();
        for (i, &role) in roles.iter().enumerate() {
            if matches!(
                role,
                Role::Density { region: 0, .. } | Role::Temperature { region: 0 }
            ) {
                nudged.params[i] += covariance.get(at(role), at(role)).sqrt();
            }
        }
        let nudged_terms: Vec<RegionTerms> = (0..3)
            .map(|r| nudged.region_terms(r, &shared).expect("terms"))
            .collect();
        let gradient: Vec<f64> = (0..k)
            .map(|i| nudged_terms.iter().map(|t| t.gradient[i]).sum())
            .collect();
        let decrement: f64 = (0..k)
            .flat_map(|i| (0..k).map(move |j| (i, j)))
            .map(|(i, j)| 0.5 * gradient[i] * joint[(i, j)] * gradient[j])
            .sum();
        assert!(decrement <= 1e-2, "{decrement}");

        let drifting = Measurement {
            time_background: [
                Value::Fitted(50.0),
                Value::Known(0.0),
                Value::Known(1.0),
                Value::Known(0.0),
            ],
            room_background: None,
            spread: None,
            environment_scatter: None,
            filter: None,
            ..measurement
        };
        for (most_passes, settled) in [(1, false), (2, true)] {
            let fit = fit_settled(&drifting, &calibration, most_passes, None).expect("fit");
            assert_eq!(fit.converged, settled);
            assert_eq!(
                fit.unconverged.as_deref(),
                (!settled).then_some(
                    "the open-beam fits' time and room backgrounds did not settle in 1 fits"
                )
            );
            assert_eq!(fit.covariance.is_some(), settled);
            assert_eq!(fit.unbounded.is_some(), settled);
            assert_eq!(fit.measured_pulls.is_some(), settled);
        }
    }

    #[test]
    fn a_map_under_a_pulse_calibration_is_the_joint_fit_and_a_first_hit_map_restarts_under_it() {
        for (label, first_hit) in [("poisson", false), ("first hit", true)] {
            eprintln!("case: {label}");
            map_under_pulse_calibration(first_hit);
        }
    }

    fn map_under_pulse_calibration(first_hit: bool) {
        let grid = Arc::new(grid(None).halved().expect("grid").halved().expect("grid"));
        let (_, u_hi) = grid.range_us();
        let beam = BeamSpline::constant(347.0, u_hi, 1.0e4).refined();
        let beams = [beam.clone(), beam];
        let hafnium = synthetic_isotope(72, 180, 20.0, 0.01, 0.06);
        let isotopes: Vec<Arc<[ResonanceData]>> = vec![Arc::new([hafnium.clone()]), Arc::new([])];
        let sizes: Vec<usize> = beams.iter().map(|b| b.coefficients().len()).collect();
        let layout = Arc::new(Layout::new(
            roles(&sizes, &[Some(1), None]),
            &[1.0; 2],
            &[[false; 2]; 2],
        ));
        let truth: Vec<f64> = layout
            .roles
            .iter()
            .map(|role| match *role {
                Role::Beam {
                    region,
                    coefficient,
                } => beams[region].coefficients()[coefficient],
                Role::Density { .. } => 5.0e-4,
                Role::Temperature { .. } => 300.0,
                Role::ThicknessVariance { .. } => 0.0,
                Role::Normalization => 0.93,
                Role::Background { region, term } => {
                    [[0.05, 0.0, 0.0, 0.0, 0.0], [0.0; 5]][region][term]
                }
                Role::GammaTransmission { .. } => 1.0,
                Role::CaptureGammas { .. } => 0.0,
                Role::InScatter { .. } => 0.0,
                Role::TimingOffset { .. } => 0.0,
                Role::SpreadShare => 0.0,
                Role::ScatterFraction => 0.0,
                Role::Filter => 0.0,
                Role::TimeBackground(term) => [0.0, 0.0, 1.0, 0.0][term],
                Role::RoomBackground => 0.0,
                Role::T0 => T0_US,
                Role::FlightPath => FLIGHT_PATH_M,
                Role::Pulse(n) => [0.35, 0.05, 0.0, 0.25, 0.15, 0.0, 0.0, 0.0, 1.0, 0.5, 0.5][n],
            })
            .collect();
        let mut counts: Vec<f64> =
            RegionsModel::new(&grid, &beams, &isotopes, (1.2, [0.0; 2]), T0_US, &layout)
                .evaluate(&truth)
                .expect("counts")
                .iter()
                .map(|c| c.round())
                .collect();
        let bins = counts.len() / 4;
        let acquisition = first_hit.then(|| crate::counts_map::MapFirstHit {
            shutters: (0..bins)
                .step_by(20)
                .map(|bin| crate::first_hit::Shutter {
                    start_us: f64::from(*EDGES_US.start()) + bin as f64,
                    end_us: f64::from(*EDGES_US.start()) + (bin + 20) as f64,
                    triggers: 100_000,
                })
                .collect(),
            preceding_counts: None,
        });
        if first_hit {
            // Deterministic conditional binomial means, rounded to valid counts.
            // Each pixel/run/shutter has its own surviving trigger population.
            for shutter in counts.chunks_mut(20) {
                let mut risk = 100_000.0;
                for mean in shutter {
                    *mean = (risk * -(-*mean / 100_000.0).exp_m1()).round();
                    risk -= *mean;
                }
            }
        }
        let run =
            |r: usize, run: usize| counts[(2 * r + run) * bins..(2 * r + run + 1) * bins].to_vec();
        let cube = |which: usize| {
            ndarray::Array3::from_shape_fn((bins, 2, 1), |(k, y, _)| run(y, which)[k])
        };
        let (open, sample) = (cube(0), cube(1));
        let sample_pixel = ndarray::Array2::from_shape_fn((2, 1), |(y, _)| y == 0);
        let empty_pixel = ndarray::Array2::from_shape_fn((2, 1), |(y, _)| y == 1);
        let none = ndarray::Array2::from_elem((2, 1), false);
        let material = Material {
            covariances: Vec::new(),
            library: EndfLibrary::EndfB8_0,
            excluded_ranges: Vec::new(),
            isotopes: vec![(hafnium, Value::Fitted(3.0e-4))],
            temperature_k: Value::Fitted(350.0),
            thickness_variance: Value::Known(0.0),
            lattice: None,
        };
        let background = [
            Value::Fitted(0.02),
            Value::Known(0.0),
            Value::Known(0.0),
            Value::Known(0.0),
            Value::Known(0.0),
        ];
        let map = crate::counts_map::MapMeasurement {
            time_edges_us: EDGES_US.map(f64::from).collect(),
            charge_ratio: 1.2,
            normalization: Value::Fitted(1.0),
            time_background: NO_TIME_BACKGROUND,
            room_background: None,
            open_counts: open.view(),
            sample_counts: sample.view(),
            first_hit: [acquisition.as_ref(), acquisition.as_ref()],
            open_live: None,
            sample_live: None,
            excluded: none.view(),
            sample: sample_pixel.view(),
            empty: empty_pixel.view(),
            binning: 1,
            material: material.clone(),
            background,
            gamma_transmission: Value::Known(1.0),
            capture_gammas: Value::Known(0.0),
            in_scatter: Value::Known(0.0),
            empty_background: [Value::Known(0.0); 5],
        };
        let calibration = Calibration {
            t0_us: Value::Measured {
                value: T0_US,
                sd: 0.01,
            },
            flight_path_m: Value::Fitted(FLIGHT_PATH_M),
            pulse: Pulse {
                alpha: [Value::Fitted(0.35), Value::Fitted(0.05)],
                beta: [Value::Known(0.0), Value::Known(0.25)],
                exponents: [Value::Known(0.5); 2],
                r: Value::Known(0.15),
                fwhm_squared_us2: Value::Known(0.0),
                r_high: None,
                detector_tail: None,
                energy_span_ev: (1.0, 200.0),
                n_tau: 256,
                line_span_ev: None,
                prior: Some(crate::pulse_calibration::PulsePrior {
                    numbers: vec![0, 1],
                    mean: vec![0.36, 0.05],
                    covariance: FlatMatrix {
                        data: vec![1.0e-4, -2.0e-5, -2.0e-5, 1.0e-5],
                        nrows: 2,
                        ncols: 2,
                    },
                }),
            },
        };
        let result = crate::counts_map::fit_map(&map, &calibration).expect("map");
        assert!(result.converged, "{:?}", result.unconverged);
        if first_hit {
            assert!(
                result.steps > 1,
                "shared quantities must require map restarts"
            );
        }
        let region = |r: usize, material: Option<Material>, background| Region {
            open_counts: run(r, 0),
            sample_counts: run(r, 1),
            first_hit: std::array::from_fn(|_| {
                acquisition.as_ref().map(|a| FirstHit {
                    shutters: a.shutters.clone(),
                    preceding_counts: None,
                })
            }),
            open_live: None,
            sample_live: None,
            background,
            pixels: 1.0,
            gamma_transmission: Value::Known(1.0),
            capture_gammas: Value::Known(0.0),
            in_scatter: Value::Known(0.0),
            timing_offset_us: Value::Known(0.0),
            material,
        };
        let measurement = Measurement {
            time_edges_us: map.time_edges_us.clone(),
            charge_ratio: 1.2,
            normalization: map.normalization,
            time_background: NO_TIME_BACKGROUND,
            room_background: None,
            spread: None,
            environment_scatter: None,
            filter: None,
            regions: vec![
                region(0, Some(material), background),
                region(1, None, [Value::Known(0.0); 5]),
            ],
        };
        let joint = fit_counts(&measurement, &calibration).expect("joint fit");
        assert!(joint.converged);
        let mut carrying = measurement.clone();
        carrying.regions[0]
            .material
            .as_mut()
            .expect("a material")
            .covariances = vec![(
            0,
            ResonanceCovariance {
                resonances: vec![[0, 0, 0]],
                covariance: [1e-6, 0.0, 0.0, 0.0, 1e-10, 0.0, 0.0, 0.0, 1e-8].into(),
            },
        )];
        assert!(matches!(
            fit_counts(&carrying, &calibration),
            Err(PipelineError::InvalidParameter(_))
        ));
        let covariance = joint.covariance.as_ref().expect("covariance");
        let fitted: Vec<Role> = quantities(&measurement, &calibration)
            .filter(|(_, value)| !matches!(value, Value::Known(_)))
            .map(|(role, _)| role)
            .collect();
        let at = |role: Role| fitted.iter().position(|&r| r == role).expect("fitted");
        let close = |actual: f64, a: Role, b: Role| {
            let (i, j) = (at(a), at(b));
            let scale = (covariance.get(i, i) * covariance.get(j, j)).sqrt();
            assert!(
                (actual - covariance.get(i, j)).abs() <= 1e-3 * scale,
                "{a:?} {b:?}: {actual} vs {}",
                covariance.get(i, j)
            );
        };
        let shared = [
            Role::Normalization,
            Role::T0,
            Role::FlightPath,
            Role::Pulse(0),
            Role::Pulse(1),
        ];
        let map_shared = result.shared_covariance.as_ref().expect("covariance");
        for (s, &a) in shared.iter().enumerate() {
            for (t, &b) in shared.iter().enumerate() {
                close(map_shared.get(s, t), a, b);
            }
        }
        let own = [
            Role::Density {
                region: 0,
                isotope: 0,
            },
            Role::Temperature { region: 0 },
            Role::Background { region: 0, term: 0 },
        ];
        let patch = result.covariances.covariance[[0, 0]]
            .as_ref()
            .expect("covariance");
        for (s, &a) in own.iter().enumerate() {
            for (t, &b) in own.iter().enumerate() {
                close(patch.get(s, t), a, b);
            }
        }
        let gaps = [
            (result.alpha[0] - joint.alpha[0])
                / covariance
                    .get(at(Role::Pulse(0)), at(Role::Pulse(0)))
                    .sqrt(),
            (result.t0_us - joint.t0_us) / covariance.get(at(Role::T0), at(Role::T0)).sqrt(),
            (result.densities[0][[0, 0]] - joint.regions[0].densities[0])
                / covariance.get(at(own[0]), at(own[0])).sqrt(),
        ];
        assert!(gaps.iter().all(|g| g.abs() <= 0.01), "{gaps:?}");
        let [Some(map_test), Some(joint_test)] =
            [result.pulse_consistency, joint.pulse_consistency]
        else {
            panic!("a pulse consistency");
        };
        assert_eq!(map_test.dof, joint_test.dof);
        assert!(
            (map_test.q - joint_test.q).abs() <= 1e-3 * joint_test.q,
            "{map_test:?} vs {joint_test:?}"
        );
    }

    #[test]
    fn the_background_lags_sammy_s_by_the_pulse_s_mean_delay() {
        let grid = grid(None);
        let (_, u_hi) = grid.range_us();
        let first_edge_us = f64::from(*EDGES_US.start());
        let beam = BeamSpline::constant(first_edge_us - T0_US, u_hi, 1.0e4);
        let isotopes: Arc<[ResonanceData]> = Arc::new([
            synthetic_isotope(72, 180, 20.0, 0.01, 0.06),
            synthetic_isotope(74, 182, 20.3, 0.01, 0.06),
        ]);
        let (charge_ratio, normalization) = (1.2, 0.93);
        let layout = Arc::new(Layout::new(
            roles(&[beam.coefficients().len()], &[Some(2)]),
            &[1.0],
            &[[false; 2]],
        ));
        let model = RegionsModel::new(
            &grid,
            std::slice::from_ref(&beam),
            &[isotopes],
            (charge_ratio, [0.0; 2]),
            T0_US,
            &layout,
        );
        let counts = |background: [f64; 5]| {
            let params: Vec<f64> = beam
                .coefficients()
                .iter()
                .copied()
                .chain([3.0e-4, 5.0e-4, 300.0, 0.0, normalization])
                .chain(background)
                .chain([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                .chain([T0_US, FLIGHT_PATH_M])
                .chain([0.35, 0.05, 0.0, 0.25, 0.15, 0.0, 0.0, 0.0, 1.0, 0.5, 0.5])
                .collect();
            model.evaluate(&params).expect("counts")
        };
        let [b0, b1, b2] = [0.05, 0.5, -0.01];
        let (with, without) = (counts([b0, b1, b2, 0.0, 0.0]), counts([0.0; 5]));
        let bins = with.len() / 2;
        let clock = TOF_FACTOR * FLIGHT_PATH_M;
        for k in 0..bins {
            let u = first_edge_us + 0.5 + k as f64 - T0_US;
            let root_e = clock / u;
            let b = b0 + b1 / root_e + b2 * root_e;
            let slope = b1 / clock - b2 * clock / (u * u);
            let curvature = 2.0 * b2 * clock / u.powi(3);
            let energy = root_e * root_e;
            let (alpha, beta, r) = (ALPHA.eval(energy), BETA.eval(energy), R.eval(energy));
            let mean = 3.0 / alpha + r / beta;
            let square = mean * mean + 3.0 / (alpha * alpha) + r * (2.0 - r) / (beta * beta);
            let lagged = (with[bins + k] - without[bins + k]) / (charge_ratio * normalization);
            let residual = lagged / with[k] - b + slope * mean;
            let tolerance = 0.5 * slope.abs() + 0.5 * curvature.abs() * square;
            assert!(
                residual.abs() <= tolerance,
                "{k}: {residual} vs {tolerance}"
            );
        }
    }

    #[test]
    fn a_range_leaves_out_every_bin_its_energies_arrive_in() {
        // R rises from 0 to 1 over 13-15 eV, so 14.2 eV can arrive after 13.6 eV.
        let pulse = |beta: f64| {
            [
                0.0, 25.0, 0.0, 0.5, 0.0, beta, 0.0, 0.0, 1.0, 0.0, 1.0, 0.5, 0.5,
            ]
        };
        let material = Material {
            covariances: Vec::new(),
            isotopes: vec![(
                synthetic_isotope(73, 181, 13.9, 0.01, 0.06),
                Value::Known(1e-4),
            )],
            temperature_k: Value::Known(300.0),
            library: EndfLibrary::EndfB8_1,
            excluded_ranges: vec![ExcludedRange {
                energy_ev: (13.6, 14.2),
                reason: "misplaced".into(),
            }],
            thickness_variance: Value::Known(0.0),
            lattice: None,
        };
        let bins = |edges: &[f64], beta: f64| {
            excluded_bins(edges, Some(&material), &pulse(beta), Some((13.0, 15.0)))
        };
        // Here the energies arrive between 526.877 and 546.501 µs.
        let edges: Vec<f64> = (500..=560).map(f64::from).collect();
        assert_eq!(bins(&edges, 0.01), (26..=46).collect::<Vec<usize>>());
        // With this β the arrival time has its minimum, 506.785921 µs, inside the range.
        assert_eq!(bins(&[506.784921, 506.786155], 0.0287), [0]);
    }
}

/// Check 2: the counts the model predicts at fixed numbers against an independent fold of
/// SAMMY's transmission (`tests/data/sammy-ta181/counts_reference.py`).
#[cfg(test)]
mod counts_check {
    use std::collections::HashMap;

    use nereids_core::constants::tof_to_energy;
    use nereids_endf::parser::parse_endf_file2;
    use nereids_physics::ikeda_carpenter::{DEFAULT_N_TAU, DetectorPulse};

    use super::*;
    use crate::reference::accuracy::{Judgeable, criterion};
    use crate::reference::counts_precision::{
        CountsPrecision as Precision, PARAMETERS, TEMPERATURE_CENTRES_K,
    };

    /// `value` is above `bound`, or either is NaN.
    fn exceeds(value: f64, bound: f64) -> bool {
        !matches!(
            value.partial_cmp(&bound),
            Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
        )
    }

    /// The reference files, relative to this crate.
    const DATA: &str = "../../tests/data/sammy-ta181";
    /// `[α0, α1, β0, β1, R, h², R_high, f, τ_D, p_α, p_β]`, as the reference.
    const NUMBERS: [f64; 11] = [0.5, 1.0, 0.01, 0.04, 0.3, 0.1225, 0.1, 0.1, 2.0, 0.5, 0.5];
    /// Energies in eV over which the pulse laws hold.
    const SPAN_EV: (f64, f64) = (0.3, 1000.0);
    const FLIGHT_PATH: f64 = 25.0;
    const DENSITY: f64 = 7.04e-4;
    /// Bin-centre energies in eV of the scored bins.
    const SCORED_BINS_EV: (f64, f64) = (0.5, 197.517_35);
    /// The scored resonances.
    const SCORED_EV: (f64, f64) = (0.5, 200.0);
    const LINE_4_28_EV: f64 = 4.280_412;
    /// Columns of the reference sample counts: T, then T − 1, T − ½, T, T + ½, T + 1 K.
    const TEMPERATURES: [(f64, [usize; 5], f64); 2] = [
        (TEMPERATURE_CENTRES_K[0], [2, 3, 4, 5, 6], 0.05),
        (TEMPERATURE_CENTRES_K[1], [7, 8, 9, 10, 11], 0.2),
    ];

    fn read(name: &str) -> String {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join(DATA)
            .join(name);
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
    }

    /// The rows of `name` that are not blank or comments.
    fn table(name: &str) -> Vec<Vec<f64>> {
        read(name)
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .map(|l| {
                l.split_whitespace()
                    .map(|x| x.parse().unwrap_or_else(|e| panic!("{name}: {x}: {e}")))
                    .collect()
            })
            .collect()
    }

    /// `p1b_counts_eps.txt`: the reference's error bound per measured run.
    fn eps() -> HashMap<String, f64> {
        read("p1b_counts_eps.txt")
            .lines()
            .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
            .map(|l| {
                let mut it = l.split_whitespace();
                let key = it.next().expect("key").to_owned();
                (key, it.next().expect("value").parse().expect("number"))
            })
            .collect()
    }

    fn precision() -> Option<Precision> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join(DATA)
            .join("p1b_precision.json");
        let text = match std::fs::read_to_string(&path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return None,
            Err(e) => panic!("{}: {e}", path.display()),
        };
        let sources = [
            "counts_reference.py",
            "counts_kernel.py",
            "generate_phase1.py",
            "generate.py",
            "Ta-181-mf2.endf",
            "p1b_counts.txt",
            "p1b_counts_eps.txt",
            "p1b_jacobian.txt",
        ]
        .map(|name| (name.to_owned(), read(name)))
        .into_iter()
        .collect();
        Some(
            Precision::parse(&text, &sources)
                .expect("a complete precision record bound to these references"),
        )
    }

    /// The scored bins' edges in µs and centre energies in eV, in time order.
    fn scored_bins() -> (Vec<f64>, Vec<f64>) {
        let edge = |j: usize| (112 + 16 * j) as f64 / 100.0;
        let centre = |j: usize| tof_to_energy(0.5 * (edge(j) + edge(j + 1)), FLIGHT_PATH);
        let kept: Vec<usize> = (0..)
            .take_while(|&j| centre(j) >= SCORED_BINS_EV.0)
            .filter(|&j| centre(j) <= SCORED_BINS_EV.1)
            .collect();
        (
            (kept[0]..=kept[kept.len() - 1] + 1).map(edge).collect(),
            kept.into_iter().map(centre).collect(),
        )
    }

    /// Each scored resonance's bins: centre energy in (low, high], the lowest window
    /// closed below, edges at the midpoints to the neighbours in the whole File 2 list.
    fn windows(data: &ResonanceData, centres: &[f64]) -> Vec<(f64, Vec<usize>)> {
        let mut energies: Vec<f64> = data
            .ranges
            .iter()
            .flat_map(|r| &r.l_groups)
            .flat_map(|g| &g.resonances)
            .map(|r| r.energy)
            .collect();
        energies.sort_by(f64::total_cmp);
        energies.dedup();
        (0..energies.len())
            .filter(|&i| (SCORED_EV.0..=SCORED_EV.1).contains(&energies[i]))
            .map(|i| {
                let low = if i == 0 {
                    SCORED_EV.0
                } else {
                    (0.5 * (energies[i - 1] + energies[i])).max(SCORED_EV.0)
                };
                let high = energies
                    .get(i + 1)
                    .map_or(SCORED_EV.1, |n| (0.5 * (energies[i] + n)).min(SCORED_EV.1));
                let members = (0..centres.len())
                    .filter(|&k| {
                        let e = centres[k];
                        e <= high && (e > low || (low == SCORED_EV.0 && e == low))
                    })
                    .collect();
                (energies[i], members)
            })
            .filter(|(_, k): &(f64, Vec<usize>)| !k.is_empty())
            .collect()
    }

    /// The model on `grid`, its layout and the numbers, with one region per temperature
    /// of [`TEMPERATURES`].
    ///
    /// The regions share one clock, so a Jacobian computes the grid's pulse slopes once.
    fn model_at(
        grid: &Arc<FlightTimeGrid>,
        ta: &ResonanceData,
    ) -> (RegionsModel, Arc<Layout>, Vec<f64>) {
        let (low, high) = grid.range_us();
        let spline = BeamSpline::constant(low, high, 1.0);
        let n = spline.intervals();
        let h = (high.ln() - low.ln()) / n as f64;
        // ln φ = ln 1e4 − 0.8 (x − ln 100), x = ln u: linear, so a cubic B-spline holds it
        // exactly with coefficient i at x_low + (i − 1)h.
        let coefficients: Vec<f64> = (0..n + 3)
            .map(|i| 1e4_f64.ln() - 0.8 * (low.ln() + (i as f64 - 1.0) * h - 100_f64.ln()))
            .collect();
        let beam = spline.with_coefficients(&coefficients);
        let mut layout = Layout::new(
            roles(&[coefficients.len(); 2], &[Some(1), Some(1)]),
            &[1.0, 1.0],
            &[[false, false]; 2],
        );
        layout.storage_span = Some(SPAN_EV);
        let layout = Arc::new(layout);
        let params = layout
            .roles
            .iter()
            .map(|role| match *role {
                Role::Beam { coefficient, .. } => coefficients[coefficient],
                Role::Density { .. } => DENSITY,
                Role::Temperature { region } => TEMPERATURES[region].0,
                Role::Normalization | Role::GammaTransmission { .. } => 1.0,
                // The time background's decay constant; its amplitudes stay 0.
                Role::TimeBackground(2) => 1.0,
                Role::FlightPath => FLIGHT_PATH,
                Role::Pulse(k) => NUMBERS[k],
                _ => 0.0,
            })
            .collect();
        let isotopes: [Arc<[ResonanceData]>; 2] = [Arc::new([ta.clone()]), Arc::new([ta.clone()])];
        let model = RegionsModel::new(
            grid,
            &[beam.clone(), beam],
            &isotopes,
            (1.0, [1.0, 1.0]),
            0.0,
            &layout,
        );
        (model, layout, params)
    }

    #[test]
    #[ignore = "slow; run scientific validation"]
    fn check2_counts_match_the_independent_fold() {
        let ta = parse_endf_file2(&read("Ta-181-mf2.endf")).expect("Ta-181-mf2.endf");
        let (edges, centres) = scored_bins();
        let bins = centres.len();
        let reference = table("p1b_counts.txt");
        let jacobian_ref = table("p1b_jacobian.txt");
        assert_eq!(reference.len(), bins, "one reference row per bin");
        assert_eq!(jacobian_ref.len(), bins, "one derivative row per bin");
        for (row, e) in jacobian_ref.iter().zip(&centres) {
            assert!(
                row.len() == 40 && row.iter().all(|x| x.is_finite()),
                "a derivative row at {e} eV is not 40 finite values"
            );
            assert!(
                (row[0] / e - 1.0).abs() <= 1e-11,
                "derivative row {} is not the centre {e}",
                row[0]
            );
        }
        for (row, e) in reference.iter().zip(&centres) {
            assert!(
                row.len() == 12 && row.iter().all(|x| x.is_finite()),
                "a count row at {e} eV is not 12 finite values"
            );
            assert!(
                (row[0] / e - 1.0).abs() <= 1e-11,
                "{} is not the centre {e}",
                row[0]
            );
        }
        let eps = eps();
        let precision = precision();
        let windows = windows(&ta, &centres);
        assert_eq!(windows.iter().map(|(_, k)| k.len()).sum::<usize>(), bins);
        assert!(
            windows
                .iter()
                .any(|(resonance, k)| *resonance == LINE_4_28_EV && !k.is_empty()),
            "check 2 scores the {LINE_4_28_EV} eV window"
        );
        let mut failures = Vec::new();
        let mut unjudged = Vec::new();
        // Failures where the reference's grid error is not measured: not attributed to NEREIDS.
        let mut undecided = Vec::new();

        // Decided from the reference alone, before NEREIDS runs.
        let around = |kelvin: f64| -> Option<[f64; 5]> {
            let precision = precision.as_ref()?;
            let found = [-1.0, -0.5, 0.0, 0.5, 1.0]
                .map(|d| precision.counts.get(&format!("{}", kelvin + d)).copied());
            match found {
                [Some(a), Some(b), Some(c), Some(d), Some(e)] => Some([a, b, c, d, e]),
                _ => None,
            }
        };
        let mut judged = Vec::new();
        for &(kelvin, cols, limit) in &TEMPERATURES {
            let e5 = around(kelvin);
            let mut per_window = Vec::new();
            for (resonance, k) in &windows {
                let d: Vec<f64> = k
                    .iter()
                    .map(|&i| 0.5 * (reference[i][cols[4]] - reference[i][cols[0]]))
                    .collect();
                let half: Vec<f64> = k
                    .iter()
                    .map(|&i| reference[i][cols[3]] - reference[i][cols[1]])
                    .collect();
                let accepted = *resonance != LINE_4_28_EV
                    || precision
                        .as_ref()
                        .is_some_and(|p| p.qualifies_required_window(k));
                let qualification = Judgeable::new(&d, &half, e5.filter(|_| accepted), limit);
                let marks = qualification.marks();
                if marks.contains(&false) {
                    let note = format!(
                        "check 2, {resonance} eV at {kelvin} K: marks {marks:?}; {}",
                        qualification.reasons.join("; ")
                    );
                    if *resonance == LINE_4_28_EV {
                        failures.push(format!("{note}: the 4.280412 eV window must be judged"));
                    } else {
                        unjudged.push(note);
                    }
                }
                per_window.push(marks);
            }
            judged.push(per_window);
        }

        let span = SPAN_EV;
        let pulse =
            DetectorPulse::new(laws(&NUMBERS, Some(span)), span, DEFAULT_N_TAU).expect("pulse");
        let mut grid =
            Arc::new(FlightTimeGrid::new(&edges, 0.0, FLIGHT_PATH, &pulse).expect("grid"));
        let peak = reference.iter().fold(0.0_f64, |m, r| m.max(r[1]));
        if exceeds(eps["open"], 1e-7 * peak) {
            failures.push(format!(
                "check 2: the reference's open error {:.3e}",
                eps["open"]
            ));
        }
        // Halve NEREIDS's grid until no count moves by 1e-7 of the open peak.
        // Open then sample counts, per temperature.
        let evaluate = |grid: &Arc<FlightTimeGrid>| -> Vec<Vec<f64>> {
            eprintln!("check 2: evaluate counts with {:?}", grid.rows());
            let (model, _, params) = model_at(grid, &ta);
            let y = model.evaluate(&params).expect("counts");
            y.chunks(2 * bins).map(<[f64]>::to_vec).collect()
        };
        let mut counts = evaluate(&grid);
        let mut open_eps = f64::NAN;
        let mut previous = Arc::clone(&grid);
        // At the point cap NEREIDS's own error is held to the full mark, not a tenth.
        let mut share = 0.1;
        for halving in 1..=6 {
            eprintln!("check 2: build halving {halving} from {:?}", grid.rows());
            let finer = match grid.halved() {
                Ok(finer) => Arc::new(finer),
                Err(
                    e @ nereids_physics::flight_time_grid::FlightTimeGridError::TooManyPoints {
                        ..
                    },
                ) => {
                    eprintln!(
                        "check 2: halving {halving} stopped: {e}; NEREIDS's error held to the full mark"
                    );
                    if halving == 1 {
                        failures.push(format!("check 2: NEREIDS's grid cannot be halved: {e}"));
                    }
                    share = 1.0;
                    break;
                }
                Err(e) => panic!("halved: {e}"),
            };
            let refined = evaluate(&finer);
            let nereids_eps = counts
                .iter()
                .flatten()
                .zip(refined.iter().flatten())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            open_eps = counts
                .iter()
                .zip(&refined)
                .flat_map(|(a, b)| a[..bins].iter().zip(&b[..bins]))
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            eprintln!(
                "check 2: halving {halving}, largest change {nereids_eps:.3e}, open {open_eps:.3e} \
                 (peak {peak:.4e})"
            );
            previous = std::mem::replace(&mut grid, finer);
            counts = refined;
            if nereids_eps <= 1e-7 * peak {
                break;
            }
        }
        // The open counts' mark; the sample counts' own marks are judged per window below.
        if exceeds(open_eps, share * 1e-6 * peak) {
            failures.push(format!(
                "check 2: NEREIDS's grid moves the open counts by {open_eps:.3e}"
            ));
        }

        // Open counts, the same reference at every temperature.
        let open_diff = counts
            .iter()
            .flat_map(|run| run[..bins].iter().enumerate())
            .map(|(j, &o)| (o - reference[j][1]).abs())
            .fold(0.0_f64, |m, x| {
                if x.is_nan() || m.is_nan() {
                    f64::NAN
                } else {
                    m.max(x)
                }
            });
        eprintln!(
            "check 2: open max|O_N − O_ref| = {open_diff:.3e}, limit {:.3e}",
            1e-6 * peak
        );
        eprintln!(
            "ORACLE {}",
            serde_json::json!({
                "case": "check 2, open counts", "reference_error_measured": true,
                "diagnostic_grid_budget_share": share,
                "counts": criterion(open_diff, 1e-6 * peak, eps["open"] <= 1e-7 * peak,
                    Some((open_eps, 1e-7 * peak)), false)
            })
        );
        if exceeds(open_diff, 1e-6 * peak) {
            failures.push(format!("check 2: open counts differ by {open_diff:.3e}"));
        }

        // The counts and derivatives on the accepted grid and on the grid before it.
        // Columns: the 11 pulse numbers, t0, L, then each region's temperature.
        let solve = |grid: &Arc<FlightTimeGrid>| {
            eprintln!("check 2: evaluate derivatives with {:?}", grid.rows());
            let (model, layout, params) = model_at(grid, &ta);
            let mut free: Vec<usize> = (0..11).map(|n| layout.pulse + n).collect();
            free.extend([layout.t0, layout.flight_path]);
            free.extend(
                layout
                    .regions
                    .iter()
                    .map(|r| r.temperature.expect("a material")),
            );
            let y = model.evaluate(&params).expect("counts");
            let jac = model
                .analytical_jacobian(&params, &free, &y)
                .expect("jacobian");
            (y, jac)
        };
        let (y_all, jac) = solve(&grid);
        let (y_coarse_all, jac_coarse) = solve(&previous);
        assert_eq!(y_all.len(), 2 * TEMPERATURES.len() * bins);
        for (t, &(kelvin, cols, limit)) in TEMPERATURES.iter().enumerate() {
            // This temperature's region: open rows start at `base`, sample rows follow them.
            let base = 2 * t * bins;
            let y = &y_all[base..base + 2 * bins];
            let y_coarse = &y_coarse_all[base..base + 2 * bins];
            let at = |jac: &FlatMatrix, row: usize, column: usize| jac.get(base + row, column);
            let sample: Vec<f64> = y[bins..2 * bins].to_vec();
            let slope: Vec<f64> = (0..bins).map(|j| at(&jac, bins + j, 13 + t)).collect();
            let sample_change: Vec<f64> = (0..bins)
                .map(|j| (y[bins + j] - y_coarse[bins + j]).abs())
                .collect();
            let slope_change: Vec<f64> = (0..bins)
                .map(|j| (at(&jac, bins + j, 13 + t) - at(&jac_coarse, bins + j, 13 + t)).abs())
                .collect();
            let coarse_slope = (0..bins).map(|j| at(&jac_coarse, bins + j, 13 + t));
            if y.iter()
                .chain(&slope)
                .chain(y_coarse)
                .copied()
                .chain(coarse_slope)
                .any(|x| !x.is_finite())
            {
                failures.push(format!(
                    "check 2 at {kelvin} K: a count or slope is not finite"
                ));
            }
            let measured = around(kelvin).is_some();
            let e_t = around(kelvin).map_or(0.0, |e| e[2]);
            let verdict =
                |note: String, failures: &mut Vec<String>, undecided: &mut Vec<String>| {
                    if measured {
                        failures.push(note);
                    } else {
                        undecided.push(format!(
                            "{note} (the reference's grid error here is not measured; measure it \
                         before attributing this to NEREIDS)"
                        ));
                    }
                };
            for ((resonance, k), marks) in windows.iter().zip(&judged[t]) {
                let d: Vec<f64> = k
                    .iter()
                    .map(|&i| 0.5 * (reference[i][cols[4]] - reference[i][cols[0]]))
                    .collect();
                let r: Vec<f64> = k
                    .iter()
                    .map(|&i| sample[i] - reference[i][cols[2]])
                    .collect();
                let max_d = d.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
                let bias = r.iter().zip(&d).map(|(a, b)| a * b).sum::<f64>()
                    / d.iter().map(|x| x * x).sum::<f64>();
                let max_r = r.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
                let max_slope = k
                    .iter()
                    .zip(&d)
                    .map(|(&i, d)| (slope[i] - d).abs())
                    .fold(0.0_f64, f64::max);
                let label = format!("check 2, {resonance} eV at {kelvin} K");
                // NEREIDS's own error: at most `share` of each mark.
                let change: Vec<f64> = k.iter().map(|&i| sample_change[i]).collect();
                let max_change = change.iter().fold(0.0_f64, |m, x| m.max(*x));
                let max_slope_change = k.iter().fold(0.0_f64, |m, &i| m.max(slope_change[i]));
                let change_bias = change.iter().zip(&d).map(|(a, b)| a * b.abs()).sum::<f64>()
                    / d.iter().map(|x| x * x).sum::<f64>();
                if (marks[0] || !measured) && exceeds(change_bias, share * limit) {
                    failures.push(format!(
                        "{label}: NEREIDS's grid moves b by {change_bias:.3e} K"
                    ));
                }
                if (marks[1] || !measured) && exceeds(max_change, share * 0.1 * max_d) {
                    failures.push(format!(
                        "{label}: NEREIDS's grid moves S by {max_change:.3e}"
                    ));
                }
                if (marks[2] || !measured) && exceeds(max_slope_change, share * 0.01 * max_d) {
                    failures.push(format!(
                        "{label}: NEREIDS's grid moves dS/dT by {max_slope_change:.3e}"
                    ));
                }
                eprintln!(
                    "{label}: b = {bias:+.4} K, max|r| = {max_r:.3e} (bound {:.3e}), \
                     max|D_N − D| = {max_slope:.3e} (bound {:.3e}), judged {marks:?}",
                    0.1 * max_d + e_t,
                    0.01 * max_d
                );
                eprintln!(
                    "ORACLE {}",
                    serde_json::json!({
                        "case": label, "temperature_k": kelvin,
                        "reference_error_measured": measured,
                        "diagnostic_grid_budget_share": share,
                        "required_grid_budget_share": 0.1,
                        "model_error_method": "grid refinement",
                        "model_values_finite": k.iter().all(|&i| sample[i].is_finite() && slope[i].is_finite()),
                        "bias_k": criterion(bias.abs(), limit, marks[0], Some((change_bias, 0.1 * limit)), false),
                        "residual": criterion(max_r, 0.1 * max_d + e_t, marks[1], Some((max_change, 0.01 * max_d)), false),
                        "slope": criterion(max_slope, 0.01 * max_d, marks[2], Some((max_slope_change, 0.001 * max_d)), false)
                    })
                );
                if (marks[0] || !measured) && exceeds(bias.abs(), limit) {
                    verdict(
                        format!("{label}: (i) |b| = {:.4} K", bias.abs()),
                        &mut failures,
                        &mut undecided,
                    );
                }
                if (marks[1] || !measured) && exceeds(max_r, 0.1 * max_d + e_t) {
                    verdict(
                        format!("{label}: (ii) max|r| = {max_r:.3e}"),
                        &mut failures,
                        &mut undecided,
                    );
                }
                if (marks[2] || !measured) && exceeds(max_slope, 0.01 * max_d) {
                    verdict(
                        format!("{label}: (iii) max|D_N − D| = {max_slope:.3e}"),
                        &mut failures,
                        &mut undecided,
                    );
                }
            }
            // Derivatives with respect to the 11 pulse numbers, t0 and L.
            for (column, parameter) in PARAMETERS.iter().enumerate() {
                for (run, offset, ref_col) in [
                    ("open", 0, 1 + column),
                    ("sample", bins, 14 + 13 * t + column),
                ] {
                    // Both runs enter one fit, so a number's derivatives share the larger scale.
                    let largest = [1 + column, 14 + 13 * t + column]
                        .into_iter()
                        .flat_map(|c| jacobian_ref.iter().map(move |row| row[c].abs()))
                        .fold(0.0_f64, f64::max);
                    let worst = (0..bins)
                        .map(|j| (at(&jac, offset + j, column) - jacobian_ref[j][ref_col]).abs())
                        .fold(0.0_f64, |m, x| {
                            if x.is_nan() || m.is_nan() {
                                f64::NAN
                            } else {
                                m.max(x)
                            }
                        });
                    let moved = (0..bins)
                        .map(|j| {
                            (at(&jac, offset + j, column) - at(&jac_coarse, offset + j, column))
                                .abs()
                        })
                        .fold(0.0_f64, |m, x| {
                            if x.is_nan() || m.is_nan() {
                                f64::NAN
                            } else {
                                m.max(x)
                            }
                        });
                    if exceeds(moved, share * 1e-2 * largest) {
                        failures.push(format!(
                            "check 2, ∂{run}/∂p{column} at {kelvin} K: NEREIDS's grid moves it by {moved:.3e}"
                        ));
                    }
                    eprintln!(
                        "check 2, ∂{run}/∂p{column} at {kelvin} K: max diff {worst:.3e} of {largest:.3e}"
                    );
                    let key = format!(
                        "{}_{parameter}",
                        if run == "open" {
                            "open".to_owned()
                        } else {
                            format!("{kelvin}")
                        }
                    );
                    let reference_error = precision
                        .as_ref()
                        .and_then(|p| p.derivatives.get(&key))
                        .copied();
                    let qualified = reference_error.is_some_and(|error| error <= 0.001 * largest);
                    eprintln!(
                        "ORACLE {}",
                        serde_json::json!({
                            "case": format!("check 2, d{run}/dp{column} at {kelvin} K"),
                            "temperature_k": kelvin, "reference_error_measured": reference_error.is_some(),
                            "reference_error": reference_error,
                            "diagnostic_grid_budget_share": share,
                            "derivative": criterion(worst, 0.01 * largest, qualified,
                                Some((moved, 0.001 * largest)), false)
                        })
                    );
                    if exceeds(worst, 0.01 * largest) {
                        let note = format!(
                            "check 2, ∂{run}/∂p{column} at {kelvin} K: {worst:.3e} exceeds 1% of {largest:.3e}"
                        );
                        if qualified {
                            failures.push(note);
                        } else {
                            undecided.push(format!(
                                "{note} (reference precision is missing or insufficient)"
                            ));
                        }
                    }
                }
            }
        }
        eprintln!(
            "{} marks not judged:\n{}",
            unjudged.len(),
            unjudged.join("\n")
        );
        eprintln!("{} undecided:\n{}", undecided.len(), undecided.join("\n"));
        assert!(failures.is_empty(), "{}", failures.join("\n"));
        assert!(undecided.is_empty(), "{}", undecided.join("\n"));
    }
}

fn background_change_spread(
    arrivals: &[Vec<f64>; 2],
    observations: &[Vec<nereids_fitting::likelihood::CountObservation>; 2],
    live: Option<&[f64]>,
    pixels: f64,
    used: &[f64],
    now: &[f64],
) -> f64 {
    arrivals[0]
        .iter()
        .enumerate()
        .map(|(k, &mu)| {
            let exposure = live.map_or(1.0, |v| v[k]) * pixels;
            observations[0][k].change_metric(mu, exposure * (now[k] - used[k]))
        })
        .sum()
}

#[test]
fn fit_background_change_resolves_observed_first_hit_likelihood() {
    use nereids_fitting::likelihood::CountObservation as O;
    let o = O::first_hit(99_999_999.0, 100_000_000, 100_000_000).unwrap();
    // The sample run is unrelated; settling uses open counts.
    let rows = [vec![o], vec![O::poisson(0.0).unwrap()]];
    let arrivals = [vec![28e8], vec![0.0]];
    let forward = background_change_spread(&arrivals, &rows, None, 1.0, &[0.0], &[1e8]);
    assert!(forward > BOUND);
    assert!((forward - 0.9998811911206035).abs() < 1e-14);
    let reverse = background_change_spread(&arrivals, &rows, None, 1.0, &[1e8], &[0.0]);
    assert!((reverse - 0.9999562926558414).abs() < 1e-14);
    assert!(
        background_change_spread(&[vec![0.0], vec![0.0]], &rows, None, 1.0, &[1.0], &[0.0])
            .is_infinite()
    );
    let p = [vec![O::poisson(1.0).unwrap()], vec![]];
    assert_eq!(
        background_change_spread(
            &[vec![4.0], vec![]],
            &p,
            Some(&[0.2]),
            2.5,
            &[19.0],
            &[20.0]
        ),
        0.0625
    );
}

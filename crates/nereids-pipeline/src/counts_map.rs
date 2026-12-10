//! Maps of a material's areal densities and temperature over the detector,
//! fitted as one counts fit whose regions are patches of pixels.

use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use faer::linalg::solvers::DenseSolveCore;
use faer::{Mat, Side};
use ndarray::{Array2, ArrayView2, ArrayView3, s};
use nereids_fitting::error::FittingError;
use nereids_fitting::lm::FlatMatrix;
use nereids_fitting::poisson::{
    InformationInverse, NEWTON_DECREMENT_TOL, Prior, information_inverse,
};
use nereids_fitting::statistics::{Consistency, consistency};
use nereids_physics::flight_time_grid::FlightTimeGrid;
use rayon::prelude::*;

use crate::beam::BEAM_ORIGIN_US;
use crate::counts_fit::TEMPERATURE_BOUNDS_K;
use crate::counts_fit::{
    BACKGROUND_TERMS, BeamStart, BeamStarts, Bypass, Held, MOST_PASSES, Material, Measurement,
    Region, RegionFit, RegionTerms, Role, RoomBackground, SHARED, Starts, Value, checked,
    excluded_bins, fit_counts_answer, labelled, open_frames, shared_parameters, starting_bypass,
    starts_and_widths_us,
};
use crate::error::PipelineError;
use crate::first_hit::{FirstHit, Shutter};
use crate::open_beam::{
    Acquisition, AtCap, BOUND, Calibration, PULSE_NUMBERS, Pulse, Rungs, open_beam_with_intervals,
    whole,
};

const MOST_STEPS: usize = 20;

const MOST_HALVINGS: i32 = 10;

/// The counts of every pixel of an open-beam run and a sample run recorded in
/// the same time bins, which pixels to fit, and the material behind the
/// sample.
#[derive(Debug, Clone)]
pub struct MapMeasurement<'a> {
    /// Explicit first-hit metadata for open-beam and sample runs. Requires
    /// binning one, at most one empty pixel and no live array for that run.
    pub first_hit: [Option<&'a MapFirstHit>; 2],
    /// Time-bin edges in µs.
    pub time_edges_us: Vec<f64>,
    /// `c_q`, the sample run's proton charge over the open-beam run's.
    pub charge_ratio: f64,
    /// `a`, the normalization of the sample run, the same in every pixel.
    pub normalization: Value,
    /// `[C, A, τ, D]` of the time background per pixel, as
    /// [`Measurement::time_background`], the same in every pixel;
    /// [`NO_TIME_BACKGROUND`](crate::counts_fit::NO_TIME_BACKGROUND) gives
    /// none.
    pub time_background: [Value; 4],
    /// Counts that follow each run's duration, as
    /// [`Measurement::room_background`], the same in every pixel.
    pub room_background: Option<RoomBackground>,
    /// Raw counts of the open-beam run, in (time bin, row, column).
    pub open_counts: ArrayView3<'a, f64>,
    /// Raw counts of the sample run, in (time bin, row, column).
    pub sample_counts: ArrayView3<'a, f64>,
    /// The fraction of the open-beam run's neutrons arriving in each bin that
    /// each pixel records, in (time bin, row, column), in (0, 1]; `None`
    /// records every one.
    pub open_live: Option<ArrayView3<'a, f64>>,
    /// The fraction of the sample run's neutrons arriving in each bin that
    /// each pixel records, in (time bin, row, column), in (0, 1]; `None`
    /// records every one.
    pub sample_live: Option<ArrayView3<'a, f64>>,
    /// Pixels left out of both runs, in (row, column).
    pub excluded: ArrayView2<'a, bool>,
    /// Pixels behind the sample, in (row, column).
    pub sample: ArrayView2<'a, bool>,
    /// Pixels the beam reaches through nothing and the sample scatters no
    /// neutrons into, in (row, column).
    pub empty: ArrayView2<'a, bool>,
    /// The side of a square patch, in pixels.
    pub binning: usize,
    /// The material behind the sample: its isotopes' densities and its
    /// temperature, known, fitted or within bounds, in every patch.
    pub material: Material,
    /// `[b0, b1, b2, d, f]` of the background of every patch behind the
    /// sample, as [`Region::background`], known, fitted or within bounds.
    pub background: [Value; 5],
    /// The fraction of the time background that reaches the pixels behind the
    /// sample in the sample run, as [`Region::gamma_transmission`], known,
    /// fitted or within bounds in every patch; the empty pixels take 1.
    pub gamma_transmission: Value,
    /// The capture gammas' `ε` of every patch behind the sample, as
    /// [`Region::capture_gammas`], known, fitted or within bounds; the empty
    /// pixels hold no sample and record none.
    pub capture_gammas: Value,
    /// The in-scatter's `Ω` of every patch behind the sample, as
    /// [`Region::in_scatter`], known, fitted or within bounds; the empty
    /// pixels hold no sample and record none.
    pub in_scatter: Value,
    /// `[b0, b1, b2, d, f]` of the background of the empty pixels.
    pub empty_background: [Value; 5],
}

/// First-hit shutters with retained per-pixel history for a cropped map.
#[derive(Debug, Clone)]
pub struct MapFirstHit {
    pub shutters: Vec<Shutter>,
    /// Earlier counts in each pixel of the first shutter, in (row, column).
    /// Required for a cropped first shutter; omit at the shutter start.
    pub preceding_counts: Option<Array2<u64>>,
}

impl MapMeasurement<'_> {
    fn region_first_hit(
        &self,
        pixels: &[(usize, usize)],
    ) -> Result<[Option<FirstHit>; 2], PipelineError> {
        let one = |acquisition: Option<&MapFirstHit>| -> Result<Option<FirstHit>, PipelineError> {
            let Some(acquisition) = acquisition else {
                return Ok(None);
            };
            let [pixel] = pixels else {
                return Err(PipelineError::InvalidParameter(
                    "first-hit regions must retain individual pixels; pooling is unsupported"
                        .into(),
                ));
            };
            Ok(Some(FirstHit {
                shutters: acquisition.shutters.clone(),
                preceding_counts: acquisition
                    .preceding_counts
                    .as_ref()
                    .map(|counts| counts[*pixel]),
            }))
        };
        Ok([one(self.first_hit[0])?, one(self.first_hit[1])?])
    }

    /// Each patch's kind, in (patch row, patch column); patch `(i, j)` holds
    /// the pixels starting at `(i·binning, j·binning)` up to the next patch or the
    /// image's edge.
    ///
    /// # Errors
    /// [`PipelineError::ShapeMismatch`] unless both runs' counts have one time
    /// bin per pair of edges and the same rows and columns as the three
    /// masks, and each live fraction array has their shape;
    /// [`PipelineError::InvalidParameter`] if `binning` is 0.
    pub fn patches(&self) -> Result<Array2<Patch>, PipelineError> {
        let bins = self.time_edges_us.len().saturating_sub(1);
        let (time_bins, height, width) = self.open_counts.dim();
        if self.sample_counts.dim() != self.open_counts.dim() || time_bins != bins {
            return Err(PipelineError::ShapeMismatch(format!(
                "open-beam counts of shape {:?} and sample counts of shape {:?} for {bins} \
                 time bins",
                self.open_counts.dim(),
                self.sample_counts.dim()
            )));
        }
        for (run, live) in [("open-beam", self.open_live), ("sample", self.sample_live)] {
            if let Some(live) = live.filter(|live| live.dim() != self.open_counts.dim()) {
                return Err(PipelineError::ShapeMismatch(format!(
                    "{run} live fractions of shape {:?} for counts of shape {:?}",
                    live.dim(),
                    self.open_counts.dim()
                )));
            }
        }
        for (name, mask) in [
            ("excluded", self.excluded),
            ("sample", self.sample),
            ("empty", self.empty),
        ] {
            if mask.dim() != (height, width) {
                return Err(PipelineError::ShapeMismatch(format!(
                    "the {name} mask has shape {:?} for {height}×{width} pixels",
                    mask.dim()
                )));
            }
        }
        for (run, acquisition) in self.first_hit.iter().enumerate() {
            if let Some(acquisition) = acquisition {
                if self.binning != 1 || [self.open_live, self.sample_live][run].is_some() {
                    return Err(PipelineError::InvalidParameter(
                        "first-hit maps require binning one and no live array for that run".into(),
                    ));
                }
                if acquisition
                    .preceding_counts
                    .as_ref()
                    .is_some_and(|counts| counts.dim() != (height, width))
                {
                    return Err(PipelineError::ShapeMismatch(
                        "first-hit crop history must match the detector image".into(),
                    ));
                }
                if self
                    .empty
                    .indexed_iter()
                    .filter(|&(pixel, &empty)| empty && !self.excluded[pixel])
                    .count()
                    > 1
                {
                    return Err(PipelineError::InvalidParameter("first-hit maps support at most one empty pixel; empty-region pooling is unsupported".into()));
                }
            }
        }
        let b = self.binning;
        if b == 0 {
            return Err(PipelineError::InvalidParameter(
                "a patch is at least one pixel wide".into(),
            ));
        }
        Ok(Array2::from_shape_fn(
            (height.div_ceil(b), width.div_ceil(b)),
            |patch| {
                let pixels = self.pixels(patch);
                let behind = pixels.iter().filter(|&&pixel| self.sample[pixel]).count();
                match (behind, pixels.len() - behind) {
                    (0, _) => Patch::Outside,
                    (_, 0) => Patch::Sample,
                    _ => Patch::Mixed,
                }
            },
        ))
    }

    fn pixels(&self, (i, j): (usize, usize)) -> Vec<(usize, usize)> {
        let (height, width) = self.excluded.dim();
        let b = self.binning;
        (i * b..height.min((i + 1) * b))
            .flat_map(|y| (j * b..width.min((j + 1) * b)).map(move |x| (y, x)))
            .filter(|&pixel| !self.excluded[pixel])
            .collect()
    }

    /// Each run's live fractions of a set of pixels, by [`region_live`].
    fn region_lives(
        &self,
        pixels: &[(usize, usize)],
    ) -> Result<[Option<Vec<f64>>; 2], PipelineError> {
        let cells: Vec<[usize; 2]> = pixels.iter().map(|&(y, x)| [y, x]).collect();
        let one = |counts, live: Option<ArrayView3<'_, f64>>| {
            live.map(|live| region_live(counts, live, &cells))
                .transpose()
        };
        Ok([
            one(self.open_counts, self.open_live)?,
            one(self.sample_counts, self.sample_live)?,
        ])
    }
}

/// A region's live fraction in each bin, its counts over their arrivals: `Σ C / Σ (C / L)`.
///
/// A bin with no counts in the region takes the mean `L` of its pixels.
///
/// # Arguments
/// * `counts` — Raw counts in (time bin, row, column), finite and 0 or more.
/// * `live` — Live fractions of `counts` in (0, 1], the same shape.
/// * `cells` — The region's pixels as `[row, column]`, at least one, each once.
///
/// # Errors
/// [`PipelineError::ShapeMismatch`] if the shapes differ or a cell is outside
/// them; [`PipelineError::InvalidParameter`] if `cells` or the bins are empty,
/// a cell repeats, a region count is not finite and 0 or more or its live
/// fraction not in (0, 1], or the counts overflow the sums.
pub fn region_live(
    counts: ArrayView3<'_, f64>,
    live: ArrayView3<'_, f64>,
    cells: &[[usize; 2]],
) -> Result<Vec<f64>, PipelineError> {
    if counts.shape() != live.shape() {
        return Err(PipelineError::ShapeMismatch(format!(
            "counts {:?} and live fractions {:?}",
            counts.shape(),
            live.shape()
        )));
    }
    if cells.is_empty() || counts.is_empty() {
        return Err(PipelineError::InvalidParameter(
            "a region needs a pixel and a bin".into(),
        ));
    }
    let (rows, columns) = (counts.shape()[1], counts.shape()[2]);
    if let Some(cell) = cells.iter().find(|[r, c]| *r >= rows || *c >= columns) {
        return Err(PipelineError::ShapeMismatch(format!(
            "cell {cell:?} is outside the {rows} × {columns} image"
        )));
    }
    let mut sorted = cells.to_vec();
    sorted.sort_unstable();
    if let Some(w) = sorted.windows(2).find(|w| w[0] == w[1]) {
        return Err(PipelineError::InvalidParameter(format!(
            "cell {:?} is in the region twice",
            w[0]
        )));
    }
    (0..counts.shape()[0])
        .map(|k| {
            let (mut recorded, mut arrived, mut sum) = (0.0, 0.0, 0.0);
            for &[r, c] in cells {
                let (n, l) = (counts[[k, r, c]], live[[k, r, c]]);
                if !(n.is_finite() && n >= 0.0 && l > 0.0 && l <= 1.0) {
                    return Err(PipelineError::InvalidParameter(format!(
                        "bin {k}, pixel ({r}, {c}): count {n} and live fraction {l}"
                    )));
                }
                recorded += n;
                arrived += n / l;
                sum += l;
            }
            let l = if recorded > 0.0 {
                recorded / arrived
            } else {
                sum / cells.len() as f64
            };
            if l > 0.0 && l <= 1.0 {
                Ok(l)
            } else {
                Err(PipelineError::InvalidParameter(format!(
                    "bin {k}: the region's live fraction {l} is out of range; its counts overflow"
                )))
            }
        })
        .collect()
}

/// What the pixels of a patch that are not excluded lie behind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Patch {
    /// The sample, every one: the patch is fitted.
    Sample,
    /// The sample and something else: the patch is not fitted.
    Mixed,
    /// Not the sample, or every pixel is excluded.
    Outside,
}

/// The fitted map, one value per patch.
#[derive(Debug, Clone)]
pub struct CountsMap<'a> {
    measurement: MapMeasurement<'a>,
    /// Each patch's kind, as [`MapMeasurement::patches`].
    pub patches: Array2<Patch>,
    /// Each [`Patch::Sample`]'s fit, the shared quantities held at the map's
    /// answer; `None` where the patch is not fitted or [`Self::failed`].
    pub fits: Array2<Option<RegionFit>>,
    /// Why the fit of a [`Patch::Sample`] left out of the shared quantities at
    /// the end failed: an error, no convergence, or a fitted temperature at
    /// 1 K or 5000 K, at the shared values it was last fitted at, marked when
    /// those are a halved step not taken.  `None` where the patch is not left
    /// out or not fitted.
    pub failed: Array2<Option<String>>,
    /// The empty pixels' fit; `None` when every one is excluded, or when their
    /// refit at the map's shared values fails, which ends the map
    /// unconverged.
    pub empty: Option<RegionFit>,
    /// Each isotope's areal density in atoms/barn, in the material's order:
    /// the known one, or the fitted one; NaN where the patch has no fit.
    pub densities: Vec<Array2<f64>>,
    /// Standard deviation of each density, from [`PatchCovariances::covariance`]; NaN
    /// where the density is known, held on a bound or not determined by the
    /// counts, alone or through a shared quantity, where the patch has no fit,
    /// or where the map did not converge.
    pub density_sd: Vec<Array2<f64>>,
    /// The temperature in K: the known one, or the fitted one; NaN where the
    /// patch has no fit.
    pub temperature_k: Array2<f64>,
    /// Standard deviation of the temperature in K, as [`Self::density_sd`].
    pub temperature_sd_k: Array2<f64>,
    /// Each patch's [`RegionFit::overdispersion`] of the open-beam run, then
    /// of the sample run; NaN where it is `None` or the patch has no fit.
    pub overdispersion: [Array2<f64>; 2],
    /// Whether the map converged, the patch did not fail, and the counts
    /// determine each of its fitted densities and its fitted temperature: each
    /// has a finite standard deviation or, for a density, is 0.  Whether the
    /// model describes the patch's counts is its [`Self::overdispersion`];
    /// neither says whether the values are right.
    pub identified: Array2<bool>,
    /// The normalization `a`: the known one, or the fitted one.
    pub normalization: f64,
    /// The time background's `[C, A, τ, D]`, each the known or the fitted one.
    pub time_background: [f64; 4],
    /// The room background's `ρ`: the known one, the fitted one, or 0 without
    /// one.
    pub room_background: f64,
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
    /// The fitted shared quantities, among the normalization, the time
    /// background's `C`, `A`, `τ` and `D`, the room background's `ρ`, `t0`, flight
    /// path, `α₀`, `α₁`, `β₀`, `β₁`, `R`, `h²`, `R_high`, `f` and `τ_D`, in that
    /// order.
    pub shared: Vec<&'static str>,
    /// Covariance of [`Self::shared`]: the inverse of the information on them
    /// of every patch that did not fail and of the empty pixels, each with
    /// its own quantities and beam profiled out, plus `1/sd²` for each measured
    /// shared quantity and the pulse calibration's prior.  The row and column
    /// of one on a bound or not determined by the counts are NaN, and the rest
    /// are conditional on one on a bound held there.  `None` when the map did
    /// not converge.
    pub shared_covariance: Option<FlatMatrix>,
    /// For each measured one of [`Self::shared`], in that order, its value
    /// without the bounds less its measurement over `√(sd² − variance)`, the
    /// variance also without the bounds, as
    /// [`CountsFit::measured_pulls`](crate::counts_fit::CountsFit::measured_pulls).
    /// `None` when the map did not converge, or when the fit of a patch or of
    /// the empty pixels gives no Gaussian without its bounds.
    pub measured_pulls: Option<Vec<f64>>,
    /// Whether the counts accept the pulse's calibration, as
    /// [`CountsFit::pulse_consistency`](crate::counts_fit::CountsFit::pulse_consistency),
    /// from [`Self::shared`] and the quantities of every patch not
    /// [`Self::failed`], without their bounds.  `None` without a calibration,
    /// when [`Self::measured_pulls`] is, or when [`consistency`] gives none.
    pub pulse_consistency: Option<Consistency>,
    /// A patch's fitted quantities: each fitted density, in the material's
    /// order, the temperature and the thickness variance if fitted, each fitted
    /// background term, and the gamma transmission, capture gammas and
    /// in-scatter if fitted.
    pub quantities: Vec<String>,
    /// Each patch's covariance of [`Self::quantities`] and their joint
    /// covariance across patches.
    pub covariances: PatchCovariances,
    /// Each fit's half count deviance with its selected observation laws and
    /// likelihood weights, summed over the patches with a fit and the empty pixels,
    /// outside the sample runs' [`RegionFit::excluded_bins`].
    pub deviance: f64,
    /// Whether the shared Newton decrement, window bins and summed grid spread all settled.
    pub converged: bool,
    /// Why the map did not converge, among them a summed grid spread above [`BOUND`].
    pub unconverged: Option<String>,
    /// Newton steps tried on the shared quantities, taken or not, and refits for new window bins.
    pub steps: usize,
    /// The fitted patches' summed grid-change spread at their last fits; 0 with none fitted.
    pub grid_spread: f64,
    /// The summed spread a converged map holds [`Self::grid_spread`] within: [`BOUND`].
    pub grid_bound: f64,
}

impl CountsMap<'_> {
    /// For each patch row in turn, for the open-beam run, then the sample
    /// run, the signed deviance residual `sign(y − μ)·√(2(y·ln(y/μ) + μ − y))`
    /// of each patch's counts `y` in the measurement the map was fitted to and
    /// its fit's predicted counts `μ` in each bin, in (time bin, patch
    /// column) for Poisson data. First-hit data use the conditional binomial
    /// deviance with the same sign. NaN marks a patch with no fit.
    /// Their squares over twice the overdispersion each run was weighted
    /// with, summed outside the sample runs' [`RegionFit::excluded_bins`] over
    /// every patch row with the empty pixels' alike, are [`Self::deviance`].
    pub fn residual_rows(&self) -> impl Iterator<Item = [Array2<f64>; 2]> + '_ {
        let map = &self.measurement;
        let bins = map.open_counts.dim().0;
        let width = self.patches.ncols();
        (0..self.patches.nrows()).map(move |i| {
            let mut row = [
                Array2::from_elem((bins, width), f64::NAN),
                Array2::from_elem((bins, width), f64::NAN),
            ];
            for j in 0..width {
                let Some(fit) = &self.fits[[i, j]] else {
                    continue;
                };
                let counts =
                    summed(map, &map.pixels((i, j))).expect("the fit summed this patch's counts");
                for (run, residuals) in row.iter_mut().enumerate() {
                    for (k, (&y, &mu)) in counts[run].iter().zip(&fit.predicted[run]).enumerate() {
                        residuals[[k, j]] = (2.0
                            * fit.observations[run][k].half_deviance(fit.arrivals[run][k]))
                        .sqrt()
                        .copysign(y - mu);
                    }
                }
            }
            row
        })
    }

    fn unsettled(mut self, reason: String) -> Self {
        self.converged = false;
        self.unconverged = Some(reason);
        self.shared_covariance = None;
        self.covariances.carried = None;
        self.measured_pulls = None;
        self.pulse_consistency = None;
        self.covariances.covariance.fill(None);
        for sd in self
            .density_sd
            .iter_mut()
            .chain([&mut self.temperature_sd_k])
        {
            sd.fill(f64::NAN);
        }
        self.identified.fill(false);
        self
    }
}

/// Each patch's covariance of a map's [`CountsMap::quantities`], their
/// change with the shared quantities, and the shared quantities' covariance
/// that joins the patches.
#[derive(Debug, Clone)]
pub struct PatchCovariances {
    /// Each patch's covariance of [`CountsMap::quantities`], the shared
    /// quantities' uncertainty included; the row and column of one held on a
    /// bound, or not determined by the counts, alone or through a shared
    /// quantity, are NaN.  `None` where the patch has no fit or the map has no
    /// shared covariance.
    pub covariance: Array2<Option<FlatMatrix>>,
    /// Each patch's change of [`CountsMap::quantities`] per unit change of each
    /// of [`CountsMap::shared`] at fixed counts, `−F_oo⁻¹ F_os` of its
    /// information; the row of a quantity held on a bound or not determined by
    /// the counts is NaN.  `None` where the patch has no fit.
    pub sensitivity: Array2<Option<FlatMatrix>>,
    carried: Option<FlatMatrix>,
}

impl PatchCovariances {
    /// The covariance of patch `a`'s [`CountsMap::quantities`] with a different
    /// patch `b`'s, which only the shared quantities carry, `G_a C_ss G_bᵀ` over
    /// those not held on a bound; for `a` = `b`, the part of
    /// [`Self::covariance`] they carry.  `None` where either patch is outside
    /// the grid or has no [`Self::sensitivity`], or the map has no
    /// [`CountsMap::shared_covariance`].
    pub fn cross_covariance(&self, a: (usize, usize), b: (usize, usize)) -> Option<FlatMatrix> {
        let left = self.sensitivity.get(a)?.as_ref()?;
        let right = self.sensitivity.get(b)?.as_ref()?;
        let shared = self.carried.as_ref()?;
        let k = shared.nrows;
        let undetermined = |patch: (usize, usize), i: usize| {
            self.covariance[patch]
                .as_ref()
                .is_none_or(|covariance| covariance.get(i, i).is_nan())
        };
        let mut cross = FlatMatrix::zeros(left.nrows, right.nrows);
        for i in 0..left.nrows {
            for j in 0..right.nrows {
                *cross.get_mut(i, j) = if undetermined(a, i) || undetermined(b, j) {
                    f64::NAN
                } else {
                    (0..k)
                        .flat_map(|s| (0..k).map(move |t| (s, t)))
                        .map(|(s, t)| left.get(i, s) * shared.get(s, t) * right.get(j, t))
                        .sum()
                };
            }
        }
        Some(cross)
    }
}

/// Why a map fit fits its regions again.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sweep {
    /// Each region's first fit, after its open-beam fit.
    Start,
    /// A trial step of the shared quantities.
    Trial,
    /// A fit that measures each sample run's overdispersion again; first-hit runs keep unit weight.
    Weights,
    /// A fit of the patches left out of the shared quantities.
    Failed,
}

/// What a map fit has just done.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MapProgress {
    /// The fit of the fitted patches' summed pixels, tried as the shared quantities' start.
    Summed {
        /// `None` as it begins; then whether it converged and the map starts at its values.
        used: Option<bool>,
    },
    /// A fit of the whole map begins.
    Pass {
        /// Its number, from 1, among the fits [`fit_map`] makes of the map.
        pass: usize,
    },
    /// One more region's fit of a sweep has ended, in a fit or a failure.
    Region {
        /// Why the regions are fitted.
        sweep: Sweep,
        /// Fits of this sweep ended so far; events can arrive out of this order.
        done: usize,
        /// Regions this sweep fits.
        of: usize,
    },
    /// The shared quantities' Newton decrement at the regions' last fits.
    Decrement {
        /// Newton steps and refits for new window bins so far in this pass, as [`CountsMap::steps`].
        steps: usize,
        /// `½ gᵀF⁺g` of the shared quantities.
        decrement: f64,
    },
    /// A trial step of the shared quantities is fitted.
    Trial {
        /// The step's number in this pass, counted as [`CountsMap::steps`].
        steps: usize,
        /// Times the step was halved.
        halving: usize,
        /// Change of the objective by the quadratic model `gᵀδ + ½ δᵀFδ`.
        predicted: f64,
        /// Change of the objective at the trial's fits; NaN when one failed.
        change: f64,
    },
}

impl fmt::Display for MapProgress {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Summed { used: None } => write!(f, "fit of the summed area begins"),
            Self::Summed { used: Some(true) } => {
                write!(f, "the map starts at the summed area's fit")
            }
            Self::Summed { used: Some(false) } => {
                write!(f, "the summed area's fit gave no start")
            }
            Self::Pass { pass } => write!(f, "fit {pass} of the map"),
            Self::Region { sweep, done, of } => {
                let why = match sweep {
                    Sweep::Start => "first fits",
                    Sweep::Trial => "trial step",
                    Sweep::Weights => "overdispersion fits",
                    Sweep::Failed => "fits of patches left out",
                };
                write!(f, "{why}: region {done} of {of}")
            }
            Self::Decrement { steps, decrement } => {
                write!(f, "Newton decrement {decrement:.3e} after {steps} steps")
            }
            Self::Trial {
                steps,
                halving,
                predicted,
                change,
            } => write!(
                f,
                "step {steps} halved {halving} times: objective change {change:.3e}, \
                 {predicted:.3e} predicted"
            ),
        }
    }
}

/// Fit `map.material` in each patch of `binning`×`binning` pixels whose
/// pixels not excluded all lie behind the sample, and the empty pixels not
/// excluded as one region with no material, as one counts fit whose regions
/// share the normalization, the time and room backgrounds per pixel, `t0`,
/// the flight path and the pulse: one clock, one flight path, one moderator, one proton
/// beam, and a detector efficiency that changes between the runs alike in
/// every pixel.  A region's counts are the sums over its pixels; each has its
/// own beam, background and gamma transmission, and its time and room
/// backgrounds are those per pixel times its pixels.  The empty pixels pin the normalization
/// when their `b0` is known.
///
/// Each region's open-beam fit, which starts its beam and weights its
/// open-beam run, takes the time and room backgrounds' starting numbers as
/// known; the map is fitted again with them at its fitted numbers, up to twenty times,
/// until those change the counts the open-beam fits took as known by
/// the selected count-law change metric at most [`BOUND`] over every region's open-beam
/// bins, as [`fit_counts`](crate::counts_fit::fit_counts) does; from the
/// third time on each region keeps the beam intervals its second open-beam
/// fit chose.  A map that has not settled after twenty is unconverged.
///
/// Unless a run is counted by the first-hit law, fewer than two patches are
/// fitted or no shared quantity is, the shared quantities start at their
/// values in a fit of the fitted patches' pixels as one patch, where that fit
/// converges; this moves where the steps start, not the fit.
///
/// The fit is the joint one of [`fit_counts`](crate::counts_fit::fit_counts),
/// found region by region.  With the shared quantities held, each region is
/// fitted alone, in parallel, leaving out the bins of its material's windows
/// at the shared values the steps last stopped at, first the map's starting
/// ones, and gives its information and slope on them
/// with its own quantities and beam profiled out; their sum, with the
/// calibration's prior and each measured shared quantity's, sets a Newton
/// step on the shared quantities, clamped
/// to their bounds, with one on a bound its slope pushes out of held there.
/// From its second fit on, a region keeps the beam intervals of its first
/// and starts from its last answer.
/// A trial step fits each region once, on the flight-time grid of its last
/// fit and with each run at the overdispersion that fit weighted it with, so
/// the trial minimises the objective the step was computed for; the grid is kept
/// at any trial's values, and neutrons from flight times outside it are not
/// counted.  A step that raises the regions'
/// summed deviance plus those priors' penalty, or at which a fitted patch
/// fails, is halved, up to ten times.  When the steps' Newton decrement
/// falls below [`NEWTON_DECREMENT_TOL`], every region not left out is fitted
/// again at the values reached: it measures its sample run's overdispersion
/// again, a first-hit run keeping unit weight,
/// counting in it the leverage the shared quantities have on its bins, as
/// the joint fit does, and builds and halves its grid at those values by the
/// joint fit's rules.  The steps stop when the decrement is below that tolerance at such
/// fits, with the window bins of the values they stop at left out; refitting
/// the regions with new window bins counts as a step.  Twenty
/// steps, a step that cannot fall, or a failure of the empty pixels at
/// the smallest halving of a step or at their refit at the current values end
/// the map unconverged.  The shared information and each region's
/// information on its own quantities are inverted as [`information_inverse`]
/// inverts them, the shared one scaled to its diagonal before the regions'
/// own quantities are profiled out, with the rounding of one region's bins:
/// the steps take every direction the information spans, and a quantity
/// along a direction it does not determine, or moving along one through the
/// shared quantities, has a NaN covariance.  Each region halves its grid toward
/// its share of the map's counts times [`BOUND`]; one that reaches the point cap
/// first keeps its last grid.  A converged map's summed spread is within the
/// `BOUND` the joint fit holds it to.
///
/// A patch whose fit fails, does not converge, or ends at a fitted
/// temperature of 1 K or 5000 K, at the starting shared values, at the
/// smallest halving of a step none of whose halvings is taken, or at a refit
/// at the current values, adds nothing to the shared quantities; it is fitted again after every step taken and
/// adds to them again once it fits.  A patch left out at the end is
/// [`CountsMap::failed`].
///
/// A patch has one density per isotope and one temperature: where its
/// pixels differ, these are the uniform fit of the patch's summed counts,
/// which differs from the pixels' beam-weighted means.
///
/// The map holds, for each patch, its summed counts and its fits at the
/// current and the trial shared values, so its memory is up to several
/// times that of the counts it is given, and one flight-time grid, with its
/// arrival probabilities, for each grid its regions differ in; each
/// region's grid gets finer as the number of regions grows.
///
/// # Errors
/// Everything [`MapMeasurement::patches`] refuses;
/// [`PipelineError::InvalidParameter`] if a pixel is both behind the sample
/// and empty, a density, the temperature, the thickness variance, a
/// background term, the gamma transmission, the capture gammas or the
/// in-scatter of the sample's patches is [`Value::Measured`], which would
/// count its measurement once per patch, a term of the empty pixels' background is
/// [`Value::Measured`], the material carries resonance covariances, which a
/// map does not yet carry, a count of a pixel summed into a region is not a
/// whole non-negative number, or no patch is fitted; every refusal of
/// [`fit_counts`](crate::counts_fit::fit_counts) for the material, the
/// backgrounds, the shared quantities and the pulse's calibration;
/// [`PipelineError::Fitting`] if the pulse's calibration has a covariance
/// that cannot be inverted or an eigendecomposition fails;
/// [`PipelineError::ShapeMismatch`] or [`PipelineError::InvalidParameter`] for
/// live fractions `fit_counts` refuses; [`PipelineError::FlightTimeGrid`] if
/// the grid refuses the time edges at the starting shared values.
/// [`PipelineError::InvalidParameter`] naming the first failing patch and its
/// error when no patch fits at the starting shared values, or naming the
/// empty pixels when their fit fails there; [`PipelineError::InvalidParameter`]
/// with the last patch's reason when every patch is left out later.
pub fn fit_map<'a>(
    map: &MapMeasurement<'a>,
    calibration: &Calibration,
) -> Result<CountsMap<'a>, PipelineError> {
    fit_map_reporting(map, calibration, &|_| {})
}

/// [`fit_map`], calling `progress` with each [`MapProgress`] as it happens.
///
/// `progress` is called from the threads that fit the regions.
///
/// # Errors
/// As [`fit_map`].
pub fn fit_map_reporting<'a>(
    map: &MapMeasurement<'a>,
    calibration: &Calibration,
    progress: &(dyn Fn(MapProgress) + Sync),
) -> Result<CountsMap<'a>, PipelineError> {
    fit_map_started(map, calibration, true, progress)
}

/// [`fit_map_reporting`] from the map's own starting values, without the fit
/// of the summed area.
///
/// # Errors
/// As [`fit_map`].
pub fn fit_map_as_started<'a>(
    map: &MapMeasurement<'a>,
    calibration: &Calibration,
    progress: &(dyn Fn(MapProgress) + Sync),
) -> Result<CountsMap<'a>, PipelineError> {
    fit_map_started(map, calibration, false, progress)
}

/// The shared quantities, in [`SHARED`]'s order, after a fit of the pixels of
/// every patch behind the sample as one patch.
///
/// `None` where a run is counted by the first-hit law, which forbids summing
/// pixels, fewer than two patches or no quantity of `shared` are fitted, or
/// that fit fails or does not converge.
fn summed_start(
    map: &MapMeasurement<'_>,
    calibration: &Calibration,
    shared: &Measurement,
    open: Bypass,
    progress: &(dyn Fn(MapProgress) + Sync),
) -> Option<Vec<f64>> {
    if map.first_hit.iter().any(Option::is_some) {
        return None;
    }
    let quantities = shared_parameters(shared, calibration).ok()?;
    if quantities.iter().all(|(_, parameter)| parameter.fixed) {
        return None;
    }
    let patches = map.patches().ok()?;
    let fitted = patches.iter().filter(|&&kind| kind == Patch::Sample);
    if fitted.count() < 2 {
        return None;
    }
    let (height, width) = map.excluded.dim();
    let b = map.binning;
    let outside = Array2::from_shape_fn((height, width), |(y, x)| {
        map.excluded[(y, x)] || patches[(y / b, x / b)] != Patch::Sample
    });
    let nowhere = Array2::from_elem((height, width), false);
    let whole = MapMeasurement {
        binning: height.max(width),
        excluded: outside.view(),
        empty: nowhere.view(),
        ..map.clone()
    };
    progress(MapProgress::Summed { used: None });
    let start = fit_map_from(&whole, calibration, open, None, None, &|_| {})
        .ok()
        .filter(|(fit, _)| fit.converged)
        .map(|(_, values)| values);
    progress(MapProgress::Summed {
        used: Some(start.is_some()),
    });
    start
}

fn fit_map_started<'a>(
    map: &MapMeasurement<'a>,
    calibration: &Calibration,
    summed: bool,
    progress: &(dyn Fn(MapProgress) + Sync),
) -> Result<CountsMap<'a>, PipelineError> {
    map.patches()?;
    let shared = Measurement {
        time_edges_us: Vec::new(),
        charge_ratio: map.charge_ratio,
        normalization: map.normalization,
        time_background: map.time_background,
        room_background: map.room_background,
        spread: None,
        environment_scatter: None,
        filter: None,
        regions: Vec::new(),
    };
    let mut open = starting_bypass(&shared)?;
    let bins = starts_and_widths_us(&map.time_edges_us);
    let frames = open_frames(map.room_background.as_ref());
    let empty_pixels: Vec<(usize, usize)> = map
        .empty
        .indexed_iter()
        .filter(|&(pixel, &e)| e && !map.excluded[pixel])
        .map(|(pixel, _)| pixel)
        .collect();
    let start = summed
        .then(|| summed_start(map, calibration, &shared, open, progress))
        .flatten();
    let mut intervals: Option<Vec<Option<usize>>> = None;
    for passes in 1..=MOST_PASSES {
        progress(MapProgress::Pass { pass: passes });
        let (result, _) = fit_map_from(
            map,
            calibration,
            open,
            intervals.as_deref(),
            start.as_deref(),
            progress,
        )?;
        let fitted = Bypass {
            time: result.time_background,
            room: result.room_background,
        };
        let used = open.open_counts_per_pixel(&bins, 0.0, frames);
        let now = fitted.open_counts_per_pixel(&bins, 0.0, frames);
        let regions = || {
            result
                .fits
                .indexed_iter()
                .filter_map(|(patch, fit)| Some((fit.as_ref()?, map.pixels(patch))))
                .chain(result.empty.as_ref().map(|fit| (fit, empty_pixels.clone())))
        };
        let mut spread = 0.0;
        for (fit, pixels) in regions() {
            let [live, _] = map.region_lives(&pixels)?;
            spread += background_change_spread(
                &fit.arrivals,
                &fit.observations,
                live.as_deref(),
                &pixels,
                &used,
                &now,
            );
        }
        if !result.converged || spread <= BOUND {
            return Ok(result);
        }
        if passes == MOST_PASSES {
            return Ok(result.unsettled(format!(
                "the open-beam fits' time and room backgrounds did not settle in {MOST_PASSES} \
                 fits"
            )));
        }
        if passes >= 2 {
            intervals.get_or_insert_with(|| {
                result
                    .patches
                    .indexed_iter()
                    .filter(|&(_, &kind)| kind == Patch::Sample)
                    .map(|(patch, _)| result.fits[patch].as_ref().map(|f| f.beam.intervals()))
                    .chain(
                        (!empty_pixels.is_empty())
                            .then(|| result.empty.as_ref().map(|f| f.beam.intervals())),
                    )
                    .collect()
            });
        }
        open = fitted;
    }
    unreachable!("the passes end at MOST_PASSES")
}

fn fit_map_from<'a>(
    map: &MapMeasurement<'a>,
    calibration: &Calibration,
    open: Bypass,
    intervals: Option<&[Option<usize>]>,
    start: Option<&[f64]>,
    progress: &(dyn Fn(MapProgress) + Sync),
) -> Result<(CountsMap<'a>, Vec<f64>), PipelineError> {
    let invalid = |message: String| Err(PipelineError::InvalidParameter(message));
    let patches = map.patches()?;
    if map.sample.iter().zip(&map.empty).any(|(&s, &e)| s && e) {
        return invalid("a pixel is both behind the sample and empty".into());
    }
    let material = &map.material;
    if material
        .isotopes
        .iter()
        .map(|(_, density)| density)
        .chain([&material.temperature_k, &material.thickness_variance])
        .chain(&map.background)
        .chain([
            &map.gamma_transmission,
            &map.capture_gammas,
            &map.in_scatter,
        ])
        .any(|value| matches!(value, Value::Measured { .. }))
    {
        return invalid(
            "a measured density, temperature, thickness variance, background, gamma \
             transmission, capture gammas or in-scatter of the sample's patches would count its \
             measurement once per patch; give it known, fitted or within bounds"
                .into(),
        );
    }
    if !material.covariances.is_empty() {
        return invalid("a map does not yet carry the resonance parameters' covariance".into());
    }
    if map
        .empty_background
        .iter()
        .any(|value| matches!(value, Value::Measured { .. }))
    {
        return invalid(
            "a measured background of the empty pixels is not supported by the map's region by \
             region fit; give it known, fitted or within bounds"
                .into(),
        );
    }
    let fitted_patches: Vec<(usize, usize)> = patches
        .indexed_iter()
        .filter(|&(_, &kind)| kind == Patch::Sample)
        .map(|(patch, _)| patch)
        .collect();
    if fitted_patches.is_empty() {
        let b = map.binning;
        return invalid(format!(
            "no patch of {b}×{b} pixels has all its pixels not excluded behind the sample"
        ));
    }
    let empty: Vec<(usize, usize)> = map
        .empty
        .indexed_iter()
        .filter(|&(pixel, &e)| e && !map.excluded[pixel])
        .map(|(pixel, _)| pixel)
        .collect();
    let region =
        |pixels: &[(usize, usize)], background, gamma_transmission, material: Option<Material>| {
            let [open_counts, sample_counts] = summed(map, pixels)?;
            let [open_live, sample_live] = map.region_lives(pixels)?;
            Ok::<_, PipelineError>(Region {
                first_hit: map.region_first_hit(pixels)?,
                open_counts,
                sample_counts,
                open_live,
                sample_live,
                background,
                pixels: pixels.len() as f64,
                gamma_transmission,
                capture_gammas: if material.is_some() {
                    map.capture_gammas
                } else {
                    Value::Known(0.0)
                },
                in_scatter: if material.is_some() {
                    map.in_scatter
                } else {
                    Value::Known(0.0)
                },
                timing_offset_us: Value::Known(0.0),
                material,
            })
        };
    let mut regions = fitted_patches
        .iter()
        .map(|&patch| {
            region(
                &map.pixels(patch),
                map.background,
                map.gamma_transmission,
                Some(material.clone()),
            )
        })
        .collect::<Result<Vec<Region>, PipelineError>>()?;
    if !empty.is_empty() {
        regions.push(region(
            &empty,
            map.empty_background,
            Value::Known(1.0),
            None,
        )?);
    }
    let measurement = |normalization, time_background, room_background, regions| Measurement {
        time_edges_us: map.time_edges_us.clone(),
        charge_ratio: map.charge_ratio,
        normalization,
        time_background,
        room_background,
        spread: None,
        environment_scatter: None,
        filter: None,
        regions,
    };

    let template = |background, gamma_transmission, material: Option<Material>| Region {
        open_counts: Vec::new(),
        sample_counts: Vec::new(),
        first_hit: [None, None],
        open_live: None,
        sample_live: None,
        background,
        pixels: 1.0,
        gamma_transmission,
        capture_gammas: if material.is_some() {
            map.capture_gammas
        } else {
            Value::Known(0.0)
        },
        in_scatter: if material.is_some() {
            map.in_scatter
        } else {
            Value::Known(0.0)
        },
        timing_offset_us: Value::Known(0.0),
        material,
    };
    checked(
        &measurement(
            map.normalization,
            map.time_background,
            map.room_background,
            std::iter::once(template(
                map.background,
                map.gamma_transmission,
                Some(material.clone()),
            ))
            .chain(
                (!empty.is_empty())
                    .then(|| template(map.empty_background, Value::Known(1.0), None)),
            )
            .collect(),
        ),
        calibration,
    )?;
    let parameters = shared_parameters(
        &measurement(
            map.normalization,
            map.time_background,
            map.room_background,
            vec![],
        ),
        calibration,
    )?;
    let at = |role: Role| {
        SHARED
            .iter()
            .position(|&shared| shared == role)
            .expect("a shared role")
    };
    let (time_background, room, t0) = (
        at(Role::TimeBackground(0)),
        at(Role::RoomBackground),
        at(Role::T0),
    );
    let instrument = t0..SHARED.len();
    let fitted: Vec<usize> = (0..SHARED.len())
        .filter(|&i| !parameters[i].1.fixed)
        .collect();
    let roles: Vec<Role> = fitted.iter().map(|&i| SHARED[i]).collect();
    let k = fitted.len();
    let mut prior = Mat::<f64>::zeros(k, k);
    let mut center = vec![0.0; k];
    for (a, &i) in fitted.iter().enumerate() {
        if let Value::Measured { value, sd } = parameters[i].0 {
            prior[(a, a)] = 1.0 / (sd * sd);
            center[a] = value;
        }
    }
    let mut calibrated = None;
    if let Some(pulse) = &calibration.pulse.prior {
        let at: Vec<usize> = pulse
            .numbers
            .iter()
            .map(|&n| fitted.iter().position(|&i| SHARED[i] == Role::Pulse(n)))
            .collect::<Option<_>>()
            .expect("a calibrated number is fitted");
        let numbers = Prior::correlated(&at, &pulse.mean, &pulse.covariance)?;
        let inverse = Mat::from_fn(at.len(), at.len(), |a, b| pulse.covariance.get(a, b))
            .llt(Side::Lower)
            .map_err(|e| FittingError::EvaluationFailed(format!("{e:?}")))?
            .inverse();
        for (a, &i) in at.iter().enumerate() {
            center[i] = pulse.mean[a];
            for (b, &j) in at.iter().enumerate() {
                prior[(i, j)] = inverse[(a, b)];
            }
        }
        calibrated = Some((numbers, at));
    }
    let penalty = |values: &[f64]| -> (f64, Vec<f64>) {
        let offset: Vec<f64> = (0..k).map(|a| values[fitted[a]] - center[a]).collect();
        let slope: Vec<f64> = (0..k)
            .map(|a| (0..k).map(|b| prior[(a, b)] * offset[b]).sum())
            .collect();
        (
            0.5 * offset.iter().zip(&slope).map(|(o, s)| o * s).sum::<f64>(),
            slope,
        )
    };

    // The open-beam fits keep the map's own starting values, whatever start is
    // given, so the start leaves the objective as it is.
    let own: Vec<f64> = parameters.iter().map(|(_, p)| p.value).collect();
    let origin_us = BEAM_ORIGIN_US;
    let mut values = own.clone();
    if let Some(start) = start {
        for &i in &fitted {
            let parameter = &parameters[i].1;
            values[i] = start[i].clamp(parameter.lower, parameter.upper);
        }
    }
    let open_per_pixel = open.open_counts_per_pixel(
        &starts_and_widths_us(&map.time_edges_us),
        0.0,
        open_frames(map.room_background.as_ref()),
    );
    let bins = map.open_counts.dim().0;
    let (t_low, t_high) = TEMPERATURE_BOUNDS_K;
    let fitted_temperature = !matches!(material.temperature_k, Value::Known(_));
    let labels: Vec<String> = fitted_patches
        .iter()
        .map(|patch| format!("patch {patch:?}"))
        .chain((!empty.is_empty()).then(|| "the empty pixels".to_string()))
        .collect();
    let patch_count = fitted_patches.len();
    let held_at = |values: &[f64]| {
        let known = |i: usize| Value::Known(values[t0 + i]);
        Calibration {
            t0_us: known(0),
            flight_path_m: known(1),
            pulse: Pulse {
                alpha: [known(2), known(3)],
                beta: [known(4), known(5)],
                exponents: [known(11), known(12)],
                r: known(6),
                fwhm_squared_us2: known(7),
                r_high: calibration.pulse.r_high.map(|_| known(8)),
                detector_tail: calibration
                    .pulse
                    .detector_tail
                    .map(|_| [known(9), known(10)]),
                prior: None,
                ..calibration.pulse.clone()
            },
        }
    };
    let starting = held_at(&own);
    let excluded_at = |values: &[f64]| -> Vec<Vec<usize>> {
        regions
            .iter()
            .map(|region| {
                excluded_bins(
                    &map.time_edges_us,
                    region.material.as_ref(),
                    &values[instrument.clone()],
                    calibration.pulse.storage_span(),
                )
            })
            .collect()
    };
    let excluded = RwLock::new(excluded_at(&values));
    let counted_in =
        |region: &Region| -> f64 { region.open_counts.iter().chain(&region.sample_counts).sum() };
    let all_counts: f64 = regions.iter().map(counted_in).sum();
    let budgets: Vec<f64> = regions
        .iter()
        .map(|region| BOUND * counted_in(region) / all_counts)
        .collect();
    // Regions whose fits end on equal grids share one copy.
    let grids: Mutex<Vec<Arc<FlightTimeGrid>>> = Mutex::new(Vec::new());
    let shared_grid = |grid: Arc<FlightTimeGrid>| -> Arc<FlightTimeGrid> {
        let mut grids = grids.lock().expect("the grids");
        grids.retain(|one| Arc::strong_count(one) > 1);
        match grids.iter().find(|one| same_grid(one, &grid)) {
            Some(one) => Arc::clone(one),
            None => {
                grids.push(Arc::clone(&grid));
                grid
            }
        }
    };
    let fit_region = |r: usize,
                      values: &[f64],
                      previous: Option<&Kept>,
                      shared_leverage: Option<f64>,
                      hold: bool|
     -> Swept {
        let held = held_at(values);
        let label = &labels[r];
        let one = measurement(
            Value::Known(values[at(Role::Normalization)]),
            std::array::from_fn(|i| Value::Known(values[time_background + i])),
            map.room_background.map(|room_background| RoomBackground {
                rate: Value::Known(values[room]),
                ..room_background
            }),
            vec![restarted(&regions[r], previous.map(|kept| &kept.fit))],
        );
        let beam = match previous {
            Some(kept) => BeamStart {
                beam: kept.fit.beam.clone(),
                log_level: kept.log_level,
                overdispersion: kept.fit.overdispersion[0],
                at_limit: kept.fit.beam_at_limit,
                ladder_end: kept.fit.beam_ladder_end.clone(),
            },
            None => {
                let known: Vec<f64> = open_per_pixel
                    .iter()
                    .map(|g| regions[r].pixels * g)
                    .collect();
                open_beam_with_intervals(
                    &map.time_edges_us,
                    &regions[r].open_counts,
                    &starting,
                    regions[r].first_hit[0].as_ref().map_or(
                        Acquisition::Poisson(regions[r].open_live.as_deref()),
                        Acquisition::FirstHit,
                    ),
                    Some(&known),
                    Rungs {
                        kept: intervals.and_then(|chosen| chosen[r]),
                        at_most: None,
                    },
                    None,
                )
                .map_err(|e| named(label, e))?
                .into()
            }
        };
        let log_level = beam.log_level;
        let starts = Starts {
            beams: vec![beam],
            origin_us,
            shared_leverage: shared_leverage.map(|extra| vec![extra]),
            bound: budgets[r],
            at_cap: AtCap::Kept,
            excluded: vec![excluded.read().expect("the bin lists")[r].clone()],
            held: previous.filter(|_| hold).map(|kept| Held {
                overdispersions: vec![kept.fit.overdispersion],
                grid: kept.grid.clone(),
            }),
        };
        let (fit, answer) = fit_counts_answer(&one, &held, BeamStarts::Given(&starts), None)
            .map_err(|e| named(label, e))?;
        let region_fit = fit.regions.into_iter().next().expect("one region");
        let edge = fitted_temperature
            && region_fit
                .temperature_k
                .is_some_and(|t| t == t_low || t == t_high);
        if let Some(why) = refused(
            label,
            edge.then_some((t_low, t_high)),
            (!fit.converged).then(|| fit.unconverged.as_deref().unwrap_or("no reason given")),
        ) {
            return Err(PipelineError::InvalidParameter(why));
        }
        let mut terms = answer
            .region_terms(0, &roles)
            .map_err(|e| named(label, e))?;
        if fit.unbounded.is_none() {
            terms.unbounded = None;
        }
        let (grid, halvings) = answer.halved();
        Ok(Inner {
            log_level,
            fit: region_fit,
            deviance: fit.deviance,
            terms,
            grid: (shared_grid(grid), halvings),
            spread: answer.spread(),
        })
    };
    let sweep = |values: &[f64],
                 previous: &[Option<Kept>],
                 leverage: &[Option<f64>],
                 failures: &[Option<String>],
                 failed: bool,
                 sweep: Sweep|
     -> Vec<Option<Swept>> {
        let of = failures.iter().filter(|f| f.is_some() == failed).count();
        let done = AtomicUsize::new(0);
        (0..regions.len())
            .into_par_iter()
            .map(|r| {
                (failures[r].is_some() == failed).then(|| {
                    let hold = sweep == Sweep::Trial;
                    let one = fit_region(r, values, previous[r].as_ref(), leverage[r], hold);
                    let done = done.fetch_add(1, Ordering::Relaxed) + 1;
                    progress(MapProgress::Region { sweep, done, of });
                    one
                })
            })
            .collect()
    };
    let objective = |inner: &[Option<Inner>], weights: &[Option<Inner>]| -> f64 {
        inner
            .iter()
            .zip(weights)
            .zip(&regions)
            .filter_map(|((inner, weights), region)| {
                Some((inner.as_ref()?, weights.as_ref()?, region))
            })
            .map(|(inner, weights, _region)| {
                [&inner.fit.observations[0], &inner.fit.observations[1]]
                    .into_iter()
                    .zip(&inner.fit.arrivals)
                    .enumerate()
                    .map(|(run, (counts, predicted))| {
                        counts
                            .iter()
                            .zip(predicted)
                            .enumerate()
                            .filter(|(k, _)| run == 0 || !inner.fit.excluded_bins.contains(k))
                            .map(|(_, (&o, &mu))| o.half_deviance(mu))
                            .sum::<f64>()
                            / weight(&weights.fit, run)
                    })
                    .sum::<f64>()
            })
            .sum()
    };

    let mut failures: Vec<Option<String>> = vec![None; regions.len()];
    let mut leverage: Vec<Option<f64>> = vec![None; regions.len()];
    let mut previous: Vec<Option<Kept>> = regions.iter().map(|_| None).collect();
    let mut inner: Vec<Option<Inner>> = Vec::with_capacity(regions.len());
    let mut first_failure = None;
    for (r, swept) in sweep(
        &values,
        &previous,
        &leverage,
        &failures,
        false,
        Sweep::Start,
    )
    .into_iter()
    .enumerate()
    {
        match swept.expect("every region is fitted at the start") {
            Ok(one) => inner.push(Some(one)),
            Err(error) if r >= patch_count => return Err(error),
            Err(error) => {
                failures[r] = Some(error.to_string());
                first_failure.get_or_insert(error);
                inner.push(None);
            }
        }
    }
    if inner[..patch_count].iter().all(Option::is_none) {
        return Err(first_failure.expect("a patch failed"));
    }
    let absorb = |swept: Vec<Option<Swept>>,
                  inner: &mut [Option<Inner>],
                  failures: &mut [Option<String>]| {
        for (r, one) in swept.into_iter().enumerate() {
            match one {
                Some(Ok(one)) => {
                    failures[r] = None;
                    inner[r] = Some(one);
                }
                Some(Err(error)) => {
                    failures[r] = Some(error.to_string());
                    inner[r] = None;
                }
                None => {}
            }
        }
    };
    let none_left = |failures: &[Option<String>]| {
        let reason = failures[..patch_count].iter().flatten().last();
        invalid(format!(
            "every patch of the map failed; the last: {}",
            reason.map_or("", String::as_str)
        ))
    };
    let counted = 2 * bins;
    let inverse_over = |total: &Mat<f64>, diagonal: &[f64], set: &[usize]| {
        let mut block = FlatMatrix::zeros(set.len(), set.len());
        for (a, &i) in set.iter().enumerate() {
            for (b, &j) in set.iter().enumerate() {
                *block.get_mut(a, b) = total[(i, j)];
            }
        }
        let diagonal: Vec<f64> = set.iter().map(|&i| diagonal[i]).collect();
        information_inverse(&block, &diagonal, counted)
    };
    let mut steps = 0;
    let mut converged = false;
    let mut unconverged = None;
    let mut settled = false;
    let information = loop {
        keep(&mut previous, &inner);
        let (_, prior_slope) = penalty(&values);
        let mut gradient = prior_slope;
        let mut total = prior.clone();
        let mut diagonal: Vec<f64> = (0..k).map(|a| prior[(a, a)]).collect();
        for terms in inner.iter().flatten().map(|inner| &inner.terms) {
            for a in 0..k {
                gradient[a] += terms.gradient[a];
                diagonal[a] += terms.diagonal[a];
                for b in 0..k {
                    total[(a, b)] += terms.information.get(a, b);
                }
            }
        }
        let free: Vec<usize> = (0..k)
            .filter(|&a| {
                let (value, parameter) = (values[fitted[a]], &parameters[fitted[a]].1);
                !(value == parameter.lower && gradient[a] > 0.0
                    || value == parameter.upper && gradient[a] < 0.0)
            })
            .collect();
        let off_bounds: Vec<usize> = (0..k)
            .filter(|&a| {
                let (value, parameter) = (values[fitted[a]], &parameters[fitted[a]].1);
                value != parameter.lower && value != parameter.upper
            })
            .collect();
        let spread = inverse_over(&total, &diagonal, &off_bounds)?.spanned;
        for (shared_leverage, inner) in leverage.iter_mut().zip(&inner) {
            if let Some(Inner { terms, .. }) = inner {
                *shared_leverage = Some(
                    (0..off_bounds.len())
                        .flat_map(|a| (0..off_bounds.len()).map(move |b| (a, b)))
                        .map(|(a, b)| {
                            terms.counted_information.get(off_bounds[a], off_bounds[b])
                                * spread.get(a, b)
                        })
                        .sum(),
                );
            }
        }
        let covariance = inverse_over(&total, &diagonal, &free)?.spanned;
        let step: Vec<f64> = (0..free.len())
            .map(|a| {
                -(0..free.len())
                    .map(|b| covariance.get(a, b) * gradient[free[b]])
                    .sum::<f64>()
            })
            .collect();
        let decrement: f64 = -0.5
            * (0..free.len())
                .map(|a| gradient[free[a]] * step[a])
                .sum::<f64>();
        progress(MapProgress::Decrement { steps, decrement });
        if decrement < NEWTON_DECREMENT_TOL {
            let at_answer = excluded_at(&values);
            let moved = settled && at_answer != *excluded.read().expect("the bin lists");
            if settled && !moved {
                if let Some(why) = summed_unsettled(inner.iter().flatten().map(|i| i.spread), BOUND)
                {
                    unconverged = Some(why);
                    break None;
                }
                converged = true;
                let mut unbounded = Some((prior.clone(), penalty(&values).1));
                for terms in inner.iter().flatten().map(|inner| &inner.terms) {
                    match (&mut unbounded, &terms.unbounded) {
                        (Some((total, slope)), Some((information, region_slope))) => {
                            for a in 0..k {
                                slope[a] += region_slope[a];
                                for b in 0..k {
                                    total[(a, b)] += information.get(a, b);
                                }
                            }
                        }
                        _ => unbounded = None,
                    }
                }
                break Some((total, diagonal, unbounded));
            }
            if moved {
                if steps == MOST_STEPS {
                    unconverged = Some(format!("{MOST_STEPS} Newton steps did not converge"));
                    break None;
                }
                steps += 1;
                *excluded.write().expect("the bin lists") = at_answer;
                let retried = sweep(
                    &values,
                    &previous,
                    &leverage,
                    &failures,
                    true,
                    Sweep::Failed,
                );
                absorb(retried, &mut inner, &mut failures);
                keep(&mut previous, &inner);
            }
            let fitted = inner.iter().flatten().count();
            let swept = sweep(
                &values,
                &previous,
                &leverage,
                &failures,
                false,
                Sweep::Weights,
            );
            absorb(swept, &mut inner, &mut failures);
            if let Some(reason) = failures[patch_count..].iter().flatten().next() {
                unconverged = Some(reason.clone());
                break None;
            }
            if inner[..patch_count].iter().all(Option::is_none) {
                return none_left(&failures);
            }
            // Unsettled if these fits counted leverage of other window bins or a lost region.
            settled = !moved && inner.iter().flatten().count() == fitted;
            continue;
        }
        if steps == MOST_STEPS {
            unconverged = Some(format!("{MOST_STEPS} Newton steps did not converge"));
            break None;
        }
        steps += 1;
        let before = objective(&inner, &inner) + penalty(&values).0;
        let mut lost: Vec<(usize, String)> = Vec::new();
        let accepted = (0..=MOST_HALVINGS).find_map(|halving| {
            let mut trial = values.clone();
            for (a, &f) in free.iter().enumerate() {
                let parameter = &parameters[fitted[f]].1;
                trial[fitted[f]] = (values[fitted[f]] + step[a] / f64::powi(2.0, halving))
                    .clamp(parameter.lower, parameter.upper);
            }
            let swept = sweep(&trial, &previous, &leverage, &failures, false, Sweep::Trial);
            let moved: Vec<f64> = (0..free.len())
                .map(|a| trial[fitted[free[a]]] - values[fitted[free[a]]])
                .collect();
            let predicted: f64 = (0..free.len())
                .map(|a| {
                    let curved: f64 = (0..free.len())
                        .map(|b| total[(free[a], free[b])] * moved[b])
                        .sum();
                    moved[a] * (gradient[free[a]] + 0.5 * curved)
                })
                .sum();
            let report = |change: f64| {
                progress(MapProgress::Trial {
                    steps,
                    halving: halving as usize,
                    predicted,
                    change,
                });
            };
            lost = swept
                .iter()
                .enumerate()
                .filter_map(|(r, one)| match one {
                    Some(Err(error)) => Some((r, error.to_string())),
                    _ => None,
                })
                .collect();
            if !lost.is_empty() {
                report(f64::NAN);
                return None;
            }
            let candidate: Vec<Option<Inner>> = swept
                .into_iter()
                .map(|one| one.and_then(Result::ok))
                .collect();
            let change = objective(&candidate, &inner) + penalty(&trial).0 - before;
            report(change);
            (change <= 0.0).then_some((trial, candidate))
        });
        match accepted {
            Some((trial, candidate)) => {
                values = trial;
                inner = candidate;
                let retried = sweep(
                    &values,
                    &previous,
                    &leverage,
                    &failures,
                    true,
                    Sweep::Failed,
                );
                absorb(retried, &mut inner, &mut failures);
                settled = false;
            }
            None if !lost.is_empty() && lost.iter().all(|&(r, _)| r < patch_count) => {
                for (r, reason) in lost {
                    failures[r] = Some(format!("{reason} (at a halved step not taken)"));
                    inner[r] = None;
                }
                settled = false;
                if inner[..patch_count].iter().all(Option::is_none) {
                    return none_left(&failures);
                }
            }
            None => {
                let empty_first = lost
                    .iter()
                    .position(|&(r, _)| r >= patch_count)
                    .unwrap_or(0);
                unconverged = Some(lost.into_iter().nth(empty_first).map_or_else(
                    || "no halving of a Newton step lowered the objective".to_string(),
                    |(_, reason)| reason,
                ));
                break None;
            }
        }
    };

    let interior: Vec<usize> = (0..k)
        .filter(|&a| {
            let (value, parameter) = (values[fitted[a]], &parameters[fitted[a]].1);
            value != parameter.lower && value != parameter.upper
        })
        .collect();
    let embedded = |set: &[usize], inverse: &InformationInverse| {
        let mut covariance = FlatMatrix::zeros(k, k);
        covariance.data.fill(f64::NAN);
        for (a, &i) in set.iter().enumerate() {
            for (b, &j) in set.iter().enumerate() {
                if inverse.resolved[a] && inverse.resolved[b] {
                    *covariance.get_mut(i, j) = inverse.determined.get(a, b);
                }
            }
        }
        covariance
    };
    let interior_inverse = match &information {
        Some((total, diagonal, _)) => Some(inverse_over(total, diagonal, &interior)?),
        None => None,
    };
    let shared_covariance = interior_inverse
        .as_ref()
        .map(|inverse| embedded(&interior, inverse));
    let propagated = interior_inverse
        .as_ref()
        .map(|inverse| propagated(k, &interior, inverse));
    let null: Vec<Vec<f64>> = interior_inverse
        .iter()
        .flat_map(|inverse| &inverse.undetermined)
        .map(|direction| {
            let mut along = vec![0.0; k];
            for (a, &i) in interior.iter().enumerate() {
                along[i] = direction[a];
            }
            along
        })
        .collect();
    let every: Vec<usize> = (0..k).collect();
    let unbounded = match &information {
        Some((_, diagonal, Some((total, gradient)))) => {
            let inverse = inverse_over(total, diagonal, &every)?;
            let mean: Vec<f64> = (0..k)
                .map(|a| {
                    if inverse.resolved[a] {
                        values[fitted[a]]
                            - (0..k)
                                .map(|b| inverse.determined.get(a, b) * gradient[b])
                                .sum::<f64>()
                    } else {
                        f64::NAN
                    }
                })
                .collect();
            Some((mean, embedded(&every, &inverse)))
        }
        _ => None,
    };
    let pulse_consistency = match (&calibrated, &unbounded) {
        (Some((numbers, at)), Some((mean, inverse))) => {
            let mut posterior = FlatMatrix::zeros(at.len(), at.len());
            for (a, &i) in at.iter().enumerate() {
                for (b, &j) in at.iter().enumerate() {
                    *posterior.get_mut(a, b) = inverse.get(i, j);
                }
            }
            let estimate: Vec<f64> = at.iter().map(|&i| mean[i]).collect();
            consistency(numbers, &estimate, &posterior)?
        }
        _ => None,
    };
    let measured_pulls = unbounded.as_ref().map(|(mean, inverse)| {
        (0..k)
            .filter_map(|a| match parameters[fitted[a]].0 {
                Value::Measured { value, sd } => {
                    Some((mean[a] - value) / (sd * sd - inverse.get(a, a)).sqrt())
                }
                _ => None,
            })
            .collect()
    });
    let template: Vec<(Role, String)> = material
        .isotopes
        .iter()
        .enumerate()
        .filter(|(_, (_, density))| !matches!(density, Value::Known(_)))
        .map(|(isotope, (data, _))| {
            (
                Role::Density { region: 0, isotope },
                format!("density of {}", data.isotope),
            )
        })
        .chain(
            (!matches!(material.temperature_k, Value::Known(_)))
                .then(|| (Role::Temperature { region: 0 }, "temperature".to_string())),
        )
        .chain(
            (!matches!(material.thickness_variance, Value::Known(_))).then(|| {
                (
                    Role::ThicknessVariance { region: 0 },
                    "thickness variance".to_string(),
                )
            }),
        )
        .chain(
            map.background
                .iter()
                .enumerate()
                .filter(|(_, value)| !matches!(value, Value::Known(_)))
                .map(|(term, _)| {
                    (
                        Role::Background { region: 0, term },
                        BACKGROUND_TERMS[term].to_string(),
                    )
                }),
        )
        .chain(
            (!matches!(map.gamma_transmission, Value::Known(_))).then(|| {
                (
                    Role::GammaTransmission { region: 0 },
                    "gamma transmission".to_string(),
                )
            }),
        )
        .chain((!matches!(map.capture_gammas, Value::Known(_))).then(|| {
            (
                Role::CaptureGammas { region: 0 },
                "capture gammas".to_string(),
            )
        }))
        .chain(
            (!matches!(map.in_scatter, Value::Known(_)))
                .then(|| (Role::InScatter { region: 0 }, "in-scatter".to_string())),
        )
        .collect();
    let q = template.len();

    let (rows, cols) = patches.dim();
    let blank = Array2::from_elem((rows, cols), f64::NAN);
    let isotopes = material.isotopes.len();
    let mut densities = vec![blank.clone(); isotopes];
    let mut density_sd = vec![blank.clone(); isotopes];
    let mut temperature_k = blank.clone();
    let mut temperature_sd_k = blank.clone();
    let mut overdispersion = [blank.clone(), blank];
    let mut identified = Array2::from_elem((rows, cols), false);
    let mut failed = Array2::from_elem((rows, cols), None);
    let mut fits = Array2::from_elem((rows, cols), None);
    let mut covariance = Array2::from_elem((rows, cols), None);
    let mut sensitivity = Array2::from_elem((rows, cols), None);
    for (r, &patch) in fitted_patches.iter().enumerate() {
        let Some(Inner { fit, terms, .. }) = &inner[r] else {
            failed[patch] = failures[r].clone();
            continue;
        };
        let rows_of: Vec<Option<usize>> = template
            .iter()
            .map(|(role, _)| terms.quantities.iter().position(|q| q == role))
            .collect();
        let mut slopes = FlatMatrix::zeros(q, k);
        for (a, row) in rows_of.iter().enumerate() {
            for s in 0..k {
                *slopes.get_mut(a, s) = row.map_or(f64::NAN, |i| terms.sensitivity.get(i, s));
            }
        }
        let marginal = propagated.as_ref().map(|shared| {
            let mut marginal = FlatMatrix::zeros(q, q);
            for (a, row_a) in rows_of.iter().enumerate() {
                for (b, row_b) in rows_of.iter().enumerate() {
                    *marginal.get_mut(a, b) = match (row_a, row_b) {
                        (Some(i), Some(j)) => marginal_entry(
                            &terms.covariance,
                            &terms.sensitivity,
                            shared,
                            &null,
                            (*i, *j),
                        ),
                        _ => f64::NAN,
                    };
                }
            }
            marginal
        });
        let sd = |role: Role| {
            template
                .iter()
                .position(|(r, _)| *r == role)
                .zip(marginal.as_ref())
                .map_or(f64::NAN, |(a, marginal)| marginal.get(a, a).sqrt())
        };
        for (m, &density) in fit.densities.iter().enumerate() {
            densities[m][patch] = density;
            density_sd[m][patch] = sd(Role::Density {
                region: 0,
                isotope: m,
            });
        }
        temperature_k[patch] = fit.temperature_k.unwrap_or(f64::NAN);
        temperature_sd_k[patch] = sd(Role::Temperature { region: 0 });
        for (run, phi) in overdispersion.iter_mut().zip(fit.overdispersion) {
            run[patch] = phi.unwrap_or(f64::NAN);
        }
        identified[patch] = converged
            && template.iter().all(|&(role, _)| match role {
                Role::Density { isotope, .. } => {
                    sd(role).is_finite() || fit.densities[isotope] == 0.0
                }
                Role::Temperature { .. } => sd(role).is_finite(),
                _ => true,
            });
        fits[patch] = Some(fit.clone());
        covariance[patch] = marginal;
        sensitivity[patch] = Some(slopes);
    }

    let result = CountsMap {
        measurement: map.clone(),
        patches,
        fits,
        failed,
        empty: (!empty.is_empty())
            .then(|| inner.last().and_then(|i| i.as_ref().map(|i| i.fit.clone())))
            .flatten(),
        densities,
        density_sd,
        temperature_k,
        temperature_sd_k,
        overdispersion,
        identified,
        normalization: values[at(Role::Normalization)],
        time_background: std::array::from_fn(|i| values[time_background + i]),
        room_background: values[room],
        t0_us: values[t0],
        flight_path_m: values[t0 + 1],
        alpha: [values[t0 + 2], values[t0 + 3]],
        beta: [values[t0 + 4], values[t0 + 5]],
        exponents: [values[t0 + 11], values[t0 + 12]],
        r: values[t0 + 6],
        fwhm_squared_us2: values[t0 + 7],
        r_high: calibration.pulse.r_high.map(|_| values[t0 + 8]),
        detector_tail: calibration
            .pulse
            .detector_tail
            .map(|_| [values[t0 + 9], values[t0 + 10]]),
        shared: fitted
            .iter()
            .map(|&i| {
                [
                    "normalization",
                    "time background C",
                    "time background A",
                    "time background τ",
                    "time background D",
                    "room background ρ",
                    "t0",
                    "flight path",
                ]
                .into_iter()
                .chain(PULSE_NUMBERS)
                .nth(i)
                .expect("a shared quantity")
            })
            .collect(),
        shared_covariance,
        measured_pulls,
        pulse_consistency,
        quantities: template.into_iter().map(|(_, name)| name).collect(),
        covariances: PatchCovariances {
            covariance,
            sensitivity,
            carried: propagated,
        },
        deviance: inner.iter().flatten().map(|i| i.deviance).sum(),
        converged,
        unconverged,
        steps,
        grid_spread: inner.iter().flatten().map(|i| i.spread).sum(),
        grid_bound: BOUND,
    };
    Ok((result, values))
}

type Swept = Result<Inner, PipelineError>;

struct Inner {
    log_level: f64,
    fit: RegionFit,
    deviance: f64,
    terms: RegionTerms,
    grid: (Arc<FlightTimeGrid>, usize),
    spread: f64,
}

struct Kept {
    fit: RegionFit,
    log_level: f64,
    grid: (Arc<FlightTimeGrid>, usize),
}

fn same_grid(a: &FlightTimeGrid, b: &FlightTimeGrid) -> bool {
    a.flight_times_us().len() == b.flight_times_us().len()
        && a.range_us() == b.range_us()
        && a.t0_us() == b.t0_us()
        && a.flight_path_m() == b.flight_path_m()
        && a.pulse().params() == b.pulse().params()
}

fn keep(previous: &mut [Option<Kept>], inner: &[Option<Inner>]) {
    for (kept, inner) in previous.iter_mut().zip(inner) {
        if let Some(inner) = inner {
            *kept = Some(Kept {
                fit: inner.fit.clone(),
                log_level: inner.log_level,
                grid: inner.grid.clone(),
            });
        }
    }
}

fn propagated(k: usize, interior: &[usize], inverse: &InformationInverse) -> FlatMatrix {
    let mut propagated = FlatMatrix::zeros(k, k);
    for (a, &i) in interior.iter().enumerate() {
        for (b, &j) in interior.iter().enumerate() {
            *propagated.get_mut(i, j) = inverse.determined.get(a, b);
        }
    }
    propagated
}

fn marginal_entry(
    covariance: &FlatMatrix,
    sensitivity: &FlatMatrix,
    shared: &FlatMatrix,
    null: &[Vec<f64>],
    (i, j): (usize, usize),
) -> f64 {
    let coupled = |i: usize| moves_along(|s| sensitivity.get(i, s), null);
    if coupled(i) || coupled(j) {
        return f64::NAN;
    }
    let k = shared.nrows;
    covariance.get(i, j)
        + (0..k)
            .flat_map(|s| (0..k).map(move |t| (s, t)))
            .map(|(s, t)| sensitivity.get(i, s) * shared.get(s, t) * sensitivity.get(j, t))
            .sum::<f64>()
}

fn moves_along(sensitivity: impl Fn(usize) -> f64, null: &[Vec<f64>]) -> bool {
    null.iter().any(|direction| {
        let terms: Vec<f64> = direction
            .iter()
            .enumerate()
            .map(|(s, &v)| sensitivity(s) * v)
            .collect();
        let magnitude: f64 = terms.iter().map(|t| t.abs()).sum();
        terms.iter().sum::<f64>().abs() > f64::EPSILON.sqrt() * magnitude
    })
}

/// Why the patches' grids have not settled: their summed grid-change spread above `bound`
/// or not finite.
///
/// Each spread is the two last grids' prediction change at the fine grid's fit, in the
/// count law's metric; the spreads add over bins.
fn summed_unsettled(spreads: impl IntoIterator<Item = f64>, bound: f64) -> Option<String> {
    let total: f64 = spreads.into_iter().sum();
    (total.is_nan() || total > bound).then(|| {
        format!(
            "the patches' summed grid-change spread is {total:.2e} against a bound of {bound:.2e}"
        )
    })
}

/// Why patch `label`'s fit is refused, naming both a temperature on `bounds` (K) and an
/// unconverged fit's reason; `None` when neither holds.
fn refused(label: &str, bounds: Option<(f64, f64)>, unconverged: Option<&str>) -> Option<String> {
    let bound = bounds.map(|(low, high)| format!("its temperature ended at {low} K or {high} K"));
    let fit = unconverged.map(|reason| format!("its fit did not converge ({reason})"));
    let why: Vec<String> = bound.into_iter().chain(fit).collect();
    (!why.is_empty()).then(|| format!("{label}: {}", why.join(", and ")))
}

fn named(label: &str, error: PipelineError) -> PipelineError {
    match error {
        PipelineError::InvalidParameter(_) | PipelineError::ShapeMismatch(_) => {
            labelled(label, error)
        }
        other => PipelineError::InvalidParameter(format!("{label}: {other}")),
    }
}

fn weight(fit: &RegionFit, run: usize) -> f64 {
    1.0 / fit.likelihood_weights[run]
}

fn restarted(region: &Region, previous: Option<&RegionFit>) -> Region {
    let mut region = region.clone();
    let Some(fit) = previous else {
        return region;
    };
    if let Some(material) = &mut region.material {
        for ((_, density), &at) in material.isotopes.iter_mut().zip(&fit.densities) {
            *density = restart(*density, at);
        }
        if let Some(t) = fit.temperature_k {
            material.temperature_k = restart(material.temperature_k, t);
        }
        if let Some(v) = fit.thickness_variance {
            material.thickness_variance = restart(material.thickness_variance, v);
        }
    }
    for (term, &at) in region.background.iter_mut().zip(&fit.background) {
        *term = restart(*term, at);
    }
    region.gamma_transmission = restart(region.gamma_transmission, fit.gamma_transmission);
    region.capture_gammas = restart(region.capture_gammas, fit.capture_gammas);
    region.in_scatter = restart(region.in_scatter, fit.in_scatter);
    region
}

fn restart(value: Value, at: f64) -> Value {
    match value {
        Value::Fitted(_) => Value::Fitted(at),
        Value::Within { lower, upper, .. } => Value::Within {
            start: at,
            lower,
            upper,
        },
        Value::Known(_) | Value::Measured { .. } => value,
    }
}

fn summed(
    map: &MapMeasurement<'_>,
    pixels: &[(usize, usize)],
) -> Result<[Vec<f64>; 2], PipelineError> {
    let bins = map.open_counts.dim().0;
    let mut sums = [vec![0.0; bins], vec![0.0; bins]];
    for ((run, counts), sum) in [
        ("open-beam", map.open_counts),
        ("sample", map.sample_counts),
    ]
    .into_iter()
    .zip(&mut sums)
    {
        for &(y, x) in pixels {
            for (k, (&count, total)) in counts
                .slice(s![.., y, x])
                .iter()
                .zip(sum.iter_mut())
                .enumerate()
            {
                if !whole(count) {
                    return Err(PipelineError::InvalidParameter(format!(
                        "{run} counts must be whole non-negative numbers, got {count} in bin \
                         {k} of pixel ({y}, {x})"
                    )));
                }
                *total += count;
            }
        }
    }
    Ok(sums)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unsettled_or_refused_patches_are_named_with_their_reasons() {
        {
            // The 800C patches (0,12) and (5,9) at the point cap beside 154 at their share.
            let met = 154.0 * 0.5 * BOUND / 156.0;
            assert_eq!(summed_unsettled([6.70e-5, 2.33e-4, met], BOUND), None);
            let over = summed_unsettled([6.70e-5, 2.33e-4, BOUND], BOUND).expect("over the bound");
            assert_eq!(
                over,
                "the patches' summed grid-change spread is 1.03e-2 against a bound of 1.00e-2"
            );
            assert!(summed_unsettled([f64::NAN, 1e-6], BOUND).is_some());
        }
        {
            let grid = "the flight-time grid did not settle within 100000 points";
            assert_eq!(
                refused("patch (0, 12)", Some((1.0, 5000.0)), Some(grid)).as_deref(),
                Some(
                    "patch (0, 12): its temperature ended at 1 K or 5000 K, and its fit did not \
                 converge (the flight-time grid did not settle within 100000 points)"
                )
            );
            assert_eq!(
                refused("p", None, Some(grid)).as_deref(),
                Some(
                    "p: its fit did not converge (the flight-time grid did not settle within 100000 points)"
                )
            );
            assert_eq!(
                refused("p", Some((1.0, 5000.0)), None).as_deref(),
                Some("p: its temperature ended at 1 K or 5000 K")
            );
            assert_eq!(refused("p", None, None), None);
        }
    }

    #[test]
    fn a_patch_quantity_has_the_joint_fits_variance_under_an_oblique_shared_degeneracy() {
        {
            let own = [1.0, 2.0, 0.0, 1.0, 3.0];
            let first = [1.0, 0.0, 1.0, 2.0, 1.0];
            for (column, resolved) in [(own, true), (first, false)] {
                let jacobian: Vec<[f64; 3]> = (0..5)
                    .map(|row| [column[row], first[row], 2.0 * first[row]])
                    .collect();
                let information = |a: usize, b: usize| -> f64 {
                    jacobian.iter().map(|row| row[a] * row[b]).sum()
                };
                let joint = FlatMatrix {
                    data: (0..9).map(|e| information(e / 3, e % 3)).collect(),
                    nrows: 3,
                    ncols: 3,
                };
                let diagonal: Vec<f64> = (0..3).map(|a| information(a, a)).collect();
                let oracle = information_inverse(&joint, &diagonal, 5).unwrap();
                let sensitivity = FlatMatrix {
                    data: (1..3)
                        .map(|s| -information(0, s) / information(0, 0))
                        .collect(),
                    nrows: 1,
                    ncols: 2,
                };
                let profiled = FlatMatrix {
                    data: (0..4)
                        .map(|e| {
                            let (s, t) = (1 + e / 2, 1 + e % 2);
                            information(s, t)
                                - information(s, 0) * information(0, t) / information(0, 0)
                        })
                        .collect(),
                    nrows: 2,
                    ncols: 2,
                };
                let shared = information_inverse(&profiled, &diagonal[1..], 5).unwrap();
                let own_covariance = FlatMatrix {
                    data: vec![1.0 / information(0, 0)],
                    nrows: 1,
                    ncols: 1,
                };
                let variance = marginal_entry(
                    &own_covariance,
                    &sensitivity,
                    &propagated(2, &[0, 1], &shared),
                    &shared.undetermined,
                    (0, 0),
                );
                assert_eq!(oracle.resolved[0], resolved);
                if resolved {
                    let expected = oracle.determined.get(0, 0);
                    assert!(
                        (variance / expected - 1.0).abs() <= 1e-9,
                        "{variance} vs {expected}"
                    );
                } else {
                    assert!(variance.is_nan(), "{variance}");
                }
            }
        }
        {
            let null = vec![vec![1.0, -2.0]];
            assert!(moves_along(|s| [1.0, 0.0][s], &null));
            assert!(!moves_along(|s| [2.0, 1.0][s], &null));
            assert!(!moves_along(|_| 0.0, &null));
        }
    }
}

fn background_change_spread(
    arrivals: &[Vec<f64>; 2],
    observations: &[Vec<nereids_fitting::likelihood::CountObservation>; 2],
    live: Option<&[f64]>,
    pixels: &[(usize, usize)],
    used: &[f64],
    now: &[f64],
) -> f64 {
    arrivals[0]
        .iter()
        .enumerate()
        .map(|(k, &mu)| {
            let exposure = live.map_or(1.0, |v| v[k]) * pixels.len() as f64;
            observations[0][k].change_metric(mu, exposure * (now[k] - used[k]))
        })
        .sum()
}

#[test]
fn map_background_change_resolves_observed_first_hit_likelihood() {
    use nereids_fitting::likelihood::CountObservation as O;
    let o = O::first_hit(99_999_999.0, 100_000_000, 100_000_000).unwrap();
    // The sample run is unrelated; settling uses open counts.
    let rows = [vec![o], vec![O::poisson(0.0).unwrap()]];
    let arrivals = [vec![28e8], vec![0.0]];
    let forward = background_change_spread(&arrivals, &rows, None, &[(0, 0)], &[0.0], &[1e8]);
    assert!(forward > BOUND);
    assert!((forward - 0.9998811911206035).abs() < 1e-14);
    let reverse = background_change_spread(&arrivals, &rows, None, &[(0, 0)], &[1e8], &[0.0]);
    assert!((reverse - 0.9999562926558414).abs() < 1e-14);
    assert!(
        background_change_spread(
            &[vec![0.0], vec![0.0]],
            &rows,
            None,
            &[(0, 0)],
            &[1.0],
            &[0.0]
        )
        .is_infinite()
    );
    let p = [vec![O::poisson(1.0).unwrap()], vec![]];
    assert_eq!(
        background_change_spread(
            &[vec![4.0], vec![]],
            &p,
            Some(&[0.25]),
            &[(0, 0), (0, 1), (0, 2)],
            &[19.0],
            &[20.0]
        ),
        0.140625
    );
}

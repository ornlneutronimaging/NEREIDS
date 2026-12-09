//! Shared count-likelihood fitting in the Fisher metric.
//!
//! [`poisson_fit`] supplies Poisson observations to [`fit_counts`]. The latter
//! also accepts the conditional first-hit law in [`CountObservation`]. Both
//! use this optimizer, including its priors, bounds and covariance.
//!
//! For Poisson observations, minimize half the deviance plus a Gaussian prior on each block
//! `θₚ` of measured parameters,
//!
//! ```text
//! D(θ) = Σᵢ [μᵢ(θ) − yᵢ + yᵢ ln(yᵢ / μᵢ(θ))] + ½ Σₚ (θₚ − mₚ)ᵀ Cₚ⁻¹ (θₚ − mₚ)
//! ```
//!
//! within box bounds, by projected Levenberg–Marquardt steps in the Fisher
//! metric, for models with an analytical Jacobian.  A prior adds `Cₚ⁻¹` to the
//! information, as SAMMY's Bayes update `M′⁻¹ = M⁻¹ + GᵀV⁻¹G` adds the data to
//! a prior covariance `M` (SAMMY manual, `docs/tex/fitting-procedure.tex`,
//! eq. `bayes-eq-m-prime`).

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::svd::{ComputeSvdVectors, svd, svd_scratch};
use faer::{Mat, Par, Side};

use crate::error::FittingError;
use crate::likelihood::CountObservation;
use crate::lm::{FitModel, FlatMatrix};
use crate::parameters::{FitParameter, ParameterSet};

/// Configuration for the shared count solver and its Poisson adapter.
#[derive(Debug, Clone)]
pub struct PoissonConfig {
    /// Maximum number of steps.
    pub max_iter: usize,
    /// Whether to compute the covariance and error bars after convergence.
    pub compute_covariance: bool,
    /// Steps taken before the Newton decrement can end the fit, while it exceeds rounding.
    pub min_steps: usize,
}

impl Default for PoissonConfig {
    fn default() -> Self {
        Self {
            max_iter: 200,
            compute_covariance: true,
            min_steps: 0,
        }
    }
}

/// A Gaussian prior on free parameters: a measurement of them made
/// elsewhere, with mean `m` and covariance `C = LLᵀ`.
#[derive(Debug, Clone, PartialEq)]
pub struct Prior {
    pub(crate) parameters: Vec<usize>,
    pub(crate) mean: Vec<f64>,
    pub(crate) factor: Vec<f64>,
}

impl Prior {
    /// A measurement `mean ± sd` of the parameter at index `parameter` in the
    /// [`ParameterSet`]; [`poisson_fit`] refuses a mean that is not finite or
    /// an sd that is not finite and positive.
    pub fn measured(parameter: usize, mean: f64, sd: f64) -> Self {
        Self {
            parameters: vec![parameter],
            mean: vec![mean],
            factor: vec![sd],
        }
    }

    /// A joint measurement of the parameters at `parameters` in the
    /// [`ParameterSet`], with `mean` and `covariance` in that order.
    ///
    /// # Errors
    /// `FittingError::LengthMismatch` if `mean` or `covariance` does not
    /// match `parameters`; `FittingError::InvalidConfig` if `parameters` is
    /// empty or lists a parameter twice, `mean` is not finite, or `covariance`
    /// is not finite, not symmetric to 1e-12 of `√(Cᵢᵢ Cⱼⱼ)`, or not positive
    /// definite with the condition number of its correlation matrix at most
    /// 1e10; `FittingError::EvaluationFailed` if the eigendecomposition of
    /// that matrix fails.
    pub fn correlated(
        parameters: &[usize],
        mean: &[f64],
        covariance: &FlatMatrix,
    ) -> Result<Self, FittingError> {
        let k = parameters.len();
        if k == 0 {
            return Err(FittingError::InvalidConfig(
                "a prior needs at least one parameter".into(),
            ));
        }
        for (expected, actual, field) in [
            (k, mean.len(), "prior mean"),
            (k, covariance.nrows, "prior covariance rows"),
            (k, covariance.ncols, "prior covariance columns"),
            (k * k, covariance.data.len(), "prior covariance entries"),
        ] {
            if actual != expected {
                return Err(FittingError::LengthMismatch {
                    expected,
                    actual,
                    field,
                });
            }
        }
        if !mean.iter().all(|m| m.is_finite())
            || (0..k).any(|i| parameters[..i].contains(&parameters[i]))
        {
            return Err(FittingError::InvalidConfig(format!(
                "a prior needs distinct parameters and a finite mean; got {parameters:?} and \
                 {mean:?}"
            )));
        }
        let sd: Vec<f64> = (0..k).map(|i| covariance.get(i, i).sqrt()).collect();
        if !(covariance.data.iter().all(|c| c.is_finite())
            && sd.iter().all(|&s| s > 0.0)
            && symmetric(k, |i, j| covariance.get(i, j)))
        {
            return Err(FittingError::InvalidConfig(format!(
                "a prior covariance must be finite and symmetric with a positive diagonal; \
                 got {covariance:?}"
            )));
        }
        let correlation = Mat::from_fn(k, k, |i, j| {
            if i == j {
                1.0
            } else {
                covariance.get(i, j) / sd[i] / sd[j]
            }
        });
        let eigenvalues = correlation
            .self_adjoint_eigenvalues(Side::Lower)
            .map_err(|e| FittingError::EvaluationFailed(format!("{e:?}")))?;
        let (smallest, largest) = (eigenvalues[0], eigenvalues[k - 1]);
        if !(smallest > 0.0 && largest <= MAX_PRIOR_CONDITION * smallest) {
            return Err(FittingError::InvalidConfig(format!(
                "a prior covariance must be positive definite with a correlation condition \
                 number within {MAX_PRIOR_CONDITION:e}; its correlation eigenvalues are \
                 {eigenvalues:?}"
            )));
        }
        Ok(Self::factored(parameters, mean, covariance))
    }

    pub(crate) fn factored(parameters: &[usize], mean: &[f64], covariance: &FlatMatrix) -> Self {
        let k = parameters.len();
        let sd: Vec<f64> = (0..k).map(|i| covariance.get(i, i).sqrt()).collect();
        let correlation = |i: usize, j: usize| {
            if i == j {
                1.0
            } else {
                covariance.get(i, j) / sd[i] / sd[j]
            }
        };
        let mut factor = vec![0.0; k * k];
        for i in 0..k {
            for j in 0..=i {
                let dot: f64 = (0..j).map(|l| factor[i * k + l] * factor[j * k + l]).sum();
                factor[i * k + j] = if i == j {
                    (correlation(i, i) - dot).sqrt()
                } else {
                    (correlation(i, j) - dot) / factor[j * k + j]
                };
            }
        }
        for i in 0..k {
            for j in 0..=i {
                factor[i * k + j] *= sd[i];
            }
        }
        Self {
            parameters: parameters.to_vec(),
            mean: mean.to_vec(),
            factor,
        }
    }

    pub(crate) fn covariance(&self, i: usize, j: usize) -> f64 {
        let k = self.parameters.len();
        (0..=i.min(j))
            .map(|l| self.factor[i * k + l] * self.factor[j * k + l])
            .sum()
    }

    pub(crate) fn is_valid(&self) -> bool {
        let k = self.parameters.len();
        self.mean.iter().all(|m| m.is_finite())
            && self.factor.iter().all(|f| f.is_finite())
            && (0..k).all(|j| self.factor[j * k + j] > 0.0)
    }

    pub(crate) fn whiten(&self, v: &mut [f64]) {
        let k = self.parameters.len();
        for i in 0..k {
            let dot: f64 = (0..i).map(|j| self.factor[i * k + j] * v[j]).sum();
            v[i] = (v[i] - dot) / self.factor[i * k + i];
        }
    }

    fn residual(&self, values: &[f64]) -> Vec<f64> {
        let mut difference: Vec<f64> = self
            .parameters
            .iter()
            .zip(&self.mean)
            .map(|(&p, m)| values[p] - m)
            .collect();
        self.whiten(&mut difference);
        difference
    }

    fn inverse_factor(&self) -> Vec<f64> {
        let k = self.parameters.len();
        let mut inverse = vec![0.0; k * k];
        for j in 0..k {
            let mut column = vec![0.0; k];
            column[j] = 1.0;
            self.whiten(&mut column);
            for (i, c) in column.iter().enumerate() {
                inverse[i * k + j] = *c;
            }
        }
        inverse
    }
}

pub(crate) fn symmetric(k: usize, entry: impl Fn(usize, usize) -> f64) -> bool {
    (0..k).all(|i| {
        (0..i).all(|j| {
            let scale = (entry(i, i) * entry(j, j)).abs().sqrt();
            (entry(j, i) - entry(i, j)).abs() <= 1e-12 * scale
        })
    })
}

/// Result of [`poisson_fit`].
#[derive(Debug, Clone)]
pub struct PoissonResult {
    /// Half the selected count-law deviance at `params`, without the
    /// priors.
    pub deviance: f64,
    /// Number of steps taken.
    pub iterations: usize,
    /// Whether the expected-information Newton decrement fell below 1e-6
    /// inside the bounds: within about 0.0014 standard errors of a minimum
    /// where the deviance is quadratic there.  Also true where no step
    /// lowered the objective with `own` below 1e-6 and its trial steps tested
    /// that; see [`poisson_fit`].
    pub converged: bool,
    /// The rule that ended the fit.
    pub stop: Stop,
    /// The free parameters, by their place among them, that the direction
    /// holding most of the Newton decrement moves most, where the fit stopped
    /// at its step limit or with no step; empty otherwise.
    pub moving: Vec<usize>,
    /// The Newton decrement where the fit last took its slopes: the decrease
    /// the expected information predicts is left.  `None` before the first.
    pub decrement: Option<f64>,
    /// The free parameter with the largest Newton decrement of its own, the
    /// others held, and that decrement `½gⱼ²/Fⱼⱼ`, where the fit last took
    /// its slopes.
    pub own: Option<(usize, f64)>,
    /// The trial steps the fit rejected.
    pub rejected: Rejected,
    /// Final parameter values (all parameters, including fixed).
    pub params: Vec<f64>,
    /// Covariance of the free parameters; the rows and columns of a
    /// parameter without an error bar are NaN.  `None` when the fit did not
    /// converge or covariance computation is disabled.
    pub covariance: Option<FlatMatrix>,
    /// Standard error of each free parameter; `None` for a parameter on a
    /// bound or with a component along a direction the data do not
    /// determine, larger than the SVD's rounding for that parameter.  `None`
    /// overall when `covariance` is.
    pub uncertainties: Option<Vec<Option<f64>>>,
    /// Whether each free parameter ended on one of its bounds.
    pub on_bound: Vec<bool>,
    /// Each count's leverage: the diagonal of the hat matrix of the free
    /// parameters off their bounds.  The leverages sum to the number of
    /// directions in those parameters the counts and priors determine, less
    /// the share the priors take.  `None` when `covariance` is `None` or its
    /// decomposition fails.
    pub leverage: Option<Vec<f64>>,
    /// The free parameters' Gaussian without their bounds; see [`Unbounded`].
    /// `None` when `covariance` is, when the decomposition over every free
    /// parameter fails, or when a bin predicted zero adds slope to the
    /// gradient of a parameter on a bound.
    pub unbounded: Option<Unbounded>,
}

/// The trial steps [`poisson_fit`] rejected, counted by cause.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Rejected {
    /// Trials whose model or weighted linearization could not be used,
    /// including predictions with another number of counts.
    pub refused: usize,
    /// Trials whose objective was not finite, as for a count predicted
    /// negative, or zero where something was counted.
    pub impossible: usize,
    /// Trials whose objective was finite and not lower.
    pub not_lower: usize,
    /// Why the last refused trial could not be used.
    pub reason: Option<String>,
    /// The decrease predicted for the last trial that tested the fit, as
    /// taken, and the rise it gave; `None` where the trials are no test.
    pub tested: Option<(f64, f64)>,
    /// Where no step lowered the objective, the free parameter whose move in
    /// that trial raised it most when made alone, with the move and the rise.
    pub alone: Option<(usize, f64, f64)>,
    /// Where no step lowered the objective, its value when the model is
    /// evaluated there again, less the value the fit held.
    pub again: Option<f64>,
    /// The rises half the move of [`Self::alone`] and its opposite gave, unless a bound stops one.
    pub around: Option<[f64; 2]>,
    /// The count whose share of the objective that move changed most, its
    /// prediction before and after, and how many predictions the move changed
    /// by over 1e-6 of themselves.
    pub most: Option<(usize, f64, f64, usize)>,
}

/// The rule that ended [`poisson_fit`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stop {
    /// The Newton decrement fell below [`NEWTON_DECREMENT_TOL`], or no step
    /// lowers the objective with every parameter's own decrement below it and
    /// the trial steps a test of that.
    Minimum,
    /// The objective is not finite at the start, as when a count is predicted
    /// negative, or zero where something was counted.
    Start,
    /// A slope of the predicted counts, weighted by its bin, is not finite.
    Slope,
    /// The singular value decomposition of the slopes failed.
    Decomposition,
    /// `max_iter` steps were taken.
    StepLimit,
    /// No step lowers the objective, with [`NEWTON_DECREMENT_TOL`] or more
    /// left to one parameter on its own or the trial steps no test of that.
    NoStep,
}

impl std::fmt::Display for Stop {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Minimum => "the fitter reached a minimum",
            Self::Start => {
                "the objective is not finite at the start, as when a count is predicted \
                 negative, or zero where something was counted"
            }
            Self::Slope => "a weighted slope of the predicted counts is not finite",
            Self::Decomposition => "the decomposition of the slopes failed",
            Self::StepLimit => "the fitter reached its step limit",
            Self::NoStep => "no step of the fitter lowers the objective",
        })
    }
}

/// The expected-information (Fisher scoring) expansion of the objective at
/// the fit over every free parameter, bounds left out: covariance `F⁻¹`, `F`
/// the expected information of all free parameters, and mean `θ̂ − F⁻¹g`, `g`
/// the objective's gradient at the fit, which the convergence test makes
/// negligible off the bounds.  Both are taken over the directions the counts
/// and priors determine; the mean and the rows and columns of a parameter
/// with a component along a direction they do not determine are NaN.  With
/// none on a bound the covariance is [`PoissonResult::covariance`].
#[derive(Debug, Clone)]
pub struct Unbounded {
    pub mean: Vec<f64>,
    pub covariance: FlatMatrix,
}

/// The expected-information Newton decrement below which [`poisson_fit`]
/// reports a minimum.
pub const NEWTON_DECREMENT_TOL: f64 = 1e-6;

const DEGENERATE_EIGENVALUE: f64 = 1e-12;

const MAX_PRIOR_CONDITION: f64 = 1e-2 / DEGENERATE_EIGENVALUE;

const MAX_REJECTIONS: usize = 60;

const INITIAL_DAMPING: f64 = 1e-3;

/// How many times smaller the other model's error in the decrease must be before it is preferred.
const MODEL_PREFERENCE: f64 = 1.5;

/// `obs·ln(obs/mean) + mean − obs`, by C. Loader's `bd0` ("Fast and
/// accurate computation of binomial probabilities", 2000): a series in
/// `v = (obs − mean)/(obs + mean)` when `|obs − mean| < 0.1 (obs + mean)`.
/// For `obs ≥ 0` and `mean > 0`; 0 when both are 0, and +∞ when only `mean`
/// is.
pub fn half_deviance(obs: f64, mean: f64) -> f64 {
    let half_sum = obs / 2.0 + mean / 2.0;
    let difference = obs - mean;
    if difference.abs() < 0.2 * half_sum {
        let v = difference / 2.0 / half_sum;
        let mut sum = difference * v;
        let mut term = obs * (2.0 * v);
        let mut j = 1.0;
        loop {
            term *= v * v;
            let next = sum + term / (2.0 * j + 1.0);
            if next == sum {
                return sum;
            }
            sum = next;
            j += 1.0;
        }
    } else if obs == 0.0 {
        mean
    } else {
        obs * (obs.ln() - mean.ln()) + mean - obs
    }
}

fn deviance(observations: &[CountObservation], y_model: &[f64]) -> f64 {
    (observations.iter().zip(y_model))
        .map(|(&obs, &mean)| obs.half_deviance(mean))
        .sum()
}

fn objective(
    observations: &[CountObservation],
    y_model: &[f64],
    priors: &[Prior],
    params: &ParameterSet,
) -> f64 {
    let values = params.all_values();
    deviance(observations, y_model)
        + priors
            .iter()
            .map(|p| 0.5 * p.residual(&values).iter().map(|w| w.powi(2)).sum::<f64>())
            .sum::<f64>()
}

struct Linearization {
    weighted: FlatMatrix,
    residual: Vec<f64>,
    zero_slope: Vec<f64>,
    gradient: Vec<f64>,
    /// The model's slopes of the expected counts, one row per count.
    slopes: FlatMatrix,
    /// Per count, the derivative of the objective in the expected count.
    score: Vec<f64>,
    /// Per count, the objective's slope in the law's natural parameter `η` and the divisor of
    /// `∇μ` in `∇η`.
    natural: Vec<Option<(f64, f64)>>,
    /// The expected counts.
    means: Vec<f64>,
}

impl Linearization {
    fn is_finite(&self) -> bool {
        self.weighted
            .data
            .iter()
            .chain(&self.zero_slope)
            .chain(&self.residual)
            .chain(&self.gradient)
            .all(|v| v.is_finite())
    }

    /// The decrease the expected information predicts for lowering the free
    /// parameters by `step`.
    fn predicted(&self, step: &[f64]) -> f64 {
        let slope: f64 = self.gradient.iter().zip(step).map(|(g, d)| g * d).sum();
        let change = |row: usize| -> f64 {
            let moved = step.iter().enumerate();
            moved.map(|(j, d)| self.weighted.get(row, j) * d).sum()
        };
        slope
            - 0.5
                * (0..self.weighted.nrows)
                    .map(|row| change(row).powi(2))
                    .sum::<f64>()
    }
}

/// `y♯ = Σᵢ ρᵢ(x₊)(∇ηᵢ(x₊) − ∇ηᵢ(x))` (Dennis, Gay, Welsch 1977, Eq. 3.2), `ηᵢ` the natural
/// parameter of count `i`'s law and `ρᵢ` the objective's slope in it, for the step `moved`.
///
/// A count with no natural parameter at either point, as where `μᵢ = 0`, adds its own gradient
/// change less its expected information at `x₊` times the step.
fn second_order_change(
    before: &Linearization,
    after: &Linearization,
    moved: &[f64],
    observations: &[CountObservation],
) -> Vec<f64> {
    let cols = after.slopes.ncols;
    let mut change = vec![0.0; cols];
    for (i, observation) in observations.iter().enumerate() {
        let (now, then) = (
            &after.slopes.data[i * cols..(i + 1) * cols],
            &before.slopes.data[i * cols..(i + 1) * cols],
        );
        match (before.natural[i], after.natural[i]) {
            (Some((_, divisor)), Some((slope, divisor_after))) => {
                if slope == 0.0 || !slope.is_finite() {
                    continue;
                }
                let shrink = observation.divisor_change(before.means[i], after.means[i]);
                for (j, change) in change.iter_mut().enumerate() {
                    *change +=
                        slope * ((now[j] - then[j]) / divisor_after + then[j] / divisor * shrink);
                }
            }
            _ => {
                let (score, score_before) = (after.score[i], before.score[i]);
                if !(score.is_finite() && score_before.is_finite()) {
                    continue;
                }
                let weighted = &after.weighted.data[i * cols..(i + 1) * cols];
                let along = dot(weighted, moved);
                for (j, change) in change.iter_mut().enumerate() {
                    *change += score * now[j] - score_before * then[j] - along * weighted[j];
                }
            }
        }
    }
    change
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// A secant estimate `S` of `Σᵢ ρᵢ∇²ηᵢ`, the objective's Hessian less the expected information
/// (J. E. Dennis, D. M. Gay, R. E. Welsch, NBER Working Paper 196, 1977).
///
/// `ηᵢ` is the natural parameter of count `i`'s law, in which its observed and expected
/// information agree, and `ρᵢ` the objective's slope in `ηᵢ`.
///
/// `S` starts at zero. After each accepted step `s` with `sᵀv > 0`, `v` the gradient change, `S`
/// is sized by `τ = min(|sᵀy♯|/|sᵀSs|, 1)` (Eq. 4.1) and updated so that `S₊s = y♯` (Theorem 3.1).
struct Secant {
    size: usize,
    matrix: Option<Vec<f64>>,
}

impl Secant {
    fn new(size: usize) -> Self {
        Self { size, matrix: None }
    }

    fn times(&self, s: &[f64]) -> Vec<f64> {
        match &self.matrix {
            Some(m) => m.chunks_exact(self.size).map(|row| dot(row, s)).collect(),
            None => vec![0.0; self.size],
        }
    }

    fn get(&self, a: usize, b: usize) -> f64 {
        self.matrix.as_ref().map_or(0.0, |m| m[a * self.size + b])
    }

    fn update(&mut self, s: &[f64], y_sharp: &[f64], v: &[f64]) {
        let sv = dot(s, v);
        let finite = |x: &[f64]| x.iter().all(|value| value.is_finite());
        if !(sv > 0.0 && sv.is_finite() && finite(y_sharp) && finite(v)) {
            return;
        }
        let ss = self.times(s);
        let curved = dot(s, &ss).abs();
        let sized = dot(s, y_sharp).abs();
        let tau = if curved > sized { sized / curved } else { 1.0 };
        let a: Vec<f64> = y_sharp.iter().zip(&ss).map(|(y, t)| y - tau * t).collect();
        let along = dot(s, &a) / (sv * sv);
        let n = self.size;
        let mut matrix = self.matrix.take().unwrap_or_else(|| vec![0.0; n * n]);
        for i in 0..n {
            for j in 0..n {
                let entry = &mut matrix[i * n + j];
                *entry = tau * *entry + (a[i] * v[j] + v[i] * a[j]) / sv - along * v[i] * v[j];
            }
        }
        if finite(&matrix) {
            self.matrix = Some(matrix);
        }
    }
}

fn linearize(
    model: &dyn FitModel,
    params: &ParameterSet,
    free: &[usize],
    priors: &[Prior],
    observations: &[CountObservation],
    y_model: &[f64],
) -> Result<Linearization, FittingError> {
    let mut weighted = model
        .analytical_jacobian(&params.all_values(), free, y_model)
        .ok_or_else(|| {
            FittingError::InvalidConfig(
                "poisson_fit needs a model with an analytical Jacobian".into(),
            )
        })?;
    for (expected, actual, field) in [
        (
            observations.len(),
            weighted.nrows,
            "analytical Jacobian rows",
        ),
        (free.len(), weighted.ncols, "analytical Jacobian columns"),
        (
            observations.len().checked_mul(free.len()).ok_or_else(|| {
                FittingError::InvalidConfig("analytical Jacobian size overflows".into())
            })?,
            weighted.data.len(),
            "analytical Jacobian entries",
        ),
    ] {
        if expected != actual {
            return Err(FittingError::LengthMismatch {
                expected,
                actual,
                field,
            });
        }
    }
    let slopes = weighted.clone();
    let rows: Vec<_> = observations
        .iter()
        .zip(y_model)
        .map(|(observation, &mean)| observation.linearization(mean))
        .collect();
    let mut zero_slope = vec![0.0; weighted.ncols];
    for (i, &(r, multiplier, _, zero_score)) in rows.iter().enumerate() {
        for (j, z) in zero_slope.iter_mut().enumerate() {
            let slope = weighted.get(i, j);
            if r > 0.0 {
                // Dividing first is safe for r >= 1. For r < 1, keep the
                // original divisor to avoid overflowing an intermediate slope.
                *weighted.get_mut(i, j) = if r >= 1.0 {
                    (slope / r) * multiplier
                } else {
                    slope / (r / multiplier)
                };
            } else {
                if zero_score != 0.0 {
                    *z += slope * zero_score;
                }
                *weighted.get_mut(i, j) = 0.0;
            }
        }
    }
    let score: Vec<f64> = (observations.iter().zip(y_model))
        .map(|(observation, &mean)| observation.score(mean))
        .collect();
    let natural: Vec<_> = (observations.iter().zip(y_model))
        .map(|(observation, &mean)| observation.natural(mean))
        .collect();
    let mut residual: Vec<f64> = rows.iter().map(|row| row.2).collect();
    let mut row = weighted.nrows;
    weighted.nrows += priors.iter().map(|p| p.parameters.len()).sum::<usize>();
    weighted.data.resize(weighted.nrows * weighted.ncols, 0.0);
    let values = params.all_values();
    for prior in priors {
        let k = prior.parameters.len();
        let inverse = prior.inverse_factor();
        for (i, w) in prior.residual(&values).into_iter().enumerate() {
            for (j, parameter) in prior.parameters.iter().enumerate().take(i + 1) {
                let col = free
                    .iter()
                    .position(|index| index == parameter)
                    .expect("priors are on free parameters");
                *weighted.get_mut(row, col) = inverse[i * k + j];
            }
            residual.push(w);
            row += 1;
        }
    }
    let gradient = zero_slope
        .iter()
        .enumerate()
        .map(|(j, z)| {
            z + (0..weighted.nrows)
                .map(|i| weighted.get(i, j) * residual[i])
                .sum::<f64>()
        })
        .collect();
    Ok(Linearization {
        weighted,
        residual,
        zero_slope,
        gradient,
        slopes,
        score,
        natural,
        means: y_model.to_vec(),
    })
}

fn column_scale(weighted: &FlatMatrix, col: usize) -> (f64, f64) {
    let peak = (0..weighted.nrows).fold(0.0_f64, |m, i| m.max(weighted.get(i, col).abs()));
    let length = (0..weighted.nrows)
        .map(|i| (weighted.get(i, col) / peak).powi(2))
        .sum::<f64>()
        .sqrt();
    (peak, length)
}

/// Runs `VZEROUPPER` on x86-64 when the processor has AVX; does nothing elsewhere.
///
/// On a Xeon Gold 6258R the score check of a 2356 by 515 matrix took 0.34 s
/// after the SVD without it and 0.13 s with it.
#[cfg(target_arch = "x86_64")]
fn clear_upper_halves() {
    #[target_feature(enable = "avx")]
    fn clear() {
        std::arch::x86_64::_mm256_zeroupper();
    }
    if std::arch::is_x86_feature_detected!("avx") {
        // SAFETY: the processor has AVX, the one requirement of `clear`.
        unsafe { clear() }
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn clear_upper_halves() {}

/// The singular values, thin left vectors and right vectors of `scaled`.
fn thin_svd(scaled: &Mat<f64>) -> Option<(Vec<f64>, Mat<f64>, Mat<f64>)> {
    let (rows, k) = (scaled.nrows(), scaled.ncols());
    let mut values = Mat::<f64>::zeros(rows.min(k), rows.min(k));
    let mut left = Mat::<f64>::zeros(rows, rows.min(k));
    let mut v = Mat::<f64>::zeros(k, k);
    let params = Default::default();
    let factored = svd(
        scaled.as_ref(),
        values.diagonal_mut(),
        Some(left.as_mut()),
        Some(v.as_mut()),
        Par::Seq,
        MemStack::new(&mut MemBuffer::new(svd_scratch::<f64>(
            rows,
            k,
            ComputeSvdVectors::Thin,
            ComputeSvdVectors::Full,
            Par::Seq,
            params,
        ))),
        params,
    );
    clear_upper_halves();
    factored.ok()?;
    let singular = (0..rows.min(k)).map(|j| values[(j, j)]).collect();
    Some((singular, left, v))
}

/// Rows [`finite_scores`] sums together, reusing one column's weights.
const SCORE_ROWS: usize = 32;

/// `left` with an entry zeroed wherever `scaled·v` resolves a product that
/// `singular·left` lost, and those products by direction as `(row, product)`.
fn finite_scores(
    scaled: &Mat<f64>,
    v: &Mat<f64>,
    singular: &[f64],
    left: &Mat<f64>,
) -> (Mat<f64>, Vec<Vec<(usize, f64)>>) {
    let (rows, k, directions) = (scaled.nrows(), scaled.ncols(), singular.len());
    let mut residual_left = left.clone();
    let mut row_scores = vec![Vec::new(); k];
    // The SVD can lose a tiny entry of u whose product with a large residual is finite, so A·v
    // is checked against s·u. Unresolved A·v keeps u: rounding in v would taint weak directions.
    let dimension = rows.max(k) as f64;
    let rounding = (dimension * f64::EPSILON) / (1.0 - dimension * f64::EPSILON);
    let floor = (2 * k + 1) as f64 * f64::from_bits(1);
    // `weights[col * directions + direction]` is `v[(col, direction)]`.
    let mut weights = vec![0.0_f64; k * directions];
    for direction in 0..directions {
        for (col, &weight) in v.col_as_slice(direction).iter().enumerate() {
            weights[col * directions + direction] = weight;
        }
    }
    // A zero entry times a finite weight is a zero term, which changes no sum.
    let skip_zeros = weights.iter().all(|weight| weight.is_finite());
    let mut dot = vec![0.0_f64; SCORE_ROWS * directions];
    let mut magnitude = vec![0.0_f64; SCORE_ROWS * directions];
    for first in (0..rows).step_by(SCORE_ROWS) {
        let count = SCORE_ROWS.min(rows - first);
        dot.fill(0.0);
        magnitude.fill(0.0);
        // Every sum adds its terms in the columns' order, so it is the
        // sum of one product at a time to the last bit.
        for (col, weights) in weights.chunks_exact(directions.max(1)).enumerate().take(k) {
            let entries = &scaled.col_as_slice(col)[first..first + count];
            let sums = dot.chunks_exact_mut(directions.max(1));
            let sizes = magnitude.chunks_exact_mut(directions.max(1));
            for ((&entry, sums), sizes) in entries.iter().zip(sums).zip(sizes) {
                if skip_zeros && entry == 0.0 {
                    continue;
                }
                for ((sum, size), &weight) in sums.iter_mut().zip(sizes).zip(weights) {
                    let term = entry * weight;
                    *sum += term;
                    *size += term.abs();
                }
            }
        }
        for offset in 0..count {
            let row = first + offset;
            for direction in (0..directions).filter(|&direction| singular[direction] != 0.0) {
                let dot = dot[offset * directions + direction];
                let error = rounding * magnitude[offset * directions + direction] + floor;
                let reconstructed = singular[direction] * left[(row, direction)];
                if dot.abs() > error && (dot - reconstructed).abs() > error {
                    residual_left[(row, direction)] = 0.0;
                    row_scores[direction].push((row, dot));
                }
            }
        }
    }
    (residual_left, row_scores)
}

struct Decomposition {
    columns: Vec<usize>,
    largest: Vec<f64>,
    length: Vec<f64>,
    rows: usize,
    singular: Vec<f64>,
    left: Mat<f64>,
    residual_left: Mat<f64>,
    row_scores: Vec<Vec<(usize, f64)>>,
    right: Vec<Vec<f64>>,
}

impl Decomposition {
    fn new(weighted: &FlatMatrix, columns: &[usize]) -> Option<Self> {
        let (mut kept, mut largest, mut length) = (vec![], vec![], vec![]);
        for &col in columns {
            let (peak, norm) = column_scale(weighted, col);
            if peak > 0.0 {
                kept.push(col);
                largest.push(peak);
                length.push(norm);
            }
        }
        let (rows, k) = (weighted.nrows, kept.len());
        let scaled = Mat::from_fn(rows, k, |row, i| {
            weighted.get(row, kept[i]) / largest[i] / length[i]
        });
        let (singular, left, v) = thin_svd(&scaled)?;
        let (residual_left, row_scores) = finite_scores(&scaled, &v, &singular, &left);
        Some(Self {
            columns: kept,
            largest,
            length,
            rows,
            singular: (0..k)
                .map(|j| singular.get(j).copied().unwrap_or(0.0))
                .collect(),
            left,
            residual_left,
            row_scores,
            right: (0..k)
                .map(|j| (0..k).map(|i| v[(i, j)]).collect())
                .collect(),
        })
    }

    fn unscale(&self, i: usize, value: f64) -> f64 {
        value / self.length[i] / self.largest[i]
    }

    fn spanned(&self) -> impl Iterator<Item = usize> + '_ {
        let largest = self.singular.iter().fold(0.0_f64, |m, &s| m.max(s));
        let rank_floor = f64::EPSILON * self.rows.max(self.singular.len()) as f64 * largest;
        (0..self.singular.len()).filter(move |&k| self.singular[k] > rank_floor)
    }

    fn along(&self, k: usize, linear: &Linearization) -> f64 {
        let zero_part: f64 = self
            .columns
            .iter()
            .enumerate()
            .map(|(i, &col)| self.right[k][i] * self.unscale(i, linear.zero_slope[col]))
            .sum();
        let residual_part: f64 = (0..self.rows)
            .map(|row| self.residual_left[(row, k)] * linear.residual[row])
            .sum();
        let row_score: f64 = self.row_scores[k]
            .iter()
            .map(|&(row, dot)| dot * linear.residual[row])
            .sum();
        residual_part + (zero_part + row_score) / self.singular[k]
    }

    fn newton_decrement(&self, linear: &Linearization) -> f64 {
        0.5 * self
            .spanned()
            .map(|k| self.along(k, linear).powi(2))
            .sum::<f64>()
    }

    /// The column whose parameter has the largest Newton decrement with the
    /// others held, and that decrement `½gⱼ²/Fⱼⱼ`.
    fn own(&self, linear: &Linearization) -> Option<(usize, f64)> {
        let columns = self.columns.iter().enumerate();
        columns
            .map(|(i, &col)| (col, 0.5 * self.unscale(i, linear.gradient[col]).powi(2)))
            .max_by(|a, b| a.1.total_cmp(&b.1))
    }

    fn moving(&self, linear: &Linearization) -> Vec<usize> {
        let share = |k: &usize| self.along(*k, linear).abs();
        let Some(k) = self.spanned().max_by(|a, b| share(a).total_cmp(&share(b))) else {
            return Vec::new();
        };
        let weights = &self.right[k];
        let peak = weights.iter().fold(0.0_f64, |m, w| m.max(w.abs()));
        let most = self.columns.iter().zip(weights);
        most.filter(|(_, w)| w.abs() >= 0.5 * peak)
            .map(|(&col, _)| col)
            .collect()
    }

    fn is_determined(&self, k: usize) -> bool {
        self.singular[k].powi(2) >= DEGENERATE_EIGENVALUE
    }

    fn determined(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.singular.len()).filter(|&k| self.is_determined(k))
    }

    fn step(
        &self,
        directions: impl Iterator<Item = usize>,
        linear: &Linearization,
        n_free: usize,
        damping: f64,
    ) -> Vec<f64> {
        let mut direction = vec![0.0; n_free];
        for k in directions {
            let s = self.singular[k];
            let coefficient = self.along(k, linear) * s / (s * s + damping);
            for (i, &col) in self.columns.iter().enumerate() {
                direction[col] += self.unscale(i, self.right[k][i] * coefficient);
            }
        }
        direction
    }

    /// The length of the step at `damping` in the scaled coordinates, and
    /// the slope of its square in `damping`, negated and halved.
    fn reach(&self, linear: &Linearization, damping: f64) -> [f64; 2] {
        let (mut square, mut slope) = (0.0, 0.0);
        for k in self.spanned() {
            let s = self.singular[k];
            let coefficient = self.along(k, linear) * s / (s * s + damping);
            square += coefficient.powi(2);
            slope += coefficient.powi(2) / (s * s + damping);
        }
        [square.sqrt(), slope]
    }

    /// The damping whose step is `radius` long, 0 where the undamped step is
    /// shorter (J. J. Moré, Lect. Notes Math. 630, 105–116, 1978, §5).
    fn damping_within(&self, linear: &Linearization, radius: f64) -> f64 {
        let mut damping = 0.0;
        for _ in 0..100 {
            let [length, slope] = self.reach(linear, damping);
            let more = length.powi(2) / slope * (length - radius) / radius;
            if length <= 1.1 * radius || !more.is_finite() {
                break;
            }
            damping += more;
        }
        damping
    }

    fn scales(&self) -> Vec<f64> {
        (0..self.columns.len())
            .map(|i| self.largest[i] * self.length[i])
            .collect()
    }

    /// `S` scaled to these coordinates, `S_ab/(scaleₐ·scale_b)`, entry `(a, b)`.
    fn scaled_secant(&self, secant: &Secant, scale: &[f64], a: usize, b: usize) -> f64 {
        secant.get(self.columns[a], self.columns[b]) / scale[a] / scale[b]
    }

    /// Per singular direction, whether its expected information is below
    /// [`DEGENERATE_EIGENVALUE`] times the largest; `S` is left out along such directions.
    ///
    /// There a secant estimate built from a few steps can exceed `F` by orders while holding
    /// cross terms the update books along the direction, not the objective's curvature.
    fn unresolved(&self) -> Vec<bool> {
        let largest = self.singular.iter().fold(0.0_f64, |m, s| m.max(s * s));
        (self.singular.iter())
            .map(|s| s * s < DEGENERATE_EIGENVALUE * largest)
            .collect()
    }

    /// `S` in the scaled singular directions, zero along the `unresolved` ones.
    fn resolved_secant(&self, secant: &Secant, unresolved: &[bool]) -> Mat<f64> {
        let k = self.columns.len();
        let scale = self.scales();
        let right = Mat::from_fn(k, k, |a, m| self.right[m][a]);
        let scaled_secant = Mat::from_fn(k, k, |a, b| self.scaled_secant(secant, &scale, a, b));
        let mut projected = right.transpose() * &scaled_secant * &right;
        for (m, _) in unresolved.iter().enumerate().filter(|(_, u)| **u) {
            for d in 0..k {
                projected[(m, d)] = 0.0;
                projected[(d, m)] = 0.0;
            }
        }
        projected
    }

    /// `sᵀSs` for the step `s` over the free parameters, with `S` zero along the `unresolved`
    /// directions.
    fn secant_along(&self, secant: &Secant, unresolved: &[bool], step: &[f64]) -> f64 {
        let k = self.columns.len();
        let scale = self.scales();
        let along: Vec<f64> = (0..self.right.len())
            .map(|m| match unresolved[m] {
                true => 0.0,
                false => (0..k)
                    .map(|a| self.right[m][a] * scale[a] * step[self.columns[a]])
                    .sum(),
            })
            .collect();
        let resolved: Vec<f64> = (0..k)
            .map(|a| {
                (0..along.len())
                    .map(|m| self.right[m][a] * along[m])
                    .sum::<f64>()
                    / scale[a]
            })
            .collect();
        (0..k)
            .map(|a| {
                let row =
                    (0..k).map(|b| secant.get(self.columns[a], self.columns[b]) * resolved[b]);
                resolved[a] * row.sum::<f64>()
            })
            .sum()
    }

    /// The decomposition of `F + S` in these scaled coordinates, with a linearization carrying the
    /// gradient; eigenvalues below `ε` become `ε/(1 + ln(1 + ε − σ))` (Dennis, Gay, Welsch 1977, §6).
    fn augmented(
        &self,
        linear: &Linearization,
        secant: &Secant,
        unresolved: &[bool],
    ) -> Option<(Self, Linearization)> {
        let k = self.columns.len();
        let projected = self.resolved_secant(secant, unresolved);
        // Worked in the singular directions, where the gradient keeps its resolved components.
        let right = Mat::from_fn(k, k, |a, m| self.right[m][a]);
        let hessian = Mat::from_fn(k, k, |a, b| {
            let fisher = if a == b {
                self.singular[a].powi(2)
            } else {
                0.0
            };
            fisher + 0.5 * (projected[(a, b)] + projected[(b, a)])
        });
        let eigen = hessian.self_adjoint_eigen(Side::Lower).ok()?;
        clear_upper_halves();
        let (values, vectors) = (eigen.S().column_vector(), eigen.U());
        let largest = (0..k).fold(0.0_f64, |m, d| m.max(values[d]));
        let diagonal = (0..k).fold(0.0_f64, |m, a| {
            m.max(
                (0..k)
                    .map(|d| (right[(a, d)] * self.singular[d]).powi(2))
                    .sum(),
            )
        });
        let floor = (DEGENERATE_EIGENVALUE * largest).max(100.0 * f64::EPSILON * diagonal);
        if !(floor > 0.0 && floor.is_finite()) {
            return None;
        }
        let singular: Vec<f64> = (0..k)
            .map(|d| {
                let value = values[d];
                let raised = if value >= floor {
                    value
                } else {
                    floor / (1.0 + (1.0 + floor - value).ln())
                };
                raised.sqrt()
            })
            .collect();
        let gradient: Vec<f64> = (0..k)
            .map(|m| {
                let s = self.singular[m];
                if s > 0.0 {
                    self.along(m, linear) * s
                } else {
                    0.0
                }
            })
            .collect();
        let residual = (0..k)
            .map(|d| (0..k).map(|m| vectors[(m, d)] * gradient[m]).sum::<f64>() / singular[d])
            .collect();
        let directions = &right * vectors;
        let identity = Mat::from_fn(k, k, |a, b| if a == b { 1.0 } else { 0.0 });
        let decomposition = Self {
            columns: self.columns.clone(),
            largest: self.largest.clone(),
            length: self.length.clone(),
            rows: k,
            singular,
            left: identity.clone(),
            residual_left: identity,
            row_scores: vec![Vec::new(); k],
            right: (0..k)
                .map(|d| (0..k).map(|a| directions[(a, d)]).collect())
                .collect(),
        };
        let n_free = linear.gradient.len();
        let carried = Linearization {
            weighted: FlatMatrix::zeros(0, n_free),
            residual,
            zero_slope: vec![0.0; n_free],
            gradient: linear.gradient.clone(),
            slopes: FlatMatrix::zeros(0, n_free),
            score: Vec::new(),
            natural: Vec::new(),
            means: Vec::new(),
        };
        Some((decomposition, carried))
    }

    fn leverage(&self, counts: usize) -> Vec<f64> {
        (0..counts)
            .map(|row| self.spanned().map(|k| self.left[(row, k)].powi(2)).sum())
            .collect()
    }

    fn error_bars(&self, n_free: usize) -> (FlatMatrix, Vec<Option<f64>>) {
        let n = self.columns.len();
        let determined: Vec<bool> = (0..n).map(|k| self.is_determined(k)).collect();
        let largest = self.singular.iter().fold(0.0_f64, |m, &s| m.max(s));
        let resolved: Vec<bool> = (0..n)
            .map(|i| {
                let sensitivity: f64 = (0..n)
                    .filter(|&k| determined[k])
                    .map(|k| self.right[k][i].abs() / self.singular[k])
                    .sum();
                let rounding = f64::EPSILON * self.rows.max(n) as f64 * largest * sensitivity;
                (0..n)
                    .filter(|&k| !determined[k])
                    .map(|k| self.right[k][i].powi(2))
                    .sum::<f64>()
                    <= rounding.powi(2)
            })
            .collect();
        let variance = |i: usize, j: usize| -> f64 {
            (0..n)
                .filter(|&k| determined[k])
                .map(|k| self.right[k][i] * self.right[k][j] / self.singular[k].powi(2))
                .sum()
        };
        let (mut covariance, mut errors) = withheld(n_free);
        for i in (0..n).filter(|&i| resolved[i]) {
            for j in (0..n).filter(|&j| resolved[j]) {
                *covariance.get_mut(self.columns[i], self.columns[j]) =
                    self.unscale(j, self.unscale(i, variance(i, j)));
            }
            errors[self.columns[i]] = Some(self.unscale(i, variance(i, i).sqrt()));
        }
        (covariance, errors)
    }
}

/// The inverses of the expected information `information` of `rows` counts,
/// split as [`poisson_fit`] splits its directions into those its steps take
/// and those its covariance keeps.  In the information scaled to a unit
/// `diagonal`, its own or, for an information with other parameters profiled
/// out, the one it had before, `spanned` keeps every eigen-direction whose
/// eigenvalue is above the eigendecomposition's rounding, `ε·max(rows, k)`
/// times the largest, `k` the number of parameters with information, and `determined` keeps those of them whose eigenvalue is
/// also at least 1e-12; where that rounding exceeds 1e-12, it is the cutoff
/// of both.  A parameter with no information has a zero row and
/// column in both.  `resolved[i]` is whether parameter `i` has information
/// and, beyond rounding, no component along a direction `determined` leaves
/// out; `undetermined` holds those directions, in the parameters' units.
#[derive(Debug, Clone)]
pub struct InformationInverse {
    pub spanned: FlatMatrix,
    pub determined: FlatMatrix,
    pub resolved: Vec<bool>,
    pub undetermined: Vec<Vec<f64>>,
}

/// [`InformationInverse`] of `information`, the expected information of
/// `rows` counts, scaled to `diagonal`.
///
/// # Errors
/// [`FittingError::InvalidConfig`] if `information` is not square, does not
/// hold its entries, has an entry that is not finite, or is not symmetric to
/// 1e-12 of `√(dᵢdⱼ)`, or if `diagonal` is not one finite non-negative entry
/// per row, zero only on a row of zeros; [`FittingError::EvaluationFailed`] if its eigendecomposition
/// fails.
pub fn information_inverse(
    information: &FlatMatrix,
    diagonal: &[f64],
    rows: usize,
) -> Result<InformationInverse, FittingError> {
    let n = information.nrows;
    if information.ncols != n
        || information.data.len() != n * n
        || !information.data.iter().all(|x| x.is_finite())
        || diagonal.len() != n
        || !diagonal.iter().all(|d| d.is_finite() && *d >= 0.0)
        || (0..n).any(|i| diagonal[i] == 0.0 && (0..n).any(|j| information.get(i, j) != 0.0))
        || !(0..n).all(|i| {
            (0..i).all(|j| {
                (information.get(i, j) - information.get(j, i)).abs()
                    <= 1e-12 * (diagonal[i] * diagonal[j]).sqrt()
            })
        })
    {
        return Err(FittingError::InvalidConfig(format!(
            "an expected information is a finite symmetric square matrix with a finite \
             non-negative diagonal to scale it by; got {} by {} with {} entries and {} \
             diagonal entries",
            information.nrows,
            information.ncols,
            information.data.len(),
            diagonal.len()
        )));
    }
    let kept: Vec<usize> = (0..n).filter(|&i| diagonal[i] > 0.0).collect();
    let k = kept.len();
    if k == 0 {
        return Ok(InformationInverse {
            spanned: FlatMatrix::zeros(n, n),
            determined: FlatMatrix::zeros(n, n),
            resolved: vec![false; n],
            undetermined: Vec::new(),
        });
    }
    let scale: Vec<f64> = kept.iter().map(|&i| diagonal[i].sqrt()).collect();
    let eigen = Mat::from_fn(k, k, |a, b| {
        information.get(kept[a], kept[b]) / (scale[a] * scale[b])
    })
    .self_adjoint_eigen(Side::Lower)
    .map_err(|e| FittingError::EvaluationFailed(format!("{e:?}")))?;
    let (values, vectors) = (eigen.S().column_vector(), eigen.U());
    let singular: Vec<f64> = (0..k).map(|d| values[d].max(0.0).sqrt()).collect();
    let largest = singular.iter().fold(0.0_f64, |m, &s| m.max(s));
    let rank_floor = f64::EPSILON * rows.max(k) as f64 * largest.powi(2);
    let inverse = |keep: &dyn Fn(usize) -> bool| {
        let mut inverse = FlatMatrix::zeros(n, n);
        for a in 0..k {
            for b in 0..k {
                *inverse.get_mut(kept[a], kept[b]) = (0..k)
                    .filter(|&d| keep(d))
                    .map(|d| vectors[(a, d)] * vectors[(b, d)] / values[d])
                    .sum::<f64>()
                    / (scale[a] * scale[b]);
            }
        }
        inverse
    };
    let is_spanned = |d: usize| values[d] > rank_floor;
    let is_determined = |d: usize| is_spanned(d) && values[d] >= DEGENERATE_EIGENVALUE;
    let mut resolved = vec![false; n];
    for a in 0..k {
        let sensitivity: f64 = (0..k)
            .filter(|&d| is_determined(d))
            .map(|d| vectors[(a, d)].abs() / singular[d])
            .sum();
        let rounding = f64::EPSILON * rows.max(k) as f64 * largest * sensitivity;
        resolved[kept[a]] = (0..k)
            .filter(|&d| !is_determined(d))
            .map(|d| vectors[(a, d)].powi(2))
            .sum::<f64>()
            <= rounding.powi(2);
    }
    let undetermined = (0..k)
        .filter(|&d| !is_determined(d))
        .map(|d| {
            let mut direction = vec![0.0; n];
            for a in 0..k {
                direction[kept[a]] = vectors[(a, d)] / scale[a];
            }
            direction
        })
        .collect();
    Ok(InformationInverse {
        spanned: inverse(&is_spanned),
        determined: inverse(&is_determined),
        resolved,
        undetermined,
    })
}

fn withheld(n_free: usize) -> (FlatMatrix, Vec<Option<f64>>) {
    let mut covariance = FlatMatrix::zeros(n_free, n_free);
    covariance.data.fill(f64::NAN);
    (covariance, vec![None; n_free])
}

fn on_bound(param: &FitParameter) -> bool {
    param.value == param.lower || param.value == param.upper
}

fn held_by_bound(param: &FitParameter, gradient: f64) -> bool {
    (param.value == param.lower && gradient > 0.0) || (param.value == param.upper && gradient < 0.0)
}

/// Fit `params` to the counts `y_obs` by minimizing half the Poisson
/// deviance plus `½(θₚ − mₚ)ᵀCₚ⁻¹(θₚ − mₚ)` for each of the `priors`, within
/// the parameter bounds.
///
/// The model must provide an analytical Jacobian at every point the fit
/// visits.  A trial predicting a negative count, or zero where something was
/// counted, is rejected; a bin predicted zero with no counts adds its slope
/// to the gradient and nothing to the information. A decreasing trial with a
/// non-finite weighted linearization is also rejected and retried at a smaller
/// radius. The initial weighted linearization must be finite. Each step is the
/// Levenberg–Marquardt step `(F + λI)⁻¹g` in coordinates scaled to unit
/// Fisher information, projected onto the box, with `λ` 1e-3 at first and
/// then that which keeps the step within a trust radius (J. J. Moré, Lect.
/// Notes Math. 630, 105–116, 1978): twice the length of a step that
/// delivers over three quarters of the decrease predicted for it as taken if
/// that is longer, a quarter of the length of one that delivers under a
/// quarter or does not lower the objective, which is then retried.  `F` in the
/// step is `F + S` while that model is preferred, `S` a secant estimate of the
/// curvature `F` leaves out (J. E. Dennis, D. M. Gay, R. E. Welsch, NBER
/// Working Paper 196, 1977, Eqs. 3.2 and 4.1, Theorem 3.1) with eigenvalues
/// kept positive (their §6).  The fit prefers `F` at first; a trial that does
/// not lower the objective is retried once per step at the same radius with
/// the other model if that model's predicted decrease erred 1.5 times less, and
/// an accepted step changes the preference by the same test (their §5).  The
/// convergence test and the covariance use `F` alone.  A free
/// parameter on its bound whose gradient points out of the box is held there
/// for the step and left out of the convergence test.
///
/// The fit has converged when the Newton decrement `½ gᵀF⁺g` over the
/// parameters not held by a bound (on it, gradient pointing out),
/// `F = Jᵀ diag(1/μ) J + Σₚ Cₚ⁻¹` the expected information, each `Cₚ⁻¹` on
/// its prior's parameters, is below 1e-6: the
/// quadratic model built on `F` predicts less than 1e-6 of further
/// decrease. Before `config.min_steps` steps it must also be within the
/// rounding of the objective defined below.  Where the deviance is quadratic near the minimum this puts the
/// fit within about 0.0014 standard errors of it, and within 0.01 where the
/// expected information overstates the curvature, as at one count per bin.
/// The fit has also converged when none of its trial steps lowers the
/// objective and the decrement of each parameter with the others held,
/// `½gⱼ²/Fⱼⱼ`, is below 1e-6, provided those steps tested that since the fit
/// last moved beyond the rounding of the objective and of the predicted
/// counts, `ε·(n·|objective| + Σ|yᵢ − μᵢ|)` over `n` counts: the last
/// rejected one predicted to lower the objective beyond that rounding was
/// evaluated and, as taken after rounding and the bounds, still predicted so,
/// and none rejected after it was refused or impossible. No decreasing trial
/// in that iteration may have had an unusable weighted linearization. Along
/// a weakly determined direction a slope error, or a curvature the expected
/// information leaves out, can keep `½ gᵀF⁺g` large where no decrease is
/// left.
/// Where it is not quadratic — weakly determined parameters on a curved or
/// flat likelihood ridge, a minimum at infinity, or a parameter that adds
/// counts to a bin predicted near zero — the fit can stop short of the
/// minimum, or at another local minimum, and the error bars are not standard
/// errors.  A minimum where a bin's prediction reaches zero inside the box is
/// reported unconverged.
///
/// It stops unconverged when no step lowers the objective otherwise, when the
/// Jacobian
/// weighted by its bins is not finite or its decomposition fails, when the
/// objective is not finite at the start, as for a negative count or zero where
/// something was counted, or after `config.max_iter` steps;
/// [`PoissonResult::stop`] says which.  A trial whose
/// prediction has another length than `y_obs` is rejected.
///
/// # Errors
/// `FittingError::EmptyData` if `y_obs` is empty;
/// `FittingError::InvalidConfig` if an observation is negative or not
/// finite, a parameter value is not finite, a free parameter's bounds are
/// inverted, NaN or admit no finite value, a prior is not on free
/// parameters, two priors are on one parameter, a prior's mean is not finite
/// or a measured sd not finite and positive, or the model returns no
/// analytical Jacobian;
/// `FittingError::LengthMismatch` if the prediction or the Jacobian does not
/// match `y_obs` and the free parameters; the model's error if it fails at
/// the start.
pub fn poisson_fit(
    model: &dyn FitModel,
    y_obs: &[f64],
    priors: &[Prior],
    params: &mut ParameterSet,
    config: &PoissonConfig,
) -> Result<PoissonResult, FittingError> {
    let observations = y_obs
        .iter()
        .map(|&count| CountObservation::poisson(count))
        .collect::<Result<Vec<_>, _>>()?;
    fit_counts(model, &observations, priors, params, config)
}

/// Fit count observations with their declared likelihoods in the shared optimizer.
/// The model returns expected arrivals. Each observation supplies the exact
/// objective, score and Fisher metric, including conditional first-hit history.
/// Priors, bounds, convergence rules and covariance use the same solver as
/// [`poisson_fit`], which is its Poisson-only adapter.
///
/// # Errors
/// As for [`poisson_fit`], including empty observations and invalid model shapes.
pub fn fit_counts(
    model: &dyn FitModel,
    observations: &[CountObservation],
    priors: &[Prior],
    params: &mut ParameterSet,
    config: &PoissonConfig,
) -> Result<PoissonResult, FittingError> {
    if observations.is_empty() {
        return Err(FittingError::EmptyData);
    }
    let y_obs: Vec<f64> = observations
        .iter()
        .map(|observation| observation.count())
        .collect();
    if let Some(p) = params.params.iter().find(|p| {
        !p.value.is_finite()
            || (!p.fixed
                && (p.lower.is_nan()
                    || p.upper.is_nan()
                    || p.lower > p.upper
                    || p.lower == f64::INFINITY
                    || p.upper == f64::NEG_INFINITY))
    }) {
        return Err(FittingError::InvalidConfig(format!(
            "parameter {} = {} with bounds [{}, {}]",
            p.name, p.value, p.lower, p.upper
        )));
    }
    let covered: Vec<usize> = priors.iter().flat_map(|p| p.parameters.clone()).collect();
    if let Some((i, prior)) = priors.iter().enumerate().find(|(_, p)| {
        p.parameters.iter().any(|&parameter| {
            params.params.get(parameter).is_none_or(|param| param.fixed)
                || covered.iter().filter(|&&c| c == parameter).count() > 1
        }) || !p.is_valid()
    }) {
        return Err(FittingError::InvalidConfig(format!(
            "prior {i} must be on free parameters without another prior, with a finite mean \
             and finite positive sds; got parameters {:?} with mean {:?}",
            prior.parameters, prior.mean
        )));
    }
    params.set_free_values(&params.free_values());
    let mut y_model = model.evaluate(&params.all_values())?;
    if y_model.len() != y_obs.len() {
        return Err(FittingError::LengthMismatch {
            expected: y_model.len(),
            actual: y_obs.len(),
            field: "y_obs",
        });
    }
    let free = params.free_indices();
    let mut value = objective(observations, &y_model, priors, params);
    let mut iterations = 0;
    let mut at_minimum = None;
    let mut stop = Stop::Start;
    let mut moving = Vec::new();
    let mut decrement = None;
    let mut own = None;
    let mut rejected = Rejected::default();
    let mut radius: Option<f64> = None;
    let mut last = None;
    // The objective where `rejected.tested` was recorded.
    let mut tested_at = value;
    let mut cached_linear = None;
    let mut secant = Secant::new(free.len());
    let mut prefer_augmented = false;
    while value.is_finite() {
        let linear = match cached_linear.take() {
            Some(linear) => linear,
            None => linearize(model, params, &free, priors, observations, &y_model)?,
        };
        if !linear.is_finite() {
            stop = Stop::Slope;
            break;
        }
        let movable: Vec<usize> = (0..free.len())
            .filter(|&j| !held_by_bound(&params.params[free[j]], linear.gradient[j]))
            .collect();
        let Some(decomposition) = Decomposition::new(&linear.weighted, &movable) else {
            stop = Stop::Decomposition;
            break;
        };
        let left = decomposition.newton_decrement(&linear);
        let alone = decomposition.own(&linear);
        decrement = Some(left);
        own = alone;
        let misfit: f64 = observations
            .iter()
            .zip(&y_model)
            .map(|(observation, &mean)| observation.misfit(mean))
            .sum();
        let resolved = f64::EPSILON * (y_obs.len() as f64 * value.abs() + misfit);
        if left < NEWTON_DECREMENT_TOL && (iterations >= config.min_steps || left <= resolved) {
            at_minimum = Some(linear);
            stop = Stop::Minimum;
            break;
        }
        if iterations == config.max_iter {
            stop = Stop::StepLimit;
            moving = decomposition.moving(&linear);
            break;
        }
        let secant_on = secant.matrix.is_some();
        let unresolved = decomposition.unresolved();
        let mut augmented = (prefer_augmented && secant_on)
            .then(|| decomposition.augmented(&linear, &secant, &unresolved))
            .flatten();
        let mut use_augmented = augmented.is_some();
        let mut switched = false;
        // The model, objective and length of a rejected trial retried with the other model.
        let mut retried: Option<(bool, f64, f64)> = None;
        let predicted = |taken: &[f64], with_secant: bool| {
            linear.predicted(taken)
                - if with_secant && secant_on {
                    0.5 * decomposition.secant_along(&secant, &unresolved, taken)
                } else {
                    0.0
                }
        };
        let start = params.free_values();
        let mut accepted = None;
        let mut unusable_decrease = false;
        // The last rejected trial point and its objective, reused for an identical trial, as the
        // objective at the start is for a trial that rounds back to it.
        let mut last_rejected: Option<(Vec<f64>, f64)> = None;
        for _ in 0..MAX_REJECTIONS {
            let (step_decomposition, step_linear) = match (&augmented, use_augmented) {
                (Some((decomposition, linear)), true) => (decomposition, linear),
                _ => (&decomposition, &linear),
            };
            let mut switch_now = false;
            let mut rejected_value = f64::INFINITY;
            let damping = radius.map_or(INITIAL_DAMPING, |radius| {
                step_decomposition.damping_within(step_linear, radius)
            });
            let [length, _] = step_decomposition.reach(step_linear, damping);
            let direction = step_decomposition.step(
                step_decomposition.spanned(),
                step_linear,
                free.len(),
                damping,
            );
            let unprojected: Vec<f64> = start.iter().zip(&direction).map(|(x, d)| x - d).collect();
            params.set_free_values(&unprojected);
            let point = params.free_values();
            let taken: Vec<f64> = (start.iter().zip(&point))
                .map(|(x, trial)| x - trial)
                .collect();
            // A bound can clip the step; the radius shrinks from the scaled step evaluated.
            let scale = step_decomposition.scales();
            let evaluated = (step_decomposition.columns.iter().enumerate())
                .map(|(a, &column)| (scale[a] * taken[column]).powi(2))
                .sum::<f64>()
                .sqrt();
            let shrinkable = if evaluated > 0.0 {
                length.min(evaluated)
            } else {
                length
            };
            let repeated = match point == start {
                true => Some(value),
                false => (last_rejected.as_ref())
                    .filter(|(previous, _)| *previous == point)
                    .map(|(_, value)| *value),
            };
            let trial = match repeated {
                Some(_) => Ok(None),
                None => model
                    .evaluate(&params.all_values())
                    .and_then(|predictions| {
                        if predictions.len() == y_obs.len() {
                            Ok(Some(predictions))
                        } else {
                            Err(FittingError::LengthMismatch {
                                expected: y_obs.len(),
                                actual: predictions.len(),
                                field: "model predictions",
                            })
                        }
                    }),
            };
            let rise = match trial {
                Ok(trial_model) => {
                    let trial_value = match (&trial_model, repeated) {
                        (Some(counts), _) => objective(observations, counts, priors, params),
                        (None, value) => value.unwrap_or(f64::INFINITY),
                    };
                    let actual = value - trial_value;
                    let current = predicted(&taken, use_augmented);
                    let other_better = secant_on
                        && MODEL_PREFERENCE * (predicted(&taken, !use_augmented) - actual).abs()
                            < (current - actual).abs();
                    if let (true, Some(trial_model)) = (trial_value < value, trial_model) {
                        let trial_linear = match linearize(
                            model,
                            params,
                            &free,
                            priors,
                            observations,
                            &trial_model,
                        ) {
                            Ok(linear) => linear,
                            Err(error) => {
                                params.set_free_values(&start);
                                return Err(error);
                            }
                        };
                        if trial_linear.is_finite() {
                            let gain = actual / current;
                            prefer_augmented = use_augmented != other_better;
                            radius = Some(if gain > 0.75 {
                                radius.map_or(2.0 * length, |radius| radius.max(2.0 * length))
                            } else if gain >= 0.25 {
                                radius.unwrap_or(length)
                            } else {
                                length / 4.0
                            });
                            if tested_at - trial_value > resolved {
                                (rejected.tested, last) = (None, None);
                            }
                            accepted =
                                Some((trial_model, trial_value, trial_linear, taken.clone()));
                            break;
                        }
                        // A finite decrease is unusable if the next Fisher step cannot be formed,
                        // and it disproves the fallback's claim that no tested step lowered the fit.
                        unusable_decrease = true;
                        rejected.refused += 1;
                        rejected.reason =
                            Some("the trial's weighted linearization is not finite".into());
                        None
                    } else {
                        if trial_value.is_finite() {
                            rejected_value = trial_value;
                            switch_now = !switched && other_better;
                            last_rejected = Some((point, trial_value));
                        }
                        match trial_value.is_finite() {
                            true => rejected.not_lower += 1,
                            false => rejected.impossible += 1,
                        }
                        trial_value.is_finite().then_some(trial_value - value)
                    }
                }
                Err(reason) => {
                    rejected.refused += 1;
                    rejected.reason = Some(reason.to_string());
                    None
                }
            };
            if rise.is_none() || linear.predicted(&direction) > resolved {
                let as_taken = linear.predicted(&taken);
                rejected.tested = rise
                    .filter(|_| as_taken > resolved)
                    .map(|rise| (as_taken, rise));
                last = rejected.tested.map(|_| taken);
                tested_at = value;
            }
            params.set_free_values(&start);
            if switch_now {
                if !use_augmented && augmented.is_none() {
                    augmented = decomposition.augmented(&linear, &secant, &unresolved);
                }
                if use_augmented || augmented.is_some() {
                    retried = Some((use_augmented, rejected_value, shrinkable));
                    use_augmented = !use_augmented;
                    switched = true;
                    continue;
                }
            }
            // After a failed retry the model whose trial rose less goes on, from its own length.
            let shrink_from = match retried.take() {
                Some((first, first_value, first_length)) if first_value <= rejected_value => {
                    use_augmented = first;
                    first_length
                }
                _ => shrinkable,
            };
            radius = Some(shrink_from / 4.0);
        }
        let Some((trial_model, trial_value, trial_linear, taken)) = accepted else {
            let alone = alone.map_or(0.0, |(_, left)| left);
            if !unusable_decrease && rejected.tested.is_some() && alone < NEWTON_DECREMENT_TOL {
                at_minimum = Some(linear);
                stop = Stop::Minimum;
            } else {
                stop = Stop::NoStep;
                moving = decomposition.moving(&linear);
                let moves = last.iter().flatten().enumerate();
                let alone = moves
                    .filter(|(_, step)| **step != 0.0)
                    .filter_map(|(j, step)| {
                        let mut moved = start.clone();
                        moved[j] -= step;
                        params.set_free_values(&moved);
                        let counts = model.evaluate(&params.all_values()).ok()?;
                        (counts.len() == y_obs.len()).then(|| {
                            (
                                j,
                                -step,
                                objective(observations, &counts, priors, params) - value,
                            )
                        })
                    });
                rejected.alone = alone.max_by(|a, b| a.2.total_cmp(&b.2));
                if let Some((j, by, _)) = rejected.alone {
                    let mut moved_by = |by: f64| {
                        let mut moved = start.clone();
                        moved[j] += by;
                        params.set_free_values(&moved);
                        if params.params[free[j]].value != moved[j] {
                            return None;
                        }
                        let counts = model.evaluate(&params.all_values()).ok()?;
                        (counts.len() == y_obs.len()).then(|| {
                            (
                                objective(observations, &counts, priors, params) - value,
                                counts,
                            )
                        })
                    };
                    rejected.around = (moved_by(0.5 * by).zip(moved_by(-by)))
                        .map(|(half, opposite)| [half.0, opposite.0]);
                    rejected.most = moved_by(by).and_then(|(_, counts)| {
                        let changed = (y_model.iter().zip(&counts))
                            .filter(|(before, after)| {
                                (*after - *before).abs() > 1e-6 * before.abs()
                            })
                            .count();
                        let change = |k: usize| {
                            (observations[k].half_deviance(counts[k])
                                - observations[k].half_deviance(y_model[k]))
                            .abs()
                        };
                        (0..counts.len())
                            .max_by(|&a, &b| change(a).total_cmp(&change(b)))
                            .map(|k| (k, y_model[k], counts[k], changed))
                    });
                }
                params.set_free_values(&start);
                let again = model.evaluate(&params.all_values()).ok();
                rejected.again = again
                    .filter(|counts| counts.len() == y_obs.len())
                    .map(|counts| objective(observations, &counts, priors, params) - value);
            }
            break;
        };
        let moved: Vec<f64> = taken.iter().map(|d| -d).collect();
        let gradient_change: Vec<f64> = (trial_linear.gradient.iter().zip(&linear.gradient))
            .map(|(after, before)| after - before)
            .collect();
        secant.update(
            &moved,
            &second_order_change(&linear, &trial_linear, &moved, observations),
            &gradient_change,
        );
        y_model = trial_model;
        value = trial_value;
        cached_linear = Some(trial_linear);
        iterations += 1;
    }

    let bounded: Vec<bool> = free
        .iter()
        .map(|&idx| on_bound(&params.params[idx]))
        .collect();
    let (covariance, uncertainties, leverage, unbounded) = match &at_minimum {
        Some(linear) if config.compute_covariance => {
            let interior: Vec<usize> = (0..free.len()).filter(|&j| !bounded[j]).collect();
            let decomposition = Decomposition::new(&linear.weighted, &interior);
            let (covariance, errors) = decomposition.as_ref().map_or_else(
                || withheld(free.len()),
                |decomposition| decomposition.error_bars(free.len()),
            );
            let leverage = decomposition
                .as_ref()
                .map(|decomposition| decomposition.leverage(y_obs.len()));
            let unbounded = unbounded(linear, &params.free_values(), &bounded);
            (Some(covariance), Some(errors), leverage, unbounded)
        }
        _ => (None, None, None, None),
    };
    Ok(PoissonResult {
        deviance: deviance(observations, &y_model),
        iterations,
        converged: at_minimum.is_some(),
        stop,
        moving,
        decrement,
        own,
        rejected,
        params: params.all_values(),
        covariance,
        uncertainties,
        on_bound: bounded,
        leverage,
        unbounded,
    })
}

fn unbounded(linear: &Linearization, fitted: &[f64], bounded: &[bool]) -> Option<Unbounded> {
    if (0..fitted.len()).any(|j| bounded[j] && linear.zero_slope[j] != 0.0) {
        return None;
    }
    let columns: Vec<usize> = (0..fitted.len()).collect();
    let decomposition = Decomposition::new(&linear.weighted, &columns)?;
    let step = decomposition.step(decomposition.determined(), linear, fitted.len(), 0.0);
    let covariance = decomposition.error_bars(fitted.len()).0;
    let mean = (0..fitted.len())
        .map(|i| {
            if covariance.get(i, i).is_nan() {
                f64::NAN
            } else {
                fitted[i] - step[i]
            }
        })
        .collect();
    Some(Unbounded { mean, covariance })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_hit_weighting_keeps_a_representable_large_slope() {
        struct Steep;
        impl FitModel for Steep {
            fn evaluate(&self, params: &[f64]) -> Result<Vec<f64>, FittingError> {
                Ok(vec![std::f64::consts::LN_2 + 1.7e308 * params[0]])
            }
            fn analytical_jacobian(
                &self,
                _: &[f64],
                free: &[usize],
                _: &[f64],
            ) -> Option<FlatMatrix> {
                Some(FlatMatrix {
                    nrows: 1,
                    ncols: free.len(),
                    data: vec![1.7e308; free.len()],
                })
            }
        }
        let params = ParameterSet::new(vec![FitParameter::unbounded("theta", 0.0)]);
        let linear = linearize(
            &Steep,
            &params,
            &[0],
            &[],
            &[CountObservation::first_hit(0.0, 1, 1).unwrap()],
            &[std::f64::consts::LN_2],
        )
        .unwrap();
        // At p=q=1/2 and N=R=1, the Fisher information in arrivals is 1.
        assert!(linear.is_finite());
        assert!((linear.weighted.get(0, 0) / 1.7e308 - 1.0).abs() < 4.0 * f64::EPSILON);
        assert!((linear.gradient[0] / 1.7e308 - 1.0).abs() < 4.0 * f64::EPSILON);
    }

    /// Simple model: y = a * exp(-b * x)
    /// This mimics transmission: counts = flux * exp(-density * sigma)
    struct ExponentialModel {
        x: Vec<f64>,
        flux: Vec<f64>,
    }

    impl FitModel for ExponentialModel {
        fn evaluate(&self, params: &[f64]) -> Result<Vec<f64>, FittingError> {
            let b = params[0]; // "density"
            Ok(self
                .x
                .iter()
                .zip(self.flux.iter())
                .map(|(&xi, &fi)| fi * (-b * xi).exp())
                .collect())
        }
    }

    struct Decay {
        t: Vec<f64>,
        jacobian_factor: f64,
    }

    impl FitModel for Decay {
        fn evaluate(&self, params: &[f64]) -> Result<Vec<f64>, FittingError> {
            Ok(self
                .t
                .iter()
                .map(|&t| params[0] * (-params[1] * t).exp())
                .collect())
        }

        fn analytical_jacobian(
            &self,
            params: &[f64],
            free_param_indices: &[usize],
            _y_current: &[f64],
        ) -> Option<FlatMatrix> {
            let mut jacobian = FlatMatrix::zeros(self.t.len(), free_param_indices.len());
            for (row, &t) in self.t.iter().enumerate() {
                let e = (-params[1] * t).exp();
                for (col, &index) in free_param_indices.iter().enumerate() {
                    let slope = [e, -params[0] * t * e][index];
                    *jacobian.get_mut(row, col) = slope * self.jacobian_factor;
                }
            }
            Some(jacobian)
        }
    }

    /// Counts `1e6·(a + b·(1 + tilt·x))`: only the tilt tells `a` and `b` apart.
    /// The slopes in `b` are off by `error·(x² − ⅓)` of their size, and a
    /// last bin counts `a − floor` under a `floor`.
    struct Tilted {
        x: Vec<f64>,
        tilt: f64,
        error: f64,
        floor: Option<f64>,
    }

    impl FitModel for Tilted {
        fn evaluate(&self, params: &[f64]) -> Result<Vec<f64>, FittingError> {
            let counts = |x: &f64| 1e6 * (params[0] + params[1] * (1.0 + self.tilt * x));
            let last = self.floor.map(|floor| params[0] - floor);
            Ok(self.x.iter().map(counts).chain(last).collect())
        }

        fn analytical_jacobian(
            &self,
            _params: &[f64],
            free: &[usize],
            y_current: &[f64],
        ) -> Option<FlatMatrix> {
            let mut jacobian = FlatMatrix::zeros(y_current.len(), free.len());
            for (col, &index) in free.iter().enumerate() {
                for (row, x) in self.x.iter().enumerate() {
                    let off = 1.0 + self.error * (x * x - 1.0 / 3.0);
                    *jacobian.get_mut(row, col) = [1e6, 1e6 * (1.0 + self.tilt * x) * off][index];
                }
                if self.floor.is_some() {
                    *jacobian.get_mut(self.x.len(), col) = [1.0, 0.0][index];
                }
            }
            Some(jacobian)
        }
    }

    /// Two bins of `1e6 + 100(u + v) + 25((u − v)/2)² ± 0.01(u − v)`.
    struct Valley;

    impl FitModel for Valley {
        fn evaluate(&self, params: &[f64]) -> Result<Vec<f64>, FittingError> {
            let (sum, half) = (params[0] + params[1], 0.5 * (params[0] - params[1]));
            let level = 1e6 + 100.0 * sum + 25.0 * half * half;
            Ok(vec![level + 0.02 * half, level - 0.02 * half])
        }

        fn analytical_jacobian(
            &self,
            params: &[f64],
            free: &[usize],
            _y_current: &[f64],
        ) -> Option<FlatMatrix> {
            let half = 0.5 * (params[0] - params[1]);
            let mut jacobian = FlatMatrix::zeros(2, free.len());
            for (col, &index) in free.iter().enumerate() {
                for (row, tilt) in [0.01, -0.01].into_iter().enumerate() {
                    *jacobian.get_mut(row, col) = 100.0 + [1.0, -1.0][index] * (25.0 * half + tilt);
                }
            }
            Some(jacobian)
        }
    }

    /// `model` with `origin` as the zero of its parameters.
    struct Offset<M> {
        model: M,
        origin: f64,
    }

    impl<M: FitModel> FitModel for Offset<M> {
        fn evaluate(&self, params: &[f64]) -> Result<Vec<f64>, FittingError> {
            let from: Vec<f64> = params.iter().map(|p| p - self.origin).collect();
            self.model.evaluate(&from)
        }

        fn analytical_jacobian(
            &self,
            params: &[f64],
            free: &[usize],
            y_current: &[f64],
        ) -> Option<FlatMatrix> {
            let from: Vec<f64> = params.iter().map(|p| p - self.origin).collect();
            self.model.analytical_jacobian(&from, free, y_current)
        }
    }

    #[test]
    fn a_fit_no_step_lowers_converges_with_no_decrease_left_to_a_parameter_on_its_own() {
        let x: Vec<f64> = (0..200).map(|i| f64::from(i) / 99.5 - 1.0).collect();
        let fit = |tilt: f64, error: f64, power: i32, start: [f64; 2], floor: Option<f64>| {
            let observed: Vec<f64> = (x.iter())
                .map(|x| 2e6 * (1.0 + 0.01 * x.powi(power)))
                .chain(floor.map(|_| 0.0))
                .collect();
            let mut params = ParameterSet::new(vec![
                FitParameter::unbounded("a", start[0]),
                FitParameter::unbounded("b", start[1]),
            ]);
            let model = Tilted {
                x: x.clone(),
                tilt,
                error,
                floor,
            };
            poisson_fit(
                &model,
                &observed,
                &[],
                &mut params,
                &PoissonConfig::default(),
            )
            .unwrap()
        };
        let report = |fit: &PoissonResult| {
            format!(
                "{:?} {:?} {:?} {:?} {:?}",
                fit.stop, fit.decrement, fit.own, fit.rejected, fit.params
            )
        };
        // The counts curve as x², which leaves a misfit, and are fitted best by b = 0.
        let level = 2.0 + 0.02 * x.iter().map(|x| x * x).sum::<f64>() / 200.0;
        let weak = fit(1e-4, 1e-7, 2, [level, 0.0], None);
        assert_eq!(weak.stop, Stop::Minimum, "{}", report(&weak));
        assert!(
            weak.decrement.unwrap() > NEWTON_DECREMENT_TOL && weak.params[1].abs() < 1e-6,
            "{}",
            report(&weak)
        );
        assert!(weak.uncertainties.unwrap().iter().all(Option::is_some));

        let wrong = fit(1e-4, 1e-2, 2, [level, 0.0], None);
        assert_eq!(wrong.stop, Stop::NoStep, "{}", report(&wrong));
        let (alone, left) = wrong.own.unwrap();
        let (predicted, rise) = wrong.rejected.tested.unwrap();
        assert!(
            alone == 1 && left > NEWTON_DECREMENT_TOL && predicted > 0.0 && rise >= 0.0,
            "{}",
            report(&wrong)
        );

        // Every step toward b = 0 lowers a, which the last bin forbids.
        let walled = fit(1e-4, 0.0, 2, [level + 1.0, -1.0], Some(level + 1.0));
        // The stable projection can reach a minimum even along this weak direction.
        let unseen = fit(1e-12, 0.0, 1, [1.3, 0.4], None);
        assert_eq!(unseen.stop, Stop::Minimum, "{}", report(&unseen));
        // Independent two-column Fisher calculation in coordinates
        // [J_a, (J_b-J_a)/tilt]. The subtraction is exact for these nearby
        // floating-point slopes; the determinant no longer cancels at 1e-24.
        let (mut f00, mut f01, mut f11, mut g0, mut g1) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for &x in &x {
            let observed = 2e6 * (1.0 + 0.01 * x);
            let predicted = 1e6 * (unseen.params[0] + unseen.params[1] * (1.0 + 1e-12 * x));
            let j0 = 1e6;
            let j1 = (1e6 * (1.0 + 1e-12 * x) - j0) / 1e-12;
            let score = 1.0 - observed / predicted;
            g0 += j0 * score;
            g1 += j1 * score;
            f00 += j0 * j0 / predicted;
            f01 += j0 * j1 / predicted;
            f11 += j1 * j1 / predicted;
        }
        let exact_decrement =
            0.5 * (f11 * g0 * g0 - 2.0 * f01 * g0 * g1 + f00 * g1 * g1) / (f00 * f11 - f01 * f01);
        assert!((0.0..NEWTON_DECREMENT_TOL).contains(&exact_decrement));
        // One bin's misfit puts every predicted decrease within the objective's rounding.
        let model = Affine {
            offset: vec![1e8, 1e8, 1.0],
            jacobian: vec![vec![1e8, 1e8], vec![1e8, 1.00001e8], vec![0.0; 2]],
        };
        let observed = [9.9e7, 1.01e8, 1e30];
        let config = PoissonConfig::default();
        let hidden = poisson_fit(&model, &observed, &[], &mut two_free(), &config).unwrap();
        // Every step rounds away against parameters of 1e16.
        let model = Offset {
            model: Affine {
                offset: vec![1e8; 2],
                jacobian: vec![vec![1e8, 1e8], vec![1e8, 1.00001e8]],
            },
            origin: 1e16,
        };
        let mut far = ParameterSet::new(
            ["a", "b"]
                .map(|name| FitParameter::unbounded(name, 1e16))
                .to_vec(),
        );
        let lost = poisson_fit(&model, &[9.9e7, 1.01e8], &[], &mut far, &config).unwrap();
        // The first step is taken and fails on the curve; every smaller one rounds away.
        let model = Offset {
            model: Valley,
            origin: 1e16,
        };
        far.set_free_values(&[1e16; 2]);
        let coarse = poisson_fit(&model, &[1.004e6, 9.96e5], &[], &mut far, &config).unwrap();
        for untested in [walled, hidden, lost, coarse] {
            assert_eq!(untested.stop, Stop::NoStep, "{}", report(&untested));
            assert!(
                untested.own.unwrap().1 < NEWTON_DECREMENT_TOL
                    && untested.rejected.tested.is_none(),
                "{}",
                report(&untested)
            );
        }
    }

    /// Ten bins `1e6 + 1e3·(a + b·x)`, the first with 5e4 more once `b ≥ 1`.
    struct Jump;

    impl FitModel for Jump {
        fn evaluate(&self, p: &[f64]) -> Result<Vec<f64>, FittingError> {
            let step = |i: usize| if i == 0 && p[1] >= 1.0 { 5e4 } else { 0.0 };
            Ok((0..10)
                .map(|i| 1e6 + 1e3 * (p[0] + p[1] * (i as f64 / 9.0 - 0.5)) + step(i))
                .collect())
        }

        fn analytical_jacobian(&self, _: &[f64], _: &[usize], _: &[f64]) -> Option<FlatMatrix> {
            let mut jacobian = FlatMatrix::zeros(10, 2);
            for i in 0..10 {
                *jacobian.get_mut(i, 0) = 1e3;
                *jacobian.get_mut(i, 1) = 1e3 * (i as f64 / 9.0 - 0.5);
            }
            Some(jacobian)
        }
    }

    /// Two bins `1e6 ± 1e3·a`, halfway to 1.005e6 the first time they are evaluated.
    struct Fickle(std::cell::Cell<bool>);

    impl FitModel for Fickle {
        fn evaluate(&self, p: &[f64]) -> Result<Vec<f64>, FittingError> {
            let pull = if self.0.replace(false) { 0.5 } else { 0.0 };
            Ok([1.0, -1.0]
                .map(|sign| 1e6 + 1e3 * sign * p[0])
                .map(|count| count + pull * (1.005e6 - count))
                .to_vec())
        }

        fn analytical_jacobian(&self, _: &[f64], _: &[usize], _: &[f64]) -> Option<FlatMatrix> {
            let mut jacobian = FlatMatrix::zeros(2, 1);
            jacobian.data = vec![1e3, -1e3];
            Some(jacobian)
        }
    }

    /// Two bins near 1e6 counts, half deviance about `½[(k(v − u²))² + (1 − u)²]`.
    struct Curved(f64);

    impl FitModel for Curved {
        fn evaluate(&self, p: &[f64]) -> Result<Vec<f64>, FittingError> {
            Ok(vec![
                1e6 + self.0 * 1e3 * (p[1] - p[0] * p[0]),
                1e6 + 1e3 * (1.0 - p[0]),
            ])
        }

        fn analytical_jacobian(&self, p: &[f64], _: &[usize], _: &[f64]) -> Option<FlatMatrix> {
            let mut jacobian = FlatMatrix::zeros(2, 2);
            jacobian.data = vec![-2e3 * self.0 * p[0], 1e3 * self.0, -1e3, 0.0];
            Some(jacobian)
        }
    }

    #[test]
    fn a_fit_follows_a_narrow_curved_valley_to_its_minimum() {
        let mut params = ParameterSet::new(vec![
            FitParameter::unbounded("u", -1.2),
            FitParameter::unbounded("v", 1.0),
        ]);
        let config = PoissonConfig::default();
        let fit = poisson_fit(&Curved(300.0), &[1e6; 2], &[], &mut params, &config).unwrap();
        // Within the decrement test's accuracy of (1, 1): ½ΔᵀFΔ < 1e-6, F there from 1e6 counts.
        let (du, dv) = (fit.params[0] - 1.0, fit.params[1] - 1.0);
        let distance = 0.5 * ((-6e5 * du + 3e5 * dv).powi(2) + (1e3 * du).powi(2)) / 1e6;
        assert!(
            fit.converged && distance < NEWTON_DECREMENT_TOL,
            "{distance:e} {fit:?}"
        );
    }

    fn decay(jacobian_factor: f64) -> Decay {
        Decay {
            t: (0..25).map(|i| 0.2 * f64::from(i)).collect(),
            jacobian_factor,
        }
    }

    fn decay_params(a: f64, b: f64, a_upper: f64) -> ParameterSet {
        ParameterSet::new(vec![
            FitParameter {
                name: "a".into(),
                value: a,
                lower: 0.0,
                upper: a_upper,
                fixed: false,
            },
            FitParameter::non_negative("b", b),
        ])
    }

    fn fit_decay(
        model: &Decay,
        observed: &[f64],
        start: (f64, f64),
        max_iter: usize,
    ) -> PoissonResult {
        let mut params = decay_params(start.0, start.1, f64::INFINITY);
        let config = PoissonConfig {
            max_iter,
            ..PoissonConfig::default()
        };
        poisson_fit(model, observed, &[], &mut params, &config).unwrap()
    }

    #[test]
    fn half_deviance_matches_high_precision_values() {
        for (obs, mean, exact) in [
            (1_000_001.0, 1_000_000.0, 4.999_998_333_334_167e-7),
            (3.0, 2.5, 0.046_964_670_381_863_88),
            (0.0, 2.5, 2.5),
            (1.0e308, 9.0e307, 5.360_515_657_826_301e305),
            (1.7e308, 1.65e308, 7.500_373_544_579_622e304),
            (1.0, 1.0e-310, 712.801_378_828_154_2),
        ] {
            let got = half_deviance(obs, mean);
            assert!(
                ((got - exact) / exact).abs() < 1e-12,
                "{obs}, {mean}: {got}"
            );
        }
    }

    /// Inputs outside the solver contract are refused before any step.
    #[test]
    fn inputs_outside_the_contract_are_refused() {
        // Observed values that are not counts for this model.
        {
            let model = decay(1.0);
            let observed = model.evaluate(&[100.0, 1.5]).unwrap();
            let fit = |model: &dyn FitModel, observed: &[f64]| {
                poisson_fit(
                    model,
                    observed,
                    &[],
                    &mut decay_params(50.0, 1.0, f64::INFINITY),
                    &PoissonConfig::default(),
                )
            };
            let mut bad = observed.clone();
            bad[3] = f64::NAN;
            assert!(fit(&model, &bad).is_err());
            bad[3] = -1.0;
            assert!(fit(&model, &bad).is_err());
            assert!(fit(&model, &observed[1..]).is_err());
            let empty = Decay {
                t: vec![],
                jacobian_factor: 1.0,
            };
            assert!(fit(&empty, &[]).is_err());
            let no_jacobian = ExponentialModel {
                x: model.t.clone(),
                flux: vec![100.0; model.t.len()],
            };
            assert!(fit(&no_jacobian, &observed).is_err());
        }
        // A Jacobian of the wrong shape.
        {
            let mut params = ParameterSet::new(vec![FitParameter::non_negative("a", 1.0)]);
            let result = poisson_fit(
                &WrongShape,
                &[1.0; 3],
                &[],
                &mut params,
                &PoissonConfig::default(),
            );
            assert!(
                matches!(result, Err(FittingError::LengthMismatch { .. })),
                "{result:?}"
            );
        }
        // Inverted or NaN bounds.
        {
            let model = decay(1.0);
            let observed = model.evaluate(&[100.0, 1.5]).unwrap();
            for (lower, upper) in [
                (1.0, 0.0),
                (f64::NAN, 1.0),
                (0.0, f64::NAN),
                (f64::INFINITY, f64::INFINITY),
                (f64::NEG_INFINITY, f64::NEG_INFINITY),
            ] {
                let mut params = ParameterSet::new(vec![
                    FitParameter {
                        name: "a".into(),
                        value: 50.0,
                        lower,
                        upper,
                        fixed: false,
                    },
                    FitParameter::non_negative("b", 1.0),
                ]);
                let result = poisson_fit(
                    &model,
                    &observed,
                    &[],
                    &mut params,
                    &PoissonConfig::default(),
                );
                assert!(
                    matches!(result, Err(FittingError::InvalidConfig(_))),
                    "{lower}, {upper}"
                );
            }
        }
        // Non-finite parameter values.
        {
            let model = decay(1.0);
            let observed = model.evaluate(&[100.0, 1.5]).unwrap();
            for (a, b) in [(f64::NAN, 1.0), (50.0, f64::INFINITY)] {
                let mut params = ParameterSet::new(vec![
                    FitParameter::non_negative("a", a),
                    FitParameter::fixed("b", b),
                ]);
                let result = poisson_fit(
                    &model,
                    &observed,
                    &[],
                    &mut params,
                    &PoissonConfig::default(),
                );
                assert!(
                    matches!(result, Err(FittingError::InvalidConfig(_))),
                    "{a}, {b}"
                );
            }
        }
        // Priors that are not measurements of one free parameter.
        {
            let model = decay(1.0);
            let observed = model.evaluate(&[100.0, 1.5]).unwrap();
            let fit = |priors: &[Prior], fixed: bool| {
                let mut params = decay_params(50.0, 1.0, f64::INFINITY);
                params.params[1].fixed = fixed;
                poisson_fit(
                    &model,
                    &observed,
                    priors,
                    &mut params,
                    &PoissonConfig::default(),
                )
            };
            let prior = Prior::measured;
            assert!(fit(&[prior(1, 1.5, 0.1)], false).is_ok());
            for priors in [
                vec![prior(2, 1.5, 0.1)],
                vec![prior(1, 1.5, 0.1), prior(1, 1.4, 0.1)],
                vec![prior(1, f64::NAN, 0.1)],
                vec![prior(1, 1.5, 0.0)],
                vec![prior(1, 1.5, f64::INFINITY)],
                vec![block(&[0, 1]), prior(1, 1.5, 0.1)],
            ] {
                assert!(fit(&priors, false).is_err(), "{priors:?}");
            }
            assert!(fit(&[prior(1, 1.5, 0.1)], true).is_err());
            assert!(fit(&[block(&[0, 1])], false).is_ok());
        }
    }

    /// Fits that cannot take a first step end unconverged and say why.
    #[test]
    fn fits_that_cannot_step_end_unconverged() {
        let observed = decay(1.0).evaluate(&[100.0, 1.5]).unwrap();
        let mut zero_bin = ParameterSet::new(vec![FitParameter::unbounded("theta", 0.0)]);
        let silent = poisson_fit(
            &SilentZeroBin,
            &[0.0],
            &[],
            &mut zero_bin,
            &PoissonConfig::default(),
        )
        .unwrap();
        // (label, result, stop, no iterations, no uncertainties)
        let cases = [
            (
                "zero prediction at the start",
                fit_decay(&decay(1.0), &observed, (0.0, 1.0), 200),
                Some(Stop::Start),
                true,
                false,
            ),
            (
                "non-finite slope",
                fit_decay(&decay(f64::NAN), &observed, (50.0, 1.0), 200),
                Some(Stop::Slope),
                false,
                true,
            ),
            (
                "step cannot lower the deviance",
                fit_decay(&decay(-1.0), &observed, (50.0, 1.0), 200),
                Some(Stop::NoStep),
                true,
                true,
            ),
            ("non-finite slope in a zero bin", silent, None, false, false),
        ];
        for (label, result, stop, no_iterations, no_uncertainties) in cases {
            assert!(!result.converged, "{label}: {result:?}");
            assert!(
                !no_iterations || result.iterations == 0,
                "{label}: {result:?}"
            );
            assert!(
                !no_uncertainties || result.uncertainties.is_none(),
                "{label}: {result:?}"
            );
            if let Some(stop) = stop {
                assert_eq!(result.stop, stop, "{label}");
            }
        }
    }

    #[test]
    fn a_start_outside_the_bounds_ends_inside_them() {
        let model = decay(1.0);
        let observed = model.evaluate(&[100.0, 1.5]).unwrap();
        let mut params = decay_params(100.0, 1.5, 80.0);
        let result = poisson_fit(
            &model,
            &observed,
            &[],
            &mut params,
            &PoissonConfig::default(),
        )
        .unwrap();
        assert!(result.converged && result.params[0] == 80.0, "{result:?}");
        assert_eq!(result.on_bound, vec![true, false]);
        // Every unbounded Newton step leaves [0, 1], whose far end is worse than the start; the
        // fit shrinks from the step it evaluated, lowers the objective and tries no point twice.
        let model = Clipped(Default::default());
        let mut params = ParameterSet::new(vec![FitParameter {
            name: "x".into(),
            value: 0.0,
            lower: 0.0,
            upper: 1.0,
            fixed: false,
        }]);
        let fit = poisson_fit(&model, &[0.0], &[], &mut params, &PoissonConfig::default()).unwrap();
        let mut tried = model.0.take();
        let count = tried.len();
        tried.sort_by(f64::total_cmp);
        tried.dedup();
        // The stall report evaluates the end point once more.
        assert!(
            fit.deviance < 1.0 && fit.params[0] > 0.0 && count - tried.len() <= 1,
            "{fit:?} {count} trials, {} distinct",
            tried.len()
        );
    }

    /// `μ = 1 − 1e-40·x − x²/2 + x⁴`, recording each `x` it is evaluated at.
    struct Clipped(std::cell::RefCell<Vec<f64>>);

    impl FitModel for Clipped {
        fn evaluate(&self, p: &[f64]) -> Result<Vec<f64>, FittingError> {
            self.0.borrow_mut().push(p[0]);
            Ok(vec![1.0 - 1e-40 * p[0] - p[0] * p[0] / 2.0 + p[0].powi(4)])
        }

        fn analytical_jacobian(&self, p: &[f64], free: &[usize], _: &[f64]) -> Option<FlatMatrix> {
            let mut jacobian = FlatMatrix::zeros(1, free.len());
            *jacobian.get_mut(0, 0) = -1e-40 - p[0] + 4.0 * p[0].powi(3);
            Some(jacobian)
        }
    }

    #[test]
    fn a_fit_that_reaches_the_minimum_on_its_last_allowed_step_has_converged() {
        let model = decay(1.0);
        let observed = model.evaluate(&[100.0, 1.5]).unwrap();
        let steps = fit_decay(&model, &observed, (20.0, 0.3), 200).iterations;
        assert!(steps > 1);
        let last = fit_decay(&model, &observed, (20.0, 0.3), steps);
        assert!(last.converged && last.stop == Stop::Minimum, "{last:?}");
        assert!(last.moving.is_empty());
        let short = fit_decay(&model, &observed, (20.0, 0.3), steps - 1);
        assert!(
            !short.converged && short.stop == Stop::StepLimit,
            "{short:?}"
        );
    }

    /// `μᵢ = Mᵢ exp(p + Σₖ (εₖ qₖ uₖᵢ + ½ qₖ² κₖᵢ))`: two directions `qₖ` that move the counts
    /// little at first order, and a curvature `κₖ` that meets a misfit in the counts.
    struct Weak {
        level: Vec<f64>,
        slope: [Vec<f64>; 2],
        bend: [Vec<f64>; 2],
        eps: [f64; 2],
    }

    impl Weak {
        /// `∂ ln μᵢ / ∂(p, q₁, q₂)`.
        fn log_slopes(&self, p: &[f64], i: usize) -> [f64; 3] {
            let along = |k: usize| self.eps[k] * self.slope[k][i] + p[1 + k] * self.bend[k][i];
            [1.0, along(0), along(1)]
        }
    }

    impl FitModel for Weak {
        fn evaluate(&self, p: &[f64]) -> Result<Vec<f64>, FittingError> {
            let exponent = |i: usize| {
                p[0] + (0..2)
                    .map(|k| {
                        self.eps[k] * p[1 + k] * self.slope[k][i]
                            + 0.5 * p[1 + k].powi(2) * self.bend[k][i]
                    })
                    .sum::<f64>()
            };
            Ok((0..self.level.len())
                .map(|i| self.level[i] * exponent(i).exp())
                .collect())
        }

        fn analytical_jacobian(&self, p: &[f64], free: &[usize], y: &[f64]) -> Option<FlatMatrix> {
            let mut jacobian = FlatMatrix::zeros(y.len(), free.len());
            for (i, &mean) in y.iter().enumerate() {
                let slopes = self.log_slopes(p, i);
                for (col, &q) in free.iter().enumerate() {
                    *jacobian.get_mut(i, col) = mean * slopes[q];
                }
            }
            Some(jacobian)
        }
    }

    /// 1e9 counts in 200 bins, 0.1 % below the model along both curvatures.
    fn weak() -> (Weak, Vec<f64>) {
        let bins = 200;
        let x: Vec<f64> = (0..bins).map(|i| (i as f64 + 0.5) / bins as f64).collect();
        let shape: Vec<f64> = x.iter().map(|x| (-x).exp()).collect();
        let total: f64 = shape.iter().sum();
        let wave = |cycles: f64| -> Vec<f64> {
            x.iter()
                .map(|x| (cycles * std::f64::consts::PI * x).cos())
                .collect()
        };
        let model = Weak {
            level: shape.iter().map(|s| 1e9 * s / total).collect(),
            slope: [
                x.iter().map(|x| x - 0.5).collect(),
                x.iter()
                    .map(|x| (2.0 * std::f64::consts::PI * x).sin())
                    .collect(),
            ],
            bend: [wave(6.0), wave(10.0)],
            eps: [1e-2, 3e-2],
        };
        let counts = (0..bins)
            .map(|i| {
                (model.level[i] * (1.0 - 1e-3 * (model.bend[0][i] + model.bend[1][i]))).round()
            })
            .collect();
        (model, counts)
    }

    /// The exact Newton decrement `½ gᵀH⁻¹g` of half the Poisson deviance of [`weak`] at `p`,
    /// `H = Σᵢ [μᵢ dᵢdᵢᵀ + (μᵢ − yᵢ) diag(0, κ₁ᵢ, κ₂ᵢ)]` with `dᵢ = ∇ ln μᵢ`.
    fn exact_decrement(model: &Weak, counts: &[f64], p: &[f64]) -> f64 {
        let means = model.evaluate(p).unwrap();
        let (mut g, mut h) = ([0.0; 3], [[0.0; 3]; 3]);
        for (i, (&mean, &count)) in means.iter().zip(counts).enumerate() {
            let d = model.log_slopes(p, i);
            for a in 0..3 {
                g[a] += (mean - count) * d[a];
                for b in 0..3 {
                    h[a][b] += mean * d[a] * d[b];
                }
            }
            h[1][1] += (mean - count) * model.bend[0][i];
            h[2][2] += (mean - count) * model.bend[1][i];
        }
        // Gaussian elimination of H x = g; H is positive definite at a minimum.
        let mut x = g;
        for col in 0..3 {
            assert!(h[col][col] > 0.0, "H is not positive definite: {h:?}");
            let (upper, lower) = h.split_at_mut(col + 1);
            let pivot = &upper[col];
            for (offset, row) in lower.iter_mut().enumerate() {
                let factor = row[col] / pivot[col];
                for (entry, &above) in row.iter_mut().zip(pivot).skip(col) {
                    *entry -= factor * above;
                }
                x[col + 1 + offset] -= factor * x[col];
            }
        }
        for col in (0..3).rev() {
            x[col] = (x[col] - (col + 1..3).map(|k| h[col][k] * x[k]).sum::<f64>()) / h[col][col];
        }
        0.5 * (0..3).map(|a| g[a] * x[a]).sum::<f64>()
    }

    fn fit_weak(max_iter: usize) -> PoissonResult {
        let (model, counts) = weak();
        let mut params = ParameterSet::new(vec![
            FitParameter::unbounded("p", 0.0),
            FitParameter::unbounded("q1", 3.0),
            FitParameter::unbounded("q2", -2.0),
        ]);
        let config = PoissonConfig {
            max_iter,
            ..PoissonConfig::default()
        };
        poisson_fit(&model, &counts, &[], &mut params, &config).unwrap()
    }

    #[test]
    fn a_fit_reaches_a_minimum_where_the_expected_information_understates_the_curvature() {
        // At the minimum the objective curves 60 and 2.1 times more than the expected
        // information along q₁ and q₂, so one damping cannot size both steps.
        let (model, counts) = weak();
        let fit = fit_weak(PoissonConfig::default().max_iter);
        assert!(fit.converged && fit.stop == Stop::Minimum, "{fit:?}");
        assert!(fit.iterations < 60, "{} steps", fit.iterations);
        let exact = exact_decrement(&model, &counts, &fit.params);
        assert!(
            (0.0..NEWTON_DECREMENT_TOL).contains(&exact),
            "exact decrement {exact:e}"
        );
        // A fit cut short of the minimum is reported at the step limit, without error bars.
        let short = fit_weak(5);
        assert!(
            !short.converged && short.stop == Stop::StepLimit,
            "{short:?}"
        );
        assert!(short.covariance.is_none() && short.uncertainties.is_none());
        assert!(exact_decrement(&model, &counts, &short.params) > NEWTON_DECREMENT_TOL);
    }

    struct Scaled {
        x: Vec<f64>,
        slope: f64,
        tiny: f64,
    }

    impl FitModel for Scaled {
        fn evaluate(&self, params: &[f64]) -> Result<Vec<f64>, FittingError> {
            Ok(self
                .x
                .iter()
                .map(|&x| 100.0 * (self.slope * params[0] * x).exp() + self.tiny * params[1] * x)
                .collect())
        }

        fn analytical_jacobian(
            &self,
            params: &[f64],
            free_param_indices: &[usize],
            _y_current: &[f64],
        ) -> Option<FlatMatrix> {
            let mut jacobian = FlatMatrix::zeros(self.x.len(), free_param_indices.len());
            for (row, &x) in self.x.iter().enumerate() {
                let slopes = [
                    100.0 * self.slope * x * (self.slope * params[0] * x).exp(),
                    self.tiny * x,
                ];
                for (col, &index) in free_param_indices.iter().enumerate() {
                    *jacobian.get_mut(row, col) = slopes[index];
                }
            }
            Some(jacobian)
        }
    }

    fn fit_scaled(slope: f64, tiny: f64) -> PoissonResult {
        let model = Scaled {
            x: vec![1.0, 2.0, 3.0],
            slope,
            tiny,
        };
        let observed = model.evaluate(&[0.3 / slope, 0.0]).unwrap();
        let mut params = ParameterSet::new(vec![
            FitParameter::unbounded("theta", 0.0),
            FitParameter::unbounded("weak", 0.0),
        ]);
        poisson_fit(
            &model,
            &observed,
            &[],
            &mut params,
            &PoissonConfig::default(),
        )
        .unwrap()
    }

    /// Slopes whose squares overflow or underflow are fitted, never falsely converged.
    #[test]
    fn slopes_beyond_the_square_range_are_fitted_without_faking_convergence() {
        // A slope too large to square is fitted.
        {
            let result = fit_scaled(1.0e160, 1.0);
            assert!(
                result.converged && result.deviance < NEWTON_DECREMENT_TOL,
                "{result:?}"
            );
        }
        // A slope too small to square does not fake convergence.
        {
            let result = fit_scaled(1.0, 1.0e-310);
            assert!(
                !result.converged || result.deviance < NEWTON_DECREMENT_TOL,
                "{result:?}"
            );
        }
    }

    struct Line {
        x: Vec<f64>,
    }

    impl FitModel for Line {
        fn evaluate(&self, params: &[f64]) -> Result<Vec<f64>, FittingError> {
            Ok(self.x.iter().map(|&x| 1.0 + params[0] * x).collect())
        }

        fn analytical_jacobian(
            &self,
            _params: &[f64],
            free_param_indices: &[usize],
            _y_current: &[f64],
        ) -> Option<FlatMatrix> {
            let mut jacobian = FlatMatrix::zeros(self.x.len(), free_param_indices.len());
            jacobian.data.copy_from_slice(&self.x);
            Some(jacobian)
        }
    }

    struct Proportional {
        a: Vec<f64>,
    }

    impl FitModel for Proportional {
        fn evaluate(&self, params: &[f64]) -> Result<Vec<f64>, FittingError> {
            Ok(self.a.iter().map(|a| a * params[0]).collect())
        }

        fn analytical_jacobian(
            &self,
            _params: &[f64],
            free_param_indices: &[usize],
            _y_current: &[f64],
        ) -> Option<FlatMatrix> {
            let mut jacobian = FlatMatrix::zeros(self.a.len(), free_param_indices.len());
            jacobian.data.copy_from_slice(&self.a);
            Some(jacobian)
        }
    }

    #[test]
    fn a_prior_moves_the_fit_to_the_maximum_of_the_posterior() {
        let model = Proportional {
            a: vec![1.0, 2.0, 3.0, 4.0],
        };
        let observed = [3.0, 5.0, 9.0, 12.0];
        let (a_sum, y_sum): (f64, f64) = (10.0, 29.0);
        let (mean, sd) = (2.0, 0.3);
        let fit = |priors: &[Prior]| {
            let mut params = ParameterSet::new(vec![FitParameter::non_negative("theta", 1.0)]);
            poisson_fit(
                &model,
                &observed,
                priors,
                &mut params,
                &PoissonConfig::default(),
            )
            .unwrap()
        };
        let result = fit(&[Prior::measured(0, mean, sd)]);
        assert!(result.converged);
        let theta = result.params[0];
        let b = a_sum - mean / sd.powi(2);
        let root = sd.powi(2) * 0.5 * (-b + (b * b + 4.0 * y_sum / sd.powi(2)).sqrt());
        let variance = 1.0 / (a_sum / theta + 1.0 / sd.powi(2));
        assert!(
            (theta - root).abs() <= 2e-3 * variance.sqrt(),
            "{theta} vs {root}"
        );
        let covariance = result.covariance.expect("covariance").get(0, 0);
        assert!((covariance / variance - 1.0).abs() <= 1e-12, "{covariance}");
        let deviance: f64 = observed
            .iter()
            .zip(&model.a)
            .map(|(y, a)| a * theta - y + y * (y / (a * theta)).ln())
            .sum();
        assert!((result.deviance / deviance - 1.0).abs() <= 1e-12);
        let leverage = result.leverage.expect("leverage");
        for (h, a) in leverage.iter().zip(&model.a) {
            assert!((h / (a / theta * variance) - 1.0).abs() <= 1e-12, "{h}");
        }
        let unmeasured = fit(&[]).leverage.expect("leverage");
        assert!((unmeasured.iter().sum::<f64>() - 1.0).abs() <= 1e-12);
    }

    fn two_by_two(data: [f64; 4]) -> FlatMatrix {
        FlatMatrix {
            data: data.to_vec(),
            nrows: 2,
            ncols: 2,
        }
    }

    fn block(parameters: &[usize]) -> Prior {
        Prior::correlated(
            parameters,
            &[100.0, 1.5],
            &two_by_two([1.0, 0.0, 0.0, 0.01]),
        )
        .unwrap()
    }

    #[test]
    fn covariances_that_are_not_symmetric_and_well_conditioned_are_refused() {
        let correlated = |data| Prior::correlated(&[0, 1], &[0.0, 0.0], &two_by_two(data));
        let scaled = |rho: f64| correlated([1.0, rho * 1e3, rho * 1e3, 1e6]);
        assert!(scaled(1.0 - 1e-9).is_ok());
        assert!(correlated([1.0, 1e-6, 1e-6 + 1e-17, 1.0]).is_ok());
        for result in [
            scaled(1.0 - 1e-11),
            scaled(1.0 + 1e-9),
            correlated([1.0, 0.5, 0.5 + 1e-10, 1.0]),
            correlated([1.0, 1e-6, 1e-6 + 1e-11, 1.0]),
            correlated([1.0, f64::NAN, f64::NAN, 1.0]),
            correlated([0.0, 0.0, 0.0, 1.0]),
            Prior::correlated(&[0, 1], &[0.0], &two_by_two([1.0, 0.0, 0.0, 1.0])),
            Prior::correlated(
                &[0, 1],
                &[0.0, 0.0],
                &FlatMatrix {
                    data: vec![1.0, 0.0, 0.0],
                    nrows: 2,
                    ncols: 2,
                },
            ),
            Prior::correlated(&[], &[], &FlatMatrix::zeros(0, 0)),
            Prior::correlated(&[0, 1], &[f64::NAN, 0.0], &two_by_two([1.0, 0.0, 0.0, 1.0])),
            Prior::correlated(&[1, 1], &[0.0, 0.0], &two_by_two([1.0, 0.0, 0.0, 1.0])),
        ] {
            assert!(result.is_err(), "{result:?}");
        }
    }

    /// A measured prior divides by its sd and a diagonal correlated prior equals two measured ones.
    #[test]
    fn prior_forms_reduce_to_measured_priors() {
        {
            for (value, mean, sd) in [
                (1.234_567, 0.987_654_3, 0.031_4),
                (1e-7, -3.3e5, 7.0e3),
                (2.0, 2.0, 0.3),
            ] {
                let prior = Prior::measured(0, mean, sd);
                assert_eq!(
                    prior.residual(&[value])[0].to_bits(),
                    ((value - mean) / sd).to_bits()
                );
                assert_eq!(prior.inverse_factor()[0].to_bits(), (1.0 / sd).to_bits());
            }
        }
        {
            let (mean, sd) = ([3.0, 4.0], [0.5, 0.6]);
            let diagonal = two_by_two([sd[0] * sd[0], 0.0, 0.0, sd[1] * sd[1]]);
            let bits = |result: PoissonResult| -> Vec<u64> {
                result
                    .params
                    .iter()
                    .chain(&result.covariance.expect("covariance").data)
                    .chain([&result.deviance])
                    .map(|v| v.to_bits())
                    .collect()
            };
            assert_eq!(
                bits(fit_mixture(&[
                    Prior::correlated(&[0, 1], &mean, &diagonal).unwrap()
                ])),
                bits(fit_mixture(&[
                    Prior::measured(0, mean[0], sd[0]),
                    Prior::measured(1, mean[1], sd[1]),
                ]))
            );
        }
    }

    struct Mixture;

    const MIXTURE: [[f64; 2]; 5] = [[1.0, 5.0], [2.0, 3.0], [3.0, 2.0], [4.0, 1.0], [5.0, 0.5]];

    const MIXTURE_COUNTS: [f64; 5] = [21.0, 20.0, 15.0, 18.0, 16.0];

    impl FitModel for Mixture {
        fn evaluate(&self, params: &[f64]) -> Result<Vec<f64>, FittingError> {
            Ok(MIXTURE
                .iter()
                .map(|a| a[0] * params[0] + a[1] * params[1])
                .collect())
        }

        fn analytical_jacobian(
            &self,
            _params: &[f64],
            free_param_indices: &[usize],
            _y_current: &[f64],
        ) -> Option<FlatMatrix> {
            let mut jacobian = FlatMatrix::zeros(MIXTURE.len(), free_param_indices.len());
            for (row, a) in MIXTURE.iter().enumerate() {
                for (col, &index) in free_param_indices.iter().enumerate() {
                    *jacobian.get_mut(row, col) = a[index];
                }
            }
            Some(jacobian)
        }
    }

    fn fit_mixture(priors: &[Prior]) -> PoissonResult {
        let mut params = ParameterSet::new(vec![
            FitParameter::non_negative("x", 1.0),
            FitParameter::non_negative("y", 1.0),
        ]);
        poisson_fit(
            &Mixture,
            &MIXTURE_COUNTS,
            priors,
            &mut params,
            &PoissonConfig::default(),
        )
        .unwrap()
    }

    fn inverse(m: [[f64; 2]; 2]) -> [[f64; 2]; 2] {
        let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
        [
            [m[1][1] / det, -m[0][1] / det],
            [-m[1][0] / det, m[0][0] / det],
        ]
    }

    #[test]
    fn a_correlated_prior_adds_its_inverse_covariance_to_the_information() {
        let (mean, c) = ([3.0, 4.0], [[0.25, 0.15], [0.15, 0.36]]);
        let prior = Prior::correlated(&[0, 1], &mean, &two_by_two(c.concat().try_into().unwrap()));
        let result = fit_mixture(&[prior.unwrap()]);
        assert!(result.converged);
        let precision = inverse(c);
        let information = |theta: [f64; 2], observed: bool| {
            let mut information = precision;
            for (a, y) in MIXTURE.iter().zip(MIXTURE_COUNTS) {
                let mu = a[0] * theta[0] + a[1] * theta[1];
                let weight = if observed { y / mu.powi(2) } else { 1.0 / mu };
                for k in 0..2 {
                    for l in 0..2 {
                        information[k][l] += weight * a[k] * a[l];
                    }
                }
            }
            information
        };
        let mut mode = mean;
        for _ in 0..50 {
            let gradient: Vec<f64> = (0..2)
                .map(|k| {
                    (0..2)
                        .map(|l| precision[k][l] * (mode[l] - mean[l]))
                        .sum::<f64>()
                        + MIXTURE
                            .iter()
                            .zip(MIXTURE_COUNTS)
                            .map(|(a, y)| a[k] * (1.0 - y / (a[0] * mode[0] + a[1] * mode[1])))
                            .sum::<f64>()
                })
                .collect();
            let step = inverse(information(mode, true));
            for k in 0..2 {
                mode[k] -= (0..2).map(|l| step[k][l] * gradient[l]).sum::<f64>();
            }
        }
        let fitted = [result.params[0], result.params[1]];
        let expected = information(fitted, false);
        let shift: Vec<f64> = (0..2).map(|k| fitted[k] - mode[k]).collect();
        let distance = (0..2)
            .flat_map(|k| (0..2).map(move |l| (k, l)))
            .map(|(k, l)| shift[k] * expected[k][l] * shift[l])
            .sum::<f64>()
            .sqrt();
        assert!(distance <= 2e-3, "{fitted:?} vs {mode:?}");
        let covariance = inverse(expected);
        let reported = result.covariance.expect("covariance");
        for k in 0..2 {
            for l in 0..2 {
                let scale = (covariance[k][k] * covariance[l][l]).sqrt();
                assert!(
                    (reported.get(k, l) - covariance[k][l]).abs() <= 1e-12 * scale,
                    "{k}{l}: {} vs {}",
                    reported.get(k, l),
                    covariance[k][l]
                );
            }
        }
        let unbounded = result.unbounded.expect("unbounded");
        assert_eq!(unbounded.covariance.data, reported.data);
        for k in 0..2 {
            assert!((unbounded.mean[k] - fitted[k]).abs() <= 2e-3 * covariance[k][k].sqrt());
        }
    }

    const FAR_COUNTS: [f64; 5] = [9743.0, 20046.0, 30110.0, 39769.0, 49761.0];

    fn fit_far(params: Vec<FitParameter>, priors: &[Prior]) -> PoissonResult {
        let mut params = ParameterSet::new(params);
        poisson_fit(
            &Mixture,
            &FAR_COUNTS,
            priors,
            &mut params,
            &PoissonConfig::default(),
        )
        .unwrap()
    }

    #[test]
    fn the_unbounded_gaussian_is_one_newton_step_past_the_bounds() {
        let (x, y) = (
            FitParameter::non_negative("x", 9000.0),
            FitParameter::non_negative("y", 1.0),
        );
        let capped = FitParameter {
            upper: 9000.0,
            ..x.clone()
        };
        let cases = [
            (vec![x.clone(), y.clone()], None, 1),
            (vec![capped, FitParameter::unbounded("y", 1.0)], None, 0),
            (vec![x, y], Some((10.0, 20.0)), 1),
        ];
        for (params, prior, held) in cases {
            let priors: Vec<Prior> = prior
                .iter()
                .map(|&(mean, sd)| Prior::measured(1, mean, sd))
                .collect();
            let result = fit_far(params, &priors);
            assert!(result.converged && result.on_bound[held] && !result.on_bound[1 - held]);
            let theta = [result.params[0], result.params[1]];
            let (mut information, mut gradient) = ([[0.0; 2]; 2], [0.0; 2]);
            for (a, n) in MIXTURE.iter().zip(FAR_COUNTS) {
                let mu = a[0] * theta[0] + a[1] * theta[1];
                for k in 0..2 {
                    gradient[k] += a[k] * (1.0 - n / mu);
                    for l in 0..2 {
                        information[k][l] += a[k] * a[l] / mu;
                    }
                }
            }
            if let Some((mean, sd)) = prior {
                information[1][1] += sd.powi(-2);
                gradient[1] += (theta[1] - mean) / sd.powi(2);
            }
            let covariance = inverse(information);
            let unbounded = result.unbounded.expect("unbounded");
            for k in 0..2 {
                let mean = theta[k] - (0..2).map(|l| covariance[k][l] * gradient[l]).sum::<f64>();
                let sd = covariance[k][k].sqrt();
                assert!(
                    (unbounded.mean[k] - mean).abs() <= 1e-12 * sd,
                    "{held} {k}: {} vs {mean}",
                    unbounded.mean[k]
                );
                for (l, expected) in covariance[k].iter().enumerate() {
                    let scale = sd * covariance[l][l].sqrt();
                    assert!((unbounded.covariance.get(k, l) - expected).abs() <= 1e-12 * scale);
                }
            }
        }
    }

    struct Unused;

    impl FitModel for Unused {
        fn evaluate(&self, params: &[f64]) -> Result<Vec<f64>, FittingError> {
            Ok(vec![params[0]])
        }

        fn analytical_jacobian(
            &self,
            _params: &[f64],
            free_param_indices: &[usize],
            _y_current: &[f64],
        ) -> Option<FlatMatrix> {
            let mut jacobian = FlatMatrix::zeros(1, free_param_indices.len());
            for (col, &index) in free_param_indices.iter().enumerate() {
                *jacobian.get_mut(0, col) = f64::from(u8::from(index == 0));
            }
            Some(jacobian)
        }
    }

    #[test]
    fn a_parameter_on_a_bound_the_counts_do_not_determine_leaves_the_others_their_gaussian() {
        let mut params = ParameterSet::new(vec![
            FitParameter::unbounded("x", 90.0),
            FitParameter::non_negative("y", 0.0),
        ]);
        let result = poisson_fit(
            &Unused,
            &[100.0],
            &[],
            &mut params,
            &PoissonConfig::default(),
        )
        .unwrap();
        assert!(result.converged && result.on_bound == [false, true]);
        let unbounded = result.unbounded.expect("unbounded");
        let variance = unbounded.covariance.get(0, 0);
        assert!((variance / result.params[0] - 1.0).abs() <= 1e-12);
        assert!((unbounded.mean[0] - 100.0).abs() <= 2e-3 * variance.sqrt());
        assert!(unbounded.covariance.get(1, 1).is_nan() && unbounded.mean[1].is_nan());
    }

    #[test]
    fn the_unbounded_gaussian_is_the_fit_without_its_bound_to_second_order() {
        let x = FitParameter::non_negative("x", 9000.0);
        let bounded = fit_far(vec![x.clone(), FitParameter::non_negative("y", 1.0)], &[]);
        let free = fit_far(vec![x, FitParameter::unbounded("y", 1.0)], &[]);
        let covariance = free.covariance.expect("covariance");
        assert!(bounded.on_bound[1] && !free.on_bound[1]);
        assert!(free.params[1] <= -1.5 * covariance.get(1, 1).sqrt());
        let unbounded = bounded.unbounded.expect("unbounded");
        for k in 0..2 {
            let variance = covariance.get(k, k);
            assert!((unbounded.mean[k] - free.params[k]).abs() <= 0.05 * variance.sqrt());
            assert!((unbounded.covariance.get(k, k) / variance - 1.0).abs() <= 0.05);
        }
    }

    #[test]
    fn predictions_stay_positive_where_nothing_was_counted() {
        let model = Line {
            x: vec![1.0, 2.0, 3.0],
        };
        let mut params = ParameterSet::new(vec![FitParameter::unbounded("a", 0.0)]);
        let result = poisson_fit(
            &model,
            &[0.0; 3],
            &[],
            &mut params,
            &PoissonConfig::default(),
        )
        .unwrap();
        let predicted = model.evaluate(&result.params).unwrap();
        assert!(predicted.iter().all(|&mean| mean > 0.0), "{result:?}");
    }

    struct WrongShape;

    /// Rows of weight zero add no slope and no rounding to the fit.
    #[test]
    fn excluded_rows_do_not_enter_the_fit() {
        // Excluded rows do not use non-finite slopes.
        {
            let model = Affine {
                offset: vec![1.0; 2],
                jacobian: vec![vec![1.0, 0.0], vec![f64::NAN, f64::INFINITY]],
            };
            for excluded in [
                CountObservation::poisson(9.0)
                    .unwrap()
                    .with_weight(0.0)
                    .unwrap(),
                CountObservation::first_hit(0.0, 10, 0).unwrap(),
            ] {
                let rows = [CountObservation::poisson(1.0).unwrap(), excluded];
                let linear =
                    linearize(&model, &two_free(), &[0, 1], &[], &rows, &[1.0; 2]).unwrap();
                assert!(linear.is_finite());
                assert_eq!(linear.weighted.data, [1.0, 0.0, 0.0, 0.0]);
            }
        }
        // Excluded counts do not change the rounding bound.
        {
            struct ExcludedTail;
            impl FitModel for ExcludedTail {
                fn evaluate(&self, p: &[f64]) -> Result<Vec<f64>, FittingError> {
                    let mut values = Reversed {
                        slope: 0.4,
                        floor: 45.0,
                    }
                    .evaluate(p)?;
                    values.push(1.0);
                    Ok(values)
                }
                fn analytical_jacobian(
                    &self,
                    _: &[f64],
                    _: &[usize],
                    _: &[f64],
                ) -> Option<FlatMatrix> {
                    Some(FlatMatrix {
                        nrows: 5,
                        ncols: 1,
                        data: vec![-0.4, -0.4, -0.4, -0.4, 0.0],
                    })
                }
            }
            let fit = |excluded| {
                let mut observations = vec![CountObservation::poisson(100.0).unwrap(); 4];
                observations.push(
                    CountObservation::poisson(excluded)
                        .unwrap()
                        .with_weight(0.0)
                        .unwrap(),
                );
                let mut p = ParameterSet::new(vec![FitParameter::unbounded("level", 50.0)]);
                fit_counts(
                    &ExcludedTail,
                    &observations,
                    &[],
                    &mut p,
                    &PoissonConfig::default(),
                )
                .unwrap()
            };
            let baseline = fit(1.0);
            let large = fit(1e30);
            assert_eq!(baseline.rejected, large.rejected);
            assert_eq!(baseline.stop, large.stop);
            assert_eq!(baseline.params, large.params);
        }
    }

    impl FitModel for WrongShape {
        fn evaluate(&self, params: &[f64]) -> Result<Vec<f64>, FittingError> {
            Ok(vec![params[0]; 3])
        }

        fn analytical_jacobian(
            &self,
            _params: &[f64],
            free_param_indices: &[usize],
            _y_current: &[f64],
        ) -> Option<FlatMatrix> {
            Some(FlatMatrix::zeros(2, free_param_indices.len()))
        }
    }

    struct Additive;

    impl FitModel for Additive {
        fn evaluate(&self, params: &[f64]) -> Result<Vec<f64>, FittingError> {
            Ok(vec![2.0 * params[0], 1.0 - params[0]])
        }

        fn analytical_jacobian(
            &self,
            _params: &[f64],
            free_param_indices: &[usize],
            _y_current: &[f64],
        ) -> Option<FlatMatrix> {
            let mut jacobian = FlatMatrix::zeros(2, free_param_indices.len());
            jacobian.data.copy_from_slice(&[2.0, -1.0]);
            Some(jacobian)
        }
    }

    /// A bin predicted zero keeps its slope in the gradient and the convergence test.
    #[test]
    fn a_bin_predicted_zero_keeps_its_slope() {
        {
            let mut params = ParameterSet::new(vec![FitParameter {
                name: "theta".into(),
                value: 0.0,
                lower: 0.0,
                upper: 1.0,
                fixed: false,
            }]);
            let result = poisson_fit(
                &Additive,
                &[0.0, 0.0],
                &[],
                &mut params,
                &PoissonConfig::default(),
            )
            .unwrap();
            assert!(
                result.converged
                    && result.params[0] == 0.0
                    && result.on_bound == vec![true]
                    && result.unbounded.is_none(),
                "{result:?}"
            );
        }
        {
            let model = Line2 {
                offset: [0.0, 4.0],
                slope: [1.0, -4.0],
            };
            let result = poisson_fit(
                &model,
                &[0.0, 3.0],
                &[],
                &mut bounded(0.0, 1.5),
                &PoissonConfig::default(),
            )
            .unwrap();
            assert!(
                result.converged && result.iterations == 0 && result.params[0] == 0.0,
                "{result:?}"
            );
        }
    }

    struct Line2 {
        offset: [f64; 2],
        slope: [f64; 2],
    }

    impl FitModel for Line2 {
        fn evaluate(&self, params: &[f64]) -> Result<Vec<f64>, FittingError> {
            Ok((0..2)
                .map(|i| self.offset[i] + self.slope[i] * params[0])
                .collect())
        }

        fn analytical_jacobian(
            &self,
            _params: &[f64],
            free_param_indices: &[usize],
            _y_current: &[f64],
        ) -> Option<FlatMatrix> {
            let mut jacobian = FlatMatrix::zeros(2, free_param_indices.len());
            jacobian.data.copy_from_slice(&self.slope);
            Some(jacobian)
        }
    }

    fn bounded(value: f64, upper: f64) -> ParameterSet {
        ParameterSet::new(vec![FitParameter {
            name: "theta".into(),
            value,
            lower: 0.0,
            upper,
            fixed: false,
        }])
    }

    struct Affine {
        offset: Vec<f64>,
        jacobian: Vec<Vec<f64>>,
    }

    impl FitModel for Affine {
        fn evaluate(&self, params: &[f64]) -> Result<Vec<f64>, FittingError> {
            Ok(self
                .offset
                .iter()
                .zip(&self.jacobian)
                .map(|(offset, row)| {
                    offset + row.iter().zip(params).map(|(j, p)| j * p).sum::<f64>()
                })
                .collect())
        }

        fn analytical_jacobian(
            &self,
            _params: &[f64],
            free_param_indices: &[usize],
            _y_current: &[f64],
        ) -> Option<FlatMatrix> {
            let mut jacobian = FlatMatrix::zeros(self.offset.len(), free_param_indices.len());
            jacobian.data.copy_from_slice(&self.jacobian.concat());
            Some(jacobian)
        }
    }

    /// `μᵢ = exp(offsetᵢ + Jᵢ·p)`.
    struct LogAffine(Affine);

    impl FitModel for LogAffine {
        fn evaluate(&self, params: &[f64]) -> Result<Vec<f64>, FittingError> {
            Ok(self.0.evaluate(params)?.into_iter().map(f64::exp).collect())
        }

        fn analytical_jacobian(&self, p: &[f64], free: &[usize], y: &[f64]) -> Option<FlatMatrix> {
            let mut jacobian = self.0.analytical_jacobian(p, free, y)?;
            for (i, &mean) in y.iter().enumerate() {
                for j in 0..free.len() {
                    *jacobian.get_mut(i, j) *= mean;
                }
            }
            Some(jacobian)
        }
    }

    #[test]
    fn the_secant_target_is_the_curvature_the_expected_information_leaves_out() {
        let jacobian: Vec<Vec<f64>> = (0..6).map(|i| vec![1.0, f64::from(i) / 5.0]).collect();
        let linear = Affine {
            offset: vec![400.0; 6],
            jacobian: jacobian.clone(),
        };
        let log_linear = LogAffine(Affine {
            offset: vec![6.0; 6],
            jacobian,
        });
        let counts = [250.0, 700.0, 90.0, 900.0, 150.0, 600.0];
        let poisson: Vec<_> = (counts.iter())
            .map(|&c| CountObservation::poisson(c).unwrap())
            .collect();
        let first_hit: Vec<_> = (counts.iter())
            .map(|&c| CountObservation::first_hit(c, 1000, 1000).unwrap())
            .collect();
        let models: [(&dyn FitModel, &str); 2] = [(&linear, "linear"), (&log_linear, "log-linear")];
        for (model, name) in models {
            for (observations, law) in [(&poisson, "Poisson"), (&first_hit, "first hit")] {
                let at = |p: [f64; 2]| {
                    let params = ParameterSet::new(vec![
                        FitParameter::unbounded("a", p[0]),
                        FitParameter::unbounded("b", p[1]),
                    ]);
                    let means = model.evaluate(&params.all_values()).unwrap();
                    linearize(model, &params, &[0, 1], &[], observations, &means).unwrap()
                };
                let (x, s) = ([0.1, -0.2], [1e-3, -2e-3]);
                let (before, after) = (at(x), at([x[0] + s[0], x[1] + s[1]]));
                // (∇²D − F)s to first order in s, with F at the second point.
                let information_times_s: Vec<f64> = (0..2)
                    .map(|j| {
                        (0..after.weighted.nrows)
                            .map(|i| {
                                let row = (0..2).map(|k| after.weighted.get(i, k) * s[k]);
                                after.weighted.get(i, j) * row.sum::<f64>()
                            })
                            .sum()
                    })
                    .collect();
                let gradient_change: Vec<f64> = (0..2)
                    .map(|j| after.gradient[j] - before.gradient[j])
                    .collect();
                let remainder: Vec<f64> = (0..2)
                    .map(|j| gradient_change[j] - information_times_s[j])
                    .collect();
                let y_sharp = second_order_change(&before, &after, &s, observations);
                assert!(y_sharp.iter().all(|y| y.is_finite()), "{y_sharp:?}");
                let error = (0..2)
                    .map(|j| (y_sharp[j] - remainder[j]).abs())
                    .fold(0.0, f64::max);
                let scale = gradient_change.iter().fold(0.0_f64, |m, g| m.max(g.abs()));
                assert!(
                    error < 1e-2 * scale,
                    "{name} {law}: y♯ {y_sharp:?}, remainder {remainder:?}, Hs {gradient_change:?}"
                );
            }
        }
        // The first parameter's y♯ for one count between two values of it.
        let along = |model: &dyn FitModel, observation: CountObservation, from: f64, to: f64| {
            let at = |a: f64| {
                let params = ParameterSet::new(vec![
                    FitParameter::unbounded("a", a),
                    FitParameter::unbounded("b", 0.0),
                ]);
                let means = model.evaluate(&params.all_values()).unwrap();
                linearize(model, &params, &[0, 1], &[], &[observation], &means).unwrap()
            };
            second_order_change(&at(from), &at(to), &[to - from, 0.0], &[observation])[0]
        };
        // Leaving a zero mean, μ = a²: the objective curves by 2 and F by 4 at a = h.
        let h = 1e-3;
        for observation in [
            CountObservation::poisson(0.0).unwrap(),
            CountObservation::first_hit(0.0, 1, 1).unwrap(),
        ] {
            let y = along(&Squared, observation, 0.0, h);
            assert!((y / (-2.0 * h) - 1.0).abs() < 1e-5, "{observation:?}: {y}");
        }
        // First hits where p rounds to one, μ from 40 to 41 (−2.68547206595660 to 15 digits).
        let steep = Affine {
            offset: vec![0.0],
            jacobian: vec![vec![1e18, 0.0]],
        };
        let y = along(
            &steep,
            CountObservation::first_hit(0.0, 1, 1).unwrap(),
            4e-17,
            4.1e-17,
        );
        assert!((y / -2.685_472_065_956_6 - 1.0).abs() < 1e-6, "{y}");
        // A subnormal mean, whose reciprocal overflows: y♯ = 0.5.
        let faint = Affine {
            offset: vec![0.0],
            jacobian: vec![vec![1e-310, 0.0]],
        };
        let y = along(&faint, CountObservation::poisson(1.0).unwrap(), 1.0, 2.0);
        assert!((y - 0.5).abs() < 1e-12, "{y}");
        let observations = [
            CountObservation::poisson(0.0).unwrap(),
            CountObservation::poisson(2.0).unwrap(),
        ];
        let params = two_free();
        let mut secant = Secant::new(2);
        // A column scale whose square overflows: the projected S and sᵀSs agree at 0.1.
        let wide = Affine {
            offset: vec![1.0, 1.0],
            jacobian: vec![vec![2e154, 0.0], vec![0.0, 1.0]],
        };
        let means = wide.evaluate(&params.all_values()).unwrap();
        let linear = linearize(&wide, &params, &[0, 1], &[], &observations, &means).unwrap();
        let decomposition = Decomposition::new(&linear.weighted, &[0, 1]).unwrap();
        secant.matrix = Some(vec![4e307, 0.0, 0.0, 0.0]);
        let unresolved = decomposition.unresolved();
        let projected = decomposition.resolved_secant(&secant, &unresolved);
        let largest = (0..2).fold(0.0_f64, |m, d| m.max(projected[(d, d)]));
        let curvature = decomposition.secant_along(&secant, &unresolved, &[5e-155, 0.0]);
        assert!(
            (largest - 0.1).abs() < 1e-12 && (curvature - 0.1).abs() < 1e-12,
            "{largest} {curvature}"
        );
    }

    /// `μ = a²`.
    struct Squared;

    impl FitModel for Squared {
        fn evaluate(&self, params: &[f64]) -> Result<Vec<f64>, FittingError> {
            Ok(vec![params[0] * params[0]])
        }

        fn analytical_jacobian(&self, p: &[f64], free: &[usize], _: &[f64]) -> Option<FlatMatrix> {
            let mut jacobian = FlatMatrix::zeros(1, free.len());
            *jacobian.get_mut(0, 0) = 2.0 * p[0];
            Some(jacobian)
        }
    }

    fn two_free() -> ParameterSet {
        ParameterSet::new(vec![
            FitParameter::unbounded("a", 0.0),
            FitParameter::unbounded("b", 0.0),
        ])
    }

    fn at_the_start() -> PoissonConfig {
        PoissonConfig {
            max_iter: 0,
            ..PoissonConfig::default()
        }
    }

    /// A stalled fit names the parameters, quantities and trial failures behind the stop.
    #[test]
    fn a_stalled_fit_reports_why() {
        // Step limit: the parameters it was moving.
        {
            let model = Affine {
                offset: vec![1.0; 2],
                jacobian: vec![vec![1.0, 0.0], vec![0.0, 1.0e-3]],
            };
            for (observed, moving) in [([0.9, 1.0], [0]), ([1.0, 0.9], [1])] {
                let result =
                    poisson_fit(&model, &observed, &[], &mut two_free(), &at_the_start()).unwrap();
                assert_eq!(result.stop, Stop::StepLimit);
                assert_eq!(result.moving, moving);
            }
            let both = Affine {
                offset: vec![1.0; 2],
                jacobian: vec![vec![1.0, 1.0], vec![0.0, 1.0e-3]],
            };
            let result =
                poisson_fit(&both, &[1.0, 0.9], &[], &mut two_free(), &at_the_start()).unwrap();
            assert_eq!(result.moving, [0, 1]);
        }
        // A jump in the counts: the quantity that jumps.
        {
            let observed: Vec<f64> = (0..10)
                .map(|i| 1e6 + 2e3 * (i as f64 / 9.0 - 0.5))
                .collect();
            let config = PoissonConfig::default();
            let fit = poisson_fit(&Jump, &observed, &[], &mut two_free(), &config).unwrap();
            assert_eq!(fit.stop, Stop::NoStep, "{fit:?}");
            let (predicted, rise) = fit.rejected.tested.unwrap();
            let (alone, moved, risen) = fit.rejected.alone.unwrap();
            assert!(
                rise > 1e3 && predicted < 1e-3 && alone == 1 && moved > 0.0 && risen > 1e3,
                "{fit:?}"
            );
            assert_eq!(fit.rejected.again, Some(0.0));
            let [half, opposite] = fit.rejected.around.unwrap();
            let (most, before, after, changed) = fit.rejected.most.unwrap();
            assert!(
                half > 1e3
                    && opposite.abs() < 1.0
                    && (most, changed) == (0, 1)
                    && after - before > 4e4,
                "{fit:?}"
            );
            // On a lower bound just under the jump, the opposite move cannot be made.
            let under = f64::from_bits(1.0_f64.to_bits() - 1);
            let mut bounded = two_free();
            bounded.params[1].value = under;
            bounded.params[1].lower = under;
            let fit = poisson_fit(&Jump, &observed, &[], &mut bounded, &config).unwrap();
            assert_eq!(fit.stop, Stop::NoStep, "{fit:?}");
            assert!(
                fit.rejected.alone.is_some() && fit.rejected.around.is_none(),
                "{fit:?}"
            );
        }
        // Counts that change at the same parameters.
        {
            let mut params = ParameterSet::new(vec![FitParameter::unbounded("a", 3.0)]);
            let model = Fickle(std::cell::Cell::new(true));
            let config = PoissonConfig::default();
            let fit = poisson_fit(&model, &[1.005e6; 2], &[], &mut params, &config).unwrap();
            assert_eq!(fit.stop, Stop::NoStep, "{fit:?}");
            assert!(fit.rejected.again.unwrap() > 20.0, "{fit:?}");
        }
        // A malformed trial prediction: the refusal reason.
        {
            struct TrialShape;
            impl FitModel for TrialShape {
                fn evaluate(&self, p: &[f64]) -> Result<Vec<f64>, FittingError> {
                    Ok(if p[0] == 50.0 { vec![50.0] } else { vec![] })
                }
                fn analytical_jacobian(
                    &self,
                    _: &[f64],
                    _: &[usize],
                    _: &[f64],
                ) -> Option<FlatMatrix> {
                    Some(FlatMatrix {
                        nrows: 1,
                        ncols: 1,
                        data: vec![1.0],
                    })
                }
            }
            let mut p = ParameterSet::new(vec![FitParameter::unbounded("level", 50.0)]);
            let result = poisson_fit(
                &TrialShape,
                &[100.0],
                &[],
                &mut p,
                &PoissonConfig::default(),
            )
            .unwrap();
            assert!(!result.converged);
            assert!(result.rejected.refused > 0);
            assert_eq!(
                result.rejected.reason,
                Some(
                    FittingError::LengthMismatch {
                        expected: 1,
                        actual: 0,
                        field: "model predictions"
                    }
                    .to_string()
                )
            );
        }
        // Rejected trial steps, counted by reason.
        {
            let fit = |slope: f64, floor: f64| {
                let mut level = ParameterSet::new(vec![FitParameter::unbounded("level", 50.0)]);
                let model = Reversed { slope, floor };
                let config = PoissonConfig::default();
                poisson_fit(&model, &[100.0; 4], &[], &mut level, &config).unwrap()
            };
            let impossible = |r: &PoissonResult| (r.rejected.refused, r.rejected.impossible);
            let uphill = fit(1.0, f64::NEG_INFINITY);
            assert_eq!(uphill.stop, Stop::NoStep);
            assert_eq!(impossible(&uphill), (0, 0));
            assert!(uphill.rejected.not_lower >= 60, "{uphill:?}");
            assert!(
                (uphill.decrement.unwrap() - 100.0).abs() < 1e-9,
                "{uphill:?}"
            );
            assert_eq!(impossible(&fit(0.4, f64::NEG_INFINITY)), (0, 1));
            let refused = fit(0.4, 45.0);
            assert_eq!(impossible(&refused), (3, 0));
            assert_eq!(
                refused.rejected.reason.as_deref(),
                Some("model evaluation failed: below the floor")
            );
            let observed = decay(1.0).evaluate(&[100.0, 1.5]).unwrap();
            let unstarted = fit_decay(&decay(1.0), &observed, (0.0, 1.0), 200);
            assert_eq!(unstarted.decrement, None);
            assert_eq!(unstarted.rejected, Rejected::default());
        }
    }

    struct Reversed {
        slope: f64,
        floor: f64,
    }

    impl FitModel for Reversed {
        fn evaluate(&self, params: &[f64]) -> Result<Vec<f64>, FittingError> {
            if params[0] < self.floor {
                return Err(FittingError::EvaluationFailed("below the floor".into()));
            }
            Ok(vec![params[0]; 4])
        }

        fn analytical_jacobian(&self, _: &[f64], free: &[usize], _: &[f64]) -> Option<FlatMatrix> {
            let mut slopes = FlatMatrix::zeros(4, free.len());
            slopes.data.fill(-self.slope);
            Some(slopes)
        }
    }

    #[test]
    fn a_weak_direction_keeps_its_share_of_the_newton_decrement() {
        let model = Affine {
            offset: vec![1.0; 2],
            jacobian: vec![vec![1.0, 1.0], vec![1.0e-14, -1.0e-14]],
        };
        for observed in [[0.999, 0.998999], [0.999, 0.999001]] {
            let decrement = 0.5
                * observed
                    .iter()
                    .map(|y: &f64| (1.0 - y).powi(2))
                    .sum::<f64>();
            let result =
                poisson_fit(&model, &observed, &[], &mut two_free(), &at_the_start()).unwrap();
            assert_eq!(
                result.converged,
                decrement < NEWTON_DECREMENT_TOL,
                "{decrement:e}: {result:?}"
            );
        }
    }

    #[test]
    fn the_information_inverse_is_poisson_fits_covariance() {
        for weak in [0.0, 1.0e-6] {
            let jacobian = vec![
                vec![1.0, 1.0 + weak, 0.0],
                vec![2.0, 2.0, 1.0],
                vec![1.0, 1.0, 3.0],
                vec![3.0, 3.0 - weak, 1.0],
            ];
            let model = Affine {
                offset: vec![5.0; 4],
                jacobian: jacobian.clone(),
            };
            let mut parameters = ParameterSet::new(
                ["a", "b", "c"]
                    .map(|name| FitParameter::unbounded(name, 0.0))
                    .to_vec(),
            );
            let result =
                poisson_fit(&model, &[5.0; 4], &[], &mut parameters, &at_the_start()).unwrap();
            let covariance = result.covariance.expect("covariance");
            let information = FlatMatrix {
                data: (0..9)
                    .map(|e| {
                        jacobian
                            .iter()
                            .map(|row| row[e / 3] * row[e % 3] / 5.0)
                            .sum()
                    })
                    .collect(),
                nrows: 3,
                ncols: 3,
            };
            let diagonal: Vec<f64> = (0..3).map(|i| information.get(i, i)).collect();
            let inverse = information_inverse(&information, &diagonal, 4).unwrap();
            for i in 0..3 {
                assert_eq!(
                    inverse.resolved[i],
                    !covariance.get(i, i).is_nan(),
                    "{weak}: {i}"
                );
                for j in (0..3).filter(|&j| inverse.resolved[i] && inverse.resolved[j]) {
                    let (got, expected) = (inverse.determined.get(i, j), covariance.get(i, j));
                    assert!(
                        (got - expected).abs() <= 1e-9 * expected.abs().max(1.0),
                        "{weak}: {got} vs {expected}"
                    );
                }
            }
            assert_eq!(inverse.spanned.get(0, 0) > 1e12, weak > 0.0, "{weak}");
        }
    }

    /// Undetermined directions of the information invert to zero and carry no error bar.
    #[test]
    fn information_inverse_leaves_undetermined_directions_without_error_bars() {
        {
            let inverse = information_inverse(&FlatMatrix::zeros(2, 2), &[0.0; 2], 4).unwrap();
            assert!(inverse.spanned.data.iter().all(|&x| x == 0.0));
            assert!(inverse.determined.data.iter().all(|&x| x == 0.0));
            assert_eq!(inverse.resolved, [false; 2]);
            let empty = information_inverse(&FlatMatrix::zeros(0, 0), &[], 4).unwrap();
            assert!(empty.resolved.is_empty());
        }
        {
            let weak = 2.0e-12;
            let information = FlatMatrix {
                data: vec![1.0, 1.0 - weak, 1.0 - weak, 1.0],
                nrows: 2,
                ncols: 2,
            };
            for (rows, determined) in [(4, true), (100_000, false)] {
                let inverse = information_inverse(&information, &[1.0; 2], rows).unwrap();
                assert_eq!(inverse.resolved, [determined; 2], "{rows}");
                assert_eq!(
                    inverse.undetermined.len(),
                    usize::from(!determined),
                    "{rows}"
                );
            }
        }
    }

    #[test]
    fn a_zero_bin_slope_enters_every_direction_of_the_decrement() {
        let jacobian = vec![vec![1.0, 2.0], vec![1.0, 3.0], vec![2.0, -1.0]];
        let offset: Vec<f64> = vec![0.0, 4.0, 9.0];
        let root = [offset[1].sqrt(), offset[2].sqrt()];
        let w = [
            [jacobian[1][0] / root[0], jacobian[1][1] / root[0]],
            [jacobian[2][0] / root[1], jacobian[2][1] / root[1]],
        ];
        let information = |a: usize, b: usize| w[0][a] * w[0][b] + w[1][a] * w[1][b];
        let inverse_00 =
            information(1, 1) / (information(0, 0) * information(1, 1) - information(0, 1).powi(2));
        let transpose_det = w[0][0] * w[1][1] - w[1][0] * w[0][1];
        for decrement in [0.99e-6_f64, 1.01e-6] {
            let gradient = [(2.0 * decrement / inverse_00).sqrt(), 0.0];
            let rhs = [gradient[0] - jacobian[0][0], gradient[1] - jacobian[0][1]];
            let residual = [
                (rhs[0] * w[1][1] - w[1][0] * rhs[1]) / transpose_det,
                (w[0][0] * rhs[1] - w[0][1] * rhs[0]) / transpose_det,
            ];
            let observed = [
                0.0,
                offset[1] - residual[0] * root[0],
                offset[2] - residual[1] * root[1],
            ];
            let model = Affine {
                offset: offset.clone(),
                jacobian: jacobian.clone(),
            };
            let result =
                poisson_fit(&model, &observed, &[], &mut two_free(), &at_the_start()).unwrap();
            assert_eq!(
                result.converged,
                decrement < NEWTON_DECREMENT_TOL,
                "{decrement:e}: {result:?}"
            );
        }
    }

    #[test]
    fn a_fit_with_hundreds_of_parameters_has_the_error_bars_of_its_inverse_information() {
        use rand::SeedableRng;
        use rand_chacha::ChaCha12Rng;
        use rand_distr::{Distribution, StandardNormal};
        let (bins, count, level) = (300, 150, 1.0e4);
        let mut rng = ChaCha12Rng::seed_from_u64(806);
        let jacobian: Vec<Vec<f64>> = (0..bins)
            .map(|_| {
                (0..count)
                    .map(|_| StandardNormal.sample(&mut rng))
                    .collect()
            })
            .collect();
        let model = Affine {
            offset: vec![level; bins],
            jacobian: jacobian.clone(),
        };
        let mut params = ParameterSet::new(
            (0..count)
                .map(|j| FitParameter::unbounded(format!("c{j}"), 0.0))
                .collect(),
        );
        let result = poisson_fit(
            &model,
            &vec![level; bins],
            &[],
            &mut params,
            &PoissonConfig::default(),
        )
        .unwrap();
        assert!(result.converged && result.iterations == 0, "{result:?}");
        let mut cholesky = vec![vec![0.0; count]; count];
        for a in 0..count {
            for b in 0..=a {
                let information: f64 = jacobian.iter().map(|row| row[a] * row[b] / level).sum();
                let rest =
                    information - (0..b).map(|c| cholesky[a][c] * cholesky[b][c]).sum::<f64>();
                cholesky[a][b] = if a == b {
                    rest.sqrt()
                } else {
                    rest / cholesky[b][b]
                };
            }
        }
        for (j, error) in result.uncertainties.unwrap().into_iter().enumerate() {
            let mut solved = vec![0.0; count];
            for a in 0..count {
                let unit = if a == j { 1.0 } else { 0.0 };
                solved[a] = (unit - (0..a).map(|c| cholesky[a][c] * solved[c]).sum::<f64>())
                    / cholesky[a][a];
            }
            let expected = solved.iter().map(|v| v * v).sum::<f64>().sqrt();
            let error = error.unwrap();
            assert!(
                (error / expected - 1.0).abs() < 1e-10,
                "{j}: {error} vs {expected}"
            );
        }
    }

    struct SilentZeroBin;

    impl FitModel for SilentZeroBin {
        fn evaluate(&self, _params: &[f64]) -> Result<Vec<f64>, FittingError> {
            Ok(vec![0.0])
        }

        fn analytical_jacobian(
            &self,
            _params: &[f64],
            free_param_indices: &[usize],
            _y_current: &[f64],
        ) -> Option<FlatMatrix> {
            let mut jacobian = FlatMatrix::zeros(1, free_param_indices.len());
            jacobian.data[0] = f64::NAN;
            Some(jacobian)
        }
    }

    struct Wall;

    impl FitModel for Wall {
        fn evaluate(&self, params: &[f64]) -> Result<Vec<f64>, FittingError> {
            let x = params[0];
            Ok(vec![(100.0 - x + (x - 80.0).max(0.0).powi(2)).exp()])
        }

        fn analytical_jacobian(
            &self,
            params: &[f64],
            free_param_indices: &[usize],
            _y_current: &[f64],
        ) -> Option<FlatMatrix> {
            let x = params[0];
            let mean = (100.0 - x + (x - 80.0).max(0.0).powi(2)).exp();
            let mut jacobian = FlatMatrix::zeros(1, free_param_indices.len());
            jacobian.data[0] = mean * (2.0 * (x - 80.0).max(0.0) - 1.0);
            Some(jacobian)
        }
    }

    #[test]
    fn damping_recovers_after_many_accepted_steps_to_reach_the_minimum() {
        let mut params = ParameterSet::new(vec![FitParameter::unbounded("x", 0.0)]);
        let result =
            poisson_fit(&Wall, &[0.0], &[], &mut params, &PoissonConfig::default()).unwrap();
        assert!((result.params[0] - 80.5).abs() < 1e-3, "{result:?}");
    }

    /// Counts that follow `script` call by call whatever the parameters, with slopes nearly parallel in bins 0–2.
    struct Scripted {
        script: Vec<Vec<f64>>,
        calls: std::cell::Cell<usize>,
    }

    impl FitModel for Scripted {
        fn evaluate(&self, _: &[f64]) -> Result<Vec<f64>, FittingError> {
            let call = self.calls.get();
            self.calls.set(call + 1);
            Ok(self.script[call.min(self.script.len() - 1)].clone())
        }

        fn analytical_jacobian(&self, _: &[f64], free: &[usize], _: &[f64]) -> Option<FlatMatrix> {
            let mut jacobian = FlatMatrix::zeros(4, free.len());
            for (row, slopes) in [[1e4, 1e4], [0.0, 300.0], [1e4, 1e4]].iter().enumerate() {
                for (col, &index) in free.iter().enumerate() {
                    *jacobian.get_mut(row, col) = slopes[index];
                }
            }
            Some(jacobian)
        }
    }

    #[test]
    fn a_failed_trial_is_no_test_once_accepted_steps_have_lowered_the_fit_past_rounding() {
        // Bin 1 leaves a decrease along the weak direction only; bin 3 sets the objective's rounding.
        let observed = [1e8, 1e8 + 316.0, 1e8, 1.1e4];
        let at = |ulps: u64| vec![1e8, 1e8, 1e8, f64::from_bits(1e4_f64.to_bits() + ulps)];
        let observations: Vec<_> = observed
            .iter()
            .map(|&count| CountObservation::poisson(count).unwrap())
            .collect();
        let value = |ulps: u64| objective(&observations, &at(ulps), &[], &two_free());
        let resolved = f64::EPSILON * (4.0 * value(0) + 1e3 + 316.0);
        // Fifteen steps, each lowering the fit by under 0.9 of its rounding.
        let mut steps = vec![0];
        for ulps in 1..100 {
            let last = value(*steps.last().unwrap());
            if steps.len() < 16 && value(ulps) < last && last - value(ulps) < 0.9 * resolved {
                steps.push(ulps);
            }
        }
        assert!(
            steps.len() == 16 && value(0) - value(steps[2]) > resolved,
            "{steps:?}"
        );
        // A trial that rises, then those steps, then none lowers the fit.
        let rise = [vec![9.9e7], at(0)[1..].to_vec()].concat();
        let model = Scripted {
            script: [
                vec![at(0), rise],
                steps[1..].iter().map(|&k| at(k)).collect(),
            ]
            .concat(),
            calls: std::cell::Cell::new(0),
        };
        let fit = poisson_fit(
            &model,
            &observed,
            &[],
            &mut two_free(),
            &PoissonConfig::default(),
        )
        .unwrap();
        assert_eq!(fit.stop, Stop::NoStep, "{:?} {:?}", fit.rejected, fit.own);
        assert!(
            fit.iterations == 15 && fit.own.unwrap().1 < NEWTON_DECREMENT_TOL,
            "{:?} {:?}",
            fit.iterations,
            fit.own
        );
        assert!(fit.rejected.tested.is_none(), "{:?}", fit.rejected);
    }

    struct Shrinking;

    impl FitModel for Shrinking {
        fn evaluate(&self, params: &[f64]) -> Result<Vec<f64>, FittingError> {
            let bins = if params[0] < 0.5 { 3 } else { 2 };
            Ok(vec![1.0 + params[0]; bins])
        }

        fn analytical_jacobian(
            &self,
            params: &[f64],
            free_param_indices: &[usize],
            _y_current: &[f64],
        ) -> Option<FlatMatrix> {
            let bins = if params[0] < 0.5 { 3 } else { 2 };
            let mut jacobian = FlatMatrix::zeros(bins, free_param_indices.len());
            jacobian.data.fill(1.0);
            Some(jacobian)
        }
    }

    #[test]
    fn a_trial_prediction_of_the_wrong_length_is_rejected() {
        let mut params = ParameterSet::new(vec![FitParameter::non_negative("theta", 0.0)]);
        let result = poisson_fit(
            &Shrinking,
            &[3.0; 3],
            &[],
            &mut params,
            &PoissonConfig::default(),
        )
        .unwrap();
        assert_eq!(
            Shrinking.evaluate(&result.params).unwrap().len(),
            3,
            "{result:?}"
        );
    }

    /// The score check with one product at a time, in the order every sum keeps.
    fn scores_one_product_at_a_time(
        scaled: &Mat<f64>,
        v: &Mat<f64>,
        singular: &[f64],
        left: &Mat<f64>,
    ) -> (Mat<f64>, Vec<Vec<(usize, f64)>>) {
        let (rows, k) = (scaled.nrows(), scaled.ncols());
        let mut residual_left = left.clone();
        let mut row_scores = vec![Vec::new(); k];
        let dimension = rows.max(k) as f64;
        let rounding = (dimension * f64::EPSILON) / (1.0 - dimension * f64::EPSILON);
        for direction in 0..rows.min(k) {
            let singular = singular[direction];
            if singular == 0.0 {
                continue;
            }
            for row in 0..rows {
                let (mut dot, mut magnitude) = (0.0_f64, 0.0_f64);
                for col in 0..k {
                    let term = scaled[(row, col)] * v[(col, direction)];
                    dot += term;
                    magnitude += term.abs();
                }
                let error = rounding * magnitude + (2 * k + 1) as f64 * f64::from_bits(1);
                let reconstructed = singular * left[(row, direction)];
                if dot.abs() > error && (dot - reconstructed).abs() > error {
                    residual_left[(row, direction)] = 0.0;
                    row_scores[direction].push((row, dot));
                }
            }
        }
        (residual_left, row_scores)
    }

    fn matrix_bits(matrix: &Mat<f64>) -> Vec<u64> {
        let columns = 0..matrix.ncols();
        columns
            .flat_map(|j| (0..matrix.nrows()).map(move |i| matrix[(i, j)].to_bits()))
            .collect()
    }

    fn score_bits(scores: &[Vec<(usize, f64)>]) -> Vec<Vec<(usize, u64)>> {
        let bits = |list: &Vec<(usize, f64)>| list.iter().map(|&(r, d)| (r, d.to_bits())).collect();
        scores.iter().map(bits).collect()
    }

    /// The products `Decomposition::new` took and the entries it could have
    /// taken, after checking it bit for bit against one product at a time.
    fn pinned_scores(weighted: &FlatMatrix) -> (usize, usize) {
        let columns: Vec<usize> = (0..weighted.ncols).collect();
        let decomposition = Decomposition::new(weighted, &columns).unwrap();
        let scale: Vec<(f64, f64)> = decomposition
            .columns
            .iter()
            .map(|&col| column_scale(weighted, col))
            .collect();
        let scaled = Mat::from_fn(weighted.nrows, scale.len(), |row, i| {
            weighted.get(row, decomposition.columns[i]) / scale[i].0 / scale[i].1
        });
        let (singular, left, v) = thin_svd(&scaled).unwrap();
        let (kept, scores) = scores_one_product_at_a_time(&scaled, &v, &singular, &left);
        assert_eq!(matrix_bits(&decomposition.left), matrix_bits(&left));
        assert_eq!(
            matrix_bits(&decomposition.residual_left),
            matrix_bits(&kept)
        );
        assert_eq!(score_bits(&decomposition.row_scores), score_bits(&scores));
        let taken = scores.iter().map(Vec::len).sum();
        (taken, weighted.nrows * singular.len())
    }

    /// `rows` by `columns` of unit normals, row `i` times `row_scale(i)`.
    fn normal_matrix(
        seed: u64,
        rows: usize,
        columns: usize,
        row_scale: impl Fn(usize) -> f64,
    ) -> FlatMatrix {
        use rand::SeedableRng;
        use rand_distr::{Distribution, StandardNormal};
        let mut rng = rand_chacha::ChaCha12Rng::seed_from_u64(seed);
        let mut data = Vec::with_capacity(rows * columns);
        for i in 0..rows {
            for _ in 0..columns {
                let draw: f64 = StandardNormal.sample(&mut rng);
                data.push(draw * row_scale(i));
            }
        }
        FlatMatrix {
            nrows: rows,
            ncols: columns,
            data,
        }
    }

    #[test]
    fn the_score_check_takes_the_products_it_took_one_at_a_time() {
        let (mut taken, mut possible) = (0, 0);
        let mut pin = |weighted: &FlatMatrix| {
            let (t, p) = pinned_scores(weighted);
            taken += t;
            possible += p;
        };
        for (seed, &(rows, columns)) in [
            (1, 1),
            (2, 1),
            (5, 3),
            (3, 5),
            (40, 7),
            (64, 64),
            (200, 33),
            (257, 5),
            (600, 9),
        ]
        .iter()
        .enumerate()
        {
            pin(&normal_matrix(seed as u64, rows, columns, |_| 1.0));
            // Rows far below the others, the kind whose left-vector entries are lost.
            let tiny = |i: usize| [1.0, 1e-9, 1e-120, 1.0, 1e-300][i % 5];
            pin(&normal_matrix(100 + seed as u64, rows, columns, tiny));
        }
        // Entries of exact zero outside a band and one full column, and whole rows of zero.
        for (seed, &(rows, columns, reach)) in
            [(40, 7, 1), (257, 33, 2), (600, 65, 3)].iter().enumerate()
        {
            let mut banded = normal_matrix(200 + seed as u64, rows, columns, |_| 1.0);
            for row in 0..rows {
                for col in 1..columns {
                    let far = (col * rows).abs_diff(row * columns) > reach * rows;
                    if far || row % 7 == 3 {
                        *banded.get_mut(row, col) = 0.0;
                    }
                }
                if row % 7 == 3 {
                    *banded.get_mut(row, 0) = 0.0;
                }
            }
            pin(&banded);
        }
        // Two equal columns: a singular value of zero, or one of rounding size.
        let mut repeated = normal_matrix(7, 30, 4, |_| 1.0);
        for i in 0..30 {
            *repeated.get_mut(i, 3) = repeated.get(i, 0);
        }
        pin(&repeated);
        assert!(0 < taken && taken < possible, "{taken} of {possible}");
    }

    #[test]
    fn the_score_check_takes_the_first_hit_product_that_overflows_its_inverse_information() {
        struct Mixed {
            triggers: f64,
            lambda: f64,
        }
        impl FitModel for Mixed {
            fn evaluate(&self, p: &[f64]) -> Result<Vec<f64>, FittingError> {
                Ok(vec![self.triggers * (self.lambda + p[0]), 10.0 + p[0]])
            }
            fn analytical_jacobian(
                &self,
                _: &[f64],
                free: &[usize],
                _: &[f64],
            ) -> Option<FlatMatrix> {
                Some(FlatMatrix {
                    nrows: 2,
                    ncols: free.len(),
                    data: vec![self.triggers, 1.0],
                })
            }
        }
        let mut taken = 0;
        for (n, r, c, lambda) in [
            (500_000_000_u64, 1_u64, 0.0, 100.0),
            (500_000_000_u64, 1_u64, 0.0, 1400.0),
            (1_u64 << 53, 1_u64 << 53, ((1_u64 << 53) - 1) as f64, 1455.0),
        ] {
            let model = Mixed {
                triggers: n as f64,
                lambda,
            };
            let params = ParameterSet::new(vec![FitParameter::unbounded("theta", 0.0)]);
            let observations = [
                CountObservation::first_hit(c, n, r).unwrap(),
                CountObservation::poisson(10.0).unwrap(),
            ];
            let mean = model.evaluate(&[0.0]).unwrap();
            let linear = linearize(&model, &params, &[0], &[], &observations, &mean).unwrap();
            taken += pinned_scores(&linear.weighted).0;
        }
        assert!(taken > 0);
    }

    /// The row products of [`finite_scores`], checked bit for bit against one product at a time.
    fn pinned_products(
        scaled: &Mat<f64>,
        v: &Mat<f64>,
        singular: &[f64],
        left: &Mat<f64>,
    ) -> Vec<Vec<(usize, f64)>> {
        let (kept, scores) = finite_scores(scaled, v, singular, left);
        let (expected_kept, expected_scores) =
            scores_one_product_at_a_time(scaled, v, singular, left);
        assert_eq!(matrix_bits(&kept), matrix_bits(&expected_kept));
        assert_eq!(score_bits(&scores), score_bits(&expected_scores));
        scores
    }

    /// The score check skips zero singular values and keeps NaN products out.
    #[test]
    fn the_score_check_handles_zero_singular_values_and_non_finite_weights() {
        {
            // With unit right vectors and no left vectors, every product is taken.
            let entries = [[1e-3, 0.5], [0.25, -0.5], [0.5, 0.25]];
            let scaled = Mat::from_fn(3, 2, |row, col| entries[row][col]);
            let v = Mat::from_fn(2, 2, |i, j| if i == j { 1.0 } else { 0.0 });
            let left = Mat::<f64>::zeros(3, 2);
            for singular in [[0.0, 1.0], [-0.0, 1.0], [1.0, 1.0]] {
                let scores = pinned_products(&scaled, &v, &singular, &left);
                assert_eq!(scores[0].is_empty(), singular[0] == 0.0);
                assert_eq!(scores[1].len(), 3);
            }
        }
        {
            let entries = [[0.0, 0.5], [0.25, 0.0], [0.0, 0.0]];
            let scaled = Mat::from_fn(3, 2, |row, col| entries[row][col]);
            let left = Mat::<f64>::zeros(3, 2);
            for odd in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
                let weights = [[odd, 0.0], [1.0, 1.0]];
                let v = Mat::from_fn(2, 2, |col, direction| weights[col][direction]);
                let scores = pinned_products(&scaled, &v, &[1.0, 1.0], &left);
                // 0·∞ is NaN and 0.25·∞ has an infinite bound: neither sum is taken.
                assert!(scores[0].is_empty());
                assert_eq!(score_bits(&scores[1..]), vec![vec![(0, 0.5_f64.to_bits())]]);
            }
        }
    }

    #[test]
    #[ignore = "tens of seconds of one core at 2400 by 515"]
    fn the_score_check_costs_a_quarter_of_one_product_at_a_time() {
        let weighted = normal_matrix(940, 2400, 515, |_| 1.0);
        let scaled = Mat::from_fn(2400, 515, |row, col| weighted.get(row, col));
        let (singular, left, v) = thin_svd(&scaled).unwrap();
        let start = std::time::Instant::now();
        let (expected_kept, expected_scores) =
            scores_one_product_at_a_time(&scaled, &v, &singular, &left);
        let one_at_a_time = start.elapsed();
        let mut check = std::time::Duration::MAX;
        for _ in 0..3 {
            let start = std::time::Instant::now();
            let (kept, scores) = finite_scores(&scaled, &v, &singular, &left);
            check = check.min(start.elapsed());
            assert_eq!(matrix_bits(&kept), matrix_bits(&expected_kept));
            assert_eq!(score_bits(&scores), score_bits(&expected_scores));
        }
        println!("check {check:?}, one product at a time {one_at_a_time:?}");
        // The shortest of three checks: a delay fails the bound only if it hits all three.
        assert!(
            4 * check < one_at_a_time,
            "check {check:?}, one product at a time {one_at_a_time:?}"
        );
    }
}

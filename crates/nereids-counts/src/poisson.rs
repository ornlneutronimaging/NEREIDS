mod linear;

use linear::Cholesky;

pub(crate) trait PoissonModel {
    fn pre_origin_binding(&self, _p: &[f64]) -> Result<bool, PoissonError> {
        Ok(false)
    }

    fn singular_information(&self, _columns: &[usize]) -> PoissonError {
        PoissonError::SingularInformation
    }
    fn expected(&self, parameters: &[f64]) -> Result<Vec<f64>, PoissonError>;
    /// Returns one row of partial derivatives per bin, in parameter order.
    fn jacobian(&self, parameters: &[f64]) -> Result<Vec<Vec<f64>>, PoissonError>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveBound {
    Lower,
    Upper,
    Both,
}

#[derive(Debug, PartialEq)]
pub(crate) struct PoissonFit {
    pub(crate) parameters: Vec<f64>,
    pub(crate) half_deviance: f64,
    pub(crate) degrees_of_freedom: usize,
    /// Entries involving a held parameter are absent.
    pub(crate) covariance: Vec<Vec<Option<f64>>>,
    pub(crate) iterations: usize,
    pub(crate) active_bounds: Vec<Option<ActiveBound>>,
}

#[derive(Debug, PartialEq)]
pub(crate) enum PoissonError {
    Model(crate::CountsError),
    InvalidDimensions,
    InvalidParameter(usize),
    InvalidExpected(usize),
    NonFiniteJacobian { bin: usize, parameter: usize },
    InsufficientBins { included: usize, free: usize },
    NoCounts,
    SingularInformation,
    NumericalRange,
    NoDescent,
    IterationLimit(PoissonFit),
}

impl std::fmt::Display for PoissonError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Model(e) => e.fmt(f),
            Self::InvalidDimensions => f.write_str("incompatible model or parameter dimensions"),
            Self::InvalidParameter(i) => write!(f, "invalid start or bounds for parameter {i}"),
            Self::InvalidExpected(i) => write!(f, "invalid expected count in bin {i}"),
            Self::NonFiniteJacobian { bin, parameter } => write!(
                f,
                "non-finite derivative for bin {bin}, parameter {parameter}"
            ),
            Self::InsufficientBins { included, free } => {
                write!(f, "{included} bins for {free} free parameters")
            }
            Self::NoCounts => f.write_str("no positive observation in the included bins"),
            Self::SingularInformation => f.write_str("singular Fisher information"),
            Self::NumericalRange => f.write_str("value outside floating-point range"),
            Self::NoDescent => f.write_str("no feasible descent step"),
            Self::IterationLimit(fit) => {
                write!(f, "iteration limit reached after {} steps", fit.iterations)
            }
        }
    }
}

impl std::error::Error for PoissonError {}

fn bin_deviance(y: f64, mu: f64) -> f64 {
    if y == 0.0 {
        return mu;
    }
    let t = (mu - y) / y;
    if t.abs() < 1e-4 {
        y * t * t * (0.5 + t * (-1.0 / 3.0 + t * (0.25 - t / 5.0)))
    } else if t > -0.5 {
        y * (t - t.ln_1p())
    } else {
        mu - y + y * (y.ln() - mu.ln())
    }
}

/// Sums the Poisson half deviance over the included bins.
///
/// Each absent observation excludes its bin. Zero counts contribute the expected count.
pub(crate) fn half_deviance(
    observed: &[Option<u64>],
    expected: &[f64],
) -> Result<f64, PoissonError> {
    if expected.len() != observed.len() {
        return Err(PoissonError::InvalidDimensions);
    }
    let mut total = 0.0;
    for (i, (&y, &mu)) in observed.iter().zip(expected).enumerate() {
        if let Some(y) = y {
            if !mu.is_finite() || mu < 0.0 || (mu == 0.0 && y > 0) {
                return Err(PoissonError::InvalidExpected(i));
            }
            total += bin_deviance(y as f64, mu);
        }
    }
    if total.is_finite() {
        Ok(total)
    } else {
        Err(PoissonError::NumericalRange)
    }
}

type Bounds = [(f64, f64)];

fn bound_at(value: f64, (lower, upper): (f64, f64)) -> Option<ActiveBound> {
    match (value == lower, value == upper) {
        (true, true) => Some(ActiveBound::Both),
        (true, false) => Some(ActiveBound::Lower),
        (false, true) => Some(ActiveBound::Upper),
        _ => None,
    }
}

struct Scoring {
    free: Vec<usize>,
    score: Vec<f64>,
    information: Vec<Vec<f64>>,
    irregular: bool,
}

impl Scoring {
    fn evaluate(
        counts: &[Option<u64>],
        expected: &[f64],
        jacobian: &[Vec<f64>],
        active: &[Option<ActiveBound>],
        included: usize,
    ) -> Result<Self, PoissonError> {
        let n = active.len();
        if jacobian.len() != counts.len() {
            return Err(PoissonError::InvalidDimensions);
        }
        let mut score = vec![0.0; n];
        for (bin, (&y, row)) in counts.iter().zip(jacobian).enumerate() {
            let Some(y) = y else { continue };
            if row.len() != n {
                return Err(PoissonError::InvalidDimensions);
            }
            let mu = expected[bin];
            for (parameter, &derivative) in row.iter().enumerate() {
                if !derivative.is_finite() {
                    return Err(PoissonError::NonFiniteJacobian { bin, parameter });
                }
                score[parameter] += if y == 0 {
                    -derivative
                } else {
                    (derivative / mu.sqrt()) * ((y as f64 - mu) / mu.sqrt())
                };
            }
        }
        if score.iter().any(|s| !s.is_finite()) {
            return Err(PoissonError::NumericalRange);
        }
        let free: Vec<_> = (0..n)
            .filter(|&i| match active[i] {
                None => true,
                Some(ActiveBound::Lower) => score[i] > 0.0,
                Some(ActiveBound::Upper) => score[i] < 0.0,
                Some(ActiveBound::Both) => false,
            })
            .collect();
        if included < free.len() {
            return Err(PoissonError::InsufficientBins {
                included,
                free: free.len(),
            });
        }
        let mut irregular = false;
        let mut information = vec![vec![0.0; free.len()]; free.len()];
        for (bin, row) in jacobian.iter().enumerate() {
            if counts[bin].is_none() {
                continue;
            }
            let root = expected[bin].sqrt();
            if root == 0.0 {
                irregular |= free.iter().any(|&i| row[i] != 0.0);
                continue;
            }
            let weighted: Vec<_> = free.iter().map(|&i| row[i] / root).collect();
            for (i, &left) in weighted.iter().enumerate() {
                for (j, &right) in weighted.iter().enumerate() {
                    information[i][j] += left * right;
                }
            }
        }
        if information.iter().flatten().any(|v| !v.is_finite()) {
            return Err(PoissonError::NumericalRange);
        }
        let score = free.iter().map(|&i| score[i]).collect();
        Ok(Self {
            free,
            score,
            information,
            irregular,
        })
    }

    fn fill_covariance(
        &self,
        model: &impl PoissonModel,
        fit: &mut PoissonFit,
    ) -> Result<(), PoissonError> {
        let interior: Vec<_> = self
            .free
            .iter()
            .enumerate()
            .filter_map(|(k, &i)| fit.active_bounds[i].is_none().then_some(k))
            .collect();
        let matrix: Vec<Vec<_>> = interior
            .iter()
            .map(|&i| interior.iter().map(|&j| self.information[i][j]).collect())
            .collect();
        let inverse = Cholesky::factor(&matrix, 0.0)
            .map_err(|indices| {
                let columns: Vec<_> = indices.iter().map(|&i| self.free[interior[i]]).collect();
                model.singular_information(&columns)
            })?
            .inverse()?;
        for (i, &k) in interior.iter().enumerate() {
            for (j, &l) in interior.iter().enumerate() {
                fit.covariance[self.free[k]][self.free[l]] = Some(inverse[i][j]);
            }
        }
        Ok(())
    }

    fn pre_origin_stop(
        &self,
        model: &impl PoissonModel,
        p: &[f64],
        bounds: &Bounds,
        crossed: bool,
    ) -> Result<Option<PoissonError>, PoissonError> {
        if !crossed || !model.pre_origin_binding(p)? {
            return Ok(None);
        }
        let mut delta = vec![0.; p.len()];
        for (j, &i) in self.free.iter().enumerate() {
            let score = self.score[j];
            let direction = if self.irregular {
                score.signum() * p[i].abs().max(1.)
            } else {
                score / self.information[j][j]
            };
            if score != 0. {
                delta[i] = (p[i] + direction).clamp(bounds[i].0, bounds[i].1) - p[i];
            }
        }
        let relative = p
            .iter()
            .zip(&delta)
            .map(|(p, d)| d.abs() / p.abs().max(1.))
            .fold(0., f64::max);
        let scale = (1e-5 / relative).min(1.);
        let trial: Vec<_> = p
            .iter()
            .zip(delta)
            .map(|(p, d)| d.mul_add(scale, *p))
            .collect();
        Ok(match model.expected(&trial) {
            Err(PoissonError::Model(crate::CountsError::Resolution(
                e @ nereids_physics::resolution::ResolutionError::PreOrigin { .. },
            ))) => Some(PoissonError::Model(crate::CountsError::PreOriginLimit(e))),
            _ => None,
        })
    }

    fn step(
        &self,
        model: &impl PoissonModel,
        counts: &[Option<u64>],
        parameters: &[f64],
        bounds: &Bounds,
        deviance: f64,
        stationary: bool,
        constraint: &mut bool,
    ) -> Result<(Vec<f64>, f64), PoissonError> {
        *constraint = false;
        let mut search = |direction: &[f64]| -> Result<Option<(Vec<f64>, f64)>, PoissonError> {
            let mut fraction = 1.0;
            for _ in 0..64 {
                let mut trial = parameters.to_vec();
                for (&i, &delta) in self.free.iter().zip(direction) {
                    trial[i] = (parameters[i] + fraction * delta).clamp(bounds[i].0, bounds[i].1);
                }
                if trial == parameters {
                    if stationary {
                        return Ok(Some((trial, deviance)));
                    }
                    break;
                }
                if trial.iter().all(|x| x.is_finite()) {
                    match model
                        .expected(&trial)
                        .and_then(|mu| half_deviance(counts, &mu))
                    {
                        Ok(value)
                            if stationary && deviance - value <= 4.0 * f64::EPSILON * deviance =>
                        {
                            return Ok(Some((parameters.to_vec(), deviance)));
                        }
                        Ok(value) if value < deviance => {
                            return Ok(Some((trial, value)));
                        }
                        Err(PoissonError::Model(crate::CountsError::Resolution(
                            nereids_physics::resolution::ResolutionError::PreOrigin { .. },
                        ))) => {
                            *constraint = true;
                        }
                        Ok(_)
                        | Err(
                            PoissonError::InvalidExpected(_)
                            | PoissonError::NumericalRange
                            | PoissonError::Model(_),
                        ) => {}
                        Err(e) => return Err(e),
                    }
                }
                fraction *= 0.5;
            }
            Ok(None)
        };
        if self.irregular {
            // At zero mean the likelihood has a one-sided score but no finite Fisher weight.
            let direction: Vec<_> = self
                .score
                .iter()
                .zip(&self.free)
                .map(|(&s, &i)| {
                    if s == 0.0 {
                        0.0
                    } else {
                        s.signum() * parameters[i].abs().max(1.0)
                    }
                })
                .collect();
            if let Some(step) = search(&direction)? {
                return Ok(step);
            }
            return Err(self
                .pre_origin_stop(model, parameters, bounds, *constraint)?
                .unwrap_or(PoissonError::NoDescent));
        }
        for damping in [0.0, 1e-4, 1e-2, 1.0, 100.0, 1e4] {
            let Ok(factor) = Cholesky::factor(&self.information, damping) else {
                continue;
            };
            let direction = factor.solve(&self.score)?;
            if let Some(step) = search(&direction)? {
                return Ok(step);
            }
        }
        let diagonal: Vec<_> = self
            .score
            .iter()
            .enumerate()
            .map(|(i, &s)| {
                if s == 0.0 {
                    0.0
                } else {
                    s / self.information[i][i]
                }
            })
            .collect();
        if diagonal.iter().all(|v| v.is_finite()) {
            if let Some(step) = search(&diagonal)? {
                return Ok(step);
            }
            return Err(self
                .pre_origin_stop(model, parameters, bounds, *constraint)?
                .unwrap_or(PoissonError::NoDescent));
        }
        Err(PoissonError::NumericalRange)
    }
}

/// Fits expected counts on a box by projected Fisher scoring.
///
/// Supply one observation per model bin and one inclusive bound pair per parameter. Absent observations are excluded. Finite starting values are projected into the box.
pub(crate) fn fit_poisson(
    model: &impl PoissonModel,
    counts: &[Option<u64>],
    start: &[f64],
    bounds: &[(f64, f64)],
    max_iterations: usize,
) -> Result<PoissonFit, PoissonError> {
    if start.len() != bounds.len() {
        return Err(PoissonError::InvalidDimensions);
    }
    if !counts.iter().flatten().any(|&y| y > 0) {
        return Err(PoissonError::NoCounts);
    }
    let included = counts.iter().flatten().count();
    let mut parameters = Vec::with_capacity(start.len());
    for (i, (&x, &(lo, hi))) in start.iter().zip(bounds).enumerate() {
        if !x.is_finite()
            || lo.is_nan()
            || hi.is_nan()
            || lo > hi
            || lo == f64::INFINITY
            || hi == f64::NEG_INFINITY
        {
            return Err(PoissonError::InvalidParameter(i));
        }
        parameters.push(x.clamp(lo, hi));
    }
    let mut constraint = false;
    for iterations in 0..=max_iterations {
        let expected = model.expected(&parameters)?;
        let deviance = half_deviance(counts, &expected)?;
        let active = parameters
            .iter()
            .zip(bounds)
            .map(|(&p, &b)| bound_at(p, b))
            .collect::<Vec<_>>();
        let scoring = Scoring::evaluate(
            counts,
            &expected,
            &model.jacobian(&parameters)?,
            &active,
            included,
        )?;
        let factor = Cholesky::factor(&scoring.information, 0.0);
        // The projected score must be within 1e-4 Fisher standard errors and a full
        // scoring step must offer no deviance decrease beyond round-off.
        let stationary = !scoring.irregular
            && factor
                .as_ref()
                .is_ok_and(|f| f.score_norm(&scoring.score) <= 1e-4);
        let mut converged = false;
        if stationary || iterations < max_iterations {
            let (trial, _) = scoring
                .step(
                    model,
                    counts,
                    &parameters,
                    bounds,
                    deviance,
                    stationary,
                    &mut constraint,
                )
                .map_err(|e| match (&e, &factor) {
                    (PoissonError::NoDescent, Err(indices)) => {
                        let columns: Vec<_> = indices.iter().map(|&i| scoring.free[i]).collect();
                        model.singular_information(&columns)
                    }
                    _ => e,
                })?;
            converged = stationary && trial == parameters;
            if !converged && iterations < max_iterations {
                parameters = trial;
                continue;
            }
        }
        let degrees_of_freedom = included - active.iter().filter(|b| b.is_none()).count();
        let mut fit = PoissonFit {
            covariance: vec![vec![None; parameters.len()]; parameters.len()],
            parameters,
            active_bounds: active,
            half_deviance: deviance,
            degrees_of_freedom,
            iterations,
        };
        if converged || factor.is_ok() {
            scoring.fill_covariance(model, &mut fit)?;
        }
        return if converged {
            Ok(fit)
        } else {
            if let Some(stop) =
                scoring.pre_origin_stop(model, &fit.parameters, bounds, constraint)?
            {
                return Err(stop);
            }
            Err(PoissonError::IterationLimit(fit))
        };
    }
    unreachable!()
}

#[cfg(test)]
mod tests;

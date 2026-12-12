use crate::FlightTimeGrid;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SplineError {
    TooFewKnots,
    NonFiniteKnot,
    NonIncreasingKnots,
    TooFewCoefficients,
    NodeOutsideRange,
    UnrepresentableSpline,
    NonFiniteCoefficient,
    NonFiniteLogFlux,
    FluxOutOfRange,
}

impl std::fmt::Display for SplineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::TooFewKnots => "at least two distinct knots are required",
            Self::NonFiniteKnot => "knots must be finite",
            Self::NonIncreasingKnots => "distinct knot locations must increase strictly",
            Self::TooFewCoefficients => "each basis function requires a coefficient",
            Self::NodeOutsideRange => "flight time must lie in the closed knot interval",
            Self::UnrepresentableSpline => "the requested knot vector cannot be represented",
            Self::NonFiniteCoefficient => "beam coefficients must be finite",
            Self::NonFiniteLogFlux => "log beam intensity is not finite",
            Self::FluxOutOfRange => "beam intensity is outside the positive finite range",
        })
    }
}

impl std::error::Error for SplineError {}

#[derive(Debug)]
pub struct BeamSpline {
    knots: Vec<f64>,
}

impl BeamSpline {
    /// Clamps a cubic basis at the first and last supplied knot locations.
    pub fn new(knots_us: &[f64]) -> Result<Self, SplineError> {
        if knots_us.len() < 2 {
            return Err(SplineError::TooFewKnots);
        }
        if knots_us.iter().any(|x| !x.is_finite()) {
            return Err(SplineError::NonFiniteKnot);
        }
        if knots_us.windows(2).any(|p| p[0] >= p[1]) {
            return Err(SplineError::NonIncreasingKnots);
        }
        let mut knots = vec![knots_us[0]; 3];
        knots.extend_from_slice(knots_us);
        knots.extend([knots_us[knots_us.len() - 1]; 3]);
        Ok(Self { knots })
    }

    /// Spaces interior knots evenly in log flight time across the grid's full interval.
    pub fn log_uniform(grid: &FlightTimeGrid, interior_count: usize) -> Result<Self, SplineError> {
        let edges = grid.cell_boundaries();
        let first = edges[0];
        let last = edges[edges.len() - 1];
        Self::on_interval(first, last, interior_count)
    }

    pub(crate) fn on_interval(
        first: f64,
        last: f64,
        interior_count: usize,
    ) -> Result<Self, SplineError> {
        let count = interior_count
            .checked_add(2)
            .ok_or(SplineError::UnrepresentableSpline)?;
        let mut knots = Vec::new();
        knots
            .try_reserve_exact(count)
            .map_err(|_| SplineError::UnrepresentableSpline)?;
        knots.push(first);
        for i in 1..=interior_count {
            let fraction = i as f64 / (count - 1) as f64;
            let knot = if last - first < first {
                let log_ratio = ((last - first) / first).ln_1p();
                (fraction * log_ratio).exp_m1().mul_add(first, first)
            } else {
                (fraction * (last.ln() - first.ln()) + first.ln()).exp()
            };
            knots.push(knot);
        }
        knots.push(last);
        Self::new(&knots)
    }

    #[cfg(test)]
    pub(crate) fn interior_knots(&self) -> &[f64] {
        &self.knots[4..self.knots.len() - 4]
    }

    pub fn coefficient_count(&self) -> usize {
        self.knots.len() - 4
    }

    /// Returns the first index and consecutive nonzero cubic basis values.
    pub fn basis(&self, u: f64) -> Result<(usize, Vec<f64>), SplineError> {
        let knots = &self.knots;
        let n = self.coefficient_count();
        if !(knots[3]..=knots[n]).contains(&u) {
            return Err(SplineError::NodeOutsideRange);
        }
        let span = knots.partition_point(|&k| k <= u).min(n) - 1;
        let mut values = [1.0, 0.0, 0.0, 0.0];
        for degree in 1..=3 {
            let mut saved = 0.0;
            for (j, value) in values[..degree].iter_mut().enumerate() {
                let lo = knots[span + j + 1 - degree];
                let hi = knots[span + j + 1];
                let width = hi - lo;
                let (left, right) = if width.is_finite() {
                    ((u - lo) / width, (hi - u) / width)
                } else {
                    let width = hi * 0.5 - lo * 0.5;
                    ((u * 0.5 - lo * 0.5) / width, (hi * 0.5 - u * 0.5) / width)
                };
                let next = left * *value;
                *value = saved + right * *value;
                saved = next;
            }
            values[degree] = saved;
        }
        let first = values.iter().position(|&v| v > 0.0).unwrap();
        let last = values.iter().rposition(|&v| v > 0.0).unwrap();
        Ok((span - 3 + first, values[first..=last].to_vec()))
    }

    fn check_coefficients(&self, coefficients: &[f64]) -> Result<(), SplineError> {
        let used = coefficients
            .get(..self.coefficient_count())
            .ok_or(SplineError::TooFewCoefficients)?;
        if used.iter().any(|x| !x.is_finite()) {
            return Err(SplineError::NonFiniteCoefficient);
        }
        Ok(())
    }

    fn evaluate(&self, coefficients: &[f64], u: f64) -> Result<f64, SplineError> {
        let (first, values) = self.basis(u)?;
        let local = &coefficients[first..first + values.len()];
        let value: f64 = values.iter().zip(local).map(|(b, c)| b * c).sum();
        if value.is_finite() {
            Ok(value)
        } else {
            Err(SplineError::NonFiniteLogFlux)
        }
    }

    pub fn ln_phi(&self, coefficients: &[f64], u: f64) -> Result<f64, SplineError> {
        self.check_coefficients(coefficients)?;
        self.evaluate(coefficients, u)
    }

    pub fn phi(&self, coefficients: &[f64], nodes: &[f64]) -> Result<Vec<f64>, SplineError> {
        self.check_coefficients(coefficients)?;
        nodes
            .iter()
            .map(|&u| {
                let flux = self.evaluate(coefficients, u)?.exp();
                if flux.is_finite() && flux > 0.0 {
                    Ok(flux)
                } else {
                    Err(SplineError::FluxOutOfRange)
                }
            })
            .collect()
    }

    pub(crate) fn extended_design(&self, nodes: &[f64]) -> Result<Vec<Vec<f64>>, SplineError> {
        let n = self.coefficient_count();
        let (lo, hi) = (self.knots[3], self.knots[n]);
        nodes
            .iter()
            .map(|&u| {
                let mut row = vec![0.; n];
                if u < lo {
                    let k = 3. * ((u - lo) / (self.knots[4] - lo));
                    row[0] = 1. - k;
                    row[1] = k;
                } else if u > hi {
                    let k = 3. * ((u - hi) / (hi - self.knots[n - 1]));
                    row[n - 2] = -k;
                    row[n - 1] = 1. + k;
                } else {
                    let (first, values) = self.basis(u)?;
                    row[first..first + values.len()].copy_from_slice(&values);
                }
                Ok(row)
            })
            .collect()
    }

    pub fn design(&self, nodes: &[f64]) -> Result<Vec<Vec<f64>>, SplineError> {
        nodes
            .iter()
            .map(|&u| {
                let (first, values) = self.basis(u)?;
                let mut row = vec![0.0; self.coefficient_count()];
                row[first..first + values.len()].copy_from_slice(&values);
                Ok(row)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests;

use super::*;
use crate::solver::bounded_quadratic_step;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ShapeSide {
    MissingError,
    Outside,
    Invalid,
    Rise(f64),
}

impl ShapeSide {
    pub fn warning(&self) -> Option<&'static str> {
        match self {
            Self::Outside => Some("one-sided at the limit"),
            Self::Invalid => Some("probe unavailable"),
            Self::Rise(x) if *x < 0. => Some("better fit at probe"),
            Self::Rise(x) if *x < 4. / 1.2_f64.powi(2) => Some("small rise"),
            Self::Rise(x) if *x > 4. * 1.2_f64.powi(2) => Some("large rise"),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ShapeCheck {
    pub target: usize,
    pub lower: ShapeSide,
    pub upper: ShapeSide,
}

impl ShapeCheck {
    pub fn probe(
        target: usize,
        error: Option<f64>,
        p: &[f64],
        bounds: &[(f64, f64)],
        covariance: &[Vec<Option<f64>>],
        score: impl Fn(&[f64]) -> Option<(Vec<f64>, Vec<Vec<f64>>)>,
        rise: impl Fn(&[f64]) -> Option<f64>,
    ) -> Self {
        let side = |sign: f64| {
            let Some(s) = error.filter(|s| s.is_finite() && *s > 0.) else {
                return ShapeSide::MissingError;
            };
            let delta = sign * 2. * s;
            let mut x = p.to_vec();
            x[target] += delta;
            let (lo, hi) = bounds[target];
            if x[target] < lo || x[target] > hi {
                return ShapeSide::Outside;
            }
            let Some(v) = covariance[target][target].filter(|v| *v > 0.) else {
                return ShapeSide::Invalid;
            };
            for j in 0..p.len() {
                if j != target
                    && let Some(c) = covariance[j][target]
                {
                    x[j] = (p[j] + c / v * delta).clamp(bounds[j].0, bounds[j].1);
                }
            }
            if x.iter().any(|v| !v.is_finite()) {
                return ShapeSide::Invalid;
            }
            let corrected = score(&x).and_then(|(g, h)| correct(target, &x, bounds, &g, &h));
            corrected
                .and_then(|y| rise(&y))
                .filter(|v| v.is_finite())
                .map_or(ShapeSide::Invalid, ShapeSide::Rise)
        };
        Self {
            target,
            lower: side(-1.),
            upper: side(1.),
        }
    }
}

fn correct(
    target: usize,
    x: &[f64],
    bounds: &[(f64, f64)],
    g: &[f64],
    h: &[Vec<f64>],
) -> Option<Vec<f64>> {
    let nuisance: Vec<_> = (0..x.len())
        .filter(|&j| j != target && bounds[j].0 < bounds[j].1)
        .filter(|&j| g[j] != 0. || h[j].iter().any(|&a| a != 0.))
        .collect();
    let mut y = x.to_vec();
    if nuisance.is_empty() {
        return Some(y);
    }
    let score: Vec<_> = nuisance.iter().map(|&j| g[j]).collect();
    let information: Vec<Vec<_>> = nuisance
        .iter()
        .map(|&j| nuisance.iter().map(|&k| h[j][k]).collect())
        .collect();
    let limits: Vec<_> = nuisance
        .iter()
        .map(|&j| (bounds[j].0 - x[j], bounds[j].1 - x[j]))
        .collect();
    let (step, _) = bounded_quadratic_step(&score, &information, &limits)?;
    for (&j, d) in nuisance.iter().zip(step) {
        y[j] = (x[j] + d).clamp(bounds[j].0, bounds[j].1);
    }
    Some(y)
}

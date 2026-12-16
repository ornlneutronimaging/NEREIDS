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
    let gradient = |j: usize, y: &[f64]| {
        g[j] - nuisance
            .iter()
            .map(|&k| h[j][k] * (y[k] - x[k]))
            .sum::<f64>()
    };
    let mut y = x.to_vec();
    let mut free = nuisance.clone();
    for _ in 0..=x.len().pow(2) {
        y = bounded_quadratic_step(&y, bounds, &free, |point, indices| {
            let n = indices.len();
            let mut l = vec![vec![0.; n]; n];
            let mut d = vec![0.; n];
            for (a, &j) in indices.iter().enumerate() {
                for (b, &k) in indices[..=a].iter().enumerate() {
                    let t = h[j][k] - (0..b).map(|i| l[a][i] * l[b][i]).sum::<f64>();
                    if a == b {
                        if t <= h[j][j] * n as f64 * f64::EPSILON {
                            return Err(());
                        }
                        l[a][b] = t.sqrt();
                    } else {
                        l[a][b] = t / l[b][b];
                    }
                }
                d[a] = (gradient(j, point) - (0..a).map(|b| l[a][b] * d[b]).sum::<f64>()) / l[a][a];
            }
            for a in (0..n).rev() {
                d[a] = (d[a] - (a + 1..n).map(|b| l[b][a] * d[b]).sum::<f64>()) / l[a][a];
            }
            d.iter().all(|v| v.is_finite()).then_some(d).ok_or(())
        })
        .ok()?;
        // A blocking constraint can cease to bind after another coordinate hits its limit.
        free.clear();
        let mut release = None;
        for &j in &nuisance {
            let (lo, hi) = bounds[j];
            let v = gradient(j, &y);
            if y[j] > lo && y[j] < hi {
                free.push(j);
            } else {
                let scale = g[j].abs()
                    + nuisance
                        .iter()
                        .map(|&k| h[j][k].abs() * (x[k].abs() + y[k].abs()))
                        .sum::<f64>();
                let tolerance = (nuisance.len() + 2) as f64 * f64::EPSILON * scale;
                if (y[j] == lo && v > tolerance) || (y[j] == hi && v < -tolerance) {
                    release = Some(j);
                }
            }
        }
        if let Some(j) = release {
            free.push(j);
        } else {
            return Some(y);
        }
    }
    None
}

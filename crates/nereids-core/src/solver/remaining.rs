const LIMIT: f64 = 5e-5;

/// Returns the remaining distance in standard errors for a stalled fit with a valid trial.
///
/// Supply full statistics, binwise reduction and allowance in half-statistic units, matrix distance in standard errors and downhill slopes. The callback supplies the statistic, reduction and allowance at the secant minimum of a bracketed overshoot.
pub fn retained_distance(
    current: f64,
    trial: f64,
    reduction: f64,
    roundoff: f64,
    matrix_distance: f64,
    (a, b): (f64, f64),
    probe: impl FnOnce(f64) -> Option<(f64, f64, f64)>,
) -> Option<f64> {
    let drop = a - b;
    let resolved = 0. ..=LIMIT / f64::EPSILON;
    if !(a > 0.
        && drop > 0.
        && drop.is_finite()
        && resolved.contains(&current)
        && resolved.contains(&trial)
        && reduction.is_finite()
        && roundoff.is_finite()
        && roundoff >= 0.
        && matrix_distance.is_finite())
    {
        return None;
    }
    let distance = matrix_distance.max(a / drop.sqrt());
    if distance > 0.01 {
        return None;
    }
    let acceptable = |value: f64, gain: f64, error: f64| {
        resolved.contains(&value)
            && gain.is_finite()
            && error.is_finite()
            && error >= 0.
            && gain >= -(0.5 * matrix_distance * matrix_distance + error)
            && gain >= -LIMIT
            && (value - current) * 0.5 <= LIMIT
    };
    if !acceptable(trial, reduction, roundoff) {
        // For convex loss along the ray, the endpoint tangent bounds the overshoot.
        if b >= 0.
            || a > LIMIT
            || reduction < b - roundoff
            || (trial - current) * 0.5 > -b + roundoff
        {
            return None;
        }
        let (value, gain, error) = probe(a / drop)?;
        if !acceptable(value, gain, error) {
            return None;
        }
    }
    Some(distance)
}

// Solve on a face in unit-diagonal coordinates. The first face tests the entire matrix.
fn solve(h: &[Vec<f64>], rhs: &[f64], free: &[usize]) -> Option<Vec<f64>> {
    let n = free.len();
    let mut l = vec![vec![0.; n]; n];
    let mut x = vec![0.; n];
    for (i, &a) in free.iter().enumerate() {
        for (j, &b) in free[..=i].iter().enumerate() {
            let v = h[a][b] - dot(&l[i][..j], &l[j][..j]);
            if i == j {
                if !v.is_finite() || v <= n as f64 * f64::EPSILON {
                    return None;
                }
                l[i][j] = v.sqrt();
            } else {
                l[i][j] = v / l[j][j];
            }
        }
        x[i] = (rhs[a] - dot(&l[i][..i], &x[..i])) / l[i][i];
    }
    for i in (0..n).rev() {
        let sum: f64 = (i + 1..n).map(|j| l[j][i] * x[j]).sum();
        x[i] = (x[i] - sum) / l[i][i];
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Returns the full bounded quadratic step and its predicted distance in standard errors.
///
/// Supply the score, symmetric positive definite information and displacement bounds for every nonfixed parameter. Returns None for unresolved curvature, failed optimality checks or a predicted half-statistic gain above 5e-5.
pub fn remaining_step(
    score: &[f64],
    information: &[Vec<f64>],
    bounds: &[(f64, f64)],
) -> Option<(Vec<f64>, f64)> {
    let (step, gain) = bounded_quadratic_step(score, information, bounds)?;
    (gain <= LIMIT).then(|| (step, (2. * gain).sqrt()))
}

/// Maximizes the quadratic gain on a box and returns the displacement and gain.
///
/// Supply a score, symmetric positive definite curvature and displacement bounds containing zero. Returns None for unresolved curvature or failed optimality checks.
///
/// # References
/// Nocedal and Wright, Numerical Optimization, second edition, Algorithm 16.3.
pub fn bounded_quadratic_step(
    score: &[f64],
    information: &[Vec<f64>],
    bounds: &[(f64, f64)],
) -> Option<(Vec<f64>, f64)> {
    let n = score.len();
    if n == 0
        || information.len() != n
        || bounds.len() != n
        || information.iter().any(|row| row.len() != n)
    {
        return None;
    }
    let scale: Vec<_> = (0..n).map(|i| information[i][i].sqrt()).collect();
    if scale.iter().any(|&v| !v.is_finite() || v <= 0.) {
        return None;
    }
    let g: Vec<_> = (0..n).map(|i| score[i] / scale[i]).collect();
    let h: Vec<Vec<_>> = information
        .iter()
        .enumerate()
        .map(|(i, row)| {
            row.iter()
                .enumerate()
                .map(|(j, &v)| v / scale[i] / scale[j])
                .collect()
        })
        .collect();
    let limits: Vec<_> = bounds
        .iter()
        .zip(&scale)
        .map(|(&(l, u), s)| (l * s, u * s))
        .collect();
    if limits.iter().any(|&(l, u)| !(l <= 0. && u >= 0. && l < u)) {
        return None;
    }
    let mut x = vec![0.; n];
    let mut held = vec![false; n];
    for _ in 0..(4 * n * n + 1) {
        let free: Vec<_> = (0..n).filter(|&j| !held[j]).collect();
        let rhs: Vec<_> = (0..n)
            .map(|i| {
                g[i] - (0..n)
                    .filter(|&j| held[j])
                    .map(|j| h[i][j] * x[j])
                    .sum::<f64>()
            })
            .collect();
        let target = solve(&h, &rhs, &free)?;
        let mut alpha = 1.;
        let mut hit = None;
        for (&j, &v) in free.iter().zip(&target) {
            let (lo, hi) = limits[j];
            let bound = v.clamp(lo, hi);
            if v != bound {
                let fraction = (bound - x[j]) / (v - x[j]);
                if !(0. ..=1.).contains(&fraction) {
                    return None;
                }
                if hit.is_none() || fraction < alpha {
                    alpha = fraction;
                    hit = Some((j, bound));
                }
            }
        }
        for (&j, &v) in free.iter().zip(&target) {
            let (lo, hi) = limits[j];
            x[j] = if hit.is_none() {
                v
            } else {
                (x[j] + alpha * (v - x[j])).clamp(lo, hi)
            };
        }
        if let Some((j, bound)) = hit {
            x[j] = bound;
            held[j] = true;
            continue;
        }
        let mut release = None;
        let mut gain = 0.;
        for i in 0..n {
            let hx = dot(&h[i], &x);
            let r = g[i] - hx;
            if !r.is_finite() {
                return None;
            }
            let magnitude =
                g[i].abs() + h[i].iter().zip(&x).map(|(a, b)| (a * b).abs()).sum::<f64>();
            let tolerance = 32. * n as f64 * f64::EPSILON * magnitude;
            if held[i] {
                // A weakly active bound can switch sides within the solve's backward error.
                if (x[i] == limits[i].0 && r > tolerance) || (x[i] == limits[i].1 && r < -tolerance)
                {
                    release = Some(i);
                }
            } else if r.abs() > tolerance {
                return None;
            }
            gain += x[i] * (g[i] - 0.5 * hx);
        }
        if let Some(j) = release {
            held[j] = false;
            continue;
        }
        if !gain.is_finite() || gain < 0. {
            return None;
        }
        let step: Vec<_> = (0..n)
            .map(|i| {
                if x[i] == limits[i].0 {
                    bounds[i].0
                } else if x[i] == limits[i].1 {
                    bounds[i].1
                } else {
                    x[i] / scale[i]
                }
            })
            .collect();
        return step.iter().all(|v| v.is_finite()).then_some((step, gain));
    }
    None
}

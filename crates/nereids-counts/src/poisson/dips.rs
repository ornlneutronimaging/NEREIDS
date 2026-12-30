use super::{Cholesky, PoissonFit, trust::dot};
use nereids_core::records::{CountSensitivity, DipTemperature};

pub(crate) fn estimate(
    report: &mut CountSensitivity,
    fit: &PoissonFit,
    t: usize,
    observed: &[Option<u64>],
    mu: &[f64],
    transmission: &[f64],
    jac: &[Vec<f64>],
) -> Option<f64> {
    let temperature = fit.parameters[t];
    let variance = fit.covariance[t][t]?;
    let robust = report.targets[t].robust_se.unwrap_or(0.);
    let scale = robust.powi(2).max(variance) / variance;
    let n = transmission.len();
    let mut falling = false;
    let minima: Vec<_> = transmission
        .windows(2)
        .enumerate()
        .filter_map(|(i, v)| {
            if (v[0] - v[1]).abs() <= 16. * f64::EPSILON * v[0].abs().max(1.) {
                return None;
            }
            let bottom = falling && v[0] < v[1];
            falling = v[0] > v[1];
            bottom.then_some(i)
        })
        .collect();
    if minima.len() < 2 {
        return None;
    }
    let mut start = 0;
    let nuisance: Vec<_> = (0..fit.parameters.len())
        .filter(|&k| k != t && fit.active_bounds[k].is_none())
        .collect();
    let p = nuisance.len();
    let mut matrix = vec![vec![0.; p]; p];
    let mut diagonal = vec![0.; p];
    let mut rhs = vec![0.; p];
    let mut lines = Vec::new();
    let mut response = 0.;
    for (index, &bin) in minima.iter().enumerate() {
        let end = minima.get(index + 1).map_or(n, |&next| {
            (bin + 1..=next)
                .filter(|&i| transmission[i].is_finite())
                .max_by(|&a, &b| transmission[a].total_cmp(&transmission[b]))
                .unwrap_or(next)
        });
        let mut cross = vec![0.; p];
        let (mut info, mut score, mut weight, mut b) = (0., 0., 0., 0.);
        for i in (start..end).chain(n + start..n + end) {
            let Some(y) = observed[i] else { continue };
            if mu[i] == 0. {
                continue;
            }
            let root = mu[i].sqrt();
            let residual = (y as f64 - mu[i]) / root;
            let d = jac[i][t] / root;
            info += d * d;
            score += d * residual;
            let mut influence = variance * d;
            for (j, &k) in nuisance.iter().enumerate() {
                let x = jac[i][k] / root;
                diagonal[j] += x * x;
                influence += fit.covariance[t][k]? * x;
                cross[j] += x * d;
                rhs[j] += x * residual;
                for (a, &l) in matrix[j].iter_mut().zip(&nuisance) {
                    *a += x * (jac[i][l] / root);
                }
            }
            weight += influence * influence;
            b += influence * d;
        }
        start = end;
        // Even before freeing nuisance terms the local error must resolve T from zero.
        if info * temperature.powi(2) <= scale || weight == 0. {
            continue;
        }
        // Eliminate the local temperature before solving for shared nuisance shifts.
        for j in 0..p {
            rhs[j] -= cross[j] * score / info;
            for (a, x) in matrix[j].iter_mut().zip(&cross) {
                *a -= cross[j] * x / info;
            }
        }
        for x in &mut cross {
            *x /= info;
        }
        lines.push((bin, score / info, info.recip(), weight, cross));
        response += b * b;
    }
    let factor = Cholesky::factor(&matrix, 0.).ok()?;
    // Scaling after elimination can hide cancellation of an entire column.
    let inverse = factor.inverse().ok()?;
    if (0..p).any(|j| diagonal[j] * inverse[j][j] > f64::EPSILON.sqrt().recip()) {
        return None;
    }
    let shift = factor.solve(&rhs).ok()?;
    let total: f64 = lines.iter().map(|l| l.3).sum();
    let mut mean_cross = vec![0.; p];
    let (mut mean, mut scatter, mut noise, mut concentration) = (0., 0., 0., 0.);
    let mut dips = Vec::new();
    for (bin, delta, var, weight, cross) in lines {
        let w = weight / total;
        let offset = delta - dot(&cross, &shift);
        let shared = dot(&cross, &factor.solve(&cross).ok()?);
        let standard_error = ((var + shared) * scale).sqrt();
        let temperature_k = temperature + offset;
        if !standard_error.is_finite() || !temperature_k.is_finite() {
            return None;
        }
        dips.push(DipTemperature {
            bin,
            temperature_k,
            standard_error,
        });
        for (m, x) in mean_cross.iter_mut().zip(cross) {
            *m += w * x;
        }
        mean += w * offset;
        scatter += w * offset * offset;
        noise += w * ((1. - w) * var + shared);
        concentration += w * w;
    }
    if dips.len() < 2 || concentration >= 1. {
        return None;
    }
    // Subtract shared covariance in the weighted mean only once.
    noise -= dot(&mean_cross, &factor.solve(&mean_cross).ok()?);
    let excess = (scatter - mean * mean - scale * noise).max(0.) / (1. - concentration);
    let se = (variance * scale + response * excess).sqrt();
    if !se.is_finite() {
        return None;
    }
    report.dip_temperatures = dips;
    if excess > 0. && se > 2.1 * variance.sqrt() {
        report
            .note
            .push_str(" The dips disagree more than their estimated errors predict.");
    }
    Some(se)
}

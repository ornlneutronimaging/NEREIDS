use super::*;
use crate::records::{Bound, PixelChecks, RetryStatus};

fn close(x: f64, y: f64) -> bool {
    x.is_finite() && y.is_finite() && (x - y).abs() <= 16. * f64::EPSILON * x.abs().max(y.abs())
}

fn valid(c: &PixelChecks, terms: &[Estimate]) -> bool {
    if let Some(shape) = &c.shape {
        use crate::records::ShapeSide;
        for (i, s) in shape.iter().enumerate() {
            let Some(e) = terms.get(s.target) else {
                return false;
            };
            let missing = e.standard_error.is_none_or(|v| v <= 0.);
            if e.bound == Bound::Fixed
                || !(e.name == "temperature" || e.name.starts_with("density of "))
                || shape[..i].iter().any(|other| other.target == s.target)
                || [&s.lower, &s.upper].iter().any(|side| {
                    matches!(side, ShapeSide::MissingError) != missing
                        || matches!(side,ShapeSide::Rise(x) if !x.is_finite())
                })
            {
                return false;
            }
        }
    }
    let n = c.interior.len();
    let v = &c.conditional_covariance;
    let free = |i: usize| terms.get(i).is_some_and(|e| e.bound == Bound::Free);
    if v.len() != n.saturating_mul(n)
        || !c.interior.windows(2).all(|w| w[0] < w[1])
        || !c.interior.iter().copied().all(free)
        || terms
            .iter()
            .enumerate()
            .any(|(i, e)| e.standard_error.is_some() && !c.interior.contains(&i))
    {
        return false;
    }
    for (i, &k) in c.interior.iter().enumerate() {
        let d = v[i * n + i];
        if !d.is_finite() || d < 0. || terms[k].standard_error.is_some_and(|s| !close(s, d.sqrt()))
        {
            return false;
        }
        for j in 0..i {
            let x = v[i * n + j];
            let scale = d.sqrt() * v[j * n + j].sqrt();
            if !close(x, v[j * n + i]) || x.abs() > scale * (1. + 16. * f64::EPSILON) {
                return false;
            }
        }
    }
    if !c.bound_effects.iter().all(|b| {
        free(b.target)
            && terms[b.target].standard_error.is_none()
            && terms
                .iter()
                .any(|e| e.name == b.term && matches!(e.bound, Bound::Lower | Bound::Upper))
    }) {
        return false;
    }
    true
}

pub(super) fn retry(p: &Provenance, c: &PixelChecks, terms: &[Estimate]) -> bool {
    use crate::settings::FitParameter;
    let varied = terms
        .iter()
        .any(|e| e.name == "temperature" && e.bound != Bound::Fixed);
    match &c.temperature {
        RetryStatus::Unavailable => true,
        RetryStatus::Held => !varied,
        RetryStatus::TooNarrow => varied,
        RetryStatus::Attempted(t) => {
            let within = match p.settings.spectrum.temperature {
                Some(FitParameter::Free { lower, upper, .. }) => {
                    lower.is_none_or(|v| v <= t.effective_k)
                        && upper.is_none_or(|v| t.effective_k <= v)
                }
                Some(FitParameter::Fixed(_)) => false,
                None => true,
            };
            varied
                && within
                && t.selected_second()
                    .is_none_or(|second| second == t.replaced)
                && !t.skipped
                && t.effective_k.is_finite()
                && t.effective_k >= 0.
                && t.requested_k.is_finite()
                && t.requested_k >= 0.
                && t.variance.is_none_or(|v| v.is_finite() && v >= 0.)
                && (if t.replaced { &t.second } else { &t.first }).is_ok()
                && t.compared_losses.is_none_or(|v| {
                    t.first.is_ok() && t.second.is_ok() && v.iter().all(|x| x.is_finite())
                })
        }
    }
}

pub(super) fn weighted(p: &Provenance, unweighted: bool) -> bool {
    p.settings.path == crate::settings::FitPath::Transmission && !unweighted && p.exposure.is_none()
}

pub(super) fn weight(p: &Provenance, unweighted: bool, c: &PixelChecks) -> bool {
    c.weight_counts
        .is_none_or(|x| x.is_finite() && x > 0. && weighted(p, unweighted))
}

pub(super) fn fit(f: &FitReport, c: &PixelChecks) -> bool {
    if !weight(&f.provenance, f.errors_scaled_by_residual_variance, c)
        || !valid(c, &f.estimates)
        || !retry(&f.provenance, c, &f.estimates)
    {
        return false;
    }
    if f.covariance.is_empty() && f.covariance_names.is_empty() {
        return true;
    }
    let n = f.estimates.len();
    f.covariance.len() == n
        && f.covariance_names
            .iter()
            .eq(f.estimates.iter().map(|e| &e.name))
        && f.covariance
            .iter()
            .enumerate()
            .all(|(i, r)| r.len() == n && r[i].is_some() == c.interior.contains(&i))
        && c.interior.iter().enumerate().all(|(i, &a)| {
            c.interior.iter().enumerate().all(|(j, &b)| {
                f.covariance[a][b]
                    .is_some_and(|x| close(x, c.conditional_covariance[i * c.interior.len() + j]))
            })
        })
}

pub(super) fn map(m: &MapReport, i: usize, c: &PixelChecks) -> bool {
    if i >= m.status.len() {
        return false;
    }
    let p = (i / m.status.ncols(), i % m.status.ncols());
    let Some(Ok(terms)) = m.pixel(p.0, p.1) else {
        return false;
    };
    weight(&m.provenance, m.unweighted, c)
        && valid(c, &terms)
        && retry(&m.provenance, c, &terms)
        && c.interior
            .iter()
            .all(|&j| m.estimates[&m.names[j]].determined[p] == 1)
}

fn support(f: &FitReport, counts: &CountSpectra, s: &crate::records::CountSensitivity) -> bool {
    use crate::settings::FitParameter;
    let n = f.predicted.len();
    let settings = &f.provenance.settings;
    let masked = &settings.spectrum.excluded;
    let residuals = &f.residuals.values;
    if residuals.len() != n
        || (!masked.is_empty() && masked.len() != n)
        || settings
            .background_shapes
            .iter()
            .flatten()
            .any(|v| v.len() != n)
        || masked
            .iter()
            .zip(residuals)
            .any(|(&skip, r)| skip && r.is_some())
    {
        return false;
    }
    let background = |i: usize| {
        settings
            .background_shapes
            .iter()
            .zip(settings.background_scales)
            .any(|(shape, scale)| {
                let upper = match scale {
                    FitParameter::Fixed(value) => value,
                    FitParameter::Free { upper, .. } => upper.unwrap_or(f64::INFINITY),
                };
                upper > 0. && shape.as_ref().is_some_and(|v| v[i] > 0.)
            })
    };
    let included = |i: usize| {
        residuals[i].is_some()
            && (counts.sample.get(i) != Some(&0) || counts.open.get(i) != Some(&0) || background(i))
    };
    if let Some(indices) = &s.excluded {
        return indices.iter().copied().eq((0..n).filter(|&i| !included(i)));
    }
    s.bins == (0..n).filter(|&i| included(i)).count()
        && (1..=2).all(|lag| {
            s.pairs[lag - 1]
                == (lag..n)
                    .filter(|&i| included(i) && included(i - lag))
                    .count()
        })
}

pub(super) fn diagnostics(f: &FitReport) -> [bool; 2] {
    [
        f.pixel_checks.as_ref().is_none_or(|c| fit(f, c)),
        f.counts.as_ref().is_none_or(|counts| {
            counts.sensitivity.as_ref().is_none_or(|s| {
                s.consistent(&f.estimates, &f.covariance_names, f.predicted.len())
                    && support(f, counts, s)
            })
        }),
    ]
}

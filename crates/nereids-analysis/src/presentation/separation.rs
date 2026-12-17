use super::*;

fn role(name: &str) -> String {
    match name {
        "TimeZero" => "time origin".into(),
        _ => name
            .chars()
            .enumerate()
            .fold(String::new(), |mut text, (i, c)| {
                if i > 0 && c.is_uppercase() {
                    text.push(' ');
                }
                text.push(c.to_ascii_lowercase());
                text
            }),
    }
}

pub(super) fn cautions(
    terms: Vec<(String, f64, bool)>,
    cov: impl Fn(usize, usize) -> Option<f64>,
) -> Vec<String> {
    let mut notes = vec![];
    let sigma = |i| {
        cov(i, i)
            .filter(|x| x.is_finite() && *x > 0.)
            .map(f64::sqrt)
    };
    // Inverting the normalized pair loses half the precision at 1 - r² = √ε.
    let limit = f64::EPSILON.sqrt();
    let tiny = |name: &str, x: f64, s: f64| {
        matches!(name, "timing width" | "path width") && x.abs() / s <= limit
    };
    for (i, (name, x, free)) in terms.iter().enumerate() {
        let Some(s) = sigma(i).filter(|_| *free) else {
            continue;
        };
        let mut paired = false;
        for (j, (other, y, varied)) in terms.iter().enumerate() {
            if i == j || !varied {
                continue;
            }
            let Some((t, c)) = sigma(j).zip(cov(i, j)) else {
                continue;
            };
            let rho = c / s.max(t) / s.min(t);
            if !rho.is_finite() || 1. - rho * rho > limit {
                continue;
            }
            paired = true;
            if i > j {
                continue;
            }
            let action = if tiny(name, *x, s) {
                format!("Try fixing {name} at zero.")
            } else if tiny(other, *y, t) {
                format!("Try fixing {other} at zero.")
            } else {
                "Try fixing one of them.".into()
            };
            notes.push(format!("The fit cannot distinguish {name} and {other}. Their separate errors are not useful. {action}"));
        }
        if !paired && tiny(name, *x, s) {
            notes.push(format!(
                "The {name} is too close to zero for its error to be useful. Try fixing it at zero."
            ));
        }
    }
    notes
}

pub(super) fn calibration(c: &SavedCalibration) -> Vec<String> {
    let terms = c
        .roles
        .iter()
        .zip(&c.values)
        .zip(&c.bounds)
        .map(|((r, &v), b)| (role(r), v, b.is_none()))
        .collect();
    cautions(terms, |i, j| *c.covariance.get(i)?.get(j)?)
}

pub(super) fn fit(f: &FitReport) -> Vec<String> {
    let terms = f
        .estimates
        .iter()
        .enumerate()
        .map(|(i, e)| {
            let name = f
                .parameter_names
                .get(i)
                .filter(|s| matches!(s.as_str(), "timing width" | "path width"))
                .unwrap_or(&e.name);
            (name.clone(), e.value, e.bound == Bound::Free)
        })
        .collect();
    cautions(terms, |i, j| {
        if !f.covariance.is_empty() {
            return *f.covariance.get(i)?.get(j)?;
        }
        let checks = f.pixel_checks.as_ref()?;
        let a = checks.interior.binary_search(&i).ok()?;
        let b = checks.interior.binary_search(&j).ok()?;
        checks
            .conditional_covariance
            .get(a * checks.interior.len() + b)
            .copied()
    })
}

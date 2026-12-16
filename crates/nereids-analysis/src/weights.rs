use crate::*;

pub(crate) fn check(
    input: &crate::run::Inputs<'_>,
    fit: &FitReport,
    values: &[f64],
    sigma: &[f64],
    excluded: &[bool],
) -> Option<f64> {
    if !matches!(
        input.dataset.measurement,
        Measurement::Transmission {
            uncertainty: Uncertainty::Supplied(_),
            ..
        }
    ) || !fit
        .provenance
        .settings
        .spectrum
        .groups
        .iter()
        .any(|g| matches!(g.density, Param::Free { .. }))
    {
        return None;
    }
    let groups = &input.settings.spectrum.groups;
    let norm = |i| {
        fit.estimate(EstimateRole::Normalization(i))
            .map(|e| e.value)
    };
    let flat = groups
        .iter()
        .all(|g| !matches!(g.density,Param::Fixed(n) if n!=0.))
        && norm(1) == Some(0.)
        && norm(2) == Some(0.)
        && (0..4).all(|i| {
            fit.estimate(EstimateRole::Background(i))
                .is_some_and(|e| e.value == 0.)
        });
    let baseline = if flat {
        vec![norm(0)?; values.len()]
    } else {
        let mut base = fit.clone();
        for (g, e) in groups.iter().zip(&mut base.estimates) {
            if matches!(g.density, Param::Free { .. }) {
                e.value = 0.;
            }
        }
        let missing: Vec<_> = sigma.iter().map(|s| s.is_infinite()).collect();
        crate::transmission::replay(input, excluded, &mut base, false, Some(&missing)).ok()?;
        base.predicted
    };
    implied(values, sigma, excluded, &fit.predicted, &baseline)
}

pub(crate) fn implied(
    values: &[f64],
    sigma: &[f64],
    excluded: &[bool],
    predicted: &[f64],
    baseline: &[f64],
) -> Option<f64> {
    let (mut total, mut information, mut shift) = (0., 0., 0.);
    let (mut mean_x, mut mean_y, mut scatter, mut cross) = (0., 0., 0., 0.);
    let mut bins = 0;
    for ((((&t, &s), &skip), &y), &b) in values
        .iter()
        .zip(sigma)
        .zip(excluded)
        .zip(predicted)
        .zip(baseline)
    {
        if skip
            || !(t > 0.
                && t.is_finite()
                && y > 0.
                && y < b
                && b.is_finite()
                && s.is_finite()
                && s > 0.)
        {
            continue;
        }
        let response = y * (b / y).ln();
        let taper = (10. * response).min(1.);
        let variance = t * (1. + t);
        let w = taper * response.powi(2) / variance;
        if w == 0. {
            continue;
        }
        total += w;
        bins += 1;
        information += taper * (response / s).powi(2);
        // First-order score from inverse variance weighting of a Poisson ratio.
        shift += taper * response * (1. + 2. * t) / variance;
        let x = 0.5 * variance.ln();
        let y = s.ln();
        let dx = x - mean_x;
        mean_x += dx * (w / total);
        mean_y += (y - mean_y) * (w / total);
        scatter += w * dx * (x - mean_x);
        cross += w * dx * (y - mean_y);
    }
    // The counting curve must explain log errors better than a constant.
    if bins < 3 || scatter <= 0. || 2. * cross <= scatter {
        return None;
    }
    let counts = information / total;
    let bias = shift / information.sqrt();
    const LIMIT: f64 = 0.5;
    (counts.is_finite() && counts > 0. && bias >= LIMIT).then_some(counts)
}

pub(crate) fn skipped(p: &Provenance) -> Option<String> {
    (p.settings.path==FitPath::Transmission && p.exposure.is_some()).then(||"The fit used ratios from paired counts. Their weights were not checked for bias. Fit the counts directly when possible.".into())
}

pub(crate) fn replay(map: &MapReport, p: (usize, usize)) -> Option<String> {
    map.checks(p.0, p.1)?
        .weight_counts
        .map(warning)
        .or_else(|| skipped(&map.provenance))
}

pub(crate) fn warning(counts: f64) -> String {
    message(counts, "")
}

fn message(counts: f64, qualifier: &str) -> String {
    let amount = if counts < 1. {
        "less than 1".into()
    } else {
        format!("about {counts:.0}")
    };
    let unit = if counts < 1.5 { "count" } else { "counts" };
    format!(
        "Under an equal-exposure counting model, the errors imply {qualifier}{amount} effective open {unit} per bin in the absorption range. If the errors came from the same counts as the transmission, fitted density can be biased upward. Use raw sample and open counts when available. Otherwise use errors from a smooth or independent estimate."
    )
}

pub(crate) fn map_warning(map: &MapReport) -> Option<String> {
    let mut counts: Vec<_> = map
        .pixel_checks
        .values()
        .filter_map(|c| c.weight_counts)
        .collect();
    let n = counts.len();
    if n == 0 {
        return (!map.pixel_checks.is_empty())
            .then(|| skipped(&map.provenance))
            .flatten();
    }
    let (below, middle, _) = counts.select_nth_unstable_by(n / 2, f64::total_cmp);
    let median = if n.is_multiple_of(2) {
        (*middle + below.iter().copied().max_by(f64::total_cmp)?) / 2.
    } else {
        *middle
    };
    let text = message(median, "a median among flagged pixels of ");
    let unit = if n == 1 { "pixel" } else { "pixels" };
    Some(format!(
        "Possible weighting bias in {n} fitted {unit}. {text}"
    ))
}

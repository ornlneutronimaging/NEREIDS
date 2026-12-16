use crate::*;

pub(crate) fn check(
    dataset: &Dataset,
    fit: &FitReport,
    values: &[f64],
    sigma: &[f64],
    excluded: &[bool],
) -> Option<f64> {
    if !matches!(
        dataset.measurement,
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
    implied(values, sigma, excluded)
}

pub(crate) fn implied(values: &[f64], sigma: &[f64], excluded: &[bool]) -> Option<f64> {
    let (mut total, mut information, mut shift) = (0., 0., 0.);
    let (mut mean_x, mut mean_y, mut scatter, mut cross) = (0., 0., 0., 0.);
    let mut bins = 0;
    for ((&t, &s), &skip) in values.iter().zip(sigma).zip(excluded) {
        if skip || !(t > 0. && t < 1. && s.is_finite() && s > 0.) {
            continue;
        }
        // Beer attenuation gives |dT / d log(density)| = -T log(T).
        let depth = -t.ln();
        let response = t * depth;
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
        shift += taper * depth * (1. + 2. * t) / (1. + t);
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
    // The calibrated upper bias scales as the inverse square root of effective counts.
    (counts > 0. && counts <= (26. / LIMIT).powi(2) && bias >= LIMIT).then_some(counts)
}

pub(crate) fn replay(map: &MapReport, p: (usize, usize)) -> Option<String> {
    map.checks(p.0, p.1)?.weight_counts.map(warning)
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
    format!(
        "Under an equal-exposure counting model, the errors imply {qualifier}{amount} effective open counts per bin in the absorption range. If the errors came from the same counts as the transmission, fitted density can be biased upward. Use raw sample and open counts when available. Otherwise use errors from a smooth or independent estimate."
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
        return None;
    }
    let (below, middle, _) = counts.select_nth_unstable_by(n / 2, f64::total_cmp);
    let median = if n.is_multiple_of(2) {
        (*middle + below.iter().copied().max_by(f64::total_cmp)?) / 2.
    } else {
        *middle
    };
    let text = message(median, "a median of ");
    let unit = if n == 1 { "pixel" } else { "pixels" };
    Some(format!("Low effective counts in {n} fitted {unit}. {text}"))
}

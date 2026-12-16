use super::*;
use crate::{CountsFit, model::CountsModel};
use nereids_core::records::ShapeCheck;

pub(crate) fn check_shape(
    model: &CountsModel<'_>,
    counts: &[Option<u64>],
    fit: &CountsFit,
) -> Vec<ShapeCheck> {
    let mut p = fit.densities.clone();
    p.push(fit.temperature_k);
    p.extend(fit.normalization);
    p.extend(fit.background);
    p.extend(fit.fitted_background.into_iter().flatten());
    let bounds: Vec<_> = model
        .parameters
        .iter()
        .map(|v| (v.lower, v.upper))
        .collect();
    let base = std::cell::OnceCell::new();
    let score = |i: usize, x: &[f64]| {
        let (ratios, rows) = model.evaluate(x, true).ok()?;
        let jac = model.projected(x, &ratios, rows, 0).ok()?;
        let (mut means, sample): (Vec<_>, Vec<_>) = model
            .pairs(x, &ratios, None)
            .ok()?
            .iter()
            .map(|p| p.means())
            .unzip();
        means.extend(sample);
        let active: Vec<_> = model
            .parameters
            .iter()
            .enumerate()
            .map(|(j, p)| (j == i || !p.free()).then_some(ActiveBound::Both))
            .collect();
        let s = Scoring::evaluate(counts, means, jac, &active, model.bins(counts)).ok()?;
        if s.irregular {
            return None;
        }
        let mut g = vec![0.; x.len()];
        let mut h = vec![vec![0.; x.len()]; x.len()];
        for (a, &j) in s.free.iter().enumerate() {
            g[j] = s.score[a];
            for (b, &k) in s.free.iter().enumerate() {
                h[j][k] = s.information[a][b];
            }
        }
        Some((g, h))
    };
    let rise = |x: &[f64]| {
        Some(
            -2. * Scoring::gain(
                counts,
                base.get_or_init(|| model.expected(&p).ok()).as_ref()?,
                &model.expected(x).ok()?,
            )
            .0,
        )
    };
    fit.density_errors
        .iter()
        .chain([&fit.temperature_error])
        .enumerate()
        .filter(|(i, _)| model.parameters[*i].free())
        .map(|(i, &s)| ShapeCheck::probe(i, s, &p, &bounds, &fit.covariance, |x| score(i, x), rise))
        .collect()
}

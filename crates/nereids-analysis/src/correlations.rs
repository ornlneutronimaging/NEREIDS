use crate::{AnalysisError, Dataset, Measurement, Selection, dataset};
use ndarray::Array3;
use serde::Serialize;

#[derive(Clone, Copy, Default, Serialize)]
pub struct Correlation {
    pub pairs: usize,
    pub correlation: Option<f64>,
    pub expected: Option<f64>,
    #[serde(skip)]
    sums: [f64; 4],
}

impl Correlation {
    fn add(&mut self, (x, t, g): (f64, f64, f64), (y, u, h): (f64, f64, f64), cov: f64) {
        if g == 0. || h == 0. {
            return;
        }
        let [xy, squares, baseline, variance] = &mut self.sums;
        *variance += t * (1. - t) * (1. - g) + u * (1. - u) * (1. - h);
        *baseline += 2. * cov;
        self.pairs += 1;
        *xy += 2. * x * y;
        *squares += x * x + y * y;
    }
}

#[derive(Default, Serialize)]
pub struct ArmCorrelations {
    pub horizontal: [Correlation; 3],
    pub vertical: [Correlation; 3],
    pub same_pixel: [Correlation; 2],
    pub unavailable: Option<&'static str>,
}

#[derive(Serialize)]
pub struct CountCorrelations {
    pub pixels: usize,
    pub sample: ArmCorrelations,
    pub open_beam: ArmCorrelations,
    pub note: &'static str,
}

/// Compare residuals in a uniform patch at the original detector and time-bin spacings.
pub fn count_correlations(
    data: &Dataset,
    selection: &Selection,
    excluded: &[bool],
) -> Result<CountCorrelations, AnalysisError> {
    let Measurement::Counts {
        sample, open_beam, ..
    } = &data.measurement
    else {
        return Err(AnalysisError::Input(
            "Supply sample and open-beam counts before normalization.".into(),
        ));
    };
    if sample.dim() != open_beam.dim() || (!excluded.is_empty() && excluded.len() != sample.dim().0)
    {
        return Err(AnalysisError::Input(
            "Match both count cubes and supply one exclusion flag per bin.".into(),
        ));
    }
    let pixels = dataset::selected_pixels(data, selection)?;
    let index: std::collections::HashMap<_, _> =
        pixels.iter().enumerate().map(|(i, &p)| (p, i)).collect();
    let neighbours: Vec<_> = pixels
        .iter()
        .map(|&(y, x)| {
            [
                index.get(&(y, x + 1)).copied(),
                index.get(&(y + 1, x)).copied(),
            ]
        })
        .collect();
    let arm = |cube: &Array3<f64>| -> Result<_, AnalysisError> {
        let totals = nereids_io::reduce::pool_counts_masked(cube.view(), &pixels, excluded)?;
        let mut out = ArmCorrelations::default();
        let n = pixels.len();
        let mut gains = vec![0.; n];
        for (i, &total) in totals.iter().enumerate() {
            if total > 0 {
                for (g, &(y, x)) in gains.iter_mut().zip(&pixels) {
                    *g += cube[[i, y, x]];
                }
            }
        }
        if totals.iter().filter(|&&v| v > 0).count() < 3
            || gains.iter().filter(|&&v| v > 0.).count() < 3
        {
            out.unavailable = Some(
                "Need three nonempty pixels and bins. With two, the fitted totals force opposite residuals.",
            );
            return Ok(out);
        }
        let sum = gains.iter().sum::<f64>();
        for g in &mut gains {
            *g /= sum;
        }
        let mut rows = vec![vec![0.; n]; 3];
        for (i, &total) in totals.iter().enumerate() {
            if total == 0 {
                continue;
            }
            let t = total as f64 / sum;
            for (j, &(y, x)) in pixels.iter().enumerate() {
                let v = cube[[i, y, x]];
                let delta = v - total as f64 * gains[j];
                rows[i % 3][j] = if delta.abs() <= 4. * f64::EPSILON * v {
                    0.
                } else {
                    delta / gains[j].sqrt()
                };
            }
            for lag in 0..=i.min(2) {
                if totals[i - lag] == 0 {
                    continue;
                }
                let u = totals[i - lag] as f64 / sum;
                let current = |k: usize| (rows[i % 3][k], t, gains[k]);
                let prior = |k: usize| (rows[(i - lag) % 3][k], u, gains[k]);
                // Conditioned on row and column totals, the null covariance separates
                // into a time factor and a gain factor (common multiplier cancels).
                let time = if lag == 0 { t * (1. - t) } else { -t * u };
                for (j, &[right, below]) in neighbours.iter().enumerate() {
                    if lag > 0 {
                        out.same_pixel[lag - 1].add(prior(j), current(j), time * (1. - gains[j]));
                    }
                    for (other, pair) in [
                        (right, &mut out.horizontal[lag]),
                        (below, &mut out.vertical[lag]),
                    ] {
                        if let Some(k) = other {
                            let cov = -time * (gains[j] * gains[k]).sqrt();
                            pair.add(prior(j), current(k), cov);
                            if lag > 0 {
                                pair.add(prior(k), current(j), cov);
                            }
                        }
                    }
                }
            }
        }
        for pair in out
            .horizontal
            .iter_mut()
            .chain(&mut out.vertical)
            .chain(&mut out.same_pixel)
        {
            let [xy, squares, baseline, variance] = pair.sums;
            if squares > 0. {
                pair.expected = Some(baseline / variance);
                pair.correlation = Some((xy / squares).clamp(-1., 1.));
            }
        }
        Ok(out)
    };
    Ok(CountCorrelations {
        pixels: pixels.len(),
        sample: arm(sample)?,
        open_beam: arm(open_beam)?,
        note: "Neighbour lags are 0, 1, 2 bins. Same-pixel lags are 1, 2. Missing values mean no pairs or no residual variation. Use a uniform patch. Expected uses the fitted totals under independence and is approximate for sparse data.",
    })
}

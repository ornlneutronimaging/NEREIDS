use crate::{AnalysisError, Dataset, Measurement, Selection, dataset};
use ndarray::Array3;
use serde::Serialize;

#[derive(Serialize)]
pub struct Correlation {
    pub pairs: usize,
    pub correlation: Option<f64>,
    pub expected: Option<f64>,
    pub reason: Option<&'static str>,
}

pub type ArmCorrelations = std::collections::BTreeMap<&'static str, Vec<Correlation>>;

#[derive(Serialize)]
pub struct CountCorrelations {
    pub pixels: usize,
    pub sample: ArmCorrelations,
    pub open_beam: ArmCorrelations,
}

/// Compare neighbouring detector pixels and time bins in a uniform patch of raw counts.
pub fn count_correlations(
    data: &Dataset,
    selection: &Selection,
    excluded: &[bool],
) -> Result<CountCorrelations, AnalysisError> {
    let invalid = |s: &str| AnalysisError::Input(s.into());
    let (sample, beam) = match &data.measurement {
        Measurement::Counts {
            sample, open_beam, ..
        } => (sample, open_beam),
        _ => return Err(invalid("Supply raw sample and open-beam counts.")),
    };
    let bins = sample.dim().0;
    if sample.dim() != beam.dim() || (!excluded.is_empty() && excluded.len() != bins) {
        return Err(invalid("Match both cubes and supply one flag per bin."));
    }
    let pixels = dataset::selected_pixels(data, selection)?;
    let positions = pixels.iter().copied().enumerate();
    let index: std::collections::HashMap<_, _> = positions.clone().map(|(i, p)| (p, i)).collect();
    let directions = [
        ("horizontal", 0usize, 1usize),
        ("vertical", 1, 0),
        ("same_pixel", 0, 0),
    ];
    let edges = directions.map(|(_, dy, dx)| {
        let pair = |(i, (y, x))| Some((i, *index.get(&(y + dy, x + dx))?));
        positions.clone().filter_map(pair).collect::<Vec<_>>()
    });
    let arm = |cube: &Array3<f64>| -> Result<_, AnalysisError> {
        let totals = nereids_io::reduce::pool_counts_masked(cube.view(), &pixels, excluded)?;
        let sum = totals.iter().map(|&t| t as f64).sum::<f64>().max(1.);
        let bins: Vec<_> = (0..bins).filter(|&i| totals[i] > 0).collect();
        let gain = |&(y, x)| bins.iter().map(|&i| cube[[i, y, x]]).sum::<f64>() / sum;
        let gains: Vec<_> = pixels.iter().map(gain).collect();
        let forced = bins.len() < 3 || gains.iter().filter(|&&g| g > 0.).count() < 3;
        let mut rows = [(); 3].map(|_| vec![0.; pixels.len()]);
        let mut stats = [[(0usize, 0., 0., 0., 0.); 3]; 3];
        for i in bins {
            let t = totals[i] as f64 / sum;
            for (j, &(y, x)) in pixels.iter().enumerate() {
                let v = cube[[i, y, x]];
                let delta = v - totals[i] as f64 * gains[j];
                let noise = delta.abs() <= 4. * f64::EPSILON * v;
                rows[i % 3][j] = if noise { 0. } else { delta / gains[j].sqrt() };
            }
            for lag in 0..=i.min(2) {
                let u = totals[i - lag] as f64 / sum;
                if u == 0. {
                    continue;
                }
                // Conditional covariance separates into time and pixel terms.
                let time = if lag == 0 { t * (1. - t) } else { -t * u };
                for (axis, edges) in stats.iter_mut().zip(&edges) {
                    let (n, xy, ss, cov, var) = &mut axis[lag];
                    let mut add = |j: usize, k: usize| {
                        let (g, h) = (gains[j], gains[k]);
                        if g * h == 0. {
                            return;
                        }
                        let (x, y) = (rows[i % 3][j], rows[(i - lag) % 3][k]);
                        *n += 1;
                        *xy += 2. * x * y;
                        *ss += x * x + y * y;
                        *cov += 2. * time * if j == k { 1. - g } else { -(g * h).sqrt() };
                        *var += t * (1. - t) * (1. - g) + u * (1. - u) * (1. - h);
                    };
                    for &(j, k) in edges {
                        add(j, k);
                        if lag > 0 && j != k {
                            add(k, j);
                        }
                    }
                }
            }
        }
        let mut out = ArmCorrelations::new();
        let need = "Need three nonempty pixels and bins. Two force opposite residuals.";
        for ((name, dy, dx), axis) in directions.into_iter().zip(stats) {
            for (pairs, xy, ss, cov, var) in axis.into_iter().skip(usize::from(dy + dx == 0)) {
                let reason = match (forced, pairs, ss) {
                    (true, ..) => Some(need),
                    (_, 0, _) => Some("No pairs."),
                    (_, _, 0.) => Some("No residual variation."),
                    _ => None,
                };
                let valid = reason.is_none();
                let correlation = valid.then(|| (xy / ss).clamp(-1., 1.));
                let expected = valid.then(|| cov / var);
                let point = Correlation {
                    pairs,
                    correlation,
                    expected,
                    reason,
                };
                out.entry(name).or_default().push(point);
            }
        }
        Ok(out)
    };
    let (sample, open_beam) = (arm(sample)?, arm(beam)?);
    Ok(CountCorrelations {
        pixels: pixels.len(),
        sample,
        open_beam,
    })
}

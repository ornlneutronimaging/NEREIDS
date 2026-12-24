use crate::{AnalysisError, Dataset, Measurement, Selection, dataset};
use ndarray::Array3;
use serde::Serialize;

#[derive(Clone, Copy, Default, Serialize)]
pub struct Correlation {
    pub pairs: usize,
    pub correlation: Option<f64>,
    #[serde(skip)]
    xy: f64,
    #[serde(skip)]
    squares: f64,
}

impl Correlation {
    fn add(&mut self, x: f64, y: f64) {
        self.pairs += 1;
        self.xy += 2. * x * y;
        self.squares += x * x + y * y;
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
    if pixels.len() < 2 {
        return Err(AnalysisError::Input(
            "Select at least two pixels from a uniform patch.".into(),
        ));
    }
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
        let mut gains = vec![[0.; 2]; n];
        let mut sums = [0.; 2];
        let mut bins = [0; 2];
        let fold = |i: usize| i / 32 % 2;
        for (i, &total) in totals.iter().enumerate() {
            if total == 0 {
                continue;
            }
            bins[fold(i)] += 1;
            sums[fold(i)] += total as f64;
            for (g, &(y, x)) in gains.iter_mut().zip(&pixels) {
                g[fold(i)] += cube[[i, y, x]];
            }
        }
        // An imprecise gain shared across many bins can mimic serial correlation.
        if bins.iter().any(|&count| count < 32) {
            out.unavailable = Some(
                "Gain estimation needs 32 nonempty, included bins in each alternating set of blocks. Shorter sets can create apparent correlations.",
            );
            return Ok(out);
        }
        if gains.iter().flatten().any(|&g| g == 0.) {
            out.unavailable =
                Some("Each pixel needs counts in both alternating sets of 32-bin blocks.");
            return Ok(out);
        }
        let mut rows = vec![vec![0.; n]; 3];
        for (i, &total) in totals.iter().enumerate() {
            if total == 0 {
                continue;
            }
            // Estimate relative gains on the opposite set of blocks.
            let f = 1 - fold(i);
            for (j, &(y, x)) in pixels.iter().enumerate() {
                let g = gains[j][f];
                let expected = total as f64 * g / sums[f];
                let observed = cube[[i, y, x]];
                let delta = observed - expected;
                rows[i % 3][j] = if delta.abs() <= 4. * f64::EPSILON * observed {
                    0.
                } else {
                    delta / (n as f64 * g / sums[f]).sqrt()
                };
            }
            let current = &rows[i % 3];
            for lag in 0..=i.min(2) {
                if totals[i - lag] == 0 {
                    continue;
                }
                let prior = &rows[(i - lag) % 3];
                for (j, &[right, below]) in neighbours.iter().enumerate() {
                    if lag > 0 {
                        out.same_pixel[lag - 1].add(prior[j], current[j]);
                    }
                    for (other, pair) in [
                        (right, &mut out.horizontal[lag]),
                        (below, &mut out.vertical[lag]),
                    ] {
                        if let Some(k) = other {
                            pair.add(prior[j], current[k]);
                            if lag > 0 {
                                pair.add(prior[k], current[j]);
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
            if pair.squares > 0. {
                pair.correlation = Some((pair.xy / pair.squares).clamp(-1., 1.));
            }
        }
        Ok(out)
    };
    Ok(CountCorrelations {
        pixels: pixels.len(),
        sample: arm(sample)?,
        open_beam: arm(open_beam)?,
        note: "Neighbour lags are 0, 1, 2 bins. Same-pixel lags are 1, 2. Missing values mean no pairs or no residual variation. Use a uniform patch. Subtracting the bin mean can induce negative correlations, especially with very few pixels.",
    })
}

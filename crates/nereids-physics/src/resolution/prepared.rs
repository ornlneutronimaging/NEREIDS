use super::{EnergyScale, Resolution, ResolutionError, WorkingGrid};
use std::sync::Arc;

#[derive(Debug)]
struct Run {
    start: usize,
    weights: Box<[f64]>,
}

#[derive(Debug)]
pub(super) struct Row {
    runs: Box<[Run]>,
    mass: f64,
}

impl Row {
    fn new(mut entries: Vec<(usize, f64)>) -> Self {
        let total: f64 = entries.iter().map(|&(_, weight)| weight).sum();
        // Discard at most one machine epsilon of the row mass in total.
        let cutoff = total * f64::EPSILON / entries.len().max(1) as f64;
        entries.retain(|&(_, weight)| weight.abs() > cutoff);
        let mass = entries.iter().map(|&(_, weight)| weight).sum();
        let runs = entries
            .chunk_by(|a, b| a.0 + 1 == b.0)
            .map(|chunk| Run {
                start: chunk[0].0,
                weights: chunk.iter().map(|&(_, weight)| weight).collect(),
            })
            .collect();
        Self { runs, mass }
    }

    pub(super) fn span(&self) -> Result<(usize, usize), ResolutionError> {
        let first = self.runs.first().ok_or(ResolutionError::GridRange)?;
        let last = self.runs.last().ok_or(ResolutionError::GridRange)?;
        Ok((first.start, last.start + last.weights.len() - 1))
    }

    pub(super) fn apply(&self, spectrum: &[f64]) -> Result<f64, ResolutionError> {
        if self.mass == 0.0 {
            return Err(ResolutionError::GridRange);
        }
        let mut sum = 0.0;
        for run in &self.runs {
            for (weight, value) in run.weights.iter().zip(&spectrum[run.start..]) {
                sum += weight * value;
            }
        }
        Ok(sum / self.mass)
    }
}

#[derive(Debug)]
pub(super) struct Prepared {
    pub(super) resolution: Resolution,
    energies: Box<[f64]>,
    data_indices: Box<[usize]>,
    pub(super) rows: Box<[Row]>,
}

impl Prepared {
    pub(super) fn new(grid: &WorkingGrid, resolution: &Resolution) -> Self {
        let scale = EnergyScale::nominal(resolution.flight_path_m());
        let rows = if grid.energies.len() < 2 {
            grid.data_indices
                .iter()
                .map(|&i| Row::new(vec![(i, 1.0)]))
                .collect()
        } else if let Resolution::Gaussian(g) = resolution {
            grid.data_indices
                .iter()
                .map(|&i| {
                    let e = grid.energies[i];
                    let t = scale.tof_us(e);
                    let mut entries: Vec<(usize, f64)> = Vec::new();
                    g.kernel(t).energy_intervals(
                        e,
                        -scale.energy_slope(e),
                        &grid.energies,
                        grid.quadratic,
                        |j, p, upper, curvature| {
                            let pair = if grid.quadratic {
                                (j - j % 2).min(grid.energies.len() - 3)
                            } else {
                                j
                            };
                            let first = if grid.quadratic { pair } else { j };
                            let last = if grid.quadratic { pair + 2 } else { j + 1 };
                            let begin = entries.first().map_or(first, |&(i, _)| i);
                            for k in entries.last().map_or(first, |&(i, _)| i + 1)..=last {
                                entries.push((k, 0.));
                            }
                            entries[j - begin].1 += p - upper;
                            entries[j + 1 - begin].1 += upper;
                            if curvature != 0. {
                                let (_, left, right) = grid.curvature_weights(j);
                                entries[pair - begin].1 -= left * curvature;
                                entries[pair + 1 - begin].1 += (left + right) * curvature;
                                entries[pair + 2 - begin].1 -= right * curvature;
                            }
                        },
                    );
                    if entries.is_empty() {
                        entries.push((i, 1.0));
                    }
                    Row::new(entries)
                })
                .collect()
        } else {
            let mut entries = vec![Vec::new(); grid.data_indices.len()];
            resolution.time_weights(grid, |row, index, p| {
                if p > 0.0 {
                    entries[row].push((index, p));
                }
            });
            entries
                .into_iter()
                .map(|mut row| {
                    row.reverse();
                    Row::new(row)
                })
                .collect()
        };
        Self {
            resolution: resolution.clone(),
            energies: grid.energies.clone().into_boxed_slice(),
            data_indices: grid.data_indices.clone().into_boxed_slice(),
            rows,
        }
    }

    pub(super) fn matches(&self, resolution: &Resolution, grid: &WorkingGrid) -> bool {
        let same_kernel = match (&self.resolution, resolution) {
            (Resolution::Gaussian(a), Resolution::Gaussian(b)) => a == b,
            (Resolution::Tabulated(a), Resolution::Tabulated(b)) => Arc::ptr_eq(a, b),
            (Resolution::IkedaCarpenter(a), Resolution::IkedaCarpenter(b)) => Arc::ptr_eq(a, b),
            _ => false,
        };
        same_kernel && *self.energies == grid.energies && *self.data_indices == grid.data_indices
    }

    pub(super) fn apply(&self, spectrum: &[f64]) -> Result<Vec<f64>, ResolutionError> {
        self.rows.iter().map(|row| row.apply(spectrum)).collect()
    }
}

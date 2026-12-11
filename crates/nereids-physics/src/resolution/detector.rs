use super::{FlightTimeGrid, Resolution, ResolutionError, refine_energy_grid};
use nereids_core::units::EnergyScale;

pub struct DetectorQuadrature {
    pub grid: FlightTimeGrid,
    /// Detector-bin weights for each node of the incident spectrum.
    pub response: Vec<Vec<(usize, f64)>>,
}

fn split_times(mut times: Vec<f64>, knots: &[f64]) -> Vec<f64> {
    let (low, high) = (times[0], times[times.len() - 1]);
    times.extend(knots.iter().copied().filter(|t| low < *t && *t < high));
    times.sort_unstable_by(f64::total_cmp);
    times.dedup_by(|a, b| a.to_bits().abs_diff(b.to_bits()) <= 32);
    if times.len() < 2 {
        times.push(high);
    } else {
        *times.last_mut().unwrap() = high;
    }
    times
}

fn refine_times(
    times: &[f64],
    scale: EnergyScale,
    features: &[(f64, f64)],
    level: usize,
    order: usize,
) -> Result<Vec<f64>, ResolutionError> {
    let original: Vec<_> = times.iter().rev().map(|&t| scale.energy_ev(t)).collect();
    Ok(refine_energy_grid(&original, features, level, order)?
        .iter()
        .rev()
        .map(|&e| match original.binary_search_by(|x| x.total_cmp(&e)) {
            Ok(i) => times[times.len() - 1 - i],
            Err(_) => scale.tof_us(e),
        })
        .collect())
}

impl Resolution {
    /// Integrate detector-bin probabilities on a grid of true flight times in microseconds.
    pub fn detector_quadrature(
        &self,
        edges: &[f64],
        source_knots_us: &[f64],
        features: &[(f64, f64)],
        level: usize,
        order: usize,
    ) -> Result<DetectorQuadrature, ResolutionError> {
        if edges.len() < 2 || source_knots_us.iter().any(|t| !t.is_finite()) {
            return Err(ResolutionError::InvalidTime);
        }
        let last = edges[edges.len() - 1];
        let (low, high) = self.detector_flight_bounds(edges[0], last)?;
        if low <= 0. || !high.is_finite() {
            return Err(ResolutionError::GridRange);
        }
        let base = FlightTimeGrid::new(edges, 1, edges[0] - low, high - last)?;
        let times = split_times(base.cell_boundaries().to_vec(), source_knots_us);
        let scale = EnergyScale::nominal(self.flight_path_m());
        if features.is_empty() {
            let boundaries = refine_times(&times, scale, features, level, order)?;
            let grid = FlightTimeGrid::on_boundaries(boundaries, order)?;
            let response = grid
                .nodes()
                .iter()
                .zip(grid.weights())
                .map(|(&t, &w)| {
                    let mut row = Vec::new();
                    self.bin_weights(t, edges, scale, |k, p| row.push((k, w * p)));
                    row
                })
                .collect();
            return Ok(DetectorQuadrature { grid, response });
        }
        let panels = split_times(
            (0..=16)
                .map(|i| {
                    if i == 16 {
                        high
                    } else {
                        (high - low).mul_add(i as f64 / 16., low)
                    }
                })
                .collect(),
            source_knots_us,
        );
        let boundaries = refine_times(&panels, scale, features, level, 4)?;
        let grid = FlightTimeGrid::on_boundaries(boundaries, 4)?;
        let detector_cells = refine_times(&times, scale, &[], level, order)?;
        let integration = FlightTimeGrid::on_boundaries(
            split_times(detector_cells, grid.cell_boundaries()),
            order.max(4),
        )?;
        let response = self.cubic_bin_weights(edges, &grid, &integration, scale);
        Ok(DetectorQuadrature { grid, response })
    }

    fn cubic_bin_weights(
        &self,
        edges: &[f64],
        grid: &FlightTimeGrid,
        integration: &FlightTimeGrid,
        scale: EnergyScale,
    ) -> Vec<Vec<(usize, f64)>> {
        let mut response = Vec::with_capacity(grid.nodes().len());
        let mut quadrature = integration
            .nodes()
            .iter()
            .copied()
            .zip(integration.weights())
            .peekable();
        let mut accumulated = vec![[0.; 4]; edges.len() - 1];
        for (cell, nodes) in grid
            .cell_boundaries()
            .windows(2)
            .zip(grid.nodes().as_chunks::<4>().0)
        {
            let mut first = accumulated.len();
            let mut end = 0;
            while let Some(&(t, &w)) = quadrature.peek() {
                if t >= cell[1] {
                    break;
                }
                quadrature.next();
                // Integrate the four cubic Lagrange basis functions against each detector bin.
                let coefficients: [f64; 4] = std::array::from_fn(|i| {
                    nodes
                        .iter()
                        .enumerate()
                        .filter(|&(j, _)| j != i)
                        .fold(w, |value, (_, x)| value * ((t - x) / (nodes[i] - x)))
                });
                self.bin_weights(t, edges, scale, |k, p| {
                    first = first.min(k);
                    end = end.max(k + 1);
                    for (sum, c) in accumulated[k].iter_mut().zip(coefficients) {
                        *sum += c * p;
                    }
                });
            }
            let mut weights: [Vec<(usize, f64)>; 4] = Default::default();
            for (k, sums) in accumulated.iter_mut().enumerate().take(end).skip(first) {
                for (row, w) in weights.iter_mut().zip(std::mem::take(sums)) {
                    if w != 0. {
                        row.push((k, w));
                    }
                }
            }
            response.extend(weights);
        }
        response
    }

    fn bin_weights(
        &self,
        time: f64,
        edges: &[f64],
        scale: EnergyScale,
        mut add: impl FnMut(usize, f64),
    ) {
        let kernel = self.kernel(time, scale.energy_ev(time));
        let (early, late) = kernel.support();
        let first = edges
            .partition_point(|&t| t <= time + early)
            .saturating_sub(1);
        let end = edges
            .partition_point(|&t| t <= time + late)
            .min(edges.len() - 1);
        for i in first..end {
            let mass = kernel.probability(edges[i] - time, edges[i + 1] - time);
            if mass > 0. {
                add(i, mass);
            }
        }
    }
}

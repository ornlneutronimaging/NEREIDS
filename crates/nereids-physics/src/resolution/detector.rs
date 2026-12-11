use super::{FlightTimeGrid, Resolution, ResolutionError, refine_energy_grid};
use nereids_core::units::EnergyScale;

pub struct DetectorQuadrature {
    pub grid: FlightTimeGrid,
    /// Detector bin and quadrature-weighted detection probability for each true flight-time node.
    pub response: Vec<Vec<(usize, f64)>>,
}

impl Resolution {
    /// Integrate detector-bin probabilities on a grid of true flight times in microseconds.
    pub fn detector_quadrature(
        &self,
        edges: &[f64],
        flux_knots_us: &[f64],
        features: &[(f64, f64)],
        level: usize,
        order: usize,
    ) -> Result<DetectorQuadrature, ResolutionError> {
        if edges.len() < 2 {
            return Err(ResolutionError::InvalidTime);
        }
        let last = edges[edges.len() - 1];
        let (low, high) = self.detector_flight_bounds(edges[0], last)?;
        if low <= 0. || !high.is_finite() {
            return Err(ResolutionError::GridRange);
        }
        let base = FlightTimeGrid::new(edges, 1, edges[0] - low, high - last)?;
        let mut times = base.cell_boundaries().to_vec();
        times.extend(
            flux_knots_us
                .iter()
                .copied()
                .filter(|t| low < *t && *t < high),
        );
        times.sort_unstable_by(f64::total_cmp);
        times.dedup();
        let nominal = EnergyScale::nominal(self.flight_path_m());
        let original: Vec<_> = times.iter().rev().map(|&t| nominal.energy_ev(t)).collect();
        let refined = refine_energy_grid(&original, features, level, order)?;
        let boundaries = refined
            .iter()
            .rev()
            .map(|&e| match original.binary_search_by(|x| x.total_cmp(&e)) {
                Ok(i) => times[times.len() - 1 - i],
                Err(_) => nominal.tof_us(e),
            })
            .collect();
        let grid = FlightTimeGrid::on_boundaries(boundaries, order)?;
        let response = self
            .detector_bin_probabilities(grid.nodes(), edges)?
            .into_iter()
            .zip(grid.weights())
            .map(|(row, w)| {
                row.into_iter()
                    .enumerate()
                    .filter(|(_, p)| *p != 0.)
                    .map(|(k, p)| (k, p * w))
                    .collect()
            })
            .collect();
        Ok(DetectorQuadrature { grid, response })
    }
}

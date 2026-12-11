use super::{EnergyScale, ModelError, Resolution};

use nereids_physics::resolution::DetectorQuadrature;

pub(super) struct BinResponse {
    pub(super) grid: DetectorQuadrature,
    origin: f64,
    pub(super) source_energies: Vec<f64>,
    pub(super) energies: Vec<f64>,
    rows: Vec<Vec<(usize, f64)>>,
}

impl BinResponse {
    pub(super) fn new(
        edges: &[f64],
        flux: Option<&[(f64, f64)]>,
        scale: EnergyScale,
        resolution: &Resolution,
        features: &[(f64, f64)],
        source_breaks: &[f64],
        level: usize,
    ) -> Result<Self, ModelError> {
        let flight: Vec<_> = edges.iter().map(|t| t - scale.t0_us).collect();
        let mut knots: Vec<_> = flux
            .unwrap_or_default()
            .iter()
            .map(|&(t, _)| t - scale.t0_us)
            .collect();
        if !features.is_empty() {
            let nominal = EnergyScale::nominal(scale.flight_path_m);
            knots.extend(source_breaks.iter().map(|&e| nominal.tof_us(e)));
        }
        let q = resolution.detector_quadrature(&flight, &knots, features, level, 4)?;
        Self::from_grid(q, edges.len() - 1, flux, scale)
    }

    pub(super) fn probe(
        &self,
        edges: &[f64],
        flux: Option<&[(f64, f64)]>,
        scale: EnergyScale,
        resolution: &Resolution,
    ) -> Result<Self, ModelError> {
        let flight: Vec<_> = edges.iter().map(|&t| t - scale.t0_us).collect();
        let q = self
            .grid
            .translated_response(resolution, &flight, self.origin - scale.t0_us)?;
        Self::from_grid(q, edges.len() - 1, flux, scale)
    }

    fn from_grid(
        mut q: DetectorQuadrature,
        bins: usize,
        flux: Option<&[(f64, f64)]>,
        scale: EnergyScale,
    ) -> Result<Self, ModelError> {
        let mut rows = vec![Vec::new(); bins];
        let nominal = EnergyScale::nominal(scale.flight_path_m);
        let source_energies = q
            .source_nodes()
            .iter()
            .map(|&t| nominal.energy_ev(t))
            .collect();
        let energies = q
            .grid
            .nodes()
            .iter()
            .map(|&t| nominal.energy_ev(t))
            .collect();
        for (node, (weights, &t)) in std::mem::take(&mut q.response)
            .into_iter()
            .zip(q.grid.nodes())
            .enumerate()
        {
            let value = flux.map_or(1., |f| interpolate(f, t + scale.t0_us));
            for (k, w) in weights {
                rows[k].push((node, w * value));
            }
        }
        for row in &mut rows {
            let mass: f64 = row.iter().map(|(_, w)| w).sum();
            if !mass.is_finite() || mass <= 0. {
                return Err(ModelError::InvalidConfiguration(
                    "detector bin has zero or nonfinite incident flux",
                ));
            }
            for (_, w) in row {
                *w /= mass;
            }
        }
        rows.reverse();
        Ok(Self {
            source_energies,
            energies,
            rows,
            grid: q,
            origin: scale.t0_us,
        })
    }

    pub(super) fn average(&self, spectrum: &[f64]) -> Vec<f64> {
        self.rows
            .iter()
            .map(|row| row.iter().map(|&(i, w)| spectrum[i] * w).sum())
            .collect()
    }
}

fn interpolate(points: &[(f64, f64)], time: f64) -> f64 {
    let i = points.partition_point(|&(t, _)| t < time);
    if i == 0 {
        return points[0].1;
    }
    if i == points.len() {
        return points[i - 1].1;
    }
    let (a, v) = points[i - 1];
    let (b, w) = points[i];
    v + (time - a) / (b - a) * (w - v)
}

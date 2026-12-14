use super::{FlightTimeGrid, Kernel, Resolution, ResolutionError, grid::refine_intervals};
use nereids_core::units::EnergyScale;

const SOURCE_ORDER: usize = 6;

pub struct DetectorQuadrature {
    pub grid: FlightTimeGrid,
    source: Option<FlightTimeGrid>,
    interpolation: Vec<(usize, [f64; SOURCE_ORDER])>,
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
    Ok(refine_intervals(&original, features, level, order, 12.)?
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
        let (low, high) = self.detector_axis_bounds(edges)?;
        if low <= 0. || !high.is_finite() {
            return Err(ResolutionError::GridRange);
        }
        let base = FlightTimeGrid::new(edges, 1, edges[0] - low, high - last)?;
        let times = split_times(base.cell_boundaries().to_vec(), source_knots_us);
        let scale = EnergyScale::nominal(self.flight_path_m());
        if features.is_empty() {
            let boundaries = refine_times(&times, scale, features, level, order)?;
            let grid = FlightTimeGrid::on_boundaries(boundaries, order)?;
            return Ok(DetectorQuadrature::on_grid(self, edges, grid, None));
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
        let boundaries = refine_times(&panels, scale, features, 0, 4)?;
        let fixed = split_times(times, &boundaries);
        let source_cells = if level == 0 {
            boundaries
        } else {
            refine_times(&boundaries, scale, &[], level, SOURCE_ORDER)?
        };
        let grid = FlightTimeGrid::on_boundaries(source_cells, SOURCE_ORDER)?;
        let mut transitions = Vec::new();
        for (i, &edge) in edges.iter().enumerate() {
            let (early, late) = self.kernel(edge, scale.energy_ev(edge)).support();
            let step = (late - early) / 24.;
            let adjacent =
                (edge - edges[i.saturating_sub(1)]).max(edges[(i + 1).min(edges.len() - 1)] - edge);
            if let Self::Gaussian(g) = self {
                let width = g.time_width(edge);
                if g.delta_e_us() == 0. {
                    if width > 0. && width < adjacent {
                        transitions.extend(
                            (-7..=7).map(|j| (edge + f64::from(j) * 0.7 * width, 0.7 * width)),
                        );
                    }
                    continue;
                }
                let decay = g.delta_e_us();
                if decay > width {
                    let onset = edge - early - 7. * width;
                    if width > 0. && width < 2. * adjacent {
                        transitions.extend((-5..=5).map(|i| (onset + f64::from(i) * width, width)));
                    }
                    if decay < 2. * adjacent {
                        for multiple in [1., 2., 3.5, 5.5, 8., 12., 17., 24., 33.] {
                            transitions.push((onset - multiple * decay, decay));
                        }
                    }
                    continue;
                }
            }
            if step > 0. && step < adjacent {
                transitions.extend((0..=24).map(|j| (edge - late + f64::from(j) * step, step)));
            }
        }
        transitions.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let mut knots = Vec::new();
        for (t, step) in transitions {
            let i = fixed.partition_point(|&x| x < t);
            if i > 0
                && i < fixed.len()
                && t - fixed[i - 1] >= 0.6 * step
                && fixed[i] - t >= 0.6 * step
                && knots.last().is_none_or(|&x| t - x >= 0.6 * step)
            {
                knots.push(t);
            }
        }
        let detector_cells = refine_times(&split_times(fixed, &knots), scale, &[], level, order)?;
        let integration = FlightTimeGrid::on_boundaries(detector_cells, order.max(4))?;
        Ok(DetectorQuadrature::on_grid(
            self,
            edges,
            integration,
            Some(grid),
        ))
    }
}
impl Kernel<'_> {
    fn bin_weights(&self, time: f64, edges: &[f64], mut add: impl FnMut(usize, f64)) {
        let (early, late) = self.support();
        let first = edges
            .partition_point(|&t| t <= time + early)
            .saturating_sub(1);
        let end = edges
            .partition_point(|&t| t <= time + late)
            .min(edges.len() - 1);
        let mut survival = None;
        for i in first..end {
            let (lo, hi) = (edges[i] - time, edges[i + 1] - time);
            let mass = match self {
                Self::Gaussian(g) => g.adjacent_probability(lo, hi, &mut survival),
                _ => self.probability(lo, hi),
            };
            if mass > 0. {
                add(i, mass);
            }
        }
    }
}

impl DetectorQuadrature {
    fn on_grid(
        resolution: &Resolution,
        edges: &[f64],
        grid: FlightTimeGrid,
        source: Option<FlightTimeGrid>,
    ) -> Self {
        let scale = EnergyScale::nominal(resolution.flight_path_m());
        let constant = match resolution {
            Resolution::Gaussian(g) if g.delta_l_m() == 0. => Some(Kernel::Gaussian(g.kernel(1.))),
            _ => None,
        };
        let response: Vec<Vec<(usize, f64)>> = grid
            .nodes()
            .iter()
            .zip(grid.weights())
            .map(|(&t, &w)| {
                let mut row = Vec::new();
                let variable;
                let kernel = match &constant {
                    Some(kernel) => kernel,
                    None => {
                        variable = resolution.kernel(t, scale.energy_ev(t));
                        &variable
                    }
                };
                kernel.bin_weights(t, edges, |k, p| row.push((k, w * p)));
                row
            })
            .collect();
        let mut interpolation = Vec::new();
        if let Some(source) = &source {
            let mut cell = 0;
            for &t in grid.nodes() {
                while t >= source.cell_boundaries()[cell + 1] {
                    cell += 1;
                }
                let start = SOURCE_ORDER * cell;
                let nodes = &source.nodes()[start..start + SOURCE_ORDER];
                let coefficients = std::array::from_fn(|i| {
                    nodes
                        .iter()
                        .enumerate()
                        .filter(|&(j, _)| j != i)
                        .fold(1., |w, (_, &x)| w * (t - x) / (nodes[i] - x))
                });
                interpolation.push((start, coefficients));
            }
        }
        Self {
            grid,
            response,
            source,
            interpolation,
        }
    }

    /// Flight times at which to evaluate cross sections before detector integration.
    pub fn source_nodes(&self) -> &[f64] {
        self.source.as_ref().unwrap_or(&self.grid).nodes()
    }

    /// Interpolate cross sections or their temperature derivatives onto integration nodes.
    pub fn interpolate(&self, values: Vec<f64>) -> Result<Vec<f64>, ResolutionError> {
        if values.len() != self.source_nodes().len() {
            return Err(ResolutionError::LengthMismatch);
        }
        if self.source.is_none() {
            return Ok(values);
        }
        Ok(self
            .interpolation
            .iter()
            .map(|&(start, w)| {
                let v = &values[start..start + SOURCE_ORDER];
                w.iter().zip(v).map(|(a, b)| a * b).sum()
            })
            .collect())
    }

    /// Recompute detector probabilities on the same quadrature cells translated by a flight-time offset in microseconds.
    pub fn translated_response(
        &self,
        resolution: &Resolution,
        edges: &[f64],
        shift: f64,
    ) -> Result<Self, ResolutionError> {
        if edges.len() < 2
            || edges.iter().any(|&e| !e.is_finite() || e <= 0.)
            || edges.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(ResolutionError::InvalidTime);
        }
        let grid = self.grid.translated(shift)?;
        let integration = self
            .source
            .as_ref()
            .map(|g| g.translated(shift))
            .transpose()?;
        Ok(Self::on_grid(resolution, edges, grid, integration))
    }
}

use super::{FlightTimeGrid, Kernel, Resolution, ResolutionError, grid::refine_intervals};
use nereids_core::units::EnergyScale;

const SOURCE_ORDER: usize = 6;

pub struct DetectorQuadrature {
    pub grid: FlightTimeGrid,
    pub max_pre_origin_fraction: f64,
    pre_origin_limit: f64,
    pulse: Option<super::pulse_response::PulseResponse>,
    moderator: Option<(std::sync::Arc<super::IkedaCarpenter>, [f64; 2])>,
    bins: usize,
    source: Option<FlightTimeGrid>,
    interpolation: Vec<(usize, [f64; SOURCE_ORDER])>,
    /// Explicit bin weights for each incident node, empty for a compressed moderator response.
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
        self.quadrature(
            edges,
            source_knots_us,
            features,
            level,
            order,
            super::DEFAULT_PRE_ORIGIN_LIMIT,
            false,
            &[],
            self,
        )
    }

    /// Prepare detector integration with a configurable flat-flux pre-origin limit.
    ///
    /// Use `integrate` to apply either explicit bin weights or a compressed moderator response.
    pub fn detector_quadrature_with_limit(
        &self,
        edges: &[f64],
        source_knots_us: &[f64],
        features: &[(f64, f64)],
        level: usize,
        order: usize,
        pre_origin_limit: f64,
    ) -> Result<DetectorQuadrature, ResolutionError> {
        self.quadrature(
            edges,
            source_knots_us,
            features,
            level,
            order,
            pre_origin_limit,
            true,
            &[],
            self,
        )
    }

    /// Prepare a single flight-time layout covering the feasible pulse shapes in a difference stencil.
    #[allow(clippy::too_many_arguments)]
    pub fn stencil_quadrature(
        &self,
        edges: &[f64],
        knots: &[f64],
        features: &[(f64, f64)],
        level: usize,
        order: usize,
        limit: f64,
        probes: &[Resolution],
    ) -> Result<DetectorQuadrature, ResolutionError> {
        self.quadrature(
            edges, knots, features, level, order, limit, true, probes, self,
        )
    }

    /// Evaluate a response on the shared difference-stencil layout.
    #[allow(clippy::too_many_arguments)]
    pub fn stencil_response(
        &self,
        edges: &[f64],
        knots: &[f64],
        features: &[(f64, f64)],
        level: usize,
        order: usize,
        limit: f64,
        probes: &[Resolution],
        response: &Resolution,
    ) -> Result<DetectorQuadrature, ResolutionError> {
        self.quadrature(
            edges, knots, features, level, order, limit, true, probes, response,
        )
    }

    fn stencil_window(
        &self,
        edges: &[f64],
        limit: f64,
        probes: &[Resolution],
    ) -> Result<super::DetectorWindow, ResolutionError> {
        let mut window = self.detector_window(edges, limit)?;
        for probe in probes {
            match probe.detector_window(edges, limit) {
                Ok(next) => {
                    window.bounds.0 = window.bounds.0.min(next.bounds.0);
                    window.bounds.1 = window.bounds.1.max(next.bounds.1);
                }
                Err(ResolutionError::PreOrigin { .. }) => (),
                Err(e) => return Err(e),
            }
        }
        Ok(window)
    }

    #[allow(clippy::too_many_arguments)]
    fn quadrature(
        &self,
        edges: &[f64],
        source_knots_us: &[f64],
        features: &[(f64, f64)],
        level: usize,
        order: usize,
        pre_origin_limit: f64,
        compact: bool,
        probes: &[Resolution],
        response: &Resolution,
    ) -> Result<DetectorQuadrature, ResolutionError> {
        if edges.len() < 2 || source_knots_us.iter().any(|t| !t.is_finite()) {
            return Err(ResolutionError::InvalidTime);
        }
        let last = edges[edges.len() - 1];
        let window = self.stencil_window(edges, pre_origin_limit, probes)?;
        let fraction = if std::ptr::eq(self, response) {
            window.max_pre_origin_fraction
        } else {
            response
                .detector_window(edges, pre_origin_limit)?
                .max_pre_origin_fraction
        };
        let (low, high) = window.bounds;
        if low <= 0. || !high.is_finite() {
            return Err(ResolutionError::GridRange);
        }
        let base = FlightTimeGrid::new(edges, 1, edges[0] - low, high - last)?;
        let times = split_times(base.cell_boundaries().to_vec(), source_knots_us);
        let scale = EnergyScale::nominal(self.flight_path_m());
        if features.is_empty() {
            let boundaries = refine_times(&times, scale, features, level, order)?;
            let grid = FlightTimeGrid::on_boundaries(boundaries, order)?;
            return Ok(DetectorQuadrature::on_grid(
                response,
                edges,
                grid,
                None,
                fraction,
                pre_origin_limit,
                compact,
            ));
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
            response,
            edges,
            integration,
            Some(grid),
            fraction,
            pre_origin_limit,
            compact,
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
        for i in first..end {
            let mass = self.probability(edges[i] - time, edges[i + 1] - time);
            if mass > 0. {
                add(i, mass);
            }
        }
    }
}

impl DetectorQuadrature {
    pub(super) fn on_grid(
        resolution: &Resolution,
        edges: &[f64],
        grid: FlightTimeGrid,
        source: Option<FlightTimeGrid>,
        max_pre_origin_fraction: f64,
        pre_origin_limit: f64,
        compact: bool,
    ) -> Self {
        let scale = EnergyScale::nominal(resolution.flight_path_m());
        let constant = match resolution {
            Resolution::Gaussian(g) if g.delta_l_m() == 0. => Some(Kernel::Gaussian(g.kernel(1.))),
            _ => None,
        };
        let pulse = match resolution {
            Resolution::IkedaCarpenter(ic) if compact => {
                super::pulse_response::PulseResponse::new(ic, edges, &grid)
            }
            _ => None,
        };
        let response = if pulse.is_some() {
            Vec::new()
        } else {
            grid.nodes()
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
                .collect()
        };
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
            max_pre_origin_fraction,
            pre_origin_limit,
            pulse,
            moderator: match resolution {
                Resolution::IkedaCarpenter(pulse) => {
                    Some((pulse.clone(), [edges[0], edges[edges.len() - 1]]))
                }
                _ => None,
            },
            bins: edges.len() - 1,
            response,
            source,
            interpolation,
        }
    }

    /// Returns the first receiving bin for a node with sufficient moderator mass in the run.
    pub fn first_receiving_bin(&self, node: usize) -> Option<usize> {
        if let Some((pulse, span)) = &self.moderator {
            let time = *self.grid.nodes().get(node)?;
            let energy = EnergyScale::nominal(pulse.flight_path_m()).energy_ev(time);
            let mass = pulse
                .kernel(energy)
                .probability(span[0] - time, span[1] - time);
            if mass < self.pre_origin_limit {
                return None;
            }
        }
        match &self.pulse {
            Some(pulse) => pulse.first_bin(node),
            None => self.response.get(node)?.first().map(|&(bin, _)| bin),
        }
    }

    /// Integrate incident values at the quadrature nodes into detector bins.
    pub fn integrate(&self, values: &[f64]) -> Result<Vec<f64>, ResolutionError> {
        if values.len() != self.grid.nodes().len() {
            return Err(ResolutionError::LengthMismatch);
        }
        if let Some(pulse) = &self.pulse {
            return Ok(pulse.apply(values));
        }
        let mut bins = vec![0.; self.bins];
        for (&v, row) in values.iter().zip(&self.response) {
            for &(i, w) in row {
                bins[i] += w * v;
            }
        }
        Ok(bins)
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
        Ok(Self::on_grid(
            resolution,
            edges,
            grid,
            integration,
            resolution
                .detector_window(edges, self.pre_origin_limit)?
                .max_pre_origin_fraction,
            self.pre_origin_limit,
            self.pulse.is_some(),
        ))
    }
}

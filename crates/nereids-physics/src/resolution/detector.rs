use super::{
    EvaluationEnd, FlightTimeGrid, Kernel, Resolution, ResolutionError, grid::refine_intervals,
};
use nereids_core::units::EnergyScale;

const SOURCE_ORDER: usize = 6;
pub(super) const MAX_RESPONSE_BYTES: usize = 256 * 1024 * 1024;

struct Omission {
    mask: Vec<f64>,
    first_bins: Vec<Option<usize>>,
    source_span: std::ops::Range<usize>,
}

pub struct DetectorQuadrature {
    pub grid: FlightTimeGrid,
    /// Initial omitted fraction or pre-origin bound for a translated counts layout.
    pub max_pre_origin_fraction: f64,
    pre_origin_limit: f64,
    scale: EnergyScale,
    end: Option<EvaluationEnd>,
    pulse: Option<super::pulse_response::PulseResponse>,
    omitted: Option<std::sync::Arc<Omission>>,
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
            None,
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
            None,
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
            edges, knots, features, level, order, limit, true, probes, None,
        )
    }

    /// Select the counts integration layout for a solve at the given starting response.
    pub fn stencil_response(
        &self,
        edges: &[f64],
        knots: &[f64],
        features: &[(f64, f64)],
        level: usize,
        order: usize,
        limit: f64,
    ) -> Result<DetectorQuadrature, ResolutionError> {
        self.sample_quadrature(edges, knots, features, level, order, limit, None, None)
    }

    /// Integrate the sample and incident beam on their common supported time interval.
    ///
    /// Supply a transmission stencil or None for the counts layout.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_quadrature(
        &self,
        edges: &[f64],
        knots: &[f64],
        features: &[(f64, f64)],
        level: usize,
        order: usize,
        limit: f64,
        probes: Option<&[Resolution]>,
        end: Option<EvaluationEnd>,
    ) -> Result<DetectorQuadrature, ResolutionError> {
        let select = probes.is_none() && matches!(self, Self::IkedaCarpenter(_));
        let mut fractions = Vec::new();
        let window = if select {
            self.window(edges, limit, Some(&mut fractions), end)?
        } else {
            self.stencil_window(edges, limit, probes.unwrap_or_default(), end)?
        };
        let mut q = self.quadrature(
            edges,
            knots,
            features,
            level,
            order,
            limit,
            true,
            &[],
            Some((window, select || window.max_pre_origin_fraction > 0.)),
        )?;
        q.end = end;
        if select {
            q.select_nodes(self, edges, &fractions)?;
        }
        Ok(q)
    }

    fn stencil_window(
        &self,
        edges: &[f64],
        limit: f64,
        probes: &[Resolution],
        end: Option<EvaluationEnd>,
    ) -> Result<super::DetectorWindow, ResolutionError> {
        let mut window = self.sample_window(edges, limit, end)?;
        for probe in probes {
            match probe.sample_window(edges, limit, end) {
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
        prepared: Option<(super::DetectorWindow, bool)>,
    ) -> Result<DetectorQuadrature, ResolutionError> {
        if edges.len() < 2 || source_knots_us.iter().any(|t| !t.is_finite()) {
            return Err(ResolutionError::InvalidTime);
        }
        let last = edges[edges.len() - 1];
        let (window, split) = match prepared {
            Some(pair) => pair,
            None => (
                self.stencil_window(edges, pre_origin_limit, probes, None)?,
                false,
            ),
        };
        let fraction = window.max_pre_origin_fraction;
        let (low, high) = window.bounds;
        if low <= EnergyScale::nominal(self.flight_path_m()).light_time_us() || !high.is_finite() {
            return Err(ResolutionError::GridRange);
        }
        let base = FlightTimeGrid::new(edges, 1, edges[0] - low, high - last)?;
        let mut times = split_times(base.cell_boundaries().to_vec(), source_knots_us);
        let scale = EnergyScale::nominal(self.flight_path_m());
        if let Self::IkedaCarpenter(ic) = self {
            let mut knots = Vec::new();
            for (i, &edge) in edges.iter().enumerate() {
                let width = if i == 0 {
                    edges[1] - edge
                } else {
                    edge - edges[i - 1]
                };
                let alpha = ic.params().alpha.eval(ic.energy(scale.energy_ev(edge)));
                if alpha * width > 8. {
                    knots.extend((1..=32).map(|j| edge - f64::from(j) / alpha));
                }
            }
            if !knots.is_empty() {
                times = split_times(times, &knots);
            }
        }
        if features.is_empty() {
            let boundaries = refine_times(&times, scale, features, level, order)?;
            let grid = FlightTimeGrid::on_boundaries(boundaries, order)?;
            return DetectorQuadrature::on_grid(
                self,
                edges,
                grid,
                None,
                fraction,
                pre_origin_limit,
                compact,
            );
        }
        let mut panels = split_times(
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
        if split {
            panels = split_times(panels, &[edges[0]]);
        }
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
        DetectorQuadrature::on_grid(
            self,
            edges,
            integration,
            Some(grid),
            fraction,
            pre_origin_limit,
            compact,
        )
    }
}
impl Kernel<'_> {
    fn bin_range(&self, time: f64, edges: &[f64]) -> std::ops::Range<usize> {
        let (early, late) = self.support();
        let first = edges
            .partition_point(|&t| t <= time + early)
            .saturating_sub(1);
        let end = edges
            .partition_point(|&t| t <= time + late)
            .min(edges.len() - 1);
        first..end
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
    ) -> Result<Self, ResolutionError> {
        let scale = EnergyScale::nominal(resolution.flight_path_m());
        if grid.nodes()[0] <= scale.light_time_us()
            || source
                .as_ref()
                .is_some_and(|g| g.nodes()[0] <= scale.light_time_us())
        {
            return Err(ResolutionError::InvalidTime);
        }
        let constant = match resolution {
            Resolution::Gaussian(g) if g.delta_l_m() == 0. => Some(Kernel::Gaussian(g.kernel(1.))),
            _ => None,
        };
        let pulse = match resolution {
            Resolution::IkedaCarpenter(ic) if compact => {
                super::pulse_response::PulseResponse::new(ic, edges, &grid)?
            }
            _ => None,
        };
        let mut response = Vec::new();
        if pulse.is_none() {
            let kernel_at = |t: f64| resolution.kernel(t, scale.energy_ev(t));
            let moderator = matches!(resolution, Resolution::IkedaCarpenter(_));
            if moderator {
                let entry = size_of::<(usize, f64)>();
                let capacity = MAX_RESPONSE_BYTES / entry;
                let fits = grid.nodes().iter().try_fold(capacity, |left, &t| {
                    left.checked_sub(kernel_at(t).bin_range(t, edges).len())
                });
                if fits.is_none() {
                    let mut entries = grid.nodes().iter().flat_map(|&t| {
                        let kernel = kernel_at(t);
                        kernel.bin_range(t, edges).filter(move |&i| {
                            kernel.probability(edges[i] - t, edges[i + 1] - t) > 0.
                        })
                    });
                    if entries.nth(capacity).is_some() {
                        return Err(ResolutionError::ResponseSize {
                            needed: (capacity + 1) * entry,
                            limit: MAX_RESPONSE_BYTES,
                        });
                    }
                }
            }
            let mut scratch = Vec::new();
            response
                .try_reserve_exact(grid.nodes().len())
                .map_err(|_| ResolutionError::GridRange)?;
            for (&t, &w) in grid.nodes().iter().zip(grid.weights()) {
                let variable;
                let kernel = match &constant {
                    Some(k) => k,
                    None => {
                        variable = kernel_at(t);
                        &variable
                    }
                };
                scratch.clear();
                let mut survival = None;
                for i in kernel.bin_range(t, edges) {
                    let (lo, hi) = (edges[i] - t, edges[i + 1] - t);
                    let mass = match kernel {
                        Kernel::Gaussian(g) => g.adjacent_probability(lo, hi, &mut survival),
                        _ => kernel.probability(lo, hi),
                    };
                    if mass > 0. {
                        scratch.push((i, w * mass));
                    }
                }
                if !moderator {
                    response.push(std::mem::take(&mut scratch));
                    continue;
                }
                let mut row = Vec::new();
                row.try_reserve_exact(scratch.len())
                    .map_err(|_| ResolutionError::GridRange)?;
                row.extend_from_slice(&scratch);
                response.push(row);
            }
        }
        let mut interpolation = Vec::new();
        if let Some(source) = &source {
            let mut cell = 0;
            for &t in grid.nodes() {
                while t >= source.cell_boundaries()[cell + 1] {
                    cell += 1;
                }
                let start = SOURCE_ORDER * cell;
                let nodes = &source.nodes()[start..start + SOURCE_ORDER];
                let mut coefficients = [1.; SOURCE_ORDER];
                for i in 0..SOURCE_ORDER {
                    let mut w = 1.;
                    for j in 0..SOURCE_ORDER {
                        if i != j {
                            w = w * (t - nodes[j]) / (nodes[i] - nodes[j]);
                        }
                    }
                    coefficients[i] = w;
                }
                interpolation.push((start, coefficients));
            }
        }
        let q = Self {
            grid,
            max_pre_origin_fraction,
            pre_origin_limit,
            scale,
            end: None,
            pulse,
            omitted: None,
            bins: edges.len() - 1,
            response,
            source,
            interpolation,
        };
        resolution.check_detector(&q, scale)?;
        Ok(q)
    }

    fn omitted_fraction(
        &self,
        edges: &[f64],
        origin: &[f64],
        omitted: &[f64],
    ) -> Result<f64, ResolutionError> {
        Ok(self
            .integrate(omitted)?
            .iter()
            .zip(edges.windows(2))
            .zip(origin)
            .map(|((&mass, e), p)| p + mass / (e[1] - e[0]))
            .fold(0., f64::max))
    }

    fn select_nodes(
        &mut self,
        start: &Resolution,
        edges: &[f64],
        origin: &[f64],
    ) -> Result<(), ResolutionError> {
        let budget = 0.5 * self.pre_origin_limit;
        let mut order: Vec<_> = self
            .grid
            .nodes()
            .iter()
            .zip(self.grid.weights())
            .enumerate()
            .map(|(i, (&t, &w))| {
                let mass = w * start
                    .kernel(t, EnergyScale::nominal(start.flight_path_m()).energy_ev(t))
                    .probability(edges[0] - t, edges[self.bins] - t);
                (i, mass)
            })
            .collect();
        order.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        let mut omitted = vec![0.; order.len()];
        let mut low = 0;
        let mut high = order.len() + 1;
        let mut count = 0;
        // Search prefixes with the same bin integral used for predictions.
        while high - low > 1 {
            let mid = (low + high) / 2;
            for &(i, _) in &order[mid.min(count)..mid.max(count)] {
                omitted[i] = if mid > count { 1. } else { 0. };
            }
            count = mid;
            let fraction = self.omitted_fraction(edges, origin, &omitted)?;
            if fraction <= budget {
                low = mid;
                self.max_pre_origin_fraction = fraction;
            } else {
                high = mid;
            }
        }
        if count > low {
            omitted[order[low].0] = 0.;
        }
        let first_bins = omitted
            .iter_mut()
            .enumerate()
            .map(|(i, drop)| {
                if *drop != 0. {
                    return None;
                }
                let bin = self.first_receiving_bin(i);
                if bin.is_none() {
                    *drop = 1.;
                }
                bin
            })
            .collect();
        let source_span = if self.source.is_some() {
            let mut active = self
                .interpolation
                .iter()
                .zip(&omitted)
                .filter_map(|(&(start, _), &drop)| (drop == 0.).then_some(start));
            let first = active.next().ok_or(ResolutionError::GridRange)?;
            first..(active.next_back().unwrap_or(first) + SOURCE_ORDER)
        } else {
            0..self.grid.nodes().len()
        };
        self.omitted = Some(std::sync::Arc::new(Omission {
            source_span,
            mask: omitted,
            first_bins,
        }));
        Ok(())
    }

    /// Can the upper Doppler tail move the first integration boundary?
    pub fn temperature_sensitive(
        &self,
        plan: &crate::xs::CrossSectionPlan<'_>,
        temperature: f64,
    ) -> bool {
        let top = plan.gaps.last().unwrap().0;
        let u = crate::doppler::doppler_width(1., plan.material.awr, temperature)
            .unwrap_or(f64::INFINITY)
            / 2.;
        let first = self.grid.cell_boundaries()[0];
        top <= self.scale.energy_ev(first).sqrt() * (1. + 32. * f64::EPSILON) + 12. * u
    }

    /// Returns the first receiving bin of a retained incident node.
    pub fn first_receiving_bin(&self, node: usize) -> Option<usize> {
        if let Some(layout) = &self.omitted {
            return *layout.first_bins.get(node)?;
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
        let nodes = self.source.as_ref().unwrap_or(&self.grid).nodes();
        self.omitted
            .as_ref()
            .map_or(nodes, |layout| &nodes[layout.source_span.clone()])
    }

    /// Interpolate cross sections or their temperature derivatives onto integration nodes.
    pub fn interpolate(&self, values: Vec<f64>) -> Result<Vec<f64>, ResolutionError> {
        if values.len() != self.source_nodes().len() {
            return Err(ResolutionError::LengthMismatch);
        }
        if self.source.is_none() {
            return Ok(values);
        }
        let offset = self
            .omitted
            .as_ref()
            .map_or(0, |layout| layout.source_span.start);
        Ok(self
            .interpolation
            .iter()
            .map(|&(start, w)| {
                if start < offset || start >= offset + values.len() {
                    return 0.;
                }
                let start = start - offset;
                let v = &values[start..start + SOURCE_ORDER];
                w.iter().zip(v).map(|(a, b)| a * b).sum()
            })
            .collect())
    }

    /// Largest omitted bin fraction at the fitted response, including mass outside the held grid.
    pub fn final_omission(
        &self,
        resolution: &Resolution,
        edges: &[f64],
    ) -> Result<f64, ResolutionError> {
        let Some(layout) = &self.omitted else {
            return Ok(self.max_pre_origin_fraction);
        };
        let Resolution::IkedaCarpenter(ic) = resolution else {
            return Err(ResolutionError::InvalidTime);
        };
        if edges.len() != self.bins + 1 {
            return Err(ResolutionError::LengthMismatch);
        }
        let mut origin = Vec::new();
        let window =
            resolution.window(edges, self.pre_origin_limit, Some(&mut origin), self.end)?;
        let boundaries = self.grid.cell_boundaries();
        let (low, high) = window.bounds;
        let left = boundaries[0];
        let right = boundaries[boundaries.len() - 1];
        if low < left || high > right {
            let rule = FlightTimeGrid::on_boundaries(vec![0., 1.], 12)?;
            let scale = EnergyScale::nominal(resolution.flight_path_m());
            for (anchor, span, sign) in [(left, left - low, -1.), (right, high - right, 1.)] {
                let mut offset = 0.;
                let alpha = ic.params().alpha.eval(ic.energy(scale.energy_ev(anchor)));
                let mut width = (edges[1] - edges[0]).min(1. / alpha);
                if sign > 0. && span > 0. {
                    width = span / 16.;
                }
                while offset < span {
                    let end = (offset + width).min(span);
                    for (&x, &w) in rule.nodes().iter().zip(rule.weights()) {
                        let t = anchor + sign * (end - offset).mul_add(x, offset);
                        let k = resolution.kernel(t, scale.energy_ev(t));
                        for j in k.bin_range(t, edges) {
                            origin[j] +=
                                w * (end - offset) * k.probability(edges[j] - t, edges[j + 1] - t)
                                    / (edges[j + 1] - edges[j]);
                        }
                    }
                    offset = end;
                    width *= 2.;
                }
            }
        }

        self.omitted_fraction(edges, &origin, &layout.mask)
    }

    /// Recompute detector probabilities on the same quadrature cells translated by a flight-time offset in microseconds.
    pub fn translated_response(
        &self,
        resolution: &Resolution,
        edges: &[f64],
        shift: f64,
    ) -> Result<Self, ResolutionError> {
        self.translated_sample(resolution, edges, shift, self.end)
    }

    /// Move the early margin with the upper evaluation limit while keeping detector cells aligned.
    pub fn translated_sample(
        &self,
        resolution: &Resolution,
        edges: &[f64],
        shift: f64,
        end: Option<EvaluationEnd>,
    ) -> Result<Self, ResolutionError> {
        let scale = EnergyScale::nominal(resolution.flight_path_m());
        let light = scale.light_time_us();
        let old = self.scale.light_time_us();
        let old_floor = self
            .end
            .map_or(old, |e| self.scale.tof_us(e.usable_ev).max(old));
        if edges.len() < 2
            || edges.iter().any(|&e| !e.is_finite() || e <= light)
            || edges.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(ResolutionError::InvalidTime);
        }
        let floor = super::earliest_time(scale, edges, end)?;
        if let Some(layout) = &self.omitted {
            let Resolution::IkedaCarpenter(_) = resolution else {
                return Err(ResolutionError::InvalidTime);
            };
            if edges.len() != self.bins + 1 || !shift.is_finite() || edges[0] - shift <= old_floor {
                return Err(ResolutionError::InvalidTime);
            }
            // The first edge bounds every bin average because survival is decreasing.
            let mut bound = resolution
                .kernel(light, f64::MAX)
                .probability(edges[0] - floor, f64::INFINITY);
            if bound > self.pre_origin_limit
                || matches!(resolution,Resolution::IkedaCarpenter(ic) if end.is_some_and(|e|e.usable_ev < *ic.ref_energies().last().unwrap()))
            {
                bound = resolution
                    .window(
                        &edges[..2],
                        self.pre_origin_limit,
                        Some(&mut Vec::new()),
                        end,
                    )?
                    .max_pre_origin_fraction;
            }
            let move_grid =
                |g: &FlightTimeGrid| g.reanchored(edges[0] - shift, shift, old_floor, floor);
            let mut q = Self::on_grid(
                resolution,
                edges,
                move_grid(&self.grid),
                self.source.as_ref().map(move_grid),
                bound,
                self.pre_origin_limit,
                true,
            )?;
            q.omitted = Some(layout.clone());
            q.end = end;
            return Ok(q);
        }
        let move_grid = |g: &FlightTimeGrid| {
            if end.is_some()
                && (self.grid.cell_boundaries()[0] + shift <= floor
                    || self.grid.cell_boundaries()[0] <= old_floor.next_up())
            {
                Ok(g.reanchored(edges[0] - shift, shift, old_floor, floor))
            } else {
                g.translated(shift)
            }
        };
        let mut q = Self::on_grid(
            resolution,
            edges,
            move_grid(&self.grid)?,
            self.source.as_ref().map(move_grid).transpose()?,
            resolution
                .sample_window(edges, self.pre_origin_limit, end)?
                .max_pre_origin_fraction,
            self.pre_origin_limit,
            self.pulse.is_some(),
        )?;
        q.end = end;
        Ok(q)
    }
}

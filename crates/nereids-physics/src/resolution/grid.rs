use super::prepared::Prepared;
use super::{Resolution, ResolutionError};
use nereids_core::units::EnergyScale;
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct WorkingGrid {
    pub energies: Vec<f64>,
    pub data_indices: Vec<usize>,
    pub(super) prepared: Option<Arc<Prepared>>,
    pub(super) quadratic: bool,
}

impl WorkingGrid {
    pub(super) fn curvature_weights(&self, j: usize) -> (usize, f64, f64) {
        let k = (j - j % 2).min(self.energies.len() - 3);
        let a = self.energies[k + 1] - self.energies[k];
        let b = self.energies[k + 2] - self.energies[k + 1];
        let h = self.energies[j + 1] - self.energies[j];
        if a.min(b) < f64::EPSILON.sqrt() * a.max(b) {
            return (k, 0., 0.);
        }
        let scale = 2. * h / (a + b);
        (k, scale * (h / a), scale * (h / b))
    }
    pub fn identity(energies: &[f64]) -> Self {
        Self {
            energies: energies.to_vec(),
            prepared: None,
            quadratic: false,
            data_indices: (0..energies.len()).collect(),
        }
    }
    pub fn is_identity(&self) -> bool {
        self.data_indices.len() == self.energies.len()
            && self.data_indices.iter().copied().eq(0..self.energies.len())
    }
    pub fn extract(&self, values: &[f64]) -> Vec<f64> {
        self.data_indices.iter().map(|&i| values[i]).collect()
    }

    /// Refine quadrature nodes around resonance centres and widths in eV.
    pub fn sample_resonances(&mut self, lines: &[(f64, f64)]) {
        if self.is_identity() || self.energies.len() < 2 {
            return;
        }
        let base = &self.energies;
        let maximum_gap = base.windows(2).map(|e| e[1] - e[0]).fold(0.0, f64::max);
        let mut extra = Vec::new();
        for &(center, width) in lines {
            if !width.is_finite()
                || width <= 0.0
                || center < base[0]
                || center > base[base.len() - 1]
            {
                continue;
            }
            for sign in [-1.0, 1.0] {
                let mut distance = 0.0;
                loop {
                    let energy = center + sign * distance;
                    let step = (width + distance) / 16.0;
                    if step <= 0.0
                        || step >= maximum_gap
                        || energy < base[0]
                        || energy > base[base.len() - 1]
                    {
                        break;
                    }
                    let j = base.partition_point(|&e| e < energy);
                    if j > 0
                        && j < base.len()
                        && base[j] - base[j - 1] > step
                        && (energy - base[j - 1]).min(base[j] - energy) > 0.1 * step
                    {
                        extra.push(energy);
                    }
                    distance += step;
                }
            }
        }
        self.insert_breaks(&extra);
    }

    /// Include interior tabulation knots on a nontrivial convolution grid.
    pub fn insert_breaks(&mut self, knots: &[f64]) {
        if self.is_identity() || self.energies.len() < 2 {
            return;
        }
        let lo = self.energies[0];
        let hi = self.energies[self.energies.len() - 1];
        let extra = knots
            .iter()
            .copied()
            .filter(|&e| e > lo && e < hi)
            .collect::<Vec<_>>();
        if !extra.is_empty() {
            let data = self.extract(&self.energies);
            self.quadratic = false;
            self.energies.extend(extra);
            self.energies.sort_unstable_by(f64::total_cmp);
            self.energies.dedup();
            self.data_indices = data
                .iter()
                .map(|e| self.energies.partition_point(|v| v < e))
                .collect();
            if let Some(previous) = self.prepared.take() {
                self.prepared = Some(Arc::new(Prepared::new(self, &previous.resolution)));
            }
        }
    }

    /// Extend sampled data with constant endpoint values.
    fn extend_nearest(&self, values: &[f64]) -> Result<Vec<f64>, ResolutionError> {
        if values.len() != self.data_indices.len()
            || self.data_indices.iter().any(|&i| i >= self.energies.len())
            || self.data_indices.windows(2).any(|i| i[0] >= i[1])
        {
            return Err(ResolutionError::LengthMismatch);
        }
        if values.is_empty() {
            return Ok(vec![]);
        }
        let mut out = vec![values[0]; self.energies.len()];
        for (index, &value) in self.data_indices.iter().zip(values) {
            out[*index] = value;
        }
        for (indices, ends) in self.data_indices.windows(2).zip(values.windows(2)) {
            let (a, b) = (indices[0], indices[1]);
            for i in a + 1..b {
                let f =
                    (self.energies[i] - self.energies[a]) / (self.energies[b] - self.energies[a]);
                out[i] = ends[0] + f * (ends[1] - ends[0]);
            }
        }
        out[*self.data_indices.last().unwrap()..].fill(*values.last().unwrap());
        Ok(out)
    }
}

pub fn refine_energy_grid(
    edges: &[f64],
    features: &[(f64, f64)],
    level: usize,
    nodes_per_cell: usize,
) -> Result<Vec<f64>, ResolutionError> {
    // Eight cubic samples per width keep the 296 K bin-integral bias below 0.001 K.
    refine_intervals(edges, features, level, nodes_per_cell, 8.)
}

pub(super) fn refine_intervals(
    edges: &[f64],
    features: &[(f64, f64)],
    level: usize,
    nodes_per_cell: usize,
    intervals_per_width: f64,
) -> Result<Vec<f64>, ResolutionError> {
    if nodes_per_cell == 0
        || edges.is_empty()
        || edges.iter().any(|&e| !e.is_finite() || e <= 0.0)
        || edges.windows(2).any(|e| e[0] >= e[1])
        || features
            .iter()
            .any(|&(c, w)| !c.is_finite() || !w.is_finite() || w < 0.0)
    {
        return Err(ResolutionError::GridRange);
    }
    let divisions = 1usize
        .checked_shl(u32::try_from(level).map_err(|_| ResolutionError::GridRange)?)
        .ok_or(ResolutionError::GridRange)?;
    let gauss_gap = std::f64::consts::FRAC_PI_2 / nodes_per_cell as f64;
    let mut out = vec![edges[0]];
    let mut right = Vec::new();
    for pair in edges.windows(2) {
        right.push(pair[1]);
        let mut a = pair[0];
        while let Some(b) = right.pop() {
            let gap = (b - a) * (gauss_gap * (b / a)).min(1.);
            let fine = features.iter().any(|&(c, w)| {
                let distance = (a - c).max(c - b).max(0.);
                w > 0. && gap * intervals_per_width > w.max(distance)
            });
            if fine {
                let mid = a.midpoint(b);
                if mid == a || mid == b {
                    return Err(ResolutionError::GridRange);
                }
                right.push(b);
                right.push(mid);
            } else {
                if divisions > 1_000_000usize.saturating_sub(out.len()) {
                    return Err(ResolutionError::GridNotConverged { level });
                }
                for k in 1..divisions {
                    let e = (b - a).mul_add(k as f64 / divisions as f64, a);
                    if e <= *out.last().unwrap() || e >= b {
                        return Err(ResolutionError::GridRange);
                    }
                    out.push(e);
                }
                out.push(b);
                a = b;
            }
        }
    }
    Ok(out)
}

pub fn working_grid(
    energies: &[f64],
    resolution: &Resolution,
    features: &[(f64, f64)],
    level: usize,
) -> Result<WorkingGrid, ResolutionError> {
    if energies.iter().any(|e| !e.is_finite() || *e <= 0.0)
        || energies.windows(2).any(|e| e[1] <= e[0])
    {
        return Err(ResolutionError::UnsortedEnergies);
    }
    let point = matches!(resolution, Resolution::Gaussian(g)
        if g.delta_t_us() == 0. && g.delta_l_m() == 0. && g.delta_e_us() == 0.);
    if energies.is_empty() || point {
        return Ok(WorkingGrid::identity(energies));
    }
    let scale = EnergyScale::nominal(resolution.flight_path_m());
    let last = energies.len() - 1;
    let earliest = scale.tof_us(energies[last]);
    let latest = scale.tof_us(energies[0]);
    let (lo, hi) = resolution.flight_bounds(earliest, latest)?;
    let emin = if hi == f64::INFINITY {
        0.0
    } else if hi == latest {
        energies[0]
    } else {
        scale.energy_ev(hi)
    };
    let low_extent = (energies[0] - emin).max(0.0);
    let lo = lo.max(scale.light_time_us());
    let high_extent = (earliest - lo).max(0.0);
    let low_step = if last == 0 {
        low_extent.max(energies[0] * 1e-6) / 64.0
    } else {
        energies[1] - energies[0]
    };
    let high_step = if last == 0 {
        high_extent.max(earliest * 1e-6) / 64.0
    } else {
        scale.tof_us(energies[last - 1]) - earliest
    };
    let nlow = (low_extent / low_step).ceil();
    let nhigh = (high_extent / high_step).ceil();
    if !nlow.is_finite() || !nhigh.is_finite() || nlow + nhigh > 1_000_000.0 {
        return Err(ResolutionError::GridRange);
    }
    let mut work = Vec::new();
    for i in (1..=nlow as usize).rev() {
        let steps = if emin == 0.0 { nlow + 0.5 } else { nlow };
        work.push(energies[0] - low_extent * (i as f64 / steps));
    }
    let start = work.len();
    work.extend_from_slice(energies);
    for i in 1..=nhigh as usize {
        let steps = if lo == scale.light_time_us() {
            nhigh + 0.5
        } else {
            nhigh
        };
        work.push(scale.energy_ev(earliest - (earliest - lo) * (i as f64 / steps)));
    }
    if work.iter().any(|e| !e.is_finite() || *e <= 0.0) || work.windows(2).any(|e| e[1] <= e[0]) {
        return Err(ResolutionError::GridRange);
    }
    let mut grid = WorkingGrid {
        prepared: None,
        energies: work,
        quadratic: false,
        data_indices: (start..start + energies.len()).collect(),
    };
    if (level > 0 || !features.is_empty()) && (low_extent > 0.0 || high_extent > 0.0) {
        grid.quadratic = matches!(resolution, Resolution::Gaussian(_));
        // Sixteen quadratic intervals per width keep the 296 K point bias below 0.005 K.
        grid.energies = refine_intervals(&grid.energies, features, level, 1, 16.)?;
        grid.quadratic &= grid.energies.len() >= 3;
        grid.data_indices = energies
            .iter()
            .map(|e| grid.energies.partition_point(|x| x < e))
            .collect();
    }
    grid.prepared = Some(Arc::new(Prepared::new(&grid, resolution)));
    Ok(grid)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpectrumEnds {
    Supported,
    Nearest,
}

pub struct SampledSpectrum {
    pub values: Vec<f64>,
    pub unsupported_points: usize,
    pub extensions: Vec<nereids_core::records::TableExtension>,
}

impl Resolution {
    /// Broaden a sampled spectrum, marking unsupported values with NaN or holding its endpoints.
    pub fn broaden_sampled(
        &self,
        energies: &[f64],
        values: &[f64],
        ends: SpectrumEnds,
    ) -> Result<SampledSpectrum, ResolutionError> {
        let mut response = self.clone();
        if response
            .coverage()
            .is_some_and(super::KernelCoverage::allows_nearest)
        {
            response.set_coverage(super::KernelCoverage::nearest());
        }
        let grid = working_grid(energies, &response, &[], 0)?;
        let spectrum = grid.extend_nearest(values)?;
        let mut result = SampledSpectrum {
            values: Vec::with_capacity(values.len()),
            unsupported_points: 0,
            extensions: vec![],
        };
        let Some(prepared) = &grid.prepared else {
            result.values = spectrum;
            return Ok(result);
        };
        let first = grid.data_indices[0];
        let last = grid.data_indices[values.len() - 1];
        let mut low = first;
        let mut high = last;
        for row in &prepared.rows {
            let (start, end) = row.span()?;
            if start < first || end > last {
                result.unsupported_points += 1;
                if ends == SpectrumEnds::Supported {
                    result.values.push(f64::NAN);
                    continue;
                }
                low = low.min(start);
                high = high.max(end);
            }
            result.values.push(row.apply(&spectrum)?);
        }
        response.check_range(grid.energies[low], grid.energies[high])?;
        if let Some(coverage) = response.coverage() {
            result.extensions = coverage.extensions();
        }
        let padding = super::KernelCoverage::nearest();
        padding.check(
            "sampled spectrum",
            energies,
            grid.energies[low],
            grid.energies[high],
        )?;
        result.extensions.extend(padding.extensions());
        Ok(result)
    }
}

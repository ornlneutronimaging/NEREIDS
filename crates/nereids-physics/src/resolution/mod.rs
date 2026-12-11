mod detector;
mod flight_time;
mod gaussian;
mod grid;
pub mod ikeda_carpenter;
mod prepared;
mod tabulated;

pub use detector::DetectorQuadrature;
pub use flight_time::{FlightTimeGrid, GridError};
pub use gaussian::GaussianParams;
pub use grid::{WorkingGrid, refine_energy_grid, working_grid};
pub use ikeda_carpenter::IkedaCarpenter;
use nereids_core::units::EnergyScale;
use std::sync::Arc;
pub use tabulated::TabulatedResolution;

#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum ResolutionError {
    #[error(transparent)]
    FlightGrid(#[from] GridError),
    #[error("energies must be finite, positive and strictly increasing")]
    UnsortedEnergies,
    #[error("spectrum length differs from grid length")]
    LengthMismatch,
    #[error("flight_path_m must be positive and finite")]
    InvalidFlightPath,
    #[error("invalid resolution width {0}")]
    InvalidWidth(&'static str),
    #[error("moderator rates must be positive and finite")]
    InvalidRate,
    #[error("invalid flight time or detector bin edges")]
    InvalidTime,
    #[error("resolution support exceeds the representable working grid")]
    GridRange,
    #[error("quadrature cell limit reached at refinement level {level}")]
    GridNotConverged { level: usize },
    #[error("{0}")]
    InvalidFormat(String),
}

#[derive(Clone, Debug)]
pub enum Resolution {
    Gaussian(GaussianParams),
    Tabulated(Arc<TabulatedResolution>),
    IkedaCarpenter(Arc<IkedaCarpenter>),
}

enum Kernel<'a> {
    Gaussian(gaussian::Gaussian),
    Tabulated(tabulated::TableKernel<'a>),
    Pulse(ikeda_carpenter::Pulse),
}

impl Kernel<'_> {
    fn support(&self) -> (f64, f64) {
        match self {
            Self::Gaussian(k) => k.support(),
            Self::Pulse(k) => (0.0, k.horizon()),
            Self::Tabulated(k) => k.support(),
        }
    }
    fn probability(&self, lo: f64, hi: f64) -> f64 {
        match self {
            Self::Gaussian(k) => k.probability(lo, hi),
            Self::Pulse(k) => k.probability(lo, hi),
            Self::Tabulated(k) => (k.cdf(hi) - k.cdf(lo)).max(0.0),
        }
    }
}

impl Resolution {
    pub fn flight_path_m(&self) -> f64 {
        match self {
            Self::Gaussian(g) => g.flight_path_m(),
            Self::Tabulated(t) => t.flight_path_m(),
            Self::IkedaCarpenter(ic) => ic.flight_path_m(),
        }
    }
    pub fn with_flight_path(&self, path: f64) -> Result<Self, ResolutionError> {
        if !path.is_finite() || path <= 0.0 {
            return Err(ResolutionError::InvalidFlightPath);
        }
        let mut result = self.clone();
        if path != self.flight_path_m() {
            match &mut result {
                Self::Gaussian(g) => g.flight_path_m = path,
                Self::Tabulated(t) => Arc::make_mut(t).flight_path_m = path,
                Self::IkedaCarpenter(ic) => Arc::make_mut(ic).tabulated.flight_path_m = path,
            }
        }
        Ok(result)
    }
    fn kernel(&self, flight: f64, energy: f64) -> Kernel<'_> {
        match self {
            Self::Gaussian(g) => Kernel::Gaussian(g.kernel(flight)),
            Self::Tabulated(t) => Kernel::Tabulated(t.kernel(energy)),
            Self::IkedaCarpenter(ic) => ic.kernel(energy),
        }
    }

    fn flight_bounds(&self, lo: f64, hi: f64) -> Result<(f64, f64), ResolutionError> {
        if let Self::Gaussian(g) = self {
            let scale = EnergyScale::nominal(g.flight_path_m());
            let mut minimum = lo;
            let mut maximum = hi;
            for t in [lo, hi] {
                let e = scale.energy_ev(t);
                let (a, b) = g.kernel(t).support();
                let low = e + a * (2.0 * e / t);
                let high = e + b * (2.0 * e / t);
                minimum = minimum.min(scale.tof_us(high));
                maximum = if low > 0.0 {
                    maximum.max(scale.tof_us(low))
                } else {
                    f64::INFINITY
                };
            }
            return Ok((minimum, maximum));
        }
        let bounds = match self {
            Self::Tabulated(t) => t.flight_bounds(lo, hi),
            Self::IkedaCarpenter(ic) => ic.flight_bounds(lo, hi),
            _ => unreachable!(),
        };
        Ok(bounds)
    }

    /// True-energy bounds in eV contributing to a detected energy interval.
    pub fn energy_bounds(&self, low_ev: f64, high_ev: f64) -> Result<(f64, f64), ResolutionError> {
        if !low_ev.is_finite() || !high_ev.is_finite() || low_ev <= 0.0 || high_ev < low_ev {
            return Err(ResolutionError::UnsortedEnergies);
        }
        let scale = EnergyScale::nominal(self.flight_path_m());
        let (lo, hi) = self.flight_bounds(scale.tof_us(high_ev), scale.tof_us(low_ev))?;
        Ok((
            if hi.is_infinite() {
                0.0
            } else {
                scale.energy_ev(hi).min(low_ev)
            },
            if lo <= 0.0 {
                f64::INFINITY
            } else {
                scale.energy_ev(lo).max(high_ev)
            },
        ))
    }

    /// Bounds true flight times contributing to a detector-time interval in microseconds relative to t0.
    ///
    /// The omitted flat-flux bin mass below zero may be at most 1e-8 times the bin width. Tabulated and moderator kernels use their zero-flight limit below the origin.
    pub fn detector_flight_bounds(
        &self,
        early: f64,
        late: f64,
    ) -> Result<(f64, f64), ResolutionError> {
        self.detector_axis_bounds(&[early, late])
    }

    /// True flight-time bounds in microseconds with at most 1e-8 of each flat-flux bin omitted at the origin.
    pub fn detector_axis_bounds(&self, edges: &[f64]) -> Result<(f64, f64), ResolutionError> {
        if edges.len() < 2
            || edges.iter().any(|&x| !x.is_finite() || x <= 0.)
            || edges.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(ResolutionError::InvalidTime);
        }
        let (early, late) = (edges[0], edges[edges.len() - 1]);
        let (lo, hi) = self.detector_support(early, late)?;
        if lo > 0. {
            return Ok((lo, hi));
        }
        let origin = self.kernel(0., f64::MAX);
        let extent = match self {
            Self::Gaussian(g) => {
                let slope = 7. * g.delta_l_m() / g.flight_path_m();
                if slope >= 1. {
                    return Err(ResolutionError::GridRange);
                }
                -lo * (1. + slope) / (1. - slope)
            }
            _ => (origin.support().1 - early).max(0.),
        };
        let rule = FlightTimeGrid::on_boundaries(vec![0., 1.], 12)?;
        let scale = EnergyScale::nominal(self.flight_path_m());
        let decreasing_after = match self {
            Self::Gaussian(_) => 0.,
            Self::Tabulated(t) => t.decreasing_after(None),
            Self::IkedaCarpenter(ic) => ic.decreasing_after(),
        };
        let mut cut = early;
        for bin in edges.windows(2) {
            let limit = 1e-8 * (bin[1] - bin[0]);
            let integrate = |a: f64, b: f64| -> f64 {
                rule.nodes()
                    .iter()
                    .zip(rule.weights())
                    .map(|(&x, &w)| {
                        let t = (b - a).mul_add(x, a);
                        let variable;
                        let kernel = match self {
                            Self::Gaussian(g) if g.delta_l_m() == 0. => &origin,
                            _ if t <= 0. && !matches!(self, Self::Gaussian(_)) => &origin,
                            _ => {
                                variable = self.kernel(t.abs(), scale.energy_ev(t.abs()));
                                &variable
                            }
                        };
                        w * kernel.probability(bin[0] - t, bin[1] - t)
                    })
                    .sum::<f64>()
                    * (b - a)
            };
            let mut mass = 0.;
            for i in 0..16 {
                mass += integrate(
                    -extent * (1. - f64::from(i) / 16.),
                    -extent * (1. - f64::from(i + 1) / 16.),
                );
            }
            if mass >= limit {
                return Err(ResolutionError::GridRange);
            }
            for i in 0..16 {
                let a = cut * f64::from(i) / 16.;
                let b = cut * f64::from(i + 1) / 16.;
                let panel = integrate(a, b);
                if mass + panel >= limit {
                    let (mut left, mut right) = (a, b);
                    for _ in 0..36 {
                        let mid = left.midpoint(right);
                        if mass + integrate(a, mid) <= limit {
                            left = mid;
                        } else {
                            right = mid;
                        }
                    }
                    cut = left;
                    break;
                }
                mass += panel;
            }
            if bin[0] - cut >= decreasing_after {
                break;
            }
        }
        if cut <= 0. {
            return Err(ResolutionError::GridRange);
        }
        Ok((cut, hi))
    }

    fn detector_support(&self, early: f64, late: f64) -> Result<(f64, f64), ResolutionError> {
        match self {
            Self::Gaussian(g) => Ok(g.detector_flight_bounds(early, late)),
            _ => self.flight_bounds(early, late),
        }
    }

    /// Integrate the detection-time distribution over consecutive half-open bins.
    pub fn detector_bin_probabilities(
        &self,
        flight_times_us: &[f64],
        bin_edges_us: &[f64],
    ) -> Result<Vec<Vec<f64>>, ResolutionError> {
        if bin_edges_us.len() < 2
            || bin_edges_us.iter().any(|t| t.is_nan())
            || bin_edges_us.windows(2).any(|t| t[1] <= t[0])
            || flight_times_us.iter().any(|t| !t.is_finite() || *t <= 0.0)
        {
            return Err(ResolutionError::InvalidTime);
        }
        let scale = EnergyScale::nominal(self.flight_path_m());
        let constant = match self {
            Self::Gaussian(g) if g.delta_l_m() == 0. => Some(Kernel::Gaussian(g.kernel(1.))),
            _ => None,
        };
        Ok(flight_times_us
            .iter()
            .map(|&t| {
                let variable;
                let kernel = match &constant {
                    Some(k) => k,
                    None => {
                        variable = self.kernel(t, scale.energy_ev(t));
                        &variable
                    }
                };
                bin_edges_us
                    .windows(2)
                    .map(|b| kernel.probability(b[0] - t, b[1] - t))
                    .collect()
            })
            .collect())
    }

    /// Convolve a transmission spectrum sampled at the working energies and return values at the data energies.
    pub fn broaden(
        &self,
        grid: &WorkingGrid,
        spectrum: &[f64],
    ) -> Result<Vec<f64>, ResolutionError> {
        if grid.energies.len() != spectrum.len() {
            return Err(ResolutionError::LengthMismatch);
        }
        if let Some(prepared) = &grid.prepared
            && prepared.matches(self, grid)
            && spectrum.iter().all(|x| x.is_finite())
        {
            return prepared.apply(spectrum);
        }
        self.broaden_plain(grid, spectrum)
    }

    fn broaden_plain(
        &self,
        grid: &WorkingGrid,
        spectrum: &[f64],
    ) -> Result<Vec<f64>, ResolutionError> {
        if grid.energies.len() != spectrum.len()
            || grid.data_indices.iter().any(|&i| i >= spectrum.len())
        {
            return Err(ResolutionError::LengthMismatch);
        }
        if grid.energies.windows(2).any(|e| e[1] <= e[0])
            || grid.energies.iter().any(|e| !e.is_finite() || *e <= 0.0)
            || grid.data_indices.windows(2).any(|i| i[1] <= i[0])
        {
            return Err(ResolutionError::UnsortedEnergies);
        }
        if spectrum.len() < 2 {
            return Ok(grid.extract(spectrum));
        }
        let scale = EnergyScale::nominal(self.flight_path_m());
        if let Self::Gaussian(g) = self {
            return Ok(grid
                .data_indices
                .iter()
                .map(|&i| {
                    let e = grid.energies[i];
                    let t = scale.tof_us(e);
                    let mut sum = 0.0;
                    let mut mass = 0.0;
                    g.kernel(t).energy_intervals(
                        e,
                        2.0 * e / t,
                        &grid.energies,
                        grid.quadratic && grid.energies.len() >= 3,
                        |j, p, upper, curvature| {
                            sum += (p - upper) * spectrum[j] + upper * spectrum[j + 1];
                            if curvature != 0. {
                                let (k, left, right) = grid.curvature_weights(j);
                                sum -= curvature
                                    * (left * (spectrum[k] - spectrum[k + 1])
                                        + right * (spectrum[k + 2] - spectrum[k + 1]));
                            }
                            mass += p;
                        },
                    );
                    if mass > 0.0 { sum / mass } else { spectrum[i] }
                })
                .collect());
        }
        let mut sum = vec![0.0; grid.data_indices.len()];
        let mut mass = vec![0.0; grid.data_indices.len()];
        self.time_weights(grid, |row, index, p| {
            sum[row] += p * spectrum[index];
            mass[row] += p;
        });
        sum.into_iter()
            .zip(mass)
            .map(|(s, m)| {
                if m > 0.0 {
                    Ok(s / m)
                } else {
                    Err(ResolutionError::GridRange)
                }
            })
            .collect()
    }

    fn time_weights(&self, grid: &WorkingGrid, mut visit: impl FnMut(usize, usize, f64)) {
        let scale = EnergyScale::nominal(self.flight_path_m());
        let times: Vec<_> = grid
            .energies
            .iter()
            .rev()
            .map(|&e| scale.tof_us(e))
            .collect();
        let targets: Vec<_> = grid
            .data_indices
            .iter()
            .rev()
            .map(|&i| times[times.len() - 1 - i])
            .collect();
        for (i, &time) in times.iter().enumerate() {
            let index = times.len() - 1 - i;
            let left = if i > 0 {
                0.5 * (time + times[i - 1])
            } else {
                (time - 0.5 * (times[1] - time)).max(0.0)
            };
            let right = if i + 1 < times.len() {
                0.5 * (time + times[i + 1])
            } else {
                time + 0.5 * (time - times[i - 1])
            };
            let kernel = self.kernel(time, grid.energies[index]);
            let (lo, hi) = kernel.support();
            let first = targets.partition_point(|&t| t < left + lo);
            let end = targets.partition_point(|&t| t <= right + hi);
            for j in first..end {
                let p = kernel.probability(targets[j] - right, targets[j] - left);
                visit(targets.len() - 1 - j, index, p);
            }
        }
    }
}

#[cfg(test)]
mod tests;

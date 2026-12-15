use crate::doppler::EvaluationEnd;
mod coverage;
pub use coverage::KernelCoverage;
mod detector;
mod flight_time;
mod folded_pulse;
mod gaussian;
mod grid;
pub mod ikeda_carpenter;
mod moderator;
pub use moderator::Moderator;
mod prepared;
mod pulse_response;
mod tabulated;

pub use detector::DetectorQuadrature;

/// Default maximum flat-flux response fraction below the light transit time.
pub const DEFAULT_PRE_ORIGIN_LIMIT: f64 = 1e-6;

#[derive(Clone, Copy, Debug)]
pub struct DetectorWindow {
    pub bounds: (f64, f64),
    pub max_pre_origin_fraction: f64,
}

pub(crate) use flight_time::gauss_legendre;
pub use flight_time::{FlightTimeGrid, GridError};
pub use gaussian::GaussianParams;
pub use grid::{SampledSpectrum, SpectrumEnds, WorkingGrid, refine_energy_grid, working_grid};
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
    #[error(
        "invalid flight time or detector bin edges. Flight times must exceed the light transit time L/c"
    )]
    InvalidTime,
    #[error(
        "resolution support exceeds the representable working grid. Narrow the time window, reduce the pulse widths or use a coarser detector grid."
    )]
    GridRange,
    #[error(
        "Detector response needs at least {needed} bytes, exceeding the {limit} byte limit. Narrow the time window, reduce the pulse widths or use a coarser detector grid."
    )]
    ResponseSize { needed: usize, limit: usize },
    #[error(
        "The bin from {low:.6} to {high:.6} µs after time zero ({energy:.6} eV) has {fraction:.16e} of its response below {boundary}, exceeding the limit {limit:.16e}. Shorten the high-energy window by excluding bins starting before {cutoff:.4} µs, or increase pre_origin_limit to accept the omission. For flat flux, unit bin mass and transmission in [0, 1], the absolute transmission error is at most {fraction:.6e}. {remedy}."
    )]
    PreOrigin {
        low: f64,
        high: f64,
        energy: f64,
        fraction: f64,
        limit: f64,
        cutoff: f64,
        remedy: &'static str,
        boundary: String,
    },
    #[error("unable to access the cached moderator pulse")]
    CacheUnavailable,
    #[error("quadrature cell limit reached at refinement level {level}")]
    GridNotConverged { level: usize },
    #[error("{0}")]
    InvalidFormat(String),
    #[error("{0}")]
    Coverage(String),
}

fn earliest_time(
    scale: EnergyScale,
    edges: &[f64],
    end: Option<EvaluationEnd>,
) -> Result<f64, ResolutionError> {
    let early = edges[0];
    let light = scale.light_time_us();
    let floor = end.map_or(light, |e| scale.tof_us(e.usable_ev).max(light));
    if early < floor {
        return Err(ResolutionError::InvalidFormat(format!(
            "Detector bin {early} to {} µs starts before {}. Shorten the high-energy window to start at or after {floor} µs. Increasing pre_origin_limit only allows more pulse tail outside the window.",
            edges[1],
            boundary(end)
        )));
    }
    Ok(floor)
}

fn boundary(end: Option<EvaluationEnd>) -> String {
    match end {
        None => "the light transit time L/c".into(),
        Some(e) => format!(
            "the usable flight time for {}-{} ({} eV, evaluation ends at {} eV)",
            e.isotope.element_symbol().unwrap_or("?"),
            e.isotope.a(),
            e.usable_ev,
            e.end_ev
        ),
    }
}

fn validate_reference_times(energies: &[f64], flight_path_m: f64) -> Result<(), ResolutionError> {
    let scale = EnergyScale::nominal(flight_path_m);
    if let Some(&e) = energies.iter().find(|&&e| !scale.tof_us(e).is_finite()) {
        return Err(ResolutionError::InvalidFormat(format!(
            "reference energy {e} eV has no representable flight time above L/c at {flight_path_m} m"
        )));
    }
    Ok(())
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
    Folded(folded_pulse::FoldedPulse),
}

impl Kernel<'_> {
    fn support(&self) -> (f64, f64) {
        match self {
            Self::Gaussian(k) => k.support(),
            Self::Pulse(k) => (0.0, k.horizon()),
            Self::Folded(k) => k.support(),
            Self::Tabulated(k) => k.support(),
        }
    }
    fn probability(&self, lo: f64, hi: f64) -> f64 {
        match self {
            Self::Gaussian(k) => k.probability(lo, hi),
            Self::Pulse(k) => k.probability(lo, hi),
            Self::Folded(k) => (k.survival(lo) - k.survival(hi)).max(0.),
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
                Self::Tabulated(t) => {
                    validate_reference_times(t.ref_energies(), path)?;
                    Arc::make_mut(t).flight_path_m = path;
                }
                Self::IkedaCarpenter(ic) => {
                    validate_reference_times(ic.ref_energies(), path)?;
                    Arc::make_mut(ic).flight_path_m = path;
                }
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
        if !lo.is_finite() || !hi.is_finite() {
            return Err(ResolutionError::InvalidTime);
        }
        if let Self::Gaussian(g) = self {
            let scale = EnergyScale::nominal(g.flight_path_m());
            let mut minimum = lo;
            let mut maximum = hi;
            for t in [lo, hi] {
                let e = scale.energy_ev(t);
                let (a, b) = g.kernel(t).support();
                let slope = scale.energy_slope(e);
                let low = e - a * slope;
                let high = e - b * slope;
                let start = scale.tof_us(high);
                minimum = minimum.min(if start.is_finite() {
                    start
                } else {
                    scale.light_time_us()
                });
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
        if matches!(self, Self::Gaussian(g) if g.delta_t_us() == 0. && g.delta_l_m() == 0. && g.delta_e_us() == 0.)
        {
            return Ok((low_ev, high_ev));
        }
        let latest = scale.tof_us(low_ev);
        let (lo, hi) = self.flight_bounds(scale.tof_us(high_ev), latest)?;
        Ok((
            if hi == latest {
                low_ev
            } else if hi.is_infinite() {
                0.0
            } else {
                scale.energy_ev(hi).min(low_ev)
            },
            if lo <= scale.light_time_us() {
                f64::INFINITY
            } else {
                scale.energy_ev(lo).max(high_ev)
            },
        ))
    }

    /// Bounds true flight times contributing to a detector-time interval in microseconds relative to t0.
    ///
    /// The default pre-origin limit is one part per million of a flat-flux bin. Tabulated and moderator kernels use their high-energy limit below the light transit time.
    pub fn detector_flight_bounds(
        &self,
        early: f64,
        late: f64,
    ) -> Result<(f64, f64), ResolutionError> {
        self.detector_axis_bounds(&[early, late])
    }

    /// True flight-time bounds in microseconds for included detector edges.
    pub fn detector_axis_bounds(&self, edges: &[f64]) -> Result<(f64, f64), ResolutionError> {
        Ok(self
            .detector_window(edges, DEFAULT_PRE_ORIGIN_LIMIT)?
            .bounds)
    }

    /// Bound true flight times and measure the largest pre-origin fraction of a flat-flux bin.
    pub fn detector_window(
        &self,
        edges: &[f64],
        pre_origin_limit: f64,
    ) -> Result<DetectorWindow, ResolutionError> {
        self.window(edges, pre_origin_limit, None, None)
    }

    /// Bound a sample response including the flat-flux mass above its usable energy range.
    pub fn sample_window(
        &self,
        edges: &[f64],
        limit: f64,
        end: Option<EvaluationEnd>,
    ) -> Result<DetectorWindow, ResolutionError> {
        self.window(edges, limit, None, end)
    }

    fn window(
        &self,
        edges: &[f64],
        pre_origin_limit: f64,
        mut fractions: Option<&mut Vec<f64>>,
        end: Option<EvaluationEnd>,
    ) -> Result<DetectorWindow, ResolutionError> {
        if !pre_origin_limit.is_finite()
            || !(0.0..1.0).contains(&pre_origin_limit)
            || pre_origin_limit == 0.
        {
            return Err(ResolutionError::InvalidFormat(
                "pre_origin_limit must lie strictly between zero and one".into(),
            ));
        }
        let scale = EnergyScale::nominal(self.flight_path_m());
        let light = scale.light_time_us();
        if edges.len() < 2
            || edges.iter().any(|&x| !x.is_finite() || x <= light)
            || edges.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(ResolutionError::InvalidTime);
        }
        let (early, late) = (edges[0], edges[edges.len() - 1]);
        let floor = earliest_time(scale, edges, end)?;
        let (lo, hi) = self.detector_support(early, late)?;
        if lo > floor && !matches!(self, Self::IkedaCarpenter(_)) {
            return Ok(DetectorWindow {
                bounds: (lo, hi),
                max_pre_origin_fraction: 0.,
            });
        }
        let clamp = match self {
            Self::IkedaCarpenter(ic) if ic.automatic => light,
            Self::IkedaCarpenter(ic) => floor.min(scale.tof_us(*ic.ref_energies().last().unwrap())),
            _ => floor,
        };
        let origin = self.kernel(light, f64::MAX);
        let extent = match self {
            Self::Gaussian(g) => {
                let slope = 7. * g.delta_l_m() / g.flight_path_m();
                if slope >= 1. {
                    return Err(ResolutionError::GridRange);
                }
                floor - lo.min(lo * (1. + slope) / (1. - slope))
            }
            Self::Tabulated(_) => (origin.support().1 - early + floor).max(floor - lo),
            _ => (origin.support().1 - early + floor).max(0.),
        };
        let rule = FlightTimeGrid::on_boundaries(vec![0., 1.], 12)?;
        let decreasing_after = match self {
            Self::Gaussian(_) => 0.,
            Self::Tabulated(t) => t.decreasing_after(None),
            Self::IkedaCarpenter(ic) => ic.decreasing_after(),
        };
        let mut cut = early;
        let mut max_pre_origin_fraction = 0.0_f64;
        for bin in edges.windows(2) {
            let width = bin[1] - bin[0];
            let integrate = |a: f64, b: f64, start: f64| -> f64 {
                rule.nodes()
                    .iter()
                    .zip(rule.weights())
                    .map(|(&x, &w)| {
                        let t = (b - a).mul_add(x, a);
                        let variable;
                        let kernel = match self {
                            Self::Gaussian(g) if g.delta_l_m() == 0. => &origin,
                            Self::Gaussian(g) => {
                                variable = Kernel::Gaussian(g.kernel(t.abs()));
                                &variable
                            }
                            _ if t <= light => &origin,
                            _ => {
                                variable = self.kernel(t, scale.energy_ev(t));
                                &variable
                            }
                        };
                        w * kernel.probability(start - t, (start - t) + width)
                    })
                    .sum::<f64>()
                    * (b - a)
            };
            let omitted = |start: f64| -> f64 {
                let variable = if clamp < floor {
                    let Self::IkedaCarpenter(ic) = self else {
                        unreachable!()
                    };
                    let alpha = ic.params().alpha.eval(ic.energy(scale.energy_ev(floor)));
                    let mut span = (1. / alpha).min((floor - clamp) / 16.);
                    let mut right = floor;
                    let mut sum = 0.;
                    while right > clamp {
                        let left = (right - span).max(clamp).min(right.next_down());
                        sum += integrate(left, right, start);
                        right = left;
                        span = (span * 2.).min((floor - clamp) / 16.);
                    }
                    sum / width
                } else {
                    0.
                };
                match &origin {
                    Kernel::Pulse(p) => {
                        return variable
                            + p.mean_survival(
                                start - clamp,
                                width,
                                &rule,
                                2. * p.horizon(),
                                |t| p.survival(t),
                            );
                    }
                    Kernel::Folded(f) => {
                        return variable
                            + f.pulse.mean_survival(
                                start - clamp,
                                width,
                                &rule,
                                f.support().1,
                                |t| f.survival(t),
                            );
                    }
                    _ => (),
                }
                (0..16)
                    .map(|i| {
                        integrate(
                            floor - extent * (1. - f64::from(i) / 16.),
                            floor - extent * (1. - f64::from(i + 1) / 16.),
                            start,
                        )
                    })
                    .sum::<f64>()
                    / width
            };
            let fraction = omitted(bin[0]);
            max_pre_origin_fraction = max_pre_origin_fraction.max(fraction);
            if fraction > pre_origin_limit {
                let mut left = bin[0];
                let mut right = left.max(decreasing_after) + extent + width;
                while omitted(right) > pre_origin_limit {
                    right *= 2.;
                }
                for _ in 0..48 {
                    let mid = left.midpoint(right);
                    if omitted(mid) > pre_origin_limit {
                        left = mid;
                    } else {
                        right = mid;
                    }
                }
                let energy = scale.energy_ev(bin[0].midpoint(bin[1]));
                let remedy = match self {
                    Self::IkedaCarpenter(ic) if ic.params().r.eval(ic.energy(f64::MAX)) > 0. => {
                        "Shorten the storage lifetime or reduce the storage fraction"
                    }
                    Self::IkedaCarpenter(_) => "Increase the slowing-down rate",
                    _ => "Narrow the pulse",
                };
                return Err(ResolutionError::PreOrigin {
                    low: bin[0],
                    high: bin[1],
                    energy,
                    fraction,
                    limit: pre_origin_limit,
                    cutoff: (right * 1e4).ceil() / 1e4,
                    remedy,
                    boundary: boundary(end),
                });
            }
            if let Some(values) = fractions.as_mut() {
                values.push(fraction);
                continue;
            }
            let limit = pre_origin_limit.min(1e-8) * width;
            let mut mass = 0.;
            let lower = lo.max(light);
            // A weak storage tail can span many thousands of prompt lifetimes.
            let split = match self.kernel(bin[0], scale.energy_ev(bin[0])) {
                Kernel::Pulse(p) => (bin[0] - 32. / p.alpha).clamp(lower, cut),
                Kernel::Folded(f) => {
                    (bin[0] - 32. / f.pulse.alpha - 10. * f.sigma - f.channel).clamp(lower, cut)
                }
                _ => cut,
            };
            let panels = [(lower, split), (split, cut)]
                .into_iter()
                .filter(|(a, b)| a < b)
                .flat_map(|(left, right)| {
                    let edge = move |i| (right - left).mul_add(f64::from(i) / 16., left);
                    (0..16).map(move |i| (edge(i), edge(i + 1)))
                });
            for (a, b) in panels {
                let panel = integrate(a, b, bin[0]);
                if mass + panel >= limit {
                    let (mut left, mut right) = (a, b);
                    for _ in 0..36 {
                        let mid = left.midpoint(right);
                        if mass + integrate(a, mid, bin[0]) <= limit {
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
            if bin[0] - cut.max(floor) >= decreasing_after {
                break;
            }
        }
        if fractions.is_some() && early > floor {
            cut = lo.max((floor + early * f64::EPSILON).clamp(floor.next_up(), early));
        }
        cut = cut.max(floor);
        if cut <= light {
            return Err(ResolutionError::GridRange);
        }
        Ok(DetectorWindow {
            bounds: (cut, hi),
            max_pre_origin_fraction,
        })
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
        let scale = EnergyScale::nominal(self.flight_path_m());
        if bin_edges_us.len() < 2
            || bin_edges_us.iter().any(|t| t.is_nan())
            || bin_edges_us.windows(2).any(|t| t[1] <= t[0])
            || flight_times_us
                .iter()
                .any(|t| !t.is_finite() || *t <= scale.light_time_us())
        {
            return Err(ResolutionError::InvalidTime);
        }
        let constant = match self {
            Self::Gaussian(g) if g.delta_l_m() == 0. => Some(Kernel::Gaussian(g.kernel(1.))),
            _ => None,
        };
        if self.coverage().is_some() {
            for &time in flight_times_us {
                let energy = scale.energy_ev(time);
                self.check_range(energy, energy)?;
            }
        }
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
        if let (Some(&low), Some(&high)) = (grid.energies.first(), grid.energies.last()) {
            self.check_range(low, high)?;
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
        if !scale
            .tof_us(grid.energies[grid.energies.len() - 1])
            .is_finite()
        {
            return Err(ResolutionError::InvalidTime);
        }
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
                        -scale.energy_slope(e),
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
                (time - 0.5 * (times[1] - time)).max(scale.light_time_us())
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

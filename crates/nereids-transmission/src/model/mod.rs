mod layout;
pub use layout::{Instrument, Layout, Normalization, Parameter, Role};

use nereids_core::units::EnergyScale;
use nereids_endf::resonance::ResonanceData;
use nereids_physics::doppler;
use nereids_physics::resolution::{Resolution, ResolutionError, WorkingGrid, working_grid};
use nereids_physics::xs::{CrossSectionError, CrossSectionPlan};
use std::borrow::Cow;

#[derive(Debug)]
pub enum ModelError {
    InvalidConfiguration(&'static str),
    OutsideBounds(Role),
    InvalidTimes,
    NonFiniteOutput,
    DifferenceStep(Role),
    CrossSection(CrossSectionError),
    Resolution(ResolutionError),
}

impl From<CrossSectionError> for ModelError {
    fn from(e: CrossSectionError) -> Self {
        Self::CrossSection(e)
    }
}
impl From<ResolutionError> for ModelError {
    fn from(e: ResolutionError) -> Self {
        Self::Resolution(e)
    }
}

struct Values<'a> {
    densities: &'a [f64],
    temperature: f64,
    norm: &'a [f64],
    background: &'a [f64],
    scale: EnergyScale,
    widths: &'a [f64],
}

impl<'a> Values<'a> {
    fn new(full: &'a [f64], groups: usize) -> Self {
        let (densities, rest) = full.split_at(groups);
        Self {
            densities,
            temperature: rest[0],
            norm: &rest[1..4],
            background: &rest[4..9],
            scale: EnergyScale {
                t0_us: rest[9],
                flight_path_m: rest[10],
            },
            widths: &rest[11..],
        }
    }
}

struct Geometry {
    grid: WorkingGrid,
    resolution: Resolution,
    basis: Vec<(f64, f64)>,
}

#[derive(Clone)]
struct GroupXs {
    sigma: Vec<f64>,
    dt: Vec<f64>,
}

struct Column {
    index: usize,
    role: Role,
    lower: f64,
    upper: f64,
}

pub(crate) struct TransmissionModel<'a> {
    times_us: Vec<f64>,
    features: Vec<(f64, f64)>,
    level: usize,
    reversed: bool,
    layout: Layout,
    plans: Vec<Vec<(CrossSectionPlan<'a>, f64)>>,
    start: Vec<f64>,
    columns: Vec<Column>,
    fixed_resolution: Option<Resolution>,
    fixed_geometry: Option<Geometry>,
    fixed_xs: Option<Vec<GroupXs>>,
    fixed_baseline: Option<Vec<(f64, f64)>>,
}

impl<'a> TransmissionModel<'a> {
    /// Prepare isotope groups for detector times in strictly monotone order.
    ///
    /// Each group has one density and finite nonnegative atom fractions summing to one. Detector times are in microseconds. Predictions preserve their input order.
    pub(crate) fn new(
        times_us: &[f64],
        groups: &[Vec<(&'a ResonanceData, f64)>],
        layout: Layout,
    ) -> Result<Self, ModelError> {
        Self::at_level(times_us, groups, layout, 0)
    }

    pub(crate) fn at_level(
        times_us: &[f64],
        groups: &[Vec<(&'a ResonanceData, f64)>],
        layout: Layout,
        level: usize,
    ) -> Result<Self, ModelError> {
        if times_us.is_empty() || !times_us.iter().all(|t| t.is_finite()) {
            return Err(ModelError::InvalidTimes);
        }
        let reversed = times_us.len() > 1 && times_us[0] < times_us[1];
        let mut times_us = times_us.to_vec();
        if reversed {
            times_us.reverse();
        }
        if times_us.windows(2).any(|w| w[1] >= w[0]) {
            return Err(ModelError::InvalidTimes);
        }
        if groups.len() != layout.densities.len()
            || groups.is_empty()
            || !layout.normalization.reference_ev.is_finite()
            || layout.normalization.reference_ev <= 0.0
        {
            return Err(ModelError::InvalidConfiguration(
                "groups, densities or reference energy",
            ));
        }
        let minimum_temperature = match layout.temperature_k {
            Parameter::Fixed(t) | Parameter::Free { lower: t, .. } => t.max(0.),
        };
        let mut features = Vec::new();
        let mut plans = Vec::new();
        for group in groups {
            if group.iter().any(|(_, f)| !f.is_finite() || *f < 0.0)
                || (group.iter().map(|(_, f)| f).sum::<f64>() - 1.0).abs() > 1e-10
            {
                return Err(ModelError::InvalidConfiguration("isotope fractions"));
            }
            let mut members = Vec::new();
            for &(data, fraction) in group.iter().filter(|(_, f)| *f > 0.) {
                let plan = CrossSectionPlan::new(data)?;
                for (centre, natural) in plan.features()? {
                    let width = if centre > 0. {
                        natural.max(doppler::doppler_width(
                            centre,
                            data.awr,
                            minimum_temperature,
                        )?)
                    } else {
                        natural
                    };
                    features.push((centre, width));
                }
                members.push((plan, fraction));
            }
            plans.push(members);
        }
        let mut start = Vec::new();
        let mut columns = Vec::new();
        for (index, (role, p)) in layout.entries().into_iter().enumerate() {
            if !p.value().is_finite() {
                return Err(ModelError::OutsideBounds(role));
            }
            if let Parameter::Free {
                start,
                lower,
                upper,
            } = p
            {
                if !(lower <= start && start <= upper && lower < upper) {
                    return Err(ModelError::OutsideBounds(role));
                }
                columns.push(Column {
                    index,
                    role,
                    lower,
                    upper,
                });
            }
            start.push(p.value());
        }
        let mut result = Self {
            times_us,
            features,
            level,
            reversed,
            layout,
            plans,
            start,
            columns,
            fixed_resolution: None,
            fixed_geometry: None,
            fixed_xs: None,
            fixed_baseline: None,
        };
        let v = Values::new(&result.start, result.plans.len());
        if v.scale.flight_path_m <= 0.0 {
            return Err(ModelError::OutsideBounds(Role::FlightPath));
        }
        let fixed_shape = !result
            .columns
            .iter()
            .any(|c| matches!(c.role, Role::Resolution(_)));
        if fixed_shape {
            result.fixed_resolution = Some(
                result
                    .layout
                    .instrument
                    .build(v.widths, v.scale.flight_path_m)?,
            );
        }
        let geometry = result.geometry(&v)?;
        if v.temperature < 0.0 {
            return Err(ModelError::OutsideBounds(Role::Temperature));
        }
        if fixed_shape
            && !result
                .columns
                .iter()
                .any(|c| matches!(c.role, Role::TimeZero | Role::FlightPath))
        {
            if matches!(result.layout.temperature_k, Parameter::Fixed(_)) {
                result.fixed_xs = Some(result.cross_sections(&geometry, &v)?);
            }
            if !result
                .columns
                .iter()
                .any(|c| matches!(c.role, Role::Normalization(_) | Role::Background(_)))
            {
                result.fixed_baseline = Some(result.baseline(&geometry, &v));
            }
            result.fixed_geometry = Some(geometry);
        }
        Ok(result)
    }

    fn expand(&self, p: &[f64]) -> Result<Vec<f64>, ModelError> {
        if p.len() != self.columns.len() {
            return Err(ModelError::InvalidConfiguration("free parameter count"));
        }
        let mut values = self.start.clone();
        for (c, &x) in self.columns.iter().zip(p) {
            if !x.is_finite() || x < c.lower || x > c.upper {
                return Err(ModelError::OutsideBounds(c.role));
            }
            values[c.index] = x;
        }
        Ok(values)
    }

    fn geometry(&self, v: &Values<'_>) -> Result<Geometry, ModelError> {
        if v.scale.flight_path_m <= 0.0 {
            return Err(ModelError::OutsideBounds(Role::FlightPath));
        }
        let energies: Vec<_> = self
            .times_us
            .iter()
            .map(|&t| v.scale.energy_ev(t))
            .collect();
        if !energies.iter().all(|e| e.is_finite() && *e > 0.0) {
            return Err(ModelError::InvalidTimes);
        }
        let resolution = match &self.fixed_resolution {
            Some(r) => r.with_flight_path(v.scale.flight_path_m)?,
            None => self
                .layout
                .instrument
                .build(v.widths, v.scale.flight_path_m)?,
        };
        let smooth_gaussian = self.features.is_empty()
            && matches!(&resolution, Resolution::Gaussian(g) if g.delta_e_us() == 0.);
        let level = self.level + usize::from(smooth_gaussian);
        let grid = working_grid(&energies, &resolution, &self.features, level)?;
        let basis = energies
            .iter()
            .map(|e| ((e / self.layout.normalization.reference_ev).ln(), e.sqrt()))
            .collect();
        Ok(Geometry {
            grid,
            resolution,
            basis,
        })
    }

    fn cross_sections(&self, g: &Geometry, v: &Values<'_>) -> Result<Vec<GroupXs>, ModelError> {
        let energies = &g.grid.energies;
        let mut groups = Vec::new();
        for plans in &self.plans {
            let mut sigma = vec![0.0; energies.len()];
            let mut dt = vec![0.0; energies.len()];
            for (plan, f) in plans {
                if v.temperature == 0.0 && matches!(self.layout.temperature_k, Parameter::Fixed(_))
                {
                    for (s, xs) in sigma.iter_mut().zip(plan.evaluate(energies)?) {
                        *s += f * xs.total;
                    }
                } else {
                    let x = doppler::broaden(plan, energies, v.temperature)?;
                    for i in 0..energies.len() {
                        sigma[i] += f * x.sigma[i].total;
                        dt[i] += f * x.dsigma_dt[i].total;
                    }
                }
            }
            groups.push(GroupXs { sigma, dt });
        }
        Ok(groups)
    }

    fn baseline(&self, g: &Geometry, v: &Values<'_>) -> Vec<(f64, f64)> {
        let a = v.background;
        g.basis
            .iter()
            .map(|&(z, root)| {
                let norm = v.norm[0] + z * (v.norm[1] + z * v.norm[2]);
                let background = a[0] + a[1] / root + a[2] * root + a[3] * (-a[4] / root).exp();
                (norm, background)
            })
            .collect()
    }

    fn evaluate(&self, p: &[f64], derivatives: bool) -> Result<Vec<f64>, ModelError> {
        let full = self.expand(p)?;
        let v = Values::new(&full, self.plans.len());
        let owned_geometry;
        let g = match &self.fixed_geometry {
            Some(g) => g,
            None => {
                owned_geometry = self.geometry(&v)?;
                &owned_geometry
            }
        };
        let xs = match &self.fixed_xs {
            Some(x) => Cow::Borrowed(x.as_slice()),
            None => Cow::Owned(self.cross_sections(g, &v)?),
        };
        let baseline = match &self.fixed_baseline {
            Some(x) => Cow::Borrowed(x.as_slice()),
            None => Cow::Owned(self.baseline(g, &v)),
        };
        let bare: Vec<_> = (0..g.grid.energies.len())
            .map(|i| {
                let depth: f64 = xs
                    .iter()
                    .zip(v.densities)
                    .map(|(x, n)| n * x.sigma[i])
                    .sum();
                (-depth).exp()
            })
            .collect();
        let convolved = if !derivatives
            || self
                .columns
                .iter()
                .any(|c| matches!(c.role, Role::Normalization(_)))
        {
            g.resolution.broaden(&g.grid, &bare)?
        } else {
            Vec::new()
        };
        let mut out = if derivatives {
            vec![0.0; self.times_us.len() * p.len()]
        } else {
            vec![0.0; self.times_us.len()]
        };
        if derivatives {
            for (j, c) in self.columns.iter().enumerate() {
                let physical = match c.role {
                    Role::Density(k) => Some(
                        bare.iter()
                            .zip(&xs[k].sigma)
                            .map(|(t, s)| -t * s)
                            .collect::<Vec<_>>(),
                    ),
                    Role::Temperature => Some(
                        bare.iter()
                            .enumerate()
                            .map(|(i, t)| {
                                -t * xs
                                    .iter()
                                    .zip(v.densities)
                                    .map(|(x, n)| n * x.dt[i])
                                    .sum::<f64>()
                            })
                            .collect(),
                    ),
                    _ => None,
                };
                let blurred = physical
                    .map(|x| g.resolution.broaden(&g.grid, &x))
                    .transpose()?;
                if matches!(
                    c.role,
                    Role::TimeZero | Role::FlightPath | Role::Resolution(_)
                ) {
                    for (row, d) in out.chunks_exact_mut(p.len()).zip(self.difference(p, j)?) {
                        row[j] = d;
                    }
                    continue;
                }
                for (i, &(z, root)) in g.basis.iter().enumerate() {
                    let d = match c.role {
                        Role::Density(_) | Role::Temperature => {
                            baseline[i].0 * blurred.as_ref().unwrap()[i]
                        }
                        Role::Normalization(k) => [1.0, z, z * z][k] * convolved[i],
                        Role::Background(k) => {
                            let tail = (-v.background[4] / root).exp();
                            [1.0, 1.0 / root, root, tail, -v.background[3] * tail / root][k]
                        }
                        _ => unreachable!(),
                    };
                    out[self.row(i) * p.len() + j] = d;
                }
            }
        } else {
            for (i, (&t, &(n, b))) in convolved.iter().zip(baseline.iter()).enumerate() {
                out[self.row(i)] = n * t + b;
            }
        }
        if out.iter().all(|x| x.is_finite()) {
            Ok(out)
        } else {
            Err(ModelError::NonFiniteOutput)
        }
    }

    fn row(&self, i: usize) -> usize {
        if self.reversed {
            self.times_us.len() - 1 - i
        } else {
            i
        }
    }

    /// Return transmission in detector-time order for the free parameter vector.
    pub(crate) fn predict(&self, p: &[f64]) -> Result<Vec<f64>, ModelError> {
        self.evaluate(p, false)
    }
    /// Return observation-major derivatives with one column per free parameter.
    pub(crate) fn jacobian(&self, p: &[f64]) -> Result<Vec<f64>, ModelError> {
        self.evaluate(p, true)
    }

    fn difference(&self, p: &[f64], j: usize) -> Result<Vec<f64>, ModelError> {
        let c = &self.columns[j];
        let x = p[j];
        // A path perturbation of L Δt/t shifts a spectral feature by one detector bin.
        let scale = if c.role == Role::FlightPath && self.times_us.len() > 1 {
            let full = self.expand(p)?;
            let t0 = Values::new(&full, self.plans.len()).scale.t0_us;
            self.times_us
                .windows(2)
                .map(|w| x * (w[0] - w[1]) / (w[0] - t0))
                .fold(x, f64::min)
        } else {
            x.abs().max(1.0)
        };
        let nominal = f64::EPSILON.cbrt() * scale;
        let lower = x - c.lower;
        let upper = c.upper - x;
        let probe = |value: f64| {
            let mut trial = p.to_vec();
            trial[j] = value;
            self.predict(&trial)
        };
        // A three-point stencil balances O(h²) truncation with O(ε/h) roundoff.
        if lower >= nominal && upper >= nominal {
            let left = (x - nominal).max(c.lower);
            let right = (x + nominal).min(c.upper);
            if left >= x || right <= x {
                return Err(ModelError::DifferenceStep(c.role));
            }
            let a = probe(left)?;
            let b = probe(right)?;
            return Ok(a
                .iter()
                .zip(b)
                .map(|(lo, hi)| (hi - lo) / (right - left))
                .collect());
        }
        let end = if upper >= lower {
            (x + 2.0 * nominal).min(c.upper)
        } else {
            (x - 2.0 * nominal).max(c.lower)
        };
        let middle = x + (end - x) / 2.0;
        let (h1, h2) = (middle - x, end - x);
        if h1 == 0.0 || middle == end {
            return Err(ModelError::DifferenceStep(c.role));
        }
        let a = probe(x)?;
        let b = probe(middle)?;
        let d = probe(end)?;
        Ok((0..a.len())
            .map(|i| {
                let first = (b[i] - a[i]) / h1;
                let second = (d[i] - a[i]) / h2;
                first + (first - second) * h1 / (h2 - h1)
            })
            .collect())
    }
}

impl crate::lm::Model for TransmissionModel<'_> {
    fn predict(&self, p: &[f64], out: &mut [f64]) {
        match self.predict(p) {
            Ok(v) if v.len() == out.len() => out.copy_from_slice(&v),
            _ => out.fill(f64::NAN),
        }
    }
    fn jacobian(&self, p: &[f64], out: &mut [f64]) {
        match self.jacobian(p) {
            Ok(v) if v.len() == out.len() => out.copy_from_slice(&v),
            _ => out.fill(f64::NAN),
        }
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod sammy;

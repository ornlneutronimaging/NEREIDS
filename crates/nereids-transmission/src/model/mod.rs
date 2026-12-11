mod bins;
mod layout;
pub use layout::{Instrument, Layout, Normalization, Parameter, Role};

use nereids_core::units::EnergyScale;
use nereids_endf::resonance::ResonanceData;
use nereids_physics::doppler;
use nereids_physics::resolution::{Resolution, ResolutionError, WorkingGrid, working_grid};
use nereids_physics::xs::{CrossSectionError, CrossSectionPlan};
use std::borrow::Cow;
use std::sync::{Arc, Mutex};

pub(super) type Plans<'a> = Vec<Vec<(Arc<CrossSectionPlan<'a>>, f64)>>;
type Sources = Vec<Vec<doppler::SourceSpectrum>>;
#[cfg(test)]
thread_local! { static SPECTRUM_BUILDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }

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
    scale: EnergyScale,
    sampling: Sampling,
    basis: Vec<(f64, f64)>,
}

enum Sampling {
    Points(WorkingGrid, Resolution),
    Bins(bins::BinResponse),
}
impl Sampling {
    fn energies(&self) -> &[f64] {
        match self {
            Self::Points(grid, _) => &grid.energies,
            Self::Bins(b) => &b.energies,
        }
    }
    fn broaden<'a>(&self, values: &'a [f64]) -> Result<Cow<'a, [f64]>, ModelError> {
        match self {
            Self::Points(grid, r) => Ok(Cow::Owned(r.broaden(grid, values)?)),
            Self::Bins(_) => Ok(Cow::Borrowed(values)),
        }
    }
    fn observations(&self, values: Vec<f64>) -> Vec<f64> {
        match self {
            Self::Points(_, _) => values,
            Self::Bins(b) => b.average(&values),
        }
    }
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
    edges: Option<Vec<f64>>,
    flux: Option<Vec<(f64, f64)>>,
    features: Vec<(f64, f64)>,
    source_breaks: Vec<f64>,
    level: usize,
    reversed: bool,
    layout: Layout,
    pub(super) plans: Plans<'a>,
    sources: Mutex<Option<(f64, Sources)>>,
    cached_xs: Mutex<Option<(f64, Arc<Vec<GroupXs>>)>>,
    start: Vec<f64>,
    columns: Vec<Column>,
    fixed_resolution: Option<Resolution>,
    fixed_geometry: Option<Geometry>,
    fixed_xs: Option<Vec<GroupXs>>,
    fixed_baseline: Option<Vec<(f64, f64)>>,
}

pub(crate) fn validate_axis(times_us: &[f64], edges: Option<&[f64]>) -> Result<bool, ModelError> {
    if times_us.is_empty() || !times_us.iter().all(|t| t.is_finite()) {
        return Err(ModelError::InvalidTimes);
    }
    let reversed = times_us.len() > 1 && times_us[0] < times_us[1];
    if let Some(e) = edges {
        let ascending = e.first() < e.last();
        if e.len() != times_us.len() + 1
            || !e.iter().all(|x| x.is_finite())
            || (times_us.len() > 1 && ascending != reversed)
            || !e.windows(2).zip(times_us).all(|(w, &t)| {
                t > w[0].min(w[1]) && t < w[0].max(w[1]) && (w[0] < w[1]) == ascending
            })
        {
            return Err(ModelError::InvalidTimes);
        }
    }
    if times_us
        .windows(2)
        .any(|w| w[0] == w[1] || (w[0] < w[1]) != reversed)
    {
        return Err(ModelError::InvalidTimes);
    }
    Ok(reversed)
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
        Self::at_level(times_us, groups, layout, 0, None, None)
    }

    pub(crate) fn at_level(
        times_us: &[f64],
        groups: &[Vec<(&'a ResonanceData, f64)>],
        layout: Layout,
        level: usize,
        edges: Option<&[f64]>,
        flux: Option<&[(f64, f64)]>,
    ) -> Result<Self, ModelError> {
        Self::with_plans(times_us, groups, layout, level, edges, flux, None)
    }

    pub(super) fn with_plans(
        times_us: &[f64],
        groups: &[Vec<(&'a ResonanceData, f64)>],
        layout: Layout,
        level: usize,
        edges: Option<&[f64]>,
        flux: Option<&[(f64, f64)]>,
        shared: Option<&Plans<'a>>,
    ) -> Result<Self, ModelError> {
        let reversed = validate_axis(times_us, edges)?;
        if let Some(f) = flux
            && (edges.is_none()
                || f.is_empty()
                || f.iter()
                    .any(|&(t, v)| !t.is_finite() || !v.is_finite() || v < 0.)
                || f.windows(2).any(|w| w[0].0 >= w[1].0))
        {
            return Err(ModelError::InvalidConfiguration(
                "incident flux requires bins and an increasing finite time axis with nonnegative rates",
            ));
        }
        let edges = edges.map(|e| {
            let mut v = e.to_vec();
            if e[0] > e[1] {
                v.reverse();
            }
            v
        });
        let mut times_us = times_us.to_vec();
        if reversed {
            times_us.reverse();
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
        let mut source_breaks = Vec::new();
        let mut plans = Vec::new();
        for (k, group) in groups.iter().enumerate() {
            if group.iter().any(|(_, f)| !f.is_finite() || *f < 0.0)
                || (group.iter().map(|(_, f)| f).sum::<f64>() - 1.0).abs() > 1e-10
            {
                return Err(ModelError::InvalidConfiguration("isotope fractions"));
            }
            let mut members = Vec::new();
            for &(data, fraction) in group.iter().filter(|(_, f)| *f > 0.) {
                let plan = match shared {
                    Some(shared) => Arc::clone(&shared[k][members.len()].0),
                    None => Arc::new(CrossSectionPlan::new(data)?),
                };
                if edges.is_some() {
                    source_breaks.extend(plan.integration_breaks());
                }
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
            source_breaks,
            features,
            edges,
            flux: flux.map(<[_]>::to_vec),
            level,
            reversed,
            layout,
            plans,
            start,
            columns,
            fixed_resolution: None,
            fixed_geometry: None,
            fixed_xs: None,
            sources: Mutex::default(),
            cached_xs: Mutex::default(),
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
        let geometry = result.geometry(&v, None)?;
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
        } else {
            *result.sources.lock().unwrap() =
                Some((v.temperature, result.prepare_sources(v.temperature)?));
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

    fn geometry(&self, v: &Values<'_>, base: Option<&Geometry>) -> Result<Geometry, ModelError> {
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
        let sampling = if let Some(base) = base {
            match &base.sampling {
                Sampling::Points(grid, _) => {
                    let mut grid = grid.clone();
                    for e in &mut grid.energies {
                        *e = v.scale.energy_ev(base.scale.tof_us(*e));
                    }
                    Sampling::Points(grid, resolution)
                }
                Sampling::Bins(bins) => Sampling::Bins(bins.probe(
                    self.edges.as_ref().unwrap(),
                    self.flux.as_deref(),
                    v.scale,
                    &resolution,
                )?),
            }
        } else if let Some(edges) = &self.edges {
            Sampling::Bins(bins::BinResponse::new(
                edges,
                self.flux.as_deref(),
                v.scale,
                &resolution,
                &self.features,
                &self.source_breaks,
                self.level,
            )?)
        } else {
            let smooth_gaussian = self.features.is_empty()
                && matches!(&resolution, Resolution::Gaussian(g) if g.delta_e_us() == 0.);
            let level = self.level + usize::from(smooth_gaussian);
            Sampling::Points(
                working_grid(&energies, &resolution, &self.features, level)?,
                resolution,
            )
        };
        let basis_energies = match &sampling {
            Sampling::Points(_, _) => energies.as_slice(),
            Sampling::Bins(b) => &b.energies,
        };
        let basis = basis_energies
            .iter()
            .map(|e| ((e / self.layout.normalization.reference_ev).ln(), e.sqrt()))
            .collect();
        Ok(Geometry {
            sampling,
            basis,
            scale: v.scale,
        })
    }

    fn prepare_sources(&self, temperature: f64) -> Result<Sources, ModelError> {
        let bounds = match self.layout.temperature_k {
            Parameter::Fixed(t) => [t, t],
            Parameter::Free { lower, upper, .. } => [lower.max(0.), upper],
        };
        let limits = |p| match p {
            Parameter::Fixed(x) => [x, x],
            Parameter::Free { lower, upper, .. } => [lower, upper],
        };
        let span = if let (Some(edges), Instrument::Gaussian(widths)) =
            (&self.edges, &self.layout.instrument)
        {
            let path = limits(self.layout.path_m);
            let origin = limits(self.layout.time_zero_us);
            let [dt, dl, de] = widths.map(|w| limits(w)[1]);
            nereids_physics::resolution::GaussianParams::new(path[0], dt, dl, de)
                .ok()
                .map(|g| {
                    g.detector_energy_span(
                        [edges[0] - origin[1], edges[edges.len() - 1] - origin[0]],
                        path[1],
                        origin[1] - origin[0],
                    )
                })
        } else {
            None
        }
        .unwrap_or([0., f64::INFINITY]);
        self.plans
            .iter()
            .map(|group| {
                group
                    .iter()
                    .map(|(plan, _)| {
                        #[cfg(test)]
                        SPECTRUM_BUILDS.set(SPECTRUM_BUILDS.get() + 1);
                        Ok(doppler::SourceSpectrum::new(
                            plan,
                            temperature,
                            self.level,
                            bounds,
                            span,
                        )?)
                    })
                    .collect()
            })
            .collect()
    }

    fn cross_sections(&self, g: &Geometry, v: &Values<'_>) -> Result<Vec<GroupXs>, ModelError> {
        let energies = match &g.sampling {
            Sampling::Bins(b) => &b.source_energies,
            other => other.energies(),
        };
        let mut sources = self.sources.lock().unwrap();
        if sources.as_ref().is_some_and(|(t, _)| *t != v.temperature) {
            *sources = Some((v.temperature, self.prepare_sources(v.temperature)?));
        }
        let mut groups = Vec::new();
        for (k, plans) in self.plans.iter().enumerate() {
            let mut sigma = vec![0.0; energies.len()];
            let mut dt = vec![0.0; energies.len()];
            for (i, (plan, f)) in plans.iter().enumerate() {
                if let Some((_, s)) = &*sources {
                    let measured =
                        matches!(&g.sampling, Sampling::Points(grid, _) if grid.is_identity());
                    for (j, &energy) in energies.iter().enumerate() {
                        let [value, slope] = if measured {
                            s[k][i].at_time(g.scale, self.times_us[j])?
                        } else {
                            s[k][i].at(energy)?
                        };
                        sigma[j] += f * value;
                        dt[j] += f * slope;
                    }
                } else if v.temperature == 0.0
                    && matches!(self.layout.temperature_k, Parameter::Fixed(_))
                {
                    #[cfg(test)]
                    SPECTRUM_BUILDS.set(SPECTRUM_BUILDS.get() + 1);
                    for (s, xs) in sigma.iter_mut().zip(plan.evaluate(energies)?) {
                        *s += f * xs.total;
                    }
                } else {
                    #[cfg(test)]
                    SPECTRUM_BUILDS.set(SPECTRUM_BUILDS.get() + 1);
                    let x = doppler::broaden(plan, energies, v.temperature)?;
                    for i in 0..energies.len() {
                        sigma[i] += f * x.sigma[i].total;
                        dt[i] += f * x.dsigma_dt[i].total;
                    }
                }
            }
            if let Sampling::Bins(b) = &g.sampling {
                sigma = b.grid.interpolate(sigma)?;
                dt = b.grid.interpolate(dt)?;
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

    fn evaluate(
        &self,
        p: &[f64],
        derivatives: bool,
        base: Option<&Geometry>,
    ) -> Result<Vec<f64>, ModelError> {
        let full = self.expand(p)?;
        let v = Values::new(&full, self.plans.len());
        let owned_geometry;
        let g = match &self.fixed_geometry {
            Some(g) => g,
            None => {
                owned_geometry = self.geometry(&v, base)?;
                &owned_geometry
            }
        };
        let owned;
        let cached;
        let xs = if let Some(xs) = &self.fixed_xs {
            xs
        } else if self.fixed_geometry.is_some() {
            let mut cache = self.cached_xs.lock().unwrap();
            if cache.as_ref().is_none_or(|(t, _)| *t != v.temperature) {
                *cache = Some((v.temperature, Arc::new(self.cross_sections(g, &v)?)));
            }
            cached = cache.as_ref().unwrap().1.clone();
            &cached
        } else {
            owned = self.cross_sections(g, &v)?;
            &owned
        };
        let baseline = match &self.fixed_baseline {
            Some(x) => Cow::Borrowed(x.as_slice()),
            None => Cow::Owned(self.baseline(g, &v)),
        };
        let mut bare = vec![0.; g.sampling.energies().len()];
        for (x, &density) in xs.iter().zip(v.densities) {
            for (depth, &sigma) in bare.iter_mut().zip(&x.sigma) {
                *depth += density * sigma;
            }
        }
        for depth in &mut bare {
            *depth = (-*depth).exp();
        }
        let convolved = if !derivatives
            || self
                .columns
                .iter()
                .any(|c| matches!(c.role, Role::Normalization(_)))
        {
            g.sampling.broaden(&bare)?
        } else {
            Cow::Borrowed(&[][..])
        };
        let mut out = if derivatives {
            vec![0.0; self.times_us.len() * p.len()]
        } else {
            vec![0.0; self.times_us.len()]
        };
        let unit_norm = v.norm == [1., 0., 0.];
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
                if let Some(mut values) = physical {
                    if let Cow::Owned(blurred) = g.sampling.broaden(&values)? {
                        values = blurred;
                    }
                    if !unit_norm {
                        for (x, &(norm, _)) in values.iter_mut().zip(baseline.iter()) {
                            *x *= norm;
                        }
                    }
                    for (i, d) in g.sampling.observations(values).into_iter().enumerate() {
                        out[self.row(i) * p.len() + j] = d;
                    }
                    continue;
                }
                if matches!(
                    c.role,
                    Role::TimeZero | Role::FlightPath | Role::Resolution(_)
                ) {
                    for (row, d) in out.chunks_exact_mut(p.len()).zip(self.difference(p, j, g)?) {
                        row[j] = d;
                    }
                    continue;
                }
                let values = g
                    .basis
                    .iter()
                    .enumerate()
                    .map(|(i, &(z, root))| match c.role {
                        Role::Normalization(k) => [1.0, z, z * z][k] * convolved[i],
                        Role::Background(k) => {
                            let tail = (-v.background[4] / root).exp();
                            [1.0, 1.0 / root, root, tail, -v.background[3] * tail / root][k]
                        }
                        _ => unreachable!(),
                    })
                    .collect();
                for (i, d) in g.sampling.observations(values).into_iter().enumerate() {
                    out[self.row(i) * p.len() + j] = d;
                }
            }
        } else {
            let mut values = match convolved {
                Cow::Owned(blurred) => blurred,
                Cow::Borrowed(_) => bare,
            };
            if !unit_norm || v.background[..4] != [0.; 4] {
                for (x, &(n, b)) in values.iter_mut().zip(baseline.iter()) {
                    *x = n * *x + b;
                }
            }
            for (i, y) in g.sampling.observations(values).into_iter().enumerate() {
                out[self.row(i)] = y;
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
        self.evaluate(p, false, None)
    }
    /// Return observation-major derivatives with one column per free parameter.
    pub(crate) fn jacobian(&self, p: &[f64]) -> Result<Vec<f64>, ModelError> {
        self.evaluate(p, true, None)
    }

    fn difference(&self, p: &[f64], j: usize, base: &Geometry) -> Result<Vec<f64>, ModelError> {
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
            self.evaluate(&trial, false, Some(base))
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
    fn predict(&self, p: &[f64], out: &mut [f64]) -> Result<(), ModelError> {
        out.copy_from_slice(&self.predict(p)?);
        Ok(())
    }
    fn jacobian(&self, p: &[f64], out: &mut [f64]) -> Result<(), ModelError> {
        out.copy_from_slice(&self.jacobian(p)?);
        Ok(())
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod sammy;

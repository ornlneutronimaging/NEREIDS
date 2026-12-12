use crate::poisson::{PoissonError, PoissonModel};
use crate::{Beam, BeamSpline, Calibration, CountsConfig, CountsData, CountsError, Parameter};
use nereids_core::units::EnergyScale;
use nereids_physics::resolution::DetectorQuadrature;
use nereids_physics::{doppler, xs::CrossSectionPlan};

use std::sync::{Arc, Mutex};

pub(crate) type GroupPlan<'a> = Vec<(Arc<CrossSectionPlan<'a>>, f64)>;
pub(crate) type Sources<'a> = Vec<Vec<doppler::SourceSpectrum<'a>>>;
type Spectra = (Vec<Vec<f64>>, Vec<Vec<f64>>);
#[cfg(test)]
thread_local! { pub(crate) static SPECTRUM_BUILDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }

pub(crate) struct Prepared<'a> {
    edges: Vec<f64>,
    nominal: EnergyScale,
    peaks: Vec<f64>,
    pub(crate) knots_us: Vec<f64>,
    pub(crate) plans: Vec<GroupPlan<'a>>,
    cached_spectra: Mutex<Option<(f64, Arc<Spectra>)>>,
    energies: Vec<f64>,
    source_energies: Vec<f64>,
    quadratures: Vec<DetectorQuadrature>,
    pub(super) response: Vec<Vec<(usize, f64)>>,
    pub(super) basis: Vec<Vec<f64>>,
    fixed_spectra: Option<Spectra>,
}

pub(crate) struct CountsModel<'a> {
    data: &'a CountsData,
    config: &'a CountsConfig,
    pub(crate) prepared: std::sync::Arc<Prepared<'a>>,
    pub(crate) parameters: Vec<Parameter>,
    pub(crate) beam_start: usize,
    pub(crate) norm_start: usize,
    pub(crate) reference_energy: f64,
}

fn spectra(
    plans: &[GroupPlan<'_>],
    energies: &[f64],
    temp: f64,
    fixed: bool,
    quadratures: &[DetectorQuadrature],
    sources: Option<&Sources>,
) -> Result<Spectra, CountsError> {
    let project = |values: Vec<f64>| -> Result<Vec<f64>, CountsError> {
        if let [q] = quadratures {
            return Ok(q.interpolate(values)?);
        }
        let mut values = values.into_iter();
        let mut result = Vec::new();
        for q in quadratures {
            result.extend(q.interpolate(values.by_ref().take(q.source_nodes().len()).collect())?);
        }
        Ok(result)
    };
    let mut values = Vec::new();
    let mut slopes = Vec::new();
    for (k, group) in plans.iter().enumerate() {
        let mut value = vec![0.0; energies.len()];
        let mut slope = vec![0.0; energies.len()];
        for (i, (plan, fraction)) in group.iter().enumerate() {
            if let Some(sources) = sources {
                for (j, &e) in energies.iter().enumerate() {
                    let [s, d] = sources[k][i].at(e)?;
                    value[j] += fraction * s;
                    slope[j] += fraction * d;
                }
                continue;
            }
            #[cfg(test)]
            SPECTRUM_BUILDS.set(SPECTRUM_BUILDS.get() + 1);
            if fixed && temp == 0. {
                for (v, xs) in value.iter_mut().zip(plan.evaluate(energies)?) {
                    *v += fraction * xs.total;
                }
                continue;
            }
            let xs = doppler::broaden(plan, energies, temp)?;
            for j in 0..energies.len() {
                value[j] += fraction * xs.sigma[j].total;
                slope[j] += fraction * xs.dsigma_dt[j].total;
            }
        }
        values.push(project(value)?);
        slopes.push(project(slope)?);
    }
    Ok((values, slopes))
}

impl<'a> Prepared<'a> {
    pub(crate) fn new(
        data: &CountsData,
        calibration: &Calibration,
        config: &'a CountsConfig,
        level: usize,
    ) -> Result<Self, CountsError> {
        Self::with_plans(data, calibration, config, level, None, None)
    }

    pub(crate) fn with_plans(
        data: &CountsData,
        calibration: &Calibration,
        config: &'a CountsConfig,
        level: usize,
        shared: Option<&[GroupPlan<'a>]>,
        sources: Option<&Sources>,
    ) -> Result<Self, CountsError> {
        data.validate()?;
        let scale = calibration.energy_scale;
        let path = scale.flight_path_m;
        if calibration.resolution.flight_path_m() != path
            || !path.is_finite()
            || path <= 0.0
            || !scale.t0_us.is_finite()
        {
            return Err(CountsError::InvalidInput(
                "inconsistent calibration geometry",
            ));
        }
        let edges: Vec<_> = data.bin_edges_us.iter().map(|&t| t - scale.t0_us).collect();
        let mut runs = Vec::new();
        let mut i = 0;
        while i < data.open.len() {
            if !data.included(i) {
                i += 1;
                continue;
            }
            let start = i;
            while i < data.open.len() && data.included(i) {
                i += 1;
            }
            let cells = &edges[start..=i];
            if !cells.iter().all(|x| x.is_finite() && *x > 0.)
                || cells.windows(2).any(|w| w[0] >= w[1])
                || runs
                    .last()
                    .is_some_and(|&(_, end): &(usize, usize)| edges[end] >= cells[0])
            {
                return Err(CountsError::InvalidInput(
                    "included detector times must be positive and increasing",
                ));
            }
            runs.push((start, i));
        }
        if runs.is_empty() {
            return Err(CountsError::NoCounts);
        }
        let nominal = EnergyScale::nominal(path);
        let mut plans = Vec::new();
        let mut peaks = Vec::new();
        let mut features = Vec::new();
        let mut source_knots = Vec::new();
        for (k, group) in config.groups.iter().enumerate() {
            group.density.validate()?;
            if group
                .members
                .iter()
                .any(|(_, f)| !f.is_finite() || *f <= 0.0)
                || (group.members.iter().map(|(_, f)| f).sum::<f64>() - 1.0).abs() > 1e-10
            {
                return Err(CountsError::InvalidInput(
                    "group fractions must be positive and sum to one",
                ));
            }
            let mut plan = Vec::new();
            for (isotope, f) in &group.members {
                let material = match shared {
                    Some(plans) => plans[k][plan.len()].0.clone(),
                    None => Arc::new(CrossSectionPlan::new(isotope)?),
                };
                source_knots.extend(
                    material
                        .integration_breaks()
                        .into_iter()
                        .map(|e| nominal.tof_us(e)),
                );
                for (centre, natural) in material.features()? {
                    let width = if centre > 0. {
                        natural.max(doppler::doppler_width(
                            centre,
                            isotope.awr,
                            config.temperature.lower,
                        )?)
                    } else {
                        natural
                    };
                    features.push((centre, width));
                }
                plan.push((material, *f));
                for range in isotope.ranges.iter().filter(|r| r.resolved) {
                    for l in &range.l_groups {
                        peaks.extend(l.resonances.iter().map(|r| r.energy));
                    }
                    if let Some(rml) = &range.rml {
                        for l in &rml.spin_groups {
                            peaks.extend(l.resonances.iter().map(|r| r.energy));
                        }
                    }
                }
            }
            plans.push(plan);
        }
        config.temperature.validate()?;
        if config.temperature.lower < 0.0 {
            return Err(CountsError::InvalidInput("temperature must be nonnegative"));
        }
        if config.nodes_per_bin == 0 {
            return Err(crate::GridError::ZeroNodes.into());
        }
        if features.is_empty() {
            source_knots.clear();
        }
        let knots = if let Beam::FixedShape(shape) = &config.beam {
            if shape.knots_us.is_empty() {
                return Err(CountsError::InvalidInput(
                    "Fixed beam shape has no knots. Refit the open-beam shape.",
                ));
            }
            shape.knots_us.clone()
        } else {
            let included: Vec<_> = runs.iter().flat_map(|&(lo, hi)| lo..hi).collect();
            let n = config
                .interior_knots
                .checked_add(4)
                .ok_or(crate::SplineError::UnrepresentableSpline)?;
            if n > included.len() {
                return Err(CountsError::UnidentifiableParameters(format!(
                    "{n} beam coefficients from {} included time bins. Reduce the interior knot count",
                    included.len()
                )));
            }
            let first = edges[included[0]];
            let last = edges[included[included.len() - 1] + 1];
            let mut knots = vec![first];
            knots
                .try_reserve(n - 3)
                .map_err(|_| crate::SplineError::UnrepresentableSpline)?;
            let mut exposure = vec![0.];
            for &i in &included {
                exposure.push(
                    exposure.last().unwrap() + ((edges[i + 1] - edges[i]) / edges[i]).ln_1p(),
                );
            }
            let mut previous_rank = 0.;
            for k in 1..=config.interior_knots {
                let target =
                    exposure[included.len()] * (k as f64 / (config.interior_knots + 1) as f64);
                let pos = exposure
                    .partition_point(|v| *v <= target)
                    .saturating_sub(1)
                    .min(included.len() - 1);
                let fraction = (target - exposure[pos]) / (exposure[pos + 1] - exposure[pos]);
                let mut rank = pos as f64 + fraction;
                if n <= included.len() {
                    rank = rank.clamp(
                        previous_rank + 1.,
                        (included.len() - (config.interior_knots + 1 - k)) as f64,
                    );
                }
                previous_rank = rank;
                let cell = included[(rank as usize).min(included.len() - 1)];
                let width = ((edges[cell + 1] - edges[cell]) / edges[cell]).ln_1p();
                knots.push(
                    (rank.fract() * width)
                        .exp_m1()
                        .mul_add(edges[cell], edges[cell]),
                );
            }
            knots.push(last);
            knots
        };
        let spline = BeamSpline::new(&knots)?;
        source_knots.extend(&knots);
        let mut quadratures = Vec::new();
        let mut source_energies = Vec::new();
        let mut nodes = Vec::new();
        let mut response = Vec::new();
        for (start, end) in runs {
            let mut quadrature = calibration.resolution.detector_quadrature(
                &edges[start..=end],
                &source_knots,
                &features,
                level,
                config.nodes_per_bin,
            )?;
            nodes.extend_from_slice(quadrature.grid.nodes());
            source_energies.extend(
                quadrature
                    .source_nodes()
                    .iter()
                    .map(|&t| nominal.energy_ev(t)),
            );
            response.extend(
                std::mem::take(&mut quadrature.response)
                    .into_iter()
                    .map(|row| {
                        row.into_iter()
                            .map(|(bin, weight)| (start + bin, weight))
                            .collect()
                    }),
            );
            quadratures.push(quadrature);
        }
        let energies: Vec<_> = nodes.iter().map(|&u| nominal.energy_ev(u)).collect();
        let basis = spline.extended_design(&nodes)?;
        let fixed_spectra = if config.temperature.free() {
            None
        } else {
            Some(spectra(
                &plans,
                &source_energies,
                config.temperature.initial,
                true,
                &quadratures,
                sources,
            )?)
        };
        Ok(Self {
            nominal,
            edges,
            peaks,
            knots_us: knots,
            plans,
            energies,
            quadratures,
            response,
            source_energies,
            basis,
            fixed_spectra,
            cached_spectra: Mutex::default(),
        })
    }
}

impl<'a> CountsModel<'a> {
    #[cfg(test)]
    pub(crate) fn new(
        data: &'a CountsData,
        calibration: &Calibration,
        config: &'a CountsConfig,
    ) -> Result<Self, CountsError> {
        let prepared = Arc::new(Prepared::new(data, calibration, config, 0)?);
        Self::for_region(data, config, prepared)
    }

    pub(crate) fn for_region(
        data: &'a CountsData,
        config: &'a CountsConfig,
        prepared: std::sync::Arc<Prepared<'a>>,
    ) -> Result<Self, CountsError> {
        let mut parameters: Vec<_> = config.groups.iter().map(|g| g.density).collect();
        let mut in_resonance = false;
        let mut outside = false;
        let mut min = f64::INFINITY;
        let mut max = 0.0_f64;
        for (i, cell) in prepared
            .edges
            .windows(2)
            .enumerate()
            .filter(|(i, _)| data.included(*i))
        {
            let e = prepared.nominal.energy_ev(cell[0].midpoint(cell[1]));
            min = min.min(e);
            max = max.max(e);
            let hit = prepared.peaks.iter().any(|&peak| {
                let time = prepared.nominal.tof_us(peak);
                time >= prepared.edges[i] && time < prepared.edges[i + 1]
            });
            in_resonance |= hit;
            outside |= !hit;
        }
        if !min.is_finite() {
            return Err(CountsError::NoCounts);
        }
        if config.temperature.free() && !in_resonance {
            return Err(CountsError::Unidentifiable(
                "temperature without a resolved resonance",
            ));
        }
        if config.normalization[0].free() && !outside {
            return Err(CountsError::Unidentifiable(
                "normalization without an off-resonance bin",
            ));
        }
        parameters.push(config.temperature);
        let beam_start = parameters.len();
        let n = prepared.knots_us.len() + 2;
        let (count, initial) = match &config.beam {
            Beam::Free => {
                let total: f64 = data
                    .open
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| data.included(*i))
                    .map(|(_, y)| *y as f64)
                    .sum();
                let width: f64 = prepared
                    .edges
                    .windows(2)
                    .enumerate()
                    .filter(|(i, _)| data.included(*i))
                    .map(|(_, c)| c[1] - c[0])
                    .sum();
                (n, (total.max(1.0) / width).ln())
            }
            Beam::FixedShape(c) => {
                if c.coefficients.len() != n || c.coefficients.iter().any(|v| !v.is_finite()) {
                    return Err(CountsError::InvalidInput(
                        "invalid fixed log-beam coefficients",
                    ));
                }
                (1, 0.0)
            }
        };
        parameters.extend(vec![
            Parameter {
                initial,
                lower: f64::NEG_INFINITY,
                upper: f64::INFINITY
            };
            count
        ]);
        let reference_energy = config
            .reference_energy_ev
            .unwrap_or_else(|| min.sqrt() * max.sqrt());
        if !reference_energy.is_finite() || reference_energy <= 0. {
            return Err(CountsError::InvalidInput(
                "normalization reference energy must be finite and positive",
            ));
        }
        let norm_start = parameters.len();
        for p in config.normalization {
            p.validate()?;
            parameters.push(p);
        }
        for (shape, &p) in data.background.iter().zip(&config.background_scales) {
            if shape.is_some() {
                p.validate()?;
                if p.lower < 0.0 {
                    return Err(CountsError::InvalidInput("negative background scale"));
                }
                parameters.push(p);
            }
        }
        let bins = 2 * data
            .open
            .iter()
            .enumerate()
            .filter(|(i, _)| data.included(*i))
            .count();
        crate::fit::check_observations(parameters.iter().map(|p| p.free()), bins, || {
            crate::fit::counts_parameter_names(config, data, count)
        })?;
        Ok(Self {
            data,
            config,
            prepared,
            parameters,
            beam_start,
            norm_start,
            reference_energy,
        })
    }

    pub(crate) fn fit_start(&self) -> Vec<f64> {
        let mut start: Vec<_> = self.parameters.iter().map(|p| p.initial).collect();
        let [norm, slope, curvature] = self.config.normalization;
        let scalar = norm.free()
            && slope.initial == 0.
            && curvature.initial == 0.
            && self.data.background[1].is_none();
        let mut probe = start.clone();
        if let Beam::FixedShape(shape) = &self.config.beam {
            // A constant log offset cancels in the fitted gain.
            probe[self.beam_start] = -shape.coefficients[0];
        } else {
            probe[self.log_intensities()].fill(0.);
        }
        if scalar {
            probe[self.norm_start] = 1.;
        }
        let Ok((open, sample)) = self.predict(&probe) else {
            return start;
        };
        let total = |arm: &[u64]| {
            arm.iter()
                .enumerate()
                .filter(|(i, _)| self.data.included(*i))
                .map(|(_, &y)| y as f64)
                .sum::<f64>()
        };

        // A common flux scale multiplies the detector integral before additive background.
        let background = self.data.background[0].as_ref().map_or(0., |shape| {
            self.config.background_scales[0].initial
                * shape
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| self.data.included(*i))
                    .map(|(_, y)| y)
                    .sum::<f64>()
        });
        let expected = open.iter().sum::<f64>() - background;
        if !expected.is_finite() || expected <= 0. {
            return start;
        }
        let log_scale = (total(&self.data.open) - background).max(1.).ln() - expected.ln();
        let gain = probe[self.beam_start] + log_scale;
        if !gain.is_finite() {
            return start;
        }
        start[self.log_intensities()].fill(gain);
        if scalar {
            let log_ratio =
                total(&self.data.sample).ln() - sample.iter().sum::<f64>().ln() - log_scale;
            let value = log_ratio.exp().clamp(norm.lower, norm.upper);
            if value.is_finite() && value > 0. {
                start[self.norm_start] = value;
            }
        }
        start
    }

    pub(crate) fn evaluate(
        &self,
        p: &[f64],
        derivatives: bool,
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>), CountsError> {
        if p.len() != self.parameters.len() {
            return Err(CountsError::InvalidInput("incorrect parameter count"));
        }
        let bins = self.data.open.len();
        let mut means = vec![0.0; 2 * bins];
        let mut jac = if derivatives {
            vec![vec![0.0; p.len()]; 2 * bins]
        } else {
            vec![]
        };
        let groups = self.prepared.plans.len();
        let owned;
        let (sigma, dsigma) = if let Some(xs) = &self.prepared.fixed_spectra {
            xs
        } else {
            let mut cache = self.prepared.cached_spectra.lock().unwrap();
            if cache.as_ref().is_none_or(|(t, _)| *t != p[groups]) {
                *cache = Some((
                    p[groups],
                    Arc::new(spectra(
                        &self.prepared.plans,
                        &self.prepared.source_energies,
                        p[groups],
                        false,
                        &self.prepared.quadratures,
                        None,
                    )?),
                ));
            }
            owned = cache.as_ref().unwrap().1.clone();
            &owned
        };
        let beam = &p[self.beam_start..self.norm_start];
        let norm = &p[self.norm_start..self.norm_start + 3];
        for (j, &energy) in self.prepared.energies.iter().enumerate() {
            let response = &self.prepared.response[j];
            if response.is_empty() {
                continue;
            }
            let basis = &self.prepared.basis[j];
            let (coeff, gain) = match &self.config.beam {
                Beam::Free => (beam, 0.0),
                Beam::FixedShape(c) => (c.coefficients.as_slice(), beam[0]),
            };
            let flux = (gain + basis.iter().zip(coeff).map(|(b, c)| b * c).sum::<f64>()).exp();
            let tau: f64 = sigma.iter().zip(p).map(|(s, n)| s[j] * n).sum();
            let trans = (-tau).exp();
            let z = (energy / self.reference_energy).ln();
            let baseline = norm[0] + z * (norm[1] + z * norm[2]);
            let attenuated = self.data.exposure_ratio * flux * trans;
            let sample = attenuated * baseline;
            if !flux.is_finite() || flux <= 0. {
                return Err(self.data.invalid_bin(response[0].0, "beam flux", flux));
            }
            if !baseline.is_finite() || baseline <= 0. {
                return Err(self
                    .data
                    .invalid_bin(bins + response[0].0, "normalization", baseline));
            }
            if !sample.is_finite() {
                return Err(self
                    .data
                    .invalid_bin(bins + response[0].0, "attenuated rate", sample));
            }
            let dt: f64 = dsigma.iter().zip(p).map(|(s, n)| s[j] * n).sum();
            for &(k, w) in &self.prepared.response[j] {
                let o = w * flux;
                let s = w * sample;
                means[k] += o;
                means[bins + k] += s;
                if !derivatives {
                    continue;
                }
                let row = &mut jac[bins + k];
                for i in 0..groups {
                    row[i] -= s * sigma[i][j];
                }
                row[groups] -= s * dt;
                for (i, &v) in [1., z, z * z].iter().enumerate() {
                    row[self.norm_start + i] += w * attenuated * v;
                }
                for i in 0..beam.len() {
                    let b = if matches!(self.config.beam, Beam::Free) {
                        basis[i]
                    } else {
                        1.0
                    };
                    jac[k][self.beam_start + i] += o * b;
                    jac[bins + k][self.beam_start + i] += s * b;
                }
            }
        }
        let mut i = self.norm_start + 3;
        for (arm, shape) in self.data.background.iter().enumerate() {
            if let Some(shape) = shape {
                for (k, &v) in shape
                    .iter()
                    .enumerate()
                    .filter(|(k, _)| self.data.included(*k))
                {
                    means[arm * bins + k] += p[i] * v;
                    if derivatives {
                        jac[arm * bins + k][i] = v;
                    }
                }
                i += 1;
            }
        }
        for (row, (&mu, &y)) in means
            .iter()
            .zip(self.data.open.iter().chain(&self.data.sample))
            .enumerate()
        {
            if !self.data.included(row % bins) {
                continue;
            }
            if !mu.is_finite() || mu < 0. || (mu == 0. && y > 0) {
                return Err(self.data.invalid_bin(row, "expected count", mu));
            }
            if derivatives
                && let Some((j, &value)) = jac[row].iter().enumerate().find(|(_, x)| !x.is_finite())
            {
                let names = crate::fit::counts_parameter_names(
                    self.config,
                    self.data,
                    self.norm_start - self.beam_start,
                );
                return Err(self.data.invalid_bin(
                    row,
                    format!("derivative for {}", names[j]),
                    value,
                ));
            }
        }
        Ok((means, jac))
    }

    pub(crate) fn predict(&self, p: &[f64]) -> Result<(Vec<f64>, Vec<f64>), CountsError> {
        let mut open = self.evaluate(p, false)?.0;
        let sample = open.split_off(self.data.open.len());
        Ok((open, sample))
    }
    pub(crate) fn jacobian(&self, p: &[f64]) -> Result<Vec<Vec<f64>>, CountsError> {
        Ok(self.evaluate(p, true)?.1)
    }
}

impl PoissonModel for CountsModel<'_> {
    fn log_intensities(&self) -> std::ops::Range<usize> {
        self.beam_start..self.norm_start
    }
    fn integrated_beam_only(&self) -> bool {
        self.config.interior_knots > 0
            && matches!(self.config.beam, Beam::Free)
            && self
                .parameters
                .iter()
                .enumerate()
                .all(|(i, p)| !p.free() || (self.beam_start..=self.norm_start).contains(&i))
    }
    fn singular_information(&self, columns: &[usize]) -> PoissonError {
        let names = crate::fit::counts_parameter_names(
            self.config,
            self.data,
            self.norm_start - self.beam_start,
        );
        crate::fit::singular_parameters(&names, columns)
    }
    fn expected(&self, p: &[f64]) -> Result<Vec<f64>, PoissonError> {
        let (mut o, s) = self.predict(p).map_err(PoissonError::Model)?;
        o.extend(s);
        Ok(o)
    }
    fn jacobian(&self, p: &[f64]) -> Result<Vec<Vec<f64>>, PoissonError> {
        self.jacobian(p).map_err(PoissonError::Model)
    }
}

use crate::poisson::{PoissonError, PoissonModel};
use crate::{Beam, BeamSpline, Calibration, CountsConfig, CountsData, CountsError, Parameter};
use nereids_core::units::EnergyScale;
use nereids_physics::resolution::{DetectorQuadrature, Resolution};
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
    run_starts: Vec<usize>,
    pub(super) first_bins: Vec<Option<usize>>,
    pub(super) basis: Vec<Vec<f64>>,
    fixed_spectra: Option<Spectra>,
}

pub(crate) struct CountsModel<'a> {
    data: &'a CountsData,
    config: &'a CountsConfig,
    pub(crate) prepared: Arc<Prepared<'a>>,
    pub(crate) parameters: Vec<Parameter>,
    pub(crate) beam_start: usize,
    pub(crate) norm_start: usize,
    pub(crate) reference_energy: f64,
}

mod spectra;
use spectra::spectra;

impl<'a> Prepared<'a> {
    pub(crate) fn sources_at(
        plans: &[GroupPlan<'a>],
        t: f64,
        level: usize,
    ) -> Result<Arc<Sources<'a>>, CountsError> {
        Ok(Arc::new(
            plans
                .iter()
                .map(|g| {
                    g.iter()
                        .map(|(plan, _)| {
                            #[cfg(test)]
                            crate::model::SPECTRUM_BUILDS
                                .set(crate::model::SPECTRUM_BUILDS.get() + 1);
                            Ok(doppler::SourceSpectrum::new(
                                Arc::clone(plan),
                                t,
                                level,
                                [t, t],
                            )?)
                        })
                        .collect::<Result<_, CountsError>>()
                })
                .collect::<Result<_, _>>()?,
        ))
    }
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
        Self::with_stencil(data, calibration, config, level, shared, sources, None)
    }

    pub(crate) fn with_stencil(
        data: &CountsData,
        calibration: &Calibration,
        config: &'a CountsConfig,
        level: usize,
        shared: Option<&[GroupPlan<'a>]>,
        sources: Option<&Sources>,
        layout: Option<&Self>,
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
        let mut run_starts = Vec::new();
        let mut first_bins = Vec::new();
        for (start, end) in runs {
            let quadrature = if let Some(base) = layout {
                base.quadratures[quadratures.len()].translated_response(
                    &calibration.resolution,
                    &edges[start..=end],
                    edges[start] - base.edges[start],
                )?
            } else {
                calibration.resolution.stencil_response(
                    &edges[start..=end],
                    &source_knots,
                    &features,
                    level,
                    config.nodes_per_bin,
                    config.pre_origin_limit,
                )?
            };
            nodes.extend_from_slice(quadrature.grid.nodes());
            source_energies.extend(
                quadrature
                    .source_nodes()
                    .iter()
                    .map(|&t| nominal.energy_ev(t)),
            );
            first_bins.extend(
                (0..quadrature.grid.nodes().len())
                    .map(|j| quadrature.first_receiving_bin(j).map(|i| start + i)),
            );
            run_starts.push(start);
            quadratures.push(quadrature);
        }
        let energies: Vec<_> = nodes.iter().map(|&u| nominal.energy_ev(u)).collect();
        let beam_nodes: Vec<_> = nodes
            .iter()
            .zip(&first_bins)
            .filter_map(|(&t, bin)| bin.map(|_| t))
            .collect();
        let mut rows = spline.extended_design(&beam_nodes)?.into_iter();
        let basis = first_bins
            .iter()
            .map(|bin| bin.map(|_| rows.next().unwrap()).unwrap_or_default())
            .collect();
        let moderator_sources = if sources.is_none()
            && !config.temperature.free()
            && matches!(calibration.resolution, Resolution::IkedaCarpenter(_))
        {
            Some(Self::sources_at(&plans, config.temperature.initial, level)?)
        } else {
            None
        };
        let sources = sources.or(moderator_sources.as_deref());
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
            run_starts,
            first_bins,
            source_energies,
            basis,
            fixed_spectra,
            cached_spectra: Mutex::default(),
        })
    }
}

impl<'a> CountsModel<'a> {
    pub(crate) fn max_pre_origin_fraction(&self) -> f64 {
        self.prepared
            .quadratures
            .iter()
            .map(|q| q.max_pre_origin_fraction)
            .fold(0., f64::max)
    }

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
        let count = match &config.beam {
            Beam::Free => n,
            Beam::FixedShape(c) => {
                if c.coefficients.len() != n || c.coefficients.iter().any(|v| !v.is_finite()) {
                    return Err(CountsError::InvalidInput(
                        "invalid fixed log-beam coefficients",
                    ));
                }
                1
            }
        };
        parameters.extend(vec![
            Parameter {
                initial: 0.,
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
        let mut total = 0.;
        let mut background = 0.;
        for (i, &y) in self.data.open.iter().enumerate() {
            if self.data.included(i) {
                total += y as f64;
                if let Some(shape) = &self.data.background[0] {
                    background += self.config.background_scales[0].initial * shape[i];
                }
            }
        }
        let gain = self
            .open_gain(total - background)
            .unwrap_or_else(|| match self.config.beam {
                Beam::Free => {
                    let width: f64 = self
                        .prepared
                        .edges
                        .windows(2)
                        .enumerate()
                        .filter(|(i, _)| self.data.included(*i))
                        .map(|(_, cell)| cell[1] - cell[0])
                        .sum();
                    (total.max(1.) / width).ln()
                }
                Beam::FixedShape(_) => 0.,
            });
        start[self.log_intensities()].fill(gain);
        start
    }

    fn open_gain(&self, signal: f64) -> Option<f64> {
        if signal <= 0. {
            return None;
        }
        // Centering the held shape keeps its arbitrary log offset out of the exponential.
        let offset = match &self.config.beam {
            Beam::Free => 0.,
            Beam::FixedShape(shape) => shape.coefficients[0],
        };
        let mut expected = 0.;
        let mut basis = self.prepared.basis.iter();
        for q in &self.prepared.quadratures {
            let mut values = Vec::with_capacity(q.grid.nodes().len());
            for basis in basis.by_ref().take(q.grid.nodes().len()) {
                if basis.is_empty() {
                    values.push(0.);
                    continue;
                }
                let flux = match &self.config.beam {
                    Beam::Free => 1.,
                    Beam::FixedShape(shape) => {
                        let log_flux = basis
                            .iter()
                            .zip(&shape.coefficients)
                            .map(|(b, c)| b * c)
                            .sum::<f64>();
                        (log_flux - offset).exp()
                    }
                };
                values.push(flux);
            }
            expected += q.integrate(&values).ok()?.iter().sum::<f64>();
        }
        let gain = signal.ln() - expected.ln() - offset;
        gain.is_finite().then_some(gain)
    }

    fn runs(&self) -> impl Iterator<Item = (&DetectorQuadrature, &[f64])> {
        let p = &self.prepared;
        p.quadratures.iter().zip(&p.run_starts).map(|(q, &i)| {
            let end = (i + 1..self.data.open.len())
                .find(|&j| !self.data.included(j))
                .unwrap_or(self.data.open.len());
            (q, &p.edges[i..=end])
        })
    }
    pub(crate) fn final_omission(&self, pulse: &Resolution) -> Result<f64, CountsError> {
        self.runs().try_fold(0_f64, |worst, (q, edges)| {
            Ok(worst.max(q.final_omission(pulse, edges)?))
        })
    }
    pub(crate) fn predict_shape(
        &self,
        p: &[f64],
        pulse: &Resolution,
    ) -> Result<Vec<f64>, CountsError> {
        let probes = self
            .runs()
            .map(|(q, edges)| q.translated_response(pulse, edges, 0.))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(self.evaluate_on(p, false, &probes)?.0)
    }
    pub(crate) fn evaluate(
        &self,
        p: &[f64],
        derivatives: bool,
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>), CountsError> {
        self.evaluate_on(p, derivatives, &self.prepared.quadratures)
    }
    fn evaluate_on(
        &self,
        p: &[f64],
        derivatives: bool,
        quadratures: &[DetectorQuadrature],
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
        let mut flux = Vec::with_capacity(self.prepared.energies.len());
        let mut sample = Vec::with_capacity(flux.capacity());
        let mut transmitted = Vec::with_capacity(flux.capacity());
        let mut log_energy = Vec::with_capacity(flux.capacity());
        let (coeff, gain) = match &self.config.beam {
            Beam::Free => (beam, 0.),
            Beam::FixedShape(c) => (c.coefficients.as_slice(), beam[0]),
        };
        for (j, &energy) in self.prepared.energies.iter().enumerate() {
            let Some(bin) = self.prepared.first_bins[j] else {
                flux.push(0.);
                sample.push(0.);
                transmitted.push(0.);
                log_energy.push(0.);
                continue;
            };
            let basis = &self.prepared.basis[j];
            let incident = (gain + basis.iter().zip(coeff).map(|(b, c)| b * c).sum::<f64>()).exp();
            let tau: f64 = sigma.iter().zip(p).map(|(s, n)| s[j] * n).sum();
            let z = (energy / self.reference_energy).ln();
            let baseline = norm[0] + z * (norm[1] + z * norm[2]);
            let attenuated = self.data.exposure_ratio * incident * (-tau).exp();
            let expected = attenuated * baseline;
            if !incident.is_finite() || incident <= 0. {
                return Err(self.data.invalid_bin(
                    bin,
                    format!(
                        "beam flux at incident flight time {:.6} µs",
                        self.prepared.nominal.tof_us(energy)
                    ),
                    incident,
                ));
            }
            if !baseline.is_finite() || baseline <= 0. {
                return Err(self.data.invalid_bin(bins + bin, "normalization", baseline));
            }
            if !expected.is_finite() {
                return Err(self
                    .data
                    .invalid_bin(bins + bin, "attenuated rate", expected));
            }
            flux.push(incident);
            sample.push(expected);
            transmitted.push(attenuated);
            log_energy.push(z);
        }
        let project = |values: &[f64]| -> Result<Vec<f64>, CountsError> {
            let mut out = vec![0.; bins];
            let mut start = 0;
            for (&bin, q) in self.prepared.run_starts.iter().zip(quadratures) {
                let end = start + q.grid.nodes().len();
                let local = q.integrate(&values[start..end])?;
                out[bin..bin + local.len()].copy_from_slice(&local);
                start = end;
            }
            Ok(out)
        };
        means[..bins].copy_from_slice(&project(&flux)?);
        means[bins..].copy_from_slice(&project(&sample)?);
        if derivatives {
            let mut column =
                |arm: usize, i: usize, value: &dyn Fn(usize) -> f64| -> Result<(), CountsError> {
                    let values: Vec<_> = self
                        .prepared
                        .first_bins
                        .iter()
                        .enumerate()
                        .map(|(j, bin)| if bin.is_some() { value(j) } else { 0. })
                        .collect();
                    for (row, v) in jac[arm * bins..].iter_mut().zip(project(&values)?) {
                        row[i] = v;
                    }
                    Ok(())
                };
            for (i, xs) in sigma.iter().enumerate() {
                column(1, i, &|j| -sample[j] * xs[j])?;
            }
            column(1, groups, &|j| {
                -sample[j] * dsigma.iter().zip(p).map(|(s, n)| s[j] * n).sum::<f64>()
            })?;
            for i in 0..3 {
                column(1, self.norm_start + i, &|j| {
                    transmitted[j] * log_energy[j].powi(i as i32)
                })?;
            }
            for i in 0..beam.len() {
                let basis = |j: usize| {
                    if matches!(self.config.beam, Beam::Free) {
                        self.prepared.basis[j][i]
                    } else {
                        1.
                    }
                };
                column(0, self.beam_start + i, &|j| flux[j] * basis(j))?;
                column(1, self.beam_start + i, &|j| sample[j] * basis(j))?;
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

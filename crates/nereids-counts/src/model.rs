use crate::poisson::{PoissonError, PoissonModel};
use crate::{Calibration, CountsConfig, CountsData, CountsError, Parameter};
use nereids_core::units::EnergyScale;
use nereids_physics::calibration::transmission_background;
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
    minimum_energy_ev: f64,
    peaks: Vec<f64>,
    pub(crate) fallback: usize,
    pub(crate) plans: Vec<GroupPlan<'a>>,
    cached_spectra: Mutex<Option<(f64, Arc<Spectra>)>>,
    energies: Vec<f64>,
    source_energies: Vec<f64>,
    quadratures: Vec<DetectorQuadrature>,
    run_starts: Vec<usize>,
    pub(super) first_bins: Vec<Option<usize>>,
    flux: Vec<f64>,
    fixed_spectra: Option<Spectra>,
}

pub(crate) struct CountsModel<'a> {
    data: &'a CountsData,
    config: &'a CountsConfig,
    pub(crate) prepared: Arc<Prepared<'a>>,
    pub(crate) parameters: Vec<Parameter>,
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
        cal: &Calibration,
        config: &'a CountsConfig,
        level: usize,
        shared: Option<&[GroupPlan<'a>]>,
        sources: Option<&Sources>,
    ) -> Result<Self, CountsError> {
        Self::with_stencil(data, cal, config, level, shared, sources, None, &|| false)
    }

    pub(crate) fn with_stencil(
        data: &CountsData,
        calibration: &Calibration,
        config: &'a CountsConfig,
        level: usize,
        shared: Option<&[GroupPlan<'a>]>,
        sources: Option<&Sources>,
        layout: Option<&Self>,
        stop: &dyn Fn() -> bool,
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
            if !(0. < group.density_scale && group.density_scale <= 1.) {
                return Err(CountsError::InvalidInput("invalid retained fraction"));
            }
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
                plan.push((material, *f * group.density_scale));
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
        if let Some(f) = &config.incident_flux {
            if config.uniform_flux
                || f.is_empty()
                || f.iter()
                    .any(|(t, r)| !t.is_finite() || !r.is_finite() || *r < 0.)
                || f.windows(2).any(|w| w[0].0 >= w[1].0)
            {
                return Err(CountsError::InvalidInput(
                    "supply increasing detector times and finite nonnegative incident rates",
                ));
            }
            if f.windows(2).any(|w| w[0].1 != w[1].1) {
                source_knots.extend(f.iter().map(|(t, _)| t - scale.t0_us));
            }
        }
        let mut flux = Vec::new();
        let mut fallback = 0;
        let mut quadratures = Vec::new();
        let mut source_energies = Vec::new();
        let mut nodes = Vec::new();
        let mut run_starts = Vec::new();
        let mut first_bins = Vec::new();
        let mut minimum_energy_ev = f64::INFINITY;
        for (start, end) in runs {
            let quadrature = if let Some(base) = layout {
                base.quadratures[quadratures.len()].translated_response(
                    &calibration.resolution,
                    &edges[start..=end],
                    edges[start] - base.edges[start],
                    stop,
                )?
            } else {
                calibration.resolution.stencil_response(
                    &edges[start..=end],
                    &source_knots,
                    &features,
                    level,
                    config.nodes_per_bin,
                    config.pre_origin_limit,
                    stop,
                )?
            };
            if let Some(&last) = quadrature.grid.cell_boundaries().last() {
                let detector = if last == edges[end] {
                    data.bin_edges_us[end]
                } else {
                    last + scale.t0_us
                };
                minimum_energy_ev = minimum_energy_ev.min(
                    nereids_core::records::ScatteringLimit::energy_at(scale, detector),
                );
            }
            let local: Vec<_> = quadrature
                .grid
                .nodes()
                .iter()
                .map(|&t| {
                    config
                        .incident_flux
                        .as_ref()
                        .map_or(1., |f| crate::profile::interpolate(f, t + scale.t0_us))
                })
                .collect();
            fallback += quadrature
                .integrate(&local)?
                .iter()
                .filter(|&&m| m == 0.)
                .count();
            flux.extend(local);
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
            minimum_energy_ev,
            edges,
            peaks,
            fallback,
            plans,
            energies,
            quadratures,
            run_starts,
            first_bins,
            source_energies,
            flux,
            fixed_spectra,
            cached_spectra: Mutex::default(),
        })
    }
}

impl<'a> CountsModel<'a> {
    pub(crate) fn opaque_floor(&self, p: &[f64]) -> bool {
        self.data.background[0].is_some()
            && self.config.background_scales[0].free()
            && self
                .prediction_pairs(p, None)
                .is_ok_and(|pairs| pairs.iter().any(|pair| pair.b > 0. && pair.means().1 == 0.))
    }

    pub(crate) fn minimum_energy_ev(&self) -> f64 {
        self.prepared.minimum_energy_ev
    }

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
        let reference_energy = config
            .reference_energy_ev
            .unwrap_or_else(|| min.sqrt() * max.sqrt());
        if !reference_energy.is_finite() || reference_energy <= 0. {
            return Err(CountsError::InvalidInput(
                "normalization reference energy must be finite and positive",
            ));
        }
        let norm_start = parameters.len();
        for p in config.normalization.into_iter().chain(config.background) {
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
        Ok(Self {
            data,
            config,
            prepared,
            parameters,
            norm_start,
            reference_energy,
        })
    }

    pub(crate) fn detector_start(&self) -> usize {
        self.norm_start + self.config.normalization.len() + self.config.background.len()
    }

    pub(crate) fn background<'p>(&self, p: &'p [f64]) -> &'p [f64; 5] {
        p[self.norm_start + 3..self.detector_start()]
            .try_into()
            .unwrap()
    }

    pub(crate) fn fit_start(&self) -> Vec<f64> {
        self.parameters.iter().map(|p| p.initial).collect()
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
        stop: &dyn Fn() -> bool,
    ) -> Result<Vec<f64>, CountsError> {
        let probes = self
            .runs()
            .map(|(q, edges)| q.translated_response(pulse, edges, 0., stop))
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
        let mut jac = if derivatives {
            vec![vec![0.; p.len()]; bins]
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
        let norm = &p[self.norm_start..self.norm_start + 3];
        let background = self.background(p);
        let mut sample = Vec::with_capacity(self.prepared.energies.len());
        let mut direct = Vec::with_capacity(sample.capacity());
        let mut transmitted = Vec::with_capacity(sample.capacity());
        let mut log_energy = Vec::with_capacity(sample.capacity());
        for (j, &energy) in self.prepared.energies.iter().enumerate() {
            let Some(bin) = self.prepared.first_bins[j] else {
                sample.push(0.);
                direct.push(0.);
                transmitted.push(0.);
                log_energy.push(0.);
                continue;
            };
            let tau: f64 = sigma.iter().zip(p).map(|(s, n)| s[j] * n).sum();
            let z = (energy / self.reference_energy).ln();
            let baseline = norm[0] + z * (norm[1] + z * norm[2]);
            let attenuated = self.data.exposure_ratio * (-tau).exp();
            let signal = attenuated * baseline;
            let expected = if background[..4] == [0.; 4] {
                signal
            } else {
                signal
                    + self.data.exposure_ratio
                        * transmission_background(energy.sqrt(), background).0
            };
            if !baseline.is_finite() || baseline <= 0. {
                return Err(self.data.invalid_bin(bins + bin, "normalization", baseline));
            }
            if !expected.is_finite() {
                return Err(self
                    .data
                    .invalid_bin(bins + bin, "attenuated rate", expected));
            }
            sample.push(expected);
            direct.push(signal);
            transmitted.push(attenuated);
            log_energy.push(z);
        }
        let mut masses = Vec::new();
        let mut start = 0;
        for q in quadratures {
            let end = start + q.grid.nodes().len();
            let mass = q.integrate(&self.prepared.flux[start..end])?;
            let flat = if mass.contains(&0.) {
                Some(q.integrate(&vec![1.; end - start])?)
            } else {
                None
            };
            masses.push((mass, flat));
            start = end;
        }
        let project = |values: &[f64]| -> Result<Vec<f64>, CountsError> {
            let mut out = vec![0.; bins];
            let mut start = 0;
            for ((&bin, q), (mass, flat)) in self
                .prepared
                .run_starts
                .iter()
                .zip(quadratures)
                .zip(&masses)
            {
                let end = start + q.grid.nodes().len();
                let weighted: Vec<_> = values[start..end]
                    .iter()
                    .zip(&self.prepared.flux[start..end])
                    .map(|(v, w)| v * w)
                    .collect();
                let local = q.integrate(&weighted)?;
                let uniform = flat
                    .as_ref()
                    .map(|_| q.integrate(&values[start..end]))
                    .transpose()?;
                for (i, &m) in mass.iter().enumerate() {
                    out[bin + i] = if m == 0. {
                        uniform.as_ref().unwrap()[i] / flat.as_ref().unwrap()[i]
                    } else {
                        local[i] / m
                    };
                    if !out[bin + i].is_finite() {
                        return Err(CountsError::NumericalRange);
                    }
                }
                start = end;
            }
            Ok(out)
        };
        let ratios = project(&sample)?;
        for (i, &r) in ratios.iter().enumerate() {
            if r < 0. {
                return Err(self.data.invalid_bin(bins + i, "sample to open ratio", r));
            }
        }
        if derivatives {
            let mut column = |i: usize, value: &dyn Fn(usize) -> f64| -> Result<(), CountsError> {
                let values: Vec<_> = self
                    .prepared
                    .first_bins
                    .iter()
                    .enumerate()
                    .map(|(j, bin)| if bin.is_some() { value(j) } else { 0. })
                    .collect();
                for (row, v) in jac.iter_mut().zip(project(&values)?) {
                    row[i] = v;
                }
                Ok(())
            };
            for (i, xs) in sigma.iter().enumerate() {
                column(i, &|j| -direct[j] * xs[j])?;
            }
            column(groups, &|j| {
                -direct[j] * dsigma.iter().zip(p).map(|(s, n)| s[j] * n).sum::<f64>()
            })?;
            for i in 0..3 {
                column(self.norm_start + i, &|j| {
                    transmitted[j] * log_energy[j].powi(i as i32)
                })?;
            }
            for (i, term) in self.config.background.iter().enumerate() {
                if term.free() {
                    column(self.norm_start + 3 + i, &|j| {
                        let root = self.prepared.energies[j].sqrt();
                        self.data.exposure_ratio * transmission_background(root, background).1[i]
                    })?;
                }
            }
        }
        Ok((ratios, jac))
    }

    pub(crate) fn pairs(
        &self,
        p: &[f64],
        ratios: &[f64],
        beam: Option<&[f64]>,
    ) -> Result<Vec<crate::profile::Pair>, CountsError> {
        let mut pairs = Vec::with_capacity(ratios.len());
        for (i, &r) in ratios.iter().enumerate() {
            let mut scales = p[self.detector_start()..].iter();
            let [a, d] = self.data.background.each_ref().map(|shape| {
                shape
                    .as_ref()
                    .filter(|_| self.data.included(i))
                    .map_or(0., |v| v[i] * scales.next().unwrap())
            });
            let b = if !self.data.included(i) {
                0.
            } else if let Some(open) = beam {
                open[i]
            } else {
                crate::profile::beam(
                    self.data.open[i] as f64,
                    self.data.sample[i] as f64,
                    r,
                    a,
                    d,
                )
            };
            let pair = crate::profile::Pair { b, r, a, d };
            let (u, v) = pair.means();
            for (row, mu, y) in [
                (i, u, self.data.open[i]),
                (i + ratios.len(), v, self.data.sample[i]),
            ] {
                if !mu.is_finite()
                    || mu < 0.
                    || (beam.is_none() && self.data.included(i) && mu == 0. && y > 0)
                {
                    return Err(self.data.invalid_bin(row, "expected count", mu));
                }
            }
            pairs.push(pair);
        }
        Ok(pairs)
    }

    pub(crate) fn prediction_pairs(
        &self,
        p: &[f64],
        beam: Option<&[f64]>,
    ) -> Result<Vec<crate::profile::Pair>, CountsError> {
        let (ratios, _) = self.evaluate(p, false)?;
        let mut pairs = self.pairs(p, &ratios, beam)?;
        // Only reported predictions have gaps. The solver needs finite working values.
        for (i, pair) in pairs.iter_mut().enumerate() {
            if !self.data.included(i) {
                pair.b = f64::NAN;
                pair.r = f64::NAN;
            }
        }
        Ok(pairs)
    }

    pub(crate) fn spectra(&self, p: &[f64]) -> Result<crate::CountPrediction, CountsError> {
        let mut out = crate::CountPrediction {
            minimum_energy_ev: self.minimum_energy_ev(),
            ..Default::default()
        };
        for (i, pair) in self.prediction_pairs(p, None)?.iter().enumerate() {
            let (o, s) = pair.means();
            out.open.push(o);
            out.sample.push(s);
            out.transmission.push(pair.r / self.data.exposure_ratio);
            out.residuals.push(if self.data.included(i) {
                pair.residual(self.data.open[i] as f64, self.data.sample[i] as f64)
            } else {
                0.
            });
        }
        Ok(out)
    }

    pub(crate) fn projected(
        &self,
        p: &[f64],
        ratios: &[f64],
        rows: Vec<Vec<f64>>,
        offset: usize,
    ) -> Result<Vec<Vec<f64>>, CountsError> {
        let mut jac = vec![vec![0.; offset + p.len()]; 2 * ratios.len()];
        for (i, (pair, row)) in self.pairs(p, ratios, None)?.iter().zip(rows).enumerate() {
            if !self.data.included(i) {
                continue;
            }
            for (j, v) in row.iter().enumerate() {
                let mut da = 0.;
                let mut ds = pair.b * v;
                let mut k = offset + self.detector_start();
                for (arm, shape) in self.data.background.iter().enumerate() {
                    if let Some(shape) = shape {
                        if j == k {
                            if arm == 0 {
                                da = shape[i];
                            } else {
                                ds = shape[i];
                            }
                        }
                        k += 1;
                    }
                }
                let (o, s) = pair.project(da, ds);
                jac[i][j] = o;
                jac[i + ratios.len()][j] = s;
            }
        }
        Ok(jac)
    }

    pub(crate) fn predict(&self, p: &[f64]) -> Result<(Vec<f64>, Vec<f64>), CountsError> {
        let (ratios, _) = self.evaluate(p, false)?;
        Ok(self
            .pairs(p, &ratios, None)?
            .iter()
            .map(|pair| pair.means())
            .unzip())
    }
    pub(crate) fn jacobian(&self, p: &[f64]) -> Result<Vec<Vec<f64>>, CountsError> {
        let (ratios, jac) = self.evaluate(p, true)?;
        self.projected(p, &ratios, jac, 0)
    }
}

impl PoissonModel for CountsModel<'_> {
    fn has_background(&self) -> bool {
        self.data.background.iter().any(Option::is_some)
    }
    fn bins(&self, _: &[Option<u64>]) -> usize {
        self.data.informative_bins()
    }
    fn reported_bins(&self, _: &[Option<u64>]) -> usize {
        self.data.supported_bins(self.config)
    }
    fn singular_information(&self, columns: &[usize]) -> PoissonError {
        let names = crate::fit::counts_parameter_names(self.config, self.data);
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

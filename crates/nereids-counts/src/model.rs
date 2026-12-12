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
    coefficients: usize,
    pub(crate) plans: Vec<GroupPlan<'a>>,
    cached_spectra: Mutex<Option<(f64, Arc<Spectra>)>>,
    energies: Vec<f64>,
    source_energies: Vec<f64>,
    quadratures: Vec<DetectorQuadrature>,
    run_starts: Vec<usize>,
    first_bins: Vec<Option<usize>>,
    resolution: Resolution,
    basis: Vec<Vec<f64>>,
    fixed_spectra: Option<Spectra>,
}

pub(crate) struct CountsModel<'a> {
    data: &'a CountsData,
    config: &'a CountsConfig,
    prepared: std::sync::Arc<Prepared<'a>>,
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
    fn check_zero_flux(
        &self,
        nodes: &[usize],
        limit: f64,
        data: &CountsData,
    ) -> Result<(), CountsError> {
        let mut offset = 0;
        for (&start, q) in self.run_starts.iter().zip(&self.quadratures) {
            let n = q.grid.nodes().len();
            let base = offset;
            offset += n;
            let lo = nodes.partition_point(|&j| j < base);
            let hi = nodes.partition_point(|&j| j < offset);
            let indices = &nodes[lo..hi];
            if indices.is_empty() {
                continue;
            }
            let mut mask = vec![0.; n];
            for &j in indices {
                mask[j - base] = 1.;
            }
            let combined = q.integrate(&mask)?;
            for (w, bin) in mask.iter_mut().zip(&self.first_bins[base..offset]) {
                *w = if bin.is_some() { 1. } else { 0. };
            }
            let flat = q.integrate(&mask)?;
            let checked: Vec<_> = combined
                .iter()
                .zip(&flat)
                .enumerate()
                .filter_map(|(k, (&w, &m))| (w > limit * m).then_some(k))
                .collect();
            if checked.is_empty() {
                continue;
            }
            let edges = &self.edges[start..=start + flat.len()];
            for &j in indices {
                let local = j - base;
                let time = q.grid.nodes()[local];
                let row = self.resolution.detector_bin_probabilities(&[time], edges)?;
                let weight = q.grid.weights()[local];
                if let Some(&k) = checked
                    .iter()
                    .find(|&&k| weight * row[0][k] > limit * flat[k])
                {
                    let bin = start + k;
                    let centre = data.bin_edges_us[bin].midpoint(data.bin_edges_us[bin + 1]);
                    let fraction = weight * row[0][k] / flat[k];
                    return Err(CountsError::Physics(format!(
                        "open bin {bin} at {centre:.6} µs has zero beam flux at incident flight time {time:.6} µs, carrying {fraction:.8e} of the bin response (limit {limit:.8e})"
                    )));
                }
            }
        }
        Ok(())
    }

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
        Self::with_stencil(
            data,
            calibration,
            config,
            level,
            shared,
            sources,
            &calibration.resolution,
            &[],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn with_stencil(
        data: &CountsData,
        calibration: &Calibration,
        config: &'a CountsConfig,
        level: usize,
        shared: Option<&[GroupPlan<'a>]>,
        sources: Option<&Sources>,
        layout: &Resolution,
        probes: &[Resolution],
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
        if config.interior_knots != 0 {
            let mut first = f64::INFINITY;
            let mut last = f64::NEG_INFINITY;
            for &(start, end) in &runs {
                let (low, high) = layout
                    .stencil_window(&edges[start..=end], config.pre_origin_limit, probes)?
                    .bounds;
                if low <= 0. || !high.is_finite() {
                    return Err(nereids_physics::resolution::ResolutionError::GridRange.into());
                }
                first = first.min(low);
                last = last.max(high);
            }
            let knots = BeamSpline::on_interval(first, last, config.interior_knots)?;
            source_knots.extend(knots.interior_knots());
        }
        let mut first = f64::INFINITY;
        let mut last = f64::NEG_INFINITY;
        let mut quadratures = Vec::new();
        let mut source_energies = Vec::new();
        let mut nodes = Vec::new();
        let mut run_starts = Vec::new();
        let mut first_bins = Vec::new();
        for (start, end) in runs {
            let quadrature = layout.stencil_quadrature(
                &edges[start..=end],
                &source_knots,
                &features,
                level,
                config.nodes_per_bin,
                config.pre_origin_limit,
                probes,
            )?;
            let quadrature = if probes.is_empty() {
                quadrature
            } else {
                quadrature.translated_response(&calibration.resolution, &edges[start..=end], 0.)?
            };
            let boundaries = quadrature.grid.cell_boundaries();
            // The nuisance beam's knot interval belongs to the trial prediction.
            let (lo, hi) = if probes.is_empty() {
                (boundaries[0], boundaries[boundaries.len() - 1])
            } else {
                calibration
                    .resolution
                    .detector_window(&edges[start..=end], config.pre_origin_limit)?
                    .bounds
            };
            first = first.min(lo);
            last = last.max(hi);
            nodes.extend_from_slice(quadrature.grid.nodes());
            source_energies.extend(
                quadrature
                    .source_nodes()
                    .iter()
                    .map(|&t| nominal.energy_ev(t)),
            );
            first_bins.extend(quadrature.grid.nodes().iter().enumerate().map(|(j, t)| {
                if (lo..=hi).contains(t) {
                    quadrature.first_receiving_bin(j).map(|i| start + i)
                } else {
                    None
                }
            }));
            run_starts.push(start);
            quadratures.push(quadrature);
        }
        let energies: Vec<_> = nodes.iter().map(|&u| nominal.energy_ev(u)).collect();
        let spline = BeamSpline::on_interval(first, last, config.interior_knots)?;
        let beam_nodes: Vec<_> = nodes
            .iter()
            .zip(&first_bins)
            .filter_map(|(&t, bin)| bin.map(|_| t))
            .collect();
        let mut rows = spline.design(&beam_nodes)?.into_iter();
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
            coefficients: spline.coefficient_count(),
            plans,
            energies,
            quadratures,
            run_starts,
            first_bins,
            resolution: calibration.resolution.clone(),
            source_energies,
            basis,
            fixed_spectra,
            cached_spectra: Mutex::default(),
        })
    }
}

impl<'a> CountsModel<'a> {
    pub(crate) fn background(&self) -> &[Option<Arc<[f64]>>; 2] {
        &self.data.background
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
        let beam_start = parameters.len();
        let n = prepared.coefficients;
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
                if c.len() != n || c.iter().any(|v| !v.is_finite()) {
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

    fn evaluate(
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
        let mut flux = Vec::with_capacity(self.prepared.energies.len());
        let mut sample = Vec::with_capacity(flux.capacity());
        let mut transmitted = Vec::with_capacity(flux.capacity());
        let mut log_energy = Vec::with_capacity(flux.capacity());
        let (coeff, gain) = match &self.config.beam {
            Beam::Free => (beam, 0.),
            Beam::FixedShape(c) => (c.as_slice(), beam[0]),
        };
        let moderator = matches!(self.prepared.resolution, Resolution::IkedaCarpenter(_));
        let mut zero_flux = Vec::new();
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
            if moderator && incident == 0. {
                zero_flux.push(j);
            }
            if !incident.is_finite()
                || (!moderator && incident == 0.)
                || !expected.is_finite()
                || baseline <= 0.
            {
                if moderator {
                    let (arm, quantity, value) = if !incident.is_finite() {
                        ("open", "beam flux", incident)
                    } else if !baseline.is_finite() || baseline <= 0. {
                        ("sample", "normalization", baseline)
                    } else {
                        ("sample", "attenuated rate", expected)
                    };
                    let time =
                        self.data.bin_edges_us[bin].midpoint(self.data.bin_edges_us[bin + 1]);
                    let incident_time = self.prepared.nominal.tof_us(energy);
                    return Err(CountsError::Physics(format!(
                        "{arm} bin {bin} at {time:.6} µs has invalid {quantity} {value:.8e} at incident flight time {incident_time:.6} µs"
                    )));
                }
                return Err(CountsError::InvalidPrediction);
            }
            flux.push(incident);
            sample.push(expected);
            transmitted.push(attenuated);
            log_energy.push(z);
        }
        if !zero_flux.is_empty() {
            self.prepared
                .check_zero_flux(&zero_flux, self.config.pre_origin_limit, self.data)?;
        }
        let project = |values: &[f64]| -> Result<Vec<f64>, CountsError> {
            let mut out = vec![0.; bins];
            let mut start = 0;
            for (&bin, q) in self
                .prepared
                .run_starts
                .iter()
                .zip(&self.prepared.quadratures)
            {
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

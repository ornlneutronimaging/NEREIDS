use crate::poisson::{PoissonError, PoissonModel};
use crate::{
    Beam, BeamSpline, Calibration, CountsConfig, CountsData, CountsError, FlightTimeGrid, Parameter,
};
use nereids_core::units::EnergyScale;
use nereids_physics::{doppler, xs::CrossSectionPlan};

type GroupPlan<'a> = Vec<(CrossSectionPlan<'a>, f64)>;
type Spectra = (Vec<Vec<f64>>, Vec<Vec<f64>>);

pub(crate) struct Prepared<'a> {
    edges: Vec<f64>,
    nominal: EnergyScale,
    peaks: Vec<f64>,
    coefficients: usize,
    plans: Vec<GroupPlan<'a>>,
    energies: Vec<f64>,
    response: Vec<Vec<(usize, f64)>>,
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
) -> Result<Spectra, CountsError> {
    let mut values = Vec::new();
    let mut slopes = Vec::new();
    for group in plans {
        let mut value = vec![0.0; energies.len()];
        let mut slope = vec![0.0; energies.len()];
        for (plan, fraction) in group {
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
        values.push(value);
        slopes.push(slope);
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
        if edges[0] <= 0.0
            || edges.iter().any(|x| !x.is_finite())
            || edges.windows(2).any(|x| x[0] >= x[1])
        {
            return Err(CountsError::InvalidInput(
                "detector times relative to t0 must be positive and increasing",
            ));
        }
        let nominal = EnergyScale::nominal(path);
        let last = edges[edges.len() - 1];
        let (low, high) = calibration
            .resolution
            .detector_flight_bounds(edges[0], last)?;
        if low <= 0.0 || !high.is_finite() {
            return Err(CountsError::InvalidInput(
                "resolution support exceeds positive finite flight times",
            ));
        }
        let margin_below = edges[0] - low;
        let margin_above = high - last;
        let mut plans = Vec::new();
        let mut peaks = Vec::new();
        let mut features = Vec::new();
        for group in &config.groups {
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
                let material = CrossSectionPlan::new(isotope)?;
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
        let base = FlightTimeGrid::new(&edges, 1, margin_below, margin_above)?;
        let times = base.cell_boundaries();
        let original: Vec<_> = times.iter().rev().map(|&u| nominal.energy_ev(u)).collect();
        let refined = nereids_physics::resolution::refine_energy_grid(
            &original,
            &features,
            level,
            config.nodes_per_bin,
        )?;
        let boundaries = refined
            .iter()
            .rev()
            .map(|&e| match original.binary_search_by(|v| v.total_cmp(&e)) {
                Ok(i) => times[times.len() - 1 - i],
                Err(_) => nominal.tof_us(e),
            })
            .collect();
        let grid = FlightTimeGrid::on_boundaries(boundaries, config.nodes_per_bin)?;
        let energies: Vec<_> = grid.nodes().iter().map(|&u| nominal.energy_ev(u)).collect();
        let response = calibration
            .resolution
            .detector_bin_probabilities(grid.nodes(), &edges)?
            .into_iter()
            .zip(grid.weights())
            .map(|(row, w)| {
                row.into_iter()
                    .enumerate()
                    .filter(|(_, p)| *p != 0.0)
                    .map(|(k, p)| (k, p * w))
                    .collect()
            })
            .collect();
        let spline = BeamSpline::log_uniform(&grid, config.interior_knots)?;
        let basis = spline.design(grid.nodes())?;
        let fixed_spectra = if config.temperature.free() {
            None
        } else {
            Some(spectra(
                &plans,
                &energies,
                config.temperature.initial,
                true,
            )?)
        };
        Ok(Self {
            nominal,
            edges,
            peaks,
            coefficients: spline.coefficient_count(),
            plans,
            energies,
            response,
            basis,
            fixed_spectra,
        })
    }
}

impl<'a> CountsModel<'a> {
    pub(crate) fn new(
        data: &'a CountsData,
        calibration: &Calibration,
        config: &'a CountsConfig,
    ) -> Result<Self, CountsError> {
        Self::at_level(data, calibration, config, 0)
    }

    pub(crate) fn at_level(
        data: &'a CountsData,
        calibration: &Calibration,
        config: &'a CountsConfig,
        level: usize,
    ) -> Result<Self, CountsError> {
        let prepared = std::sync::Arc::new(Prepared::new(data, calibration, config, level)?);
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
            owned = spectra(
                &self.prepared.plans,
                &self.prepared.energies,
                p[groups],
                false,
            )?;
            &owned
        };
        let beam = &p[self.beam_start..self.norm_start];
        let norm = &p[self.norm_start..self.norm_start + 3];
        for (j, &energy) in self.prepared.energies.iter().enumerate() {
            let basis = &self.prepared.basis[j];
            let (coeff, gain) = match &self.config.beam {
                Beam::Free => (beam, 0.0),
                Beam::FixedShape(c) => (c.as_slice(), beam[0]),
            };
            let flux = (gain + basis.iter().zip(coeff).map(|(b, c)| b * c).sum::<f64>()).exp();
            let tau: f64 = sigma.iter().zip(p).map(|(s, n)| s[j] * n).sum();
            let trans = (-tau).exp();
            let z = (energy / self.reference_energy).ln();
            let baseline = norm[0] + z * (norm[1] + z * norm[2]);
            let attenuated = self.data.exposure_ratio * flux * trans;
            let sample = attenuated * baseline;
            if !flux.is_finite() || flux <= 0.0 || !sample.is_finite() || baseline <= 0.0 {
                return Err(CountsError::InvalidPrediction);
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
                for (k, &v) in shape.iter().enumerate() {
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

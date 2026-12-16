use super::*;

pub(super) fn spectra(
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

impl CountsModel<'_> {
    pub(crate) fn max_pre_origin_fraction(&self) -> f64 {
        self.prepared
            .quadratures
            .iter()
            .map(|q| q.max_pre_origin_fraction)
            .fold(0., f64::max)
    }

    pub(super) fn moving(&self, p: &[f64]) -> bool {
        let i = self.prepared.plans.len();
        self.prepared.thermal.is_some()
            && p.get(i).is_some_and(|&t| {
                self.prepared.quadratures.iter().any(|q| {
                    self.prepared.plans.iter().flatten().any(|(plan, _)| {
                        q.temperature_sensitive(plan, t.max(self.prepared.grid_temperature))
                    })
                })
            })
    }

    pub(super) fn at_temperature<T>(
        &self,
        t: f64,
        apply: impl FnOnce(&CountsModel<'_>) -> Result<T, CountsError>,
    ) -> Result<T, CountsError> {
        let (cal, level) = self.prepared.thermal.as_ref().unwrap();
        let mut config = self.config.clone();
        config.temperature.initial = t;
        let grid = Prepared::with_stencil(
            self.data,
            cal,
            &config,
            *level,
            Some(&self.prepared.plans),
            None,
            Some(&self.prepared),
        )?;
        apply(&CountsModel::for_region(
            self.data,
            &config,
            Arc::new(grid),
        )?)
    }

    pub(crate) fn fitted_omission(&self, p: &[f64]) -> Result<f64, CountsError> {
        let Some((cal, _)) = self.prepared.thermal.as_ref() else {
            return Ok(self.max_pre_origin_fraction());
        };
        self.omission_at(p, &cal.resolution)
    }

    pub(crate) fn omission_at(&self, p: &[f64], pulse: &Resolution) -> Result<f64, CountsError> {
        if !self.moving(p) {
            return self.final_omission(pulse);
        }
        self.at_temperature(p[self.prepared.plans.len()], |m| m.final_omission(pulse))
    }

    pub(crate) fn predict_shape(
        &self,
        p: &[f64],
        pulse: &Resolution,
    ) -> Result<Vec<f64>, CountsError> {
        if self.moving(p) {
            return self.at_temperature(p[self.prepared.plans.len()], |m| m.on_pulse(p, pulse));
        }
        self.on_pulse(p, pulse)
    }

    fn on_pulse(&self, p: &[f64], pulse: &Resolution) -> Result<Vec<f64>, CountsError> {
        let probes = self
            .runs()
            .map(|(q, edges)| q.translated_response(pulse, edges, 0.))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(self.evaluate_on(p, false, &probes)?.0)
    }
    pub(super) fn thermal(
        &self,
        p: &[f64],
        derivatives: bool,
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>), CountsError> {
        let i = self.prepared.plans.len();
        let t = p[i];
        let evaluate = |t, d| {
            let mut trial = p.to_vec();
            trial[i] = t;
            self.at_temperature(t, |m| m.evaluate_on(&trial, d, &m.prepared.quadratures))
        };
        let (y, mut jac) = evaluate(t, derivatives)?;
        if derivatives {
            let mut h = f64::EPSILON.cbrt() * t.max(1.);
            let mut retries = f64::MANTISSA_DIGITS;
            let (lo, hi, width) = loop {
                let a = (t - h).max(self.config.temperature.lower);
                let b = (t + h).min(self.config.temperature.upper);
                match (evaluate(a, false), evaluate(b, false)) {
                    (Ok((lo, _)), Ok((hi, _))) => break (lo, hi, b - a),
                    (Err(e), _) if !e.infeasible_pulse() => return Err(e),
                    (_, Err(e)) if !e.infeasible_pulse() => return Err(e),
                    (Ok((lo, _)), _) if a < t => break (lo, y.clone(), t - a),
                    (_, Ok((hi, _))) if b > t => break (y.clone(), hi, b - t),
                    (Err(e), _) | (_, Err(e)) => {
                        h *= 0.5;
                        if retries == 0 || t - h == t || t + h == t {
                            return Err(e);
                        }
                        retries -= 1;
                    }
                }
            };
            for ((row, x), z) in jac.iter_mut().zip(lo).zip(hi) {
                row[i] = (z - x) / width;
            }
        }
        Ok((y, jac))
    }
}

impl<'a> Prepared<'a> {
    pub(crate) fn with_stencil(
        data: &CountsData,
        calibration: &Calibration,
        config: &'a CountsConfig,
        level: usize,
        shared: Option<&[GroupPlan<'a>]>,
        sources: Option<&Sources>,
        layout: Option<&Self>,
    ) -> Result<Self, CountsError> {
        Self::at_grid_temperature(
            data,
            calibration,
            config,
            level,
            shared,
            sources,
            layout,
            config.temperature.initial,
        )
    }
}

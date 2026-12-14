use super::*;
impl Scoring {
    fn interpolate_step(
        &self,
        p: &[f64],
        trial: &[f64],
        bounds: &Bounds,
        reduction: f64,
        max_multiplier: f64,
    ) -> Option<Vec<f64>> {
        let slope = self
            .free
            .iter()
            .zip(&self.score)
            .map(|(&i, g)| g * (trial[i] - p[i]))
            .sum::<f64>();
        let curvature = 2. * (slope - reduction);
        if !(slope > 0. && curvature > 0.) {
            return None;
        }
        let multiplier = (slope / curvature).min(32.).min(max_multiplier);
        let mut candidate = p.to_vec();
        for &i in &self.free {
            candidate[i] =
                nereids_core::solver::project_step(p[i], multiplier * (trial[i] - p[i]), bounds[i]);
        }
        Some(candidate)
    }

    pub(super) fn step(
        &self,
        model: &impl PoissonModel,
        counts: &[Option<u64>],
        parameters: &[f64],
        bounds: &Bounds,
        stationary: bool,
        included: usize,
        truncated: bool,
    ) -> Result<Step, PoissonError> {
        let deviance = self.fitted_deviance;
        const HALVINGS: usize = 15;

        let mut last_invalid = None;
        let mut size = None;
        let mut remember = |error| match error {
            PoissonError::Model(crate::CountsError::Resolution(
                e @ nereids_physics::resolution::ResolutionError::ResponseSize { .. },
            )) => size = Some(Box::new(e)),
            PoissonError::Model(
                crate::CountsError::PreOriginLimit(_)
                | crate::CountsError::Resolution(
                    nereids_physics::resolution::ResolutionError::PreOrigin { .. },
                ),
            ) => {}
            e => last_invalid = Some(e),
        };
        let mut valid_trial = false;
        let mut search =
            |direction: &[f64], small_gain: Option<f64>| -> Result<Option<Step>, PoissonError> {
                let logs = model.log_intensities();
                let largest = self
                    .free
                    .iter()
                    .zip(direction)
                    .filter(|(i, _)| logs.contains(i))
                    .map(|(_, d)| d.abs())
                    .fold(0., f64::max);
                let limit = MAX_LOG_INTENSITY_STEP / largest;
                let mut fraction = limit.min(1.);
                for _ in 0..=HALVINGS {
                    let mut trial = parameters.to_vec();
                    for (&i, &delta) in self.free.iter().zip(direction) {
                        trial[i] = nereids_core::solver::project_step(
                            parameters[i],
                            fraction * delta,
                            bounds[i],
                        );
                    }
                    if trial == parameters {
                        if stationary || fraction == 1. && small_gain.is_some() {
                            return Ok(Some(Step::Stationary));
                        }
                        break;
                    }
                    if trial.iter().all(|x| x.is_finite()) {
                        let evaluate = |mu: Vec<f64>| {
                            let value = half_deviance(counts, &mu)?;
                            let (gain, scale) = self.reduction(counts, &mu);
                            Ok((value, mu, gain, scale))
                        };
                        let mut constrained = false;
                        let value = match feasible_trial(model, parameters, &mut trial) {
                            Ok((mu, limit)) => {
                                if let Some(reason) = limit {
                                    constrained = true;
                                    let d: Vec<_> = self
                                        .free
                                        .iter()
                                        .map(|&j| trial[j] - parameters[j])
                                        .collect();
                                    let pred = trust::predicted(&self.score, &self.information, &d);
                                    if truncated && negligible_gain(pred, deviance) {
                                        return Err(PoissonError::Model(
                                            CountsError::PreOriginLimit(reason),
                                        ));
                                    }
                                }
                                evaluate(mu)
                            }
                            Err(e @ PoissonError::Model(CountsError::PreOriginLimit(_)))
                                if !stationary =>
                            {
                                return Err(e);
                            }
                            Err(e) => Err(e),
                        };
                        match value {
                            Ok((_, _, gain, scale))
                                if stationary && gain <= 4. * f64::EPSILON * deviance
                                    || fraction == 1.
                                        && gain <= GAIN_ROUNDOFF * scale.max(deviance)
                                        && small_gain.is_some_and(|predicted| {
                                            (gain - predicted).abs() <= GAIN_ROUNDOFF * deviance
                                        }) =>
                            {
                                return Ok(Some(Step::Stationary));
                            }
                            Ok((mut value, mut mu, gain, _)) if gain > 0. => {
                                if model.integrated_beam_only()
                                    && let Some(candidate) = self.interpolate_step(
                                        parameters,
                                        &trial,
                                        bounds,
                                        gain,
                                        limit / fraction,
                                    )
                                    && let Ok((v, m, improved, _)) =
                                        model.expected(&candidate).and_then(evaluate)
                                    && improved > gain
                                {
                                    (trial, value, mu) = (candidate, v, m);
                                }
                                let linear = model.jacobian(&trial).and_then(|jac| {
                                    Self::evaluate(
                                        counts,
                                        mu,
                                        &jac,
                                        &active_bounds(&trial, bounds),
                                        included,
                                    )
                                });
                                match linear {
                                    Ok(scoring) => {
                                        return Ok(Some(Step::Accepted {
                                            constrained,
                                            parameters: trial,
                                            deviance: value,
                                            scoring,
                                        }));
                                    }
                                    Err(
                                        e @ PoissonError::Model(
                                            crate::CountsError::DerivativeWorker { .. },
                                        ),
                                    ) => return Err(e),
                                    Err(
                                        e @ (PoissonError::Model(_)
                                        | PoissonError::Overflow { .. }
                                        | PoissonError::NumericalRange
                                        | PoissonError::NonFiniteJacobian { .. }),
                                    ) => remember(e),
                                    Err(e) => return Err(e),
                                }
                            }
                            Ok(_) => valid_trial = true,
                            Err(
                                e @ (PoissonError::InvalidExpected(_)
                                | PoissonError::NumericalRange
                                | PoissonError::Model(_)),
                            ) => remember(e),
                            Err(e) => return Err(e),
                        }
                    }
                    fraction *= 0.5;
                }
                Ok(None)
            };
        let finish =
            |step: Option<Step>,
             valid: bool,
             invalid: Option<PoissonError>,
             size: Option<Box<nereids_physics::resolution::ResolutionError>>| {
                if let Some(step) = step {
                    return Ok(step);
                }
                let invalid = match invalid {
                    Some(PoissonError::Model(e @ crate::CountsError::InvalidBin { .. })) => {
                        Some(Box::new(e))
                    }
                    Some(e) if !valid && !stationary && size.is_none() => return Err(e),
                    _ => None,
                };
                Ok(Step::NoDescent { invalid, size })
            };
        if self.irregular {
            // At zero mean the likelihood has a one-sided score but no finite Fisher weight.
            let direction: Vec<_> = self
                .score
                .iter()
                .zip(&self.free)
                .map(|(&s, &i)| {
                    if s == 0.0 {
                        0.0
                    } else {
                        s.signum() * parameters[i].abs().max(1.0)
                    }
                })
                .collect();
            return finish(search(&direction, None)?, valid_trial, last_invalid, size);
        }
        let local: Vec<_> = self.free.iter().map(|&j| parameters[j]).collect();
        let limits: Vec<_> = self.free.iter().map(|&j| bounds[j]).collect();
        let indices: Vec<_> = (0..local.len()).collect();
        for damping in [0.0, 1e-4, 1e-2, 1.0, 100.0, 1e4] {
            if let Ok(direction) =
                self.direction(&self.information, &local, &limits, &indices, damping)
            {
                let small_gain = if damping == 0. {
                    self.roundoff_gain(&local, &direction, deviance)
                } else {
                    None
                };
                if let Some(step) = search(&direction, small_gain)? {
                    return Ok(step);
                }
            }
        }
        let diagonal: Vec<_> = self
            .score
            .iter()
            .enumerate()
            .map(|(i, &s)| {
                if s == 0.0 {
                    0.0
                } else {
                    s / self.information[i][i]
                }
            })
            .collect();
        if diagonal.iter().all(|v| v.is_finite()) {
            return finish(search(&diagonal, None)?, valid_trial, last_invalid, size);
        }
        Err(PoissonError::NumericalRange)
    }
}

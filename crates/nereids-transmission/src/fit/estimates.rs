use super::*;

impl TransmissionFit {
    pub fn bound_parameters(&self) -> impl Iterator<Item = &str> {
        self.parameters
            .iter()
            .filter(|p| matches!(p.bound, ActiveBound::Lower | ActiveBound::Upper))
            .map(|p| p.name.as_str())
    }

    pub fn errors_conditional(&self) -> bool {
        self.bound_parameters().next().is_some()
    }
}

impl Prepared<'_> {
    pub(super) fn unbounded_at_zero(&self) -> bool {
        let mut unbounded = false;
        for &(role, parameter) in &self.entries {
            let lower = match parameter {
                Parameter::Fixed(value) => value,
                Parameter::Free { lower, .. } => lower,
            };
            match role {
                Role::Density(_) => {
                    unbounded |= matches!(
                        parameter,
                        Parameter::Free {
                            upper: f64::INFINITY,
                            ..
                        }
                    );
                }
                Role::Normalization(0) | Role::Background(0..=3) if lower < 0. => return false,
                Role::Normalization(1..=2) if !matches!(parameter, Parameter::Fixed(0.)) => {
                    return false;
                }
                _ => {}
            }
        }
        unbounded
    }

    pub(super) fn estimates(
        &self,
        state: &LmState,
        covariance: &[Vec<f64>],
        undetermined: &[usize],
    ) -> Vec<Estimate> {
        let mut fitted = state
            .parameters
            .iter()
            .copied()
            .zip(state.active_bounds.iter().copied())
            .enumerate();
        let mut errors = covariance.iter().enumerate().map(|(i, row)| row[i].sqrt());
        self.entries
            .iter()
            .zip(&self.names)
            .map(|(&(role, parameter), name)| {
                let (value, bound, identified) = match parameter {
                    Parameter::Fixed(x) => (x, ActiveBound::Fixed, false),
                    Parameter::Free { .. } => {
                        let (j, (x, b)) = fitted.next().unwrap();
                        (
                            if self.variance.contains(&j) {
                                x.sqrt()
                            } else {
                                x
                            },
                            b,
                            !undetermined.contains(&j),
                        )
                    }
                };
                let standard_error = if identified && bound == ActiveBound::Free {
                    errors.next()
                } else {
                    None
                };
                Estimate {
                    role,
                    name: name.clone(),
                    value,
                    bound,
                    standard_error,
                }
            })
            .collect()
    }
}

pub(super) fn line_coverage(
    times: &[f64],
    edges: Option<&[f64]>,
    config: &TransmissionConfig<'_>,
) -> Option<Vec<LineCoverage>> {
    let layout = &config.layout;
    if matches!(layout.temperature_k, Parameter::Fixed(_)) {
        return None;
    }
    let scale = EnergyScale {
        t0_us: layout.time_zero_us.value(),
        flight_path_m: layout.path_m.value(),
    };
    let mut centers = Vec::new();
    for (group, density) in config.groups.iter().zip(&layout.densities) {
        if matches!(density, Parameter::Fixed(0.0)) {
            continue;
        }
        for (isotope, fraction) in group {
            if *fraction == 0.0 {
                continue;
            }
            for range in &isotope.ranges {
                let ordinary = range
                    .l_groups
                    .iter()
                    .flat_map(|g| g.resonances.iter().map(|r| r.energy));
                let limited = range
                    .rml
                    .iter()
                    .flat_map(|r| &r.spin_groups)
                    .flat_map(|g| g.resonances.iter().map(|r| r.energy));
                centers.extend(
                    ordinary
                        .chain(limited)
                        .filter(|&e| {
                            e > 0.0
                                && e >= range.energy_low
                                && e <= range.energy_high
                                && range.is_evaluable(e)
                        })
                        .map(|e| scale.tof_us(e)),
                );
            }
        }
    }
    centers.sort_by(f64::total_cmp);

    let contains = |a: f64, b: f64| {
        let i = centers.partition_point(|&c| c < a.min(b));
        centers.get(i).is_some_and(|&c| c <= a.max(b))
    };
    Some(
        times
            .iter()
            .enumerate()
            .map(|(i, &time)| LineCoverage {
                at_point: edges.map_or_else(|| contains(time, time), |e| contains(e[i], e[i + 1])),
                from_previous: i > 0 && contains(times[i - 1], time),
            })
            .collect(),
    )
}

impl TransmissionFit {
    /// Returns the unscaled inverse information on determined interior terms.
    pub fn conditional_covariance(&self) -> &[Vec<f64>] {
        &self.covariance
    }

    pub(super) fn screen(&mut self, layout: &Layout, unweighted: bool) {
        use nereids_core::records::BoundEffect;
        let scale = if unweighted {
            (self.degrees_of_freedom > 0)
                .then(|| (self.chi_square / self.degrees_of_freedom as f64).sqrt())
        } else {
            Some(1.)
        };
        let targets: Vec<_> = self
            .parameters
            .iter()
            .enumerate()
            .filter_map(|(i, p)| p.standard_error.map(|s| (i, s * s)))
            .collect();
        let mut effects = vec![];
        let entries = layout.free_parameters();
        for (j, mut covariance) in std::mem::take(&mut self.releases) {
            let (role, _, (lo, hi)) = entries[j];
            let name = &self
                .parameters
                .iter()
                .find(|p| p.role == role)
                .unwrap()
                .name;
            if let Some(c) = &mut covariance {
                for (k, &(i, _)) in targets.iter().enumerate() {
                    if matches!(self.parameters[i].role, Role::Resolution(4 | 5))
                        && matches!(layout.instrument, crate::Instrument::Moderator(_))
                        && entries
                            .iter()
                            .any(|(role, x, _)| *role == self.parameters[i].role && *x > 0.)
                    {
                        c[k][k] /= (2. * self.parameters[i].value).powi(2);
                    }
                }
            }
            let width = if matches!(role, Role::Resolution(4 | 5))
                && matches!(layout.instrument, crate::Instrument::Moderator(_))
                && entries[j].1 > 0.
            {
                hi.powi(2) - lo.max(0.).powi(2)
            } else {
                hi - lo
            };
            effects.extend(BoundEffect::check(
                name,
                width,
                scale,
                &targets,
                covariance.as_deref(),
            ));
        }
        for e in &effects {
            self.parameters[e.target].standard_error = None;
        }
        self.bound_effects = Some(effects);
    }
}

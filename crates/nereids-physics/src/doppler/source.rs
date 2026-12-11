use super::table::{X, weights};
use super::{CrossSectionError, CrossSectionPlan, broaden, doppler_width, integration_knots};
use nereids_core::units::EnergyScale;

/// Total cross sections and slopes on a detector-independent velocity mesh.
pub struct SourceSpectrum {
    boundaries: Vec<f64>,
    panels: Vec<Result<[[f64; 2]; 8], CrossSectionError>>,
    span: [f64; 2],
    exact: Vec<(f64, Result<f64, CrossSectionError>)>,
}

impl SourceSpectrum {
    /// Prepare total cross sections on source panels over an energy span in eV.
    ///
    /// Temperature bounds in kelvin determine the mesh shared by all temperatures within those bounds. A zero-kelvin value can omit the temperature derivative.
    pub fn new(
        plan: &CrossSectionPlan<'_>,
        temperature: f64,
        level: usize,
        temperature_bounds: [f64; 2],
        span: [f64; 2],
    ) -> Result<Self, CrossSectionError> {
        if !span[0].is_finite()
            || span[0] < 0.
            || span[1].is_nan()
            || span[1] <= span[0]
            || !(temperature_bounds[0]..=temperature_bounds[1]).contains(&temperature)
        {
            return Err(CrossSectionError::InvalidData(
                "invalid source spectrum bounds",
            ));
        }
        let cold_value_only = temperature_bounds == [0., 0.];
        let u = doppler_width(1., plan.material.awr, temperature)? / 2.;
        let minimum_u = doppler_width(1., plan.material.awr, temperature_bounds[0])? / 2.;
        let breaks = plan.integration_breaks();
        let mut boundaries = integration_knots(plan);
        boundaries.extend(breaks.iter().map(|e| e.sqrt()));
        let last = breaks.last().copied().unwrap_or(0.).sqrt();
        let max = if temperature_bounds[1].is_infinite() {
            f64::MAX.sqrt()
        } else {
            (last + 6. * doppler_width(1., plan.material.awr, temperature_bounds[1])?)
                .min(f64::MAX.sqrt())
        };
        let min = span[0].sqrt().min(max);
        let max = span[1].sqrt().min(max);
        boundaries.retain(|&w| min < w && w < max);
        boundaries.extend([min, max]);
        let first = boundaries
            .iter()
            .copied()
            .filter(|&x| x > 0.)
            .fold(max, f64::min);
        if first > 0. {
            let mut w = first;
            while w < max {
                boundaries.push(w);
                w *= 1.25;
            }
        }
        boundaries.sort_unstable_by(f64::total_cmp);
        boundaries.dedup();
        let mandatory = boundaries.clone();
        let mut skirts = |centre: f64, width: f64, anchors: &[f64]| {
            let i = anchors.partition_point(|&w| w < centre);
            let below = i.checked_sub(1).map_or(min, |j| anchors[j].max(min));
            let above = anchors
                .get(anchors.partition_point(|&w| w <= centre))
                .copied()
                .unwrap_or(max)
                .min(max);
            let mut distance = width.max(centre * f64::EPSILON * 32.);
            if distance <= 0. {
                return;
            }
            while centre - distance > below || centre + distance < above {
                if centre - distance > below {
                    boundaries.push(centre - distance);
                }
                if centre + distance < above {
                    boundaries.push(centre + distance);
                }
                distance *= 1.22;
            }
        };
        let features = plan.features()?;
        let mut centres: Vec<_> = features
            .iter()
            .filter(|(e, _)| *e > 0.)
            .map(|(e, _)| e.sqrt())
            .collect();
        centres.sort_unstable_by(f64::total_cmp);
        for (e, width) in features {
            if e > 0. && e.sqrt() > min && e.sqrt() < max && width > 0. {
                skirts(
                    e.sqrt(),
                    (0.1 * width / e.sqrt()).max(0.35 * minimum_u),
                    &centres,
                );
            }
        }
        if !cold_value_only {
            for &w in &integration_knots(plan) {
                if w >= min && w > 0. && w <= max {
                    skirts(w, (0.35 * minimum_u).max(w * 1e-8), &mandatory);
                }
            }
        }
        boundaries.sort_unstable_by(f64::total_cmp);
        boundaries.dedup_by(|a, b| a.to_bits().abs_diff(b.to_bits()) <= 16);
        let divisions = 1usize
            .checked_shl(u32::try_from(level).unwrap_or(u32::MAX))
            .ok_or(CrossSectionError::InvalidData("source refinement overflow"))?;
        if boundaries.len().saturating_sub(1).saturating_mul(divisions) > 1_000_000 {
            return Err(CrossSectionError::InvalidData(
                "source refinement exceeds panel limit",
            ));
        }
        if divisions > 1 {
            let base = boundaries.clone();
            for ab in base.windows(2) {
                for i in 1..divisions {
                    boundaries.push((ab[1] - ab[0]).mul_add(i as f64 / divisions as f64, ab[0]));
                }
            }
            boundaries.sort_unstable_by(f64::total_cmp);
            boundaries.dedup();
        }
        let mut panels = Vec::with_capacity(boundaries.len().saturating_sub(1));
        for ab in boundaries.windows(2) {
            if ab[0] >= last + 12. * u {
                panels.push(Ok([[0.; 2]; 8]));
                continue;
            }
            let mid = ab[0].midpoint(ab[1]);
            let half = (ab[1] - ab[0]) * 0.5;
            let nodes = X.map(|x| half.mul_add(x, mid));
            let energies = nodes.map(|w| w * w);
            // The factor w removes the thermal 1/v pole before interpolation.
            let values = if cold_value_only {
                plan.evaluate(&energies)
                    .map(|v| std::array::from_fn(|i| [nodes[i] * v[i].total, 0.]))
            } else {
                broaden(plan, &energies, temperature).map(|v| {
                    std::array::from_fn(|i| {
                        [nodes[i] * v.sigma[i].total, nodes[i] * v.dsigma_dt[i].total]
                    })
                })
            };
            panels.push(values);
        }
        let exact = if cold_value_only {
            breaks
                .into_iter()
                .filter(|e| (span[0]..=span[1]).contains(e))
                .map(|e| (e, plan.evaluate_one(e).map(|x| x.total)))
                .collect()
        } else {
            vec![]
        };
        Ok(Self {
            boundaries,
            panels,
            exact,
            span,
        })
    }

    /// Interpolate the total in barns and its temperature slope in barns per kelvin.
    pub fn at(&self, energy: f64) -> Result<[f64; 2], CrossSectionError> {
        self.interpolate(energy, |mid, w| w - mid)
    }

    /// Interpolate the total and temperature slope at a detector time in microseconds.
    pub fn at_time(&self, scale: EnergyScale, time: f64) -> Result<[f64; 2], CrossSectionError> {
        let numerator = EnergyScale::nominal(scale.flight_path_m).tof_us(1.);
        let flight = time - scale.t0_us;
        // Residual of the rounded flight time, in microseconds (FastTwoSum).
        let residual = if time.abs() >= scale.t0_us.abs() {
            (time - flight) - scale.t0_us
        } else {
            time - (flight + scale.t0_us)
        };
        self.interpolate(scale.energy_ev(time), |mid, _| {
            (-mid).mul_add(residual, (-mid).mul_add(flight, numerator)) / flight
        })
    }

    fn interpolate(
        &self,
        energy: f64,
        offset: impl FnOnce(f64, f64) -> f64,
    ) -> Result<[f64; 2], CrossSectionError> {
        if energy <= 0. || !energy.is_finite() {
            return Err(CrossSectionError::InvalidEnergy(energy));
        }
        if energy < self.span[0] || energy > self.span[1] {
            return Err(CrossSectionError::InvalidData(
                "energy outside prepared spectrum",
            ));
        }
        if let Ok(i) = self.exact.binary_search_by(|(e, _)| e.total_cmp(&energy)) {
            return self.exact[i].1.clone().map(|v| [v, 0.]);
        }
        let w = energy.sqrt();
        let mut end = self.boundaries.partition_point(|&v| v <= w);
        if end > 1 && end == self.boundaries.len() && w == self.boundaries[end - 1] {
            end -= 1;
        }
        if end == 0 || end > self.panels.len() {
            return Ok([0.; 2]);
        }
        let a = self.boundaries[end - 1];
        let b = self.boundaries[end];
        let mid = a.midpoint(b);
        let t = offset(mid, w) / (0.5 * (b - a));
        let sample = self.panels[end - 1].as_ref().map_err(Clone::clone)?;
        let centre = sample[4];
        let mut sum = [0.; 2];
        for (ys, c) in sample.iter().zip(weights(t)) {
            sum[0] = (ys[0] - centre[0]).mul_add(c, sum[0]);
            sum[1] = (ys[1] - centre[1]).mul_add(c, sum[1]);
        }
        Ok(std::array::from_fn(|i| (centre[i] + sum[i]) / w))
    }
}

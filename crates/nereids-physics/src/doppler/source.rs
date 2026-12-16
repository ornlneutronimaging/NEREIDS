use super::table::{X, weights};
use super::{CrossSectionError, CrossSectionPlan, broaden, doppler_width, integration_knots};
use nereids_core::units::{EnergyScale, REST_ENERGY_EV};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

const PANEL_LIMIT: usize = 1_000_000;
const BLOCK_BITS: u32 = 48;
type Samples = [[f64; 2]; 8];

struct Panel {
    high: f64,
    samples: Option<Samples>,
}

#[derive(Default)]
struct Cache {
    panels: BTreeMap<u64, Panel>,
    exact: BTreeMap<u64, f64>,
    requested: Option<[f64; 2]>,
}

/// Total cross sections and slopes on a detector-independent velocity mesh.
pub struct SourceSpectrum<'a> {
    plan: Arc<CrossSectionPlan<'a>>,
    temperature: f64,
    cold: bool,
    knots: Vec<f64>,
    breaks: Vec<f64>,
    features: Vec<(f64, f64)>,
    extent: [f64; 2],
    u: f64,
    level: usize,
    cache: Mutex<Cache>,
}

impl<'a> SourceSpectrum<'a> {
    /// Prepare a lazy velocity mesh for total cross sections and temperature derivatives.
    ///
    /// Temperature bounds in kelvin determine the mesh shared by all temperatures within those bounds. Each populated panel stores eight samples.
    pub fn new(
        plan: Arc<CrossSectionPlan<'a>>,
        temperature: f64,
        level: usize,
        temperature_bounds: [f64; 2],
    ) -> Result<Self, CrossSectionError> {
        if !(temperature_bounds[0]..=temperature_bounds[1]).contains(&temperature) {
            return Err(CrossSectionError::InvalidData(
                "invalid source temperature bounds",
            ));
        }
        let u = doppler_width(1., plan.material.awr, temperature)? / 2.;
        let minimum_u = doppler_width(1., plan.material.awr, temperature_bounds[0])? / 2.;
        let cold = temperature_bounds == [0., 0.];
        let breaks = plan.integration_breaks();
        let material = plan.material;
        let support = material
            .ranges
            .iter()
            .map(|r| (r.energy_low, r.energy_high))
            .chain(
                material
                    .smooth
                    .values()
                    .map(|tab| (tab.points[0].0, tab.points[tab.points.len() - 1].0)),
            )
            .fold([f64::INFINITY, 0_f64], |[lo, hi], (a, b)| {
                [lo.min(a), hi.max(b)]
            });
        let extent = [
            (support[0].max(0.).sqrt() - 12. * u).max(0.),
            support[1].max(0.).sqrt() + 12. * u,
        ];
        let mut knots = integration_knots(&plan);
        knots.extend(breaks.iter().map(|v| v.sqrt()));
        knots.sort_unstable_by(f64::total_cmp);
        knots.dedup();
        let mut features: Vec<_> = plan
            .features()?
            .into_iter()
            .filter(|&(e, width)| e > 0. && width > 0.)
            .map(|(e, width)| (e.sqrt(), (width / (2. * e.sqrt())).max(minimum_u)))
            .collect();
        if !cold {
            features.extend(knots.iter().map(|&w| (w, minimum_u.max(w * 1e-8))));
        } else {
            for r in &plan.material.ranges {
                for g in &r.l_groups {
                    if g.lrx == 1 && g.awr > 0. {
                        let w = (-g.qx * (g.awr + 1.) / g.awr).sqrt();
                        if w > 0. {
                            features.push((w, w * f64::EPSILON));
                        }
                    }
                }
                if let Some(rml) = &r.rml {
                    for g in &rml.spin_groups {
                        for channel in &g.channels {
                            let w = (-channel.q * (rml.awr + 1.) / rml.awr).sqrt();
                            if w > 0. {
                                features.push((w, w * f64::EPSILON));
                            }
                        }
                    }
                }
            }
        }
        features.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        Ok(Self {
            plan,
            temperature,
            cold,
            knots,
            breaks,
            features,
            extent,
            u,
            level,
            cache: Mutex::default(),
        })
    }

    fn panel_bounds(&self, w: f64) -> (f64, f64) {
        let key = w.to_bits() >> BLOCK_BITS;
        let low = f64::from_bits(key << BLOCK_BITS);
        let high = f64::from_bits((key + 1) << BLOCK_BITS);
        let j = self.knots.partition_point(|&k| k <= w);
        let mut a = if j > 0 {
            low.max(self.knots[j - 1])
        } else {
            low
        };
        let mut b = self.knots.get(j).map_or(high, |&k| high.min(k));
        let scale = 2_f64.powi(i32::try_from(self.level).unwrap_or(i32::MAX));
        // Temperature slopes resolve the Gaussian wings on a finer mesh.
        let intervals = if self.cold { 4. } else { 6. };
        let reach = intervals * (b - a) * scale;
        let first = self.features.partition_point(|&(c, _)| c < a - reach);
        let last = self.features.partition_point(|&(c, _)| c <= b + reach);
        loop {
            let mid = a.midpoint(b);
            let gap = (b - a) * scale;
            if mid <= a
                || mid >= b
                || (gap <= high - low
                    && self.features[first..last].iter().all(|&(centre, width)| {
                        intervals * gap <= width.max((a - centre).max(centre - b))
                    }))
            {
                return (a, b);
            }
            if w < mid {
                b = mid;
            } else {
                a = mid;
            }
        }
    }

    fn sample(&self, a: f64, b: f64) -> Result<Samples, CrossSectionError> {
        let mid = a.midpoint(b);
        let half = (b - a) * 0.5;
        let nodes = X.map(|x| half.mul_add(x, mid));
        let energies = nodes.map(|w| w * w);
        // The factor w removes the thermal 1/v pole before interpolation.
        if self.cold {
            let v = self.plan.evaluate(&energies)?;
            Ok(std::array::from_fn(|i| [nodes[i] * v[i].total, 0.]))
        } else {
            let v = broaden(&self.plan, &energies, self.temperature)?;
            Ok(std::array::from_fn(|i| {
                [nodes[i] * v.sigma[i].total, nodes[i] * v.dsigma_dt[i].total]
            }))
        }
    }

    #[cfg(test)]
    pub(crate) fn sample_count(&self) -> Result<usize, CrossSectionError> {
        let cache = self
            .cache
            .lock()
            .map_err(|_| CrossSectionError::InvalidData("source spectrum lock poisoned"))?;
        Ok(8 * cache.panels.len() + cache.exact.len())
    }

    /// Interpolate the total in barns and its temperature slope in barns per kelvin.
    pub fn at(&self, energy: f64) -> Result<[f64; 2], CrossSectionError> {
        self.interpolate(energy, |mid, w| w - mid)
    }

    /// Interpolate the total and temperature slope at a detector time in microseconds.
    pub fn at_time(&self, scale: EnergyScale, time: f64) -> Result<[f64; 2], CrossSectionError> {
        let energy = scale.energy_ev(time);
        let flight = time - scale.t0_us;
        // Residual of the rounded flight time, in microseconds (FastTwoSum).
        let residual = if time.abs() >= scale.t0_us.abs() {
            (time - flight) - scale.t0_us
        } else {
            time - (flight + scale.t0_us)
        };
        self.interpolate(energy, |mid, w| {
            let slope = scale.energy_slope(energy) / (2. * w);
            // Form t√E before subtracting the panel midpoint to retain sub-ulp time shifts.
            let x = energy / REST_ENERGY_EV;
            let numerator = scale.light_time_us() * (REST_ENERGY_EV / 2.).sqrt() * (1. + x)
                / (1. + x / 2.).sqrt();
            let offset = (-mid).mul_add(flight, numerator) / flight;
            slope.mul_add(residual, offset)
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
        super::coverage::check(&self.plan, energy, self.temperature, self.u)?;
        let w = energy.sqrt();
        if w < self.extent[0] || w > self.extent[1] {
            return Ok([0.; 2]);
        }
        let mut cache = self
            .cache
            .lock()
            .map_err(|_| CrossSectionError::InvalidData("source spectrum lock poisoned"))?;
        let range = cache.requested.get_or_insert([energy; 2]);
        range[0] = range[0].min(energy);
        range[1] = range[1].max(energy);
        let requested_ev = *range;
        if self.cold
            && self
                .breaks
                .binary_search_by(|e| e.total_cmp(&energy))
                .is_ok()
        {
            let value = match cache.exact.entry(energy.to_bits()) {
                std::collections::btree_map::Entry::Occupied(e) => *e.get(),
                std::collections::btree_map::Entry::Vacant(e) => {
                    *e.insert(self.plan.evaluate_one(energy)?.total)
                }
            };
            return Ok([value, 0.]);
        }
        let cached = cache
            .panels
            .range(..=w.to_bits())
            .next_back()
            .and_then(|(&key, p)| (w < p.high).then_some(key));
        let key = if let Some(key) = cached {
            key
        } else {
            if cache.panels.len() == PANEL_LIMIT {
                return Err(CrossSectionError::SourcePanelLimit {
                    limit: PANEL_LIMIT,
                    requested_ev,
                });
            }
            let (a, b) = self.panel_bounds(w);
            // A panel node can reach an unsupported interval outside the requested kernel.
            let samples = self.sample(a, b).ok();
            cache.panels.insert(a.to_bits(), Panel { high: b, samples });
            a.to_bits()
        };
        let a = f64::from_bits(key);
        let panel = &cache.panels[&key];
        let b = panel.high;
        let Some(sample) = &panel.samples else {
            drop(cache);
            if self.cold {
                return Ok([self.plan.evaluate_one(energy)?.total, 0.]);
            }
            let result = broaden(&self.plan, &[energy], self.temperature)?;
            return Ok([result.sigma[0].total, result.dsigma_dt[0].total]);
        };
        let t = offset(a.midpoint(b), w) / (0.5 * (b - a));
        let centre = sample[4];
        let mut sum = [0.; 2];
        for (ys, c) in sample.iter().zip(weights(t)) {
            sum[0] = (ys[0] - centre[0]).mul_add(c, sum[0]);
            sum[1] = (ys[1] - centre[1]).mul_add(c, sum[1]);
        }
        Ok(std::array::from_fn(|i| (centre[i] + sum[i]) / w))
    }
}

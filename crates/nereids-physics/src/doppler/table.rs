use super::{
    CHANNELS, CrossSectionError, CrossSectionPlan, CrossSections, channels, cross_sections,
};
use nereids_core::units::BOLTZMANN_EV_PER_K;
use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::sync::LazyLock;

pub(super) const X: [f64; 8] = [
    -0.9602898564975363,
    -0.7966664774136267,
    -0.525532409916329,
    -0.1834346424956498,
    0.1834346424956498,
    0.525532409916329,
    0.7966664774136267,
    0.9602898564975363,
];
pub(super) const WEIGHT: [f64; 8] = [
    0.1012285362903763,
    0.2223810344533745,
    0.3137066458778873,
    0.362683783378362,
    0.362683783378362,
    0.3137066458778873,
    0.2223810344533745,
    0.1012285362903763,
];
type Values = [f64; CHANNELS];
const TABLE_TEMPERATURE_K: f64 = 200.;
const MAX_WIDTH_OVER_U: f64 = 1.125;
const RELATIVE_TOLERANCE: f64 = 1e-7;
const CHECK: [f64; 7] = [-0.99, -0.68, -0.36, 0., 0.36, 0.68, 0.99];
static COEFFICIENTS: LazyLock<[[f64; 8]; 7]> = LazyLock::new(|| CHECK.map(weights));

pub(super) fn weights(x: f64) -> [f64; 8] {
    static INVERSE: LazyLock<[f64; 8]> = LazyLock::new(|| {
        std::array::from_fn(|i| {
            1. / (0..8)
                .filter(|&j| i != j)
                .map(|j| X[i] - X[j])
                .product::<f64>()
        })
    });
    let mut w = *INVERSE;
    let mut product = 1.;
    for i in 0..8 {
        w[i] *= product;
        product *= x - X[i];
    }
    product = 1.;
    for i in (0..8).rev() {
        w[i] *= product;
        product *= x - X[i];
    }
    w
}

#[derive(Clone)]
enum BuildError {
    Resolution,
    Sample(f64, CrossSectionError),
}

struct Panel {
    mid: f64,
    half: f64,
    samples: [Values; 8],
}

impl Panel {
    fn interpolate(&self, weights: &[f64; 8]) -> Values {
        let mut result = [0.; CHANNELS];
        for (&w, sample) in weights.iter().zip(&self.samples) {
            for (r, &v) in result.iter_mut().zip(sample) {
                *r += w * v;
            }
        }
        result
    }

    fn build(
        plan: &CrossSectionPlan<'_>,
        low: f64,
        high: f64,
        depth: usize,
        floor: f64,
        panels: &mut Vec<Self>,
    ) -> Result<(), BuildError> {
        let mid = low.midpoint(high);
        let half = (high - low) * 0.5;
        let sample = |x: f64| {
            let w = half.mul_add(x, mid);
            let e = w * w;
            plan.evaluate_one(e)
                .map(|xs| channels(xs).map(|v| v * e))
                .map_err(|err| BuildError::Sample(w, err))
        };
        let mut panel = Self {
            mid,
            half,
            samples: [[0.; CHANNELS]; 8],
        };
        for (s, x) in panel.samples.iter_mut().zip(X) {
            *s = sample(x)?;
        }
        for (j, x) in CHECK.into_iter().enumerate() {
            let actual: Values = sample(x)?;
            let estimate = panel.interpolate(&COEFFICIENTS[j]);
            if (0..CHANNELS).any(|i| {
                (estimate[i] - actual[i]).abs()
                    > RELATIVE_TOLERANCE * actual[i].abs() + floor * mid * mid
            }) {
                if depth >= 36 || mid == low || mid == high {
                    return Err(BuildError::Resolution);
                }
                Self::build(plan, low, mid, depth + 1, floor, panels)?;
                return Self::build(plan, mid, high, depth + 1, floor, panels);
            }
        }
        panels.push(panel);
        Ok(())
    }

    fn sum(&self, v: f64, u: f64, value: &mut Values, slope: &mut Values) {
        let z = v / u;
        let mut add = |w: f64, dw: f64, sample: &Values| {
            let x = (w - v) / u;
            let weight = (-x * x).exp() * dw;
            let (k, d) = if z >= 12. {
                (weight, weight * (x * x - 0.5))
            } else {
                let q = 4. * z * (w / u);
                let image = -(-q).exp_m1();
                (
                    weight * image,
                    weight * ((x * x - 0.5) * image - q * (-q).exp()),
                )
            };
            for i in 0..CHANNELS {
                value[i] += k * sample[i];
                slope[i] += d * sample[i];
            }
        };
        if 2. * self.half <= MAX_WIDTH_OVER_U * u && (self.mid - v).abs() + self.half <= 12. * u {
            for i in 0..8 {
                add(
                    self.half.mul_add(X[i], self.mid),
                    self.half * WEIGHT[i],
                    &self.samples[i],
                );
            }
        } else {
            let a = (-1_f64).max((v - 12. * u - self.mid) / self.half);
            let b = 1_f64.min((v + 12. * u - self.mid) / self.half);
            let n = ((b - a) * self.half / (MAX_WIDTH_OVER_U * u)).ceil() as usize;
            let half = (b - a) / (2. * n as f64);
            for j in 0..n {
                let mid = half.mul_add(2. * j as f64 + 1., a);
                for i in 0..8 {
                    let t = half.mul_add(X[i], mid);
                    add(
                        self.half.mul_add(t, self.mid),
                        self.half * half * WEIGHT[i],
                        &self.interpolate(&weights(t)),
                    );
                }
            }
        }
    }
}

#[derive(Default)]
pub(crate) struct Table {
    pub(super) knots: Option<std::sync::Arc<[f64]>>,
    blocks: BTreeMap<usize, Result<Vec<Panel>, BuildError>>,
    #[cfg(test)]
    pub(super) hits: usize,
}

impl Table {
    pub(super) fn integral(
        &mut self,
        plan: &CrossSectionPlan<'_>,
        knots: &[f64],
        v: f64,
        u: f64,
        t: f64,
    ) -> Option<Result<(CrossSections, CrossSections), CrossSectionError>> {
        // Anchoring blocks at zero makes their samples independent of request order.
        let step = MAX_WIDTH_OVER_U
            * (TABLE_TEMPERATURE_K * BOLTZMANN_EV_PER_K / plan.material.awr).sqrt();
        let low = (v - 12. * u).max(0.);
        let high = v + 12. * u;
        if high / step > (1_u64 << 50) as f64 || (high - low) / step > 4096. {
            return None;
        }
        let first = (low / step).floor() as usize;
        let last = (high / step).floor() as usize;
        // The narrow-kernel handover bounds how fine a high-velocity block needs to be.
        let stride = |i: usize| 1usize << (i / super::NARROW_WIDTH_DIVISOR).max(1).ilog2();
        let mut i = first - first % stride(first);
        let mut value = [0.; CHANNELS];
        let mut slope = [0.; CHANNELS];
        while i <= last {
            let next = i.checked_add(stride(i))?;
            let panels = self.blocks.entry(i).or_insert_with(|| {
                let mut a = step * i as f64;
                let end = step * next as f64;
                let floor = 1e-12
                    * plan
                        .material
                        .ranges
                        .iter()
                        .map(|r| 0.04 * PI * r.scattering_radius.powi(2))
                        .fold(1., f64::max);
                let j = knots.partition_point(|&w| w <= a);
                let mut panels = Vec::new();
                for b in knots[j..]
                    .iter()
                    .copied()
                    .take_while(|&w| w < end)
                    .chain([end])
                {
                    Panel::build(plan, a, b, 0, floor, &mut panels)?;
                    a = b;
                }
                Ok(panels)
            });
            let panels = match panels {
                Ok(panels) => panels,
                Err(BuildError::Sample(w, e)) if (low..=high).contains(w) => {
                    return Some(Err(e.clone()));
                }
                Err(_) => return None,
            };
            for panel in panels {
                if panel.mid + panel.half > low && panel.mid - panel.half < high {
                    panel.sum(v, u, &mut value, &mut slope);
                }
            }
            i = next;
        }
        let scale = 1. / (PI.sqrt() * u * v * v);
        let sigma = value.map(|s| s * scale);
        let dt = slope.map(|s| s * scale / t);
        if sigma.iter().chain(&dt).any(|s| !s.is_finite()) {
            return None;
        }
        #[cfg(test)]
        {
            self.hits += 1;
        }
        Some(Ok((cross_sections(&sigma), cross_sections(&dt))))
    }
}

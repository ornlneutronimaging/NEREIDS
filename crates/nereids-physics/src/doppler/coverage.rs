use super::{CrossSectionError, CrossSectionPlan, table};
use std::f64::consts::PI;

const LIMIT: f64 = 1e-4;

pub(crate) fn gaps(mut spans: Vec<(f64, f64)>) -> Vec<(f64, f64)> {
    spans.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let mut end = 0.0_f64;
    let mut gaps = Vec::new();
    for (a, b) in spans {
        if a > end {
            gaps.push((end.sqrt(), a.sqrt()));
        }
        end = end.max(b);
    }
    gaps.push((end.sqrt(), f64::INFINITY));
    gaps
}

// Larson, ORNL/TM-9179/R8, Eq. III B1.7. The two laws weight relative speed to powers two and one.
fn fractions(z: f64, mut lo: f64, hi: f64) -> [f64; 2] {
    let mut sum = [0.; 2];
    let scale = z.max(1.);
    let r = z.min(1.);
    while lo < hi {
        let end = (lo + 0.5).min(hi);
        let half = (end - lo) * 0.5;
        for (node, weight) in table::X.into_iter().zip(table::WEIGHT) {
            let x = lo.midpoint(end) + half * node;
            let y = r + x / scale;
            let image = -(-4. * z * (z + x)).exp_m1();
            let term = half * weight * (-x * x).exp() * y * image;
            sum[0] += term * y;
            sum[1] += term;
        }
        lo = end;
    }
    let norm =
        PI.sqrt() * (r * r + 0.5 / scale / scale) * libm::erf(z) + r * (-z * z).exp() / scale;
    [sum[0] / norm, sum[1] / (PI.sqrt() * r)]
}

pub(super) fn check(
    plan: &CrossSectionPlan<'_>,
    energy: f64,
    temperature: f64,
    u: f64,
) -> Result<(), CrossSectionError> {
    if u == 0. {
        return Ok(());
    }
    let v = energy.sqrt();
    let mut missing = [0.; 2];
    let mut sides = 0;
    for &(a, b) in &plan.gaps {
        let lo = ((a - v) / u).max(-12.);
        let hi = ((b - v) / u).min(12.);
        if lo >= hi {
            continue;
        }
        let portion = fractions(v / u, lo, hi);
        missing[0] += portion[0];
        missing[1] += portion[1];
        sides |= match (a == 0., b.is_infinite()) {
            (true, false) => 1,
            (false, true) => 2,
            (true, true) => 3,
            (false, false) => 4,
        };
    }
    let i = usize::from(missing[1] > missing[0]);
    if missing[i] > LIMIT {
        plan.evaluate_one(energy)?;
        return Err(CrossSectionError::MissingWeight {
            energy_ev: energy,
            temperature_k: temperature,
            side: match sides {
                1 => "lower side",
                2 => "upper side",
                3 => "both sides",
                4 => "internal gap",
                5 => "lower side and internal gap",
                6 => "upper side and internal gap",
                _ => "both sides and internal gap",
            },
            fraction: missing[i].min(1.),
            law: ["constant", "1/v"][i],
        });
    }
    Ok(())
}

/// Common upper limit of sample evaluations at a free-gas temperature.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EvaluationEnd {
    pub(crate) isotope: nereids_core::types::Isotope,
    pub(crate) end_ev: f64,
    pub(crate) usable_ev: f64,
}

impl EvaluationEnd {
    /// Find the highest energy in eV allowed by the upper tail of every member.
    pub fn common<'a, 'b: 'a>(
        plans: impl Iterator<Item = &'a CrossSectionPlan<'b>>,
        temperature: f64,
    ) -> Result<Option<Self>, CrossSectionError> {
        let mut end: Option<Self> = None;
        for plan in plans {
            let top = plan.gaps.last().unwrap().0;
            let u = super::doppler_width(1., plan.material.awr, temperature)? / 2.;
            if end.is_some_and(|e| top - 12. * u > e.usable_ev.sqrt()) {
                continue;
            }
            let mut low = (top - 12. * u).max(0.);
            let mut high = top;
            while low.midpoint(high) > low && low.midpoint(high) < high {
                let v = low.midpoint(high);
                if fractions(v / u, (top - v) / u, 12.)
                    .into_iter()
                    .any(|f| f > LIMIT)
                {
                    high = v;
                } else {
                    low = v;
                }
            }
            if low > 0.
                && u > 0.
                && plan
                    .gaps
                    .iter()
                    .rev()
                    .nth(1)
                    .is_some_and(|&(_, b)| b + 12. * u > low)
            {
                let bottom = plan.gaps[plan.gaps.len() - 2].1;
                let usable = |v: f64| v >= bottom && check(plan, v * v, temperature, u).is_ok();
                if !usable(low) {
                    high = low;
                    low = bottom.midpoint(top);
                    if low >= high || !usable(low) {
                        return Err(CrossSectionError::InvalidData(
                            "no usable upper evaluation range",
                        ));
                    }
                    while low.midpoint(high) > low && low.midpoint(high) < high {
                        let v = low.midpoint(high);
                        if usable(v) {
                            low = v;
                        } else {
                            high = v;
                        }
                    }
                }
            }
            if low == 0. {
                return Err(CrossSectionError::InvalidData(
                    "no usable upper evaluation range",
                ));
            }
            if end.is_none_or(|e| low * low < e.usable_ev) {
                end = Some(Self {
                    isotope: plan.material.isotope,
                    end_ev: top * top,
                    usable_ev: low * low,
                });
            }
        }
        Ok(end)
    }
}

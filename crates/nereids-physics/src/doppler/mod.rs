use crate::xs::{CrossSectionError, CrossSectionPlan, CrossSections, LocalBackground};
use nereids_core::units::BOLTZMANN_EV_PER_K;
use std::f64::consts::PI;

mod debye;
pub use debye::{SampleTemperature, effective_temperature, sample_temperature};
mod quadrature;
mod source;
mod table;
pub use source::SourceSpectrum;
pub(crate) use table::Table;

/// Cross sections in barns and temperature derivatives in barns per kelvin.
pub struct Broadened {
    pub sigma: Vec<CrossSections>,
    pub dsigma_dt: Vec<CrossSections>,
}

/// Return the free-gas Gaussian energy width in eV.
pub fn doppler_width(
    energy_ev: f64,
    awr: f64,
    temperature_k: f64,
) -> Result<f64, CrossSectionError> {
    if !energy_ev.is_finite() || energy_ev <= 0.0 {
        return Err(CrossSectionError::InvalidEnergy(energy_ev));
    }
    if !awr.is_finite() || awr <= 0.0 {
        return Err(CrossSectionError::InvalidData(
            "expected a positive finite mass ratio",
        ));
    }
    if !temperature_k.is_finite() || temperature_k < 0.0 {
        return Err(CrossSectionError::InvalidData(
            "temperature must be non-negative and finite",
        ));
    }
    let width =
        2.0 * BOLTZMANN_EV_PER_K.sqrt() * energy_ev.sqrt() * (temperature_k.sqrt() / awr.sqrt());
    if !width.is_finite() {
        return Err(CrossSectionError::InvalidData(
            "free-gas width exceeds the numeric range",
        ));
    }
    Ok(width)
}

const CHANNELS: usize = 6;
const NARROW_WIDTH_DIVISOR: usize = 1 << ((f64::MANTISSA_DIGITS - 1) / 4);

fn channels(xs: CrossSections) -> [f64; CHANNELS] {
    [
        xs.total,
        xs.elastic,
        xs.capture,
        xs.fission,
        xs.reaction,
        xs.other_reactions,
    ]
}

fn cross_sections(values: &[f64]) -> CrossSections {
    CrossSections {
        total: values[0],
        elastic: values[1],
        capture: values[2],
        fission: values[3],
        reaction: values[4],
        other_reactions: values[5],
    }
}

/// Integrate the free-gas kernel at each requested laboratory energy in eV.
///
/// At zero kelvin the value is the unbroadened cross section. The right
/// temperature derivative requires a locally smooth velocity-weighted cross section.
///
/// # Errors
///
/// Invalid energies, temperatures or mass ratios, unsupported cross sections,
/// non-converged or non-finite integrals and unresolved derivatives fail the
/// entire call, including values. At 0 K the stencil must resolve the slope.
///
/// Narrow quadrature requires a resolvable width and converged residual.
/// For kT/A < 32 ε E, constant linear or histogram segments must cover
/// the integration interval without jumps or overlapping resonance ranges.
pub fn broaden(
    plan: &CrossSectionPlan<'_>,
    energies: &[f64],
    temperature_k: f64,
) -> Result<Broadened, CrossSectionError> {
    Ok(broaden_with_stop(plan, energies, temperature_k, &|| false)?.unwrap())
}

/// As [`broaden`], returning `None` if a stop is requested between energies.
pub fn broaden_with_stop(
    plan: &CrossSectionPlan<'_>,
    energies: &[f64],
    temperature_k: f64,
    stop: &dyn Fn() -> bool,
) -> Result<Option<Broadened>, CrossSectionError> {
    let u = doppler_width(1., plan.material.awr, temperature_k)? / 2.;
    let mut table = plan
        .doppler
        .lock()
        .map_err(|_| CrossSectionError::InvalidData("Doppler table lock poisoned"))?;
    let knots = table
        .knots
        .get_or_insert_with(|| integration_knots(plan).into())
        .clone();
    let mut sigma = Vec::with_capacity(energies.len());
    let mut dsigma_dt = Vec::with_capacity(energies.len());
    for &energy in energies {
        if stop() {
            return Ok(None);
        }
        if !energy.is_finite() || energy <= 0. {
            return Err(CrossSectionError::InvalidEnergy(energy));
        }
        let v = energy.sqrt();
        let result = if u > v / NARROW_WIDTH_DIVISOR as f64 {
            table.integral(plan, &knots, v, u, temperature_k)
        } else {
            None
        };
        let (value, slope) = match result {
            Some(Err(err @ CrossSectionError::TableRange { .. })) => {
                plan.evaluate_one(energy)?;
                return Err(node_error(err, energy, temperature_k));
            }
            Some(pair) => pair?,
            None => {
                let result = plain(plan, &[energy], temperature_k, &knots)?;
                (result.sigma[0], result.dsigma_dt[0])
            }
        };
        sigma.push(value);
        dsigma_dt.push(slope);
    }
    Ok(Some(Broadened { sigma, dsigma_dt }))
}

fn node_error(mut err: CrossSectionError, energy: f64, temperature: f64) -> CrossSectionError {
    if let CrossSectionError::TableRange { broadening, .. } = &mut err {
        *broadening = Some((energy, temperature));
    }
    err
}

fn plain(
    plan: &CrossSectionPlan<'_>,
    energies: &[f64],
    temperature_k: f64,
    knots: &[f64],
) -> Result<Broadened, CrossSectionError> {
    let u = doppler_width(1.0, plan.material.awr, temperature_k)? / 2.0;
    let mut sigma = Vec::with_capacity(energies.len());
    let mut dsigma_dt = Vec::with_capacity(energies.len());
    for &energy in energies {
        let cold = plan.evaluate_one(energy)?;
        let v = energy.sqrt();
        if u <= v / NARROW_WIDTH_DIVISOR as f64 {
            if let Some((value, slope)) =
                narrow_kernel(plan, energy, temperature_k, u, cold, knots)?
            {
                sigma.push(value);
                dsigma_dt.push(slope);
                continue;
            }
            if v + u == v {
                return Err(CrossSectionError::InvalidData("unresolved Doppler width"));
            }
        }
        let z = v / u;
        // The constant part has an analytic second moment. The reflected term underflows here.
        let subtract = z >= NARROW_WIDTH_DIVISOR as f64;
        let center = channels(cold);
        let lower = (-z).max(-12.0);
        let upper = 12.0;
        let roundoff = 32. * f64::EPSILON * z * z;
        let linear = if roundoff > 1e-5 {
            plan.linear_increments(
                energy,
                (v - 12. * u).powi(2).next_down(),
                (v + 12. * u).powi(2).next_up(),
            )
        } else {
            None
        };
        if roundoff > 1. && !matches!(linear, Some(LocalBackground::Constant)) {
            return Err(CrossSectionError::Derivative(format!(
                "unresolved Doppler derivative for {energy} eV at {temperature_k} K: round-off exceeds the thermal moment"
            )));
        }
        let integrand = |x: f64| {
            let w = u.mul_add(x, v);
            let xs = channels(
                plan.evaluate_one(w * w)
                    .map_err(|err| node_error(err, energy, temperature_k))?,
            );
            // Factoring w² − v² preserves a small energy increment across knots.
            let change = match &linear {
                Some(LocalBackground::Constant) => [0.; CHANNELS],
                Some(LocalBackground::Linear(d)) => {
                    channels(*d).map(|m| m * (u * x) * (2. * v + u * x))
                }
                Some(LocalBackground::Piecewise(f)) => channels(f((u * x) * (2. * v + u * x))),
                None => std::array::from_fn(|j| xs[j] - center[j]),
            };
            let q = 4.0 * z * (w / u);
            let difference = -(-q).exp_m1();
            let image = if q.is_infinite() { 0.0 } else { q * (-q).exp() };
            // Larson, ORNL/TM-9179/R8, Eq. III B1.7: the reflected velocity has negative weight.
            let weight = (-x * x).exp() / PI.sqrt() * (w / v);
            Ok(std::array::from_fn(|i| {
                let kernel = if i < CHANNELS {
                    difference
                } else {
                    (x * x - 0.5) * difference - image
                };
                let value = if i < 2 * CHANNELS {
                    xs[i % CHANNELS]
                } else {
                    change[i - 2 * CHANNELS]
                };
                weight * (kernel * (w / v)) * value
            }))
        };
        let integrate = |tolerance: Option<&[f64; CHANNELS]>| -> Result<_, CrossSectionError> {
            let mut a = lower;
            let mut integral = [0.0; 3 * CHANNELS];
            let mut error = [0.; CHANNELS];
            let first = knots.partition_point(|w| *w <= u.mul_add(lower, v));
            for b in knots[first..]
                .iter()
                .map(|w| (w - v) / u)
                .take_while(|&x| x < upper)
                .chain([upper])
            {
                if b > a {
                    let panel = quadrature::integrate(&integrand, a, b, 0, tolerance)?;
                    for (sum, term) in integral.iter_mut().zip(panel.moments) {
                        *sum += term;
                    }
                    for (sum, term) in error.iter_mut().zip(panel.error) {
                        *sum += term;
                    }
                    a = b;
                }
            }
            Ok((integral, error))
        };
        let (mut integral, error) = integrate(None)?;
        let (moments, residual) = integral.split_at_mut(2 * CHANNELS);
        if subtract {
            let slope = |i: usize, x: f64| {
                x / temperature_k
                    + center[i] * BOLTZMANN_EV_PER_K / (2. * plan.material.awr * energy)
            };
            let limit = |s: f64| 1e-12 + 1e-8 * s.abs();
            let mut tolerance = [f64::INFINITY; CHANNELS];
            for i in 0..CHANNELS {
                let allowed = limit(slope(i, residual[i]));
                if error[i] / temperature_k > allowed {
                    tolerance[i] = allowed * temperature_k / (upper - lower);
                }
            }
            if tolerance.iter().any(|x| x.is_finite()) {
                let (refined, error) = integrate(Some(&tolerance))?;
                for i in 0..CHANNELS {
                    if tolerance[i].is_finite() {
                        residual[i] = refined[2 * CHANNELS + i];
                        if error[i] / temperature_k > limit(slope(i, residual[i])) {
                            return Err(CrossSectionError::Derivative(
                                "unresolved Doppler derivative: residual quadrature exceeds tolerance".into(),
                            ));
                        }
                    }
                }
            }
            for (i, d) in moments[CHANNELS..].iter_mut().enumerate() {
                *d = slope(i, residual[i]);
            }
        } else {
            for d in &mut moments[CHANNELS..] {
                *d /= temperature_k;
            }
        }
        if !moments.iter().all(|x| x.is_finite()) {
            return Err(CrossSectionError::InvalidData(
                "non-finite Doppler integral",
            ));
        }
        sigma.push(cross_sections(&moments[..CHANNELS]));
        dsigma_dt.push(cross_sections(&moments[CHANNELS..]));
    }
    Ok(Broadened { sigma, dsigma_dt })
}

fn integration_knots(plan: &CrossSectionPlan<'_>) -> Vec<f64> {
    let data = plan.material;
    let mut points = plan.integration_breaks();
    for r in &data.ranges {
        for group in &r.l_groups {
            if group.lrx == 1 && group.awr > 0.0 {
                points.push(-group.qx * (group.awr + 1.0) / group.awr);
            }
            for peak in &group.resonances {
                let width = peak.gn.abs() + peak.gg.abs() + peak.gfa.abs() + peak.gfb.abs();
                points.extend([peak.energy - width, peak.energy, peak.energy + width]);
            }
        }
        if let Some(rml) = &r.rml {
            for g in &rml.spin_groups {
                for channel in &g.channels {
                    let threshold = -channel.q * (rml.awr + 1.0) / rml.awr;
                    if r.energy_low < threshold && threshold < r.energy_high {
                        points.push(threshold);
                    }
                }
                for peak in &g.resonances {
                    let width = peak.gamma_gamma.abs()
                        + peak
                            .widths
                            .iter()
                            .map(|w| if rml.reduced_widths { w * w } else { w.abs() })
                            .sum::<f64>();
                    points.extend([peak.energy - width, peak.energy, peak.energy + width]);
                }
            }
        }
    }
    points.retain(|e| *e > 0.0 && e.is_finite());
    for e in &mut points {
        *e = e.sqrt();
    }
    points.sort_unstable_by(f64::total_cmp);
    points.dedup();
    points
}

fn narrow_kernel(
    plan: &CrossSectionPlan<'_>,
    energy: f64,
    temperature_k: f64,
    u: f64,
    cold: CrossSections,
    knots: &[f64],
) -> Result<Option<(CrossSections, CrossSections)>, CrossSectionError> {
    let v = energy.sqrt();
    let failure = |sample: f64, cause: CrossSectionError| {
        CrossSectionError::Derivative(format!(
            "derivative sample at {} eV for {energy} eV at {temperature_k} K: {cause}",
            sample * sample
        ))
    };
    let mut h = 0.25 * v;
    let below = knots.partition_point(|w| *w < v);
    let above = knots.partition_point(|w| *w <= v);
    for w in below
        .checked_sub(1)
        .and_then(|i| knots.get(i))
        .into_iter()
        .chain(knots.get(above))
    {
        h = h.min(0.5 * (w - v).abs());
    }
    let weighted = |w: f64| -> Result<_, CrossSectionError> {
        Ok(
            channels(plan.evaluate_one(w * w).map_err(|e| failure(w, e))?)
                .map(|xs| xs * (w / v).powi(2)),
        )
    };
    let center = channels(cold);
    let curvature = |h: f64| -> Result<[f64; CHANNELS], CrossSectionError> {
        let left = weighted(v - h)?;
        let right = weighted(v + h)?;
        Ok(std::array::from_fn(|i| {
            ((right[i] - center[i]) + (left[i] - center[i])) / h / h
        }))
    };
    let mut peak = [0.0_f64; CHANNELS];
    let mut coarse = curvature(h)?;
    let mut previous: Option<[f64; CHANNELS]> = None;
    for _ in 0..16 {
        h *= 0.5;
        if h < 12.0 * u {
            return Ok(None);
        }
        if v + h == v || v - h == v {
            break;
        }
        let fine = curvature(h)?;
        // Gaussian moments of the quartic through v, v±h and v±2h.
        let second: [f64; CHANNELS] =
            std::array::from_fn(|i| fine[i] + (fine[i] - coarse[i]) / 3.0);
        let fourth_u2: [f64; CHANNELS] =
            std::array::from_fn(|i| 4.0 * (coarse[i] - fine[i]) * (u / h).powi(2));
        let slope = std::array::from_fn(|i| second[i] + fourth_u2[i] / 4.0);
        for i in 0..CHANNELS {
            peak[i] = peak[i].max(slope[i].abs());
        }
        let roundoff = center.map(|x| 32.0 * f64::EPSILON * x.abs() / h / h);
        if previous.is_some_and(|last| {
            (0..CHANNELS).all(|i| (slope[i] - last[i]).abs() <= 1e-5 * slope[i].abs() + roundoff[i])
        }) {
            if 32. * f64::EPSILON * v * v / h / h > 1e-5
                && (0..CHANNELS).any(|i| roundoff[i] > 1e-5 * peak[i])
            {
                return if temperature_k > 0. {
                    Ok(None)
                } else {
                    Err(CrossSectionError::Derivative(format!(
                        "unresolved narrow-kernel derivative for {energy} eV at 0 K: round-off exceeds tolerance"
                    )))
                };
            }
            let factor = BOLTZMANN_EV_PER_K / (4.0 * plan.material.awr);
            let derivative = slope.map(|d| d * factor);
            let value: [f64; CHANNELS] = std::array::from_fn(|i| {
                center[i] + u * u * (second[i] / 4.0 + fourth_u2[i] / 32.0)
            });
            if derivative.iter().chain(&value).all(|x| x.is_finite()) {
                return Ok(Some((cross_sections(&value), cross_sections(&derivative))));
            }
        }
        previous = Some(slope);
        coarse = fine;
    }
    if temperature_k > 0. {
        return Ok(None);
    }
    Err(failure(
        v + h,
        CrossSectionError::InvalidData("unresolved narrow-kernel derivative"),
    ))
}

#[cfg(test)]
pub(crate) mod tests;

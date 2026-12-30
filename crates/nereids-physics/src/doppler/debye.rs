use super::{BOLTZMANN_EV_PER_K, doppler_width};
use crate::xs::CrossSectionError;

#[derive(Debug)]
pub struct SampleTemperature {
    pub sample_k: f64,
    pub weak_binding_ratios: Vec<f64>,
    pub caution: &'static str,
}

// Vogel et al., M3NT-18LA020201016, Eq. 21.
fn thermal_part(t: f64, theta: f64, rule: &[(f64, f64)]) -> f64 {
    let upper = (64.0 / (theta / t)).min(1.0);
    let mut sum = 0.;
    for &(node, weight) in rule {
        let x = upper * (1. + node) / 2.;
        let z = (theta / t) * x;
        let occupation = if z == 0. { 1. } else { z / z.exp_m1() };
        sum += weight * x * x * occupation;
    }
    t * (1.5 * upper * sum)
}

/// Convert a Debye solid temperature to a free-gas effective temperature in kelvin.
///
/// Supply positive finite sample and Debye temperatures in kelvin.
///
/// # Errors
/// Returns an error for invalid temperatures or if the quadrature cannot be built.
pub fn effective_temperature(sample_k: f64, debye_k: f64) -> Result<f64, CrossSectionError> {
    use CrossSectionError::InvalidData;
    if !sample_k.is_finite() || sample_k <= 0. || !debye_k.is_finite() || debye_k <= 0. {
        return Err(InvalidData(
            "Supply positive finite sample and Debye temperatures.",
        ));
    }
    let rule = crate::resolution::gauss_legendre(48)
        .map_err(|_| InvalidData("cannot construct the Debye quadrature"))?;
    Ok(0.375 * debye_k + thermal_part(sample_k, debye_k, &rule))
}

/// Infer the sample temperature of one Debye solid from a free-gas effective temperature.
///
/// Supply both temperatures in kelvin and one (energy in eV, natural width
/// in eV, target-to-neutron mass ratio) triple per contributing resonance.
/// Ratios are returned in input order.
///
/// # Returns
/// Near the zero-point floor, invert both uncertainty interval endpoints.
/// Flag any interval reaching or crossing the floor as lacking a positive
/// lower bound. A symmetric error in effective temperature can give strongly
/// asymmetric sample temperatures.
///
/// # Errors
/// Inputs must be finite and positive, with at least one line and an
/// effective temperature above three eighths of the Debye temperature.
///
/// # References
/// Vogel et al., M3NT-18LA020201016, §2.1, Eqs. 18–21.
pub fn sample_temperature(
    effective_k: f64,
    debye_k: f64,
    lines: &[(f64, f64, f64)],
) -> Result<SampleTemperature, CrossSectionError> {
    use CrossSectionError::InvalidData;
    if !effective_k.is_finite() || effective_k <= 0. {
        return Err(InvalidData(
            "expected a positive finite free-gas effective temperature",
        ));
    }
    if !debye_k.is_finite() || debye_k <= 0. {
        return Err(InvalidData("expected a positive finite Debye temperature"));
    }
    let excess = effective_k - 0.375 * debye_k;
    if excess <= 0. {
        return Err(InvalidData(
            "effective temperature must exceed 3/8 of the Debye temperature",
        ));
    }
    if lines.is_empty() {
        return Err(InvalidData(
            "supply at least one resonance for the weak-binding check",
        ));
    }
    let mut ratios = Vec::with_capacity(lines.len());
    for &(energy, width, awr) in lines {
        if !width.is_finite() || width <= 0. {
            return Err(InvalidData(
                "expected a positive finite natural resonance width in eV",
            ));
        }
        let delta = doppler_width(energy, awr, effective_k)?;
        let ratio = (0.5 * width + 0.5 * delta) / (BOLTZMANN_EV_PER_K * debye_k);
        if !ratio.is_finite() {
            return Err(InvalidData("weak-binding ratio exceeds the finite range"));
        }
        ratios.push(ratio);
    }
    let rule = crate::resolution::gauss_legendre(48)
        .map_err(|_| InvalidData("cannot construct the Debye quadrature"))?;
    let (mut lo, mut hi) = (0., effective_k);
    for _ in 0..64 {
        let mid = lo + (hi - lo) / 2.;
        if mid == lo || mid == hi {
            break;
        }
        if thermal_part(mid, debye_k, &rule) < excess {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(SampleTemperature {
        sample_k: hi,
        weak_binding_ratios: ratios,
        caution: "Weak binding requires every ratio (natural width plus Doppler width)/(twice the Debye energy) to be much greater than one. Otherwise the inferred sample temperature may be unreliable.",
    })
}

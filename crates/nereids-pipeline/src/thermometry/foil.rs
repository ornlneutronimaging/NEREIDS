//! A foil's areal density at a temperature, from its density at room temperature.

use nereids_core::elements::{element_symbol, symbol_to_z};
use nereids_core::materials::linear_expansion;

/// Temperature in K of the tabulated density and the stated thickness.
pub const ROOM_TEMPERATURE_K: f64 = 293.15;

/// Areal density at `temperature_k` over that at [`ROOM_TEMPERATURE_K`].
///
/// `((1 + e(T_room)) / (1 + e(T)))²`, `e` the element's linear expansion.
///
/// # Arguments
/// * `isotopes` — Isotope names such as `Ta-181`: the element's symbol, then a hyphen.
/// * `temperature_k` — The foil's temperature in K.
///
/// # Returns
/// `None` when the names are not of one element, or it has no expansion law.
pub fn density_scale<S: AsRef<str>>(isotopes: &[S], temperature_k: f64) -> Option<f64> {
    let mut elements = isotopes
        .iter()
        .map(|name| name.as_ref().split('-').next().unwrap_or_default());
    let element = elements.next()?;
    if elements.any(|other| other != element) {
        return None;
    }
    let z = symbol_to_z(element).filter(|&z| element_symbol(z) == Some(element))?;
    let law = linear_expansion(z)?;
    let ratio = (1.0 + law.strain(ROOM_TEMPERATURE_K)) / (1.0 + law.strain(temperature_k));
    Some(ratio * ratio)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_areal_density_scales_by_the_inverse_square_of_the_linear_expansion() {
        // Worthing (1926), as tabulated by Hidnert (1929), Table 1: ΔL/L from 300 K.
        let worthing = |t: f64| 6.60e-6 * (t - 300.0) + 5.2e-10 * (t - 300.0).powi(2);
        for t in [293.15, 301.79, 640.0, 1095.0] {
            let expected = ((1.0 + worthing(293.15)) / (1.0 + worthing(t))).powi(2);
            let found = density_scale(&["Ta-181"], t).unwrap();
            assert!((found / expected - 1.0).abs() < 1e-12, "{t} K: {found}");
        }
        assert!((density_scale(&["Ta-181"], 293.15).unwrap() - 1.0).abs() < 1e-15);
        assert!((density_scale(&["Ta-181"], 1095.0).unwrap() - 0.98886).abs() < 1e-5);
        assert_eq!(
            density_scale(&["Ta-180", "Ta-181"], 640.0),
            density_scale(&["Ta-181"], 640.0)
        );
        for names in [&["W-184"][..], &["Ta-181", "W-184"], &["ta-181"], &[]] {
            assert_eq!(density_scale(names, 1095.0), None, "{names:?}");
        }
    }
}

//! A foil of one element: its isotopes, their stated densities, its lattice and its thermal expansion.

use nereids_core::elements::{element_symbol, natural_isotopes, symbol_to_z};
use nereids_core::materials::{debye_temperature, foil_areal_density, linear_expansion};
use nereids_core::types::Isotope;
use nereids_endf::resonance::ResonanceData;
use nereids_physics::lattice_doppler::PhononSpectrum;

use super::{general, plain};
use crate::error::PipelineError;

/// Temperature in K of the tabulated density and the stated thickness.
pub const ROOM_TEMPERATURE_K: f64 = 293.15;
/// Least natural abundance of an isotope that is fitted.
pub const MIN_ABUNDANCE: f64 = 1e-3;
/// Values of the Debye phonon spectrum.
pub const DEBYE_POINTS: usize = 1000;

/// One isotope of the foil.
#[derive(Debug, Clone)]
pub struct FoilIsotope {
    /// The isotope's name, such as `Ta-181`.
    pub name: String,
    /// Its resonance data.
    pub data: ResonanceData,
    /// Its stated areal density in atoms/barn, at room temperature.
    pub stated_density: f64,
}

/// A foil of one element at natural abundance, before its resonance data are loaded.
#[derive(Debug, Clone, PartialEq)]
pub struct FoilPlan {
    /// The element's symbol as given.
    pub material: String,
    /// The element's atomic number.
    pub z: u32,
    /// Each fitted isotope with its name, such as `Ta-181`, and its stated areal density in atoms/barn.
    pub isotopes: Vec<(Isotope, String, f64)>,
    /// Names of the natural isotopes below [`MIN_ABUNDANCE`].
    pub left_out: Vec<String>,
    /// The element's Debye temperature in K.
    pub debye_temperature_k: f64,
}

/// A foil whose isotopes hold their resonance data.
#[derive(Debug, Clone)]
pub struct Foil {
    /// The element's symbol as given.
    pub material: String,
    /// The fitted isotopes.
    pub isotopes: Vec<FoilIsotope>,
    /// Names of the natural isotopes left out.
    pub left_out: Vec<String>,
    /// The element's Debye temperature in K.
    pub debye_temperature_k: f64,
    /// The phonon spectrum the foil's nuclei vibrate with; `None` for the free gas.
    pub lattice: Option<PhononSpectrum>,
}

fn invalid(message: String) -> PipelineError {
    PipelineError::InvalidParameter(message)
}

/// Plans a foil of `material` at natural abundance, `thickness_mm` thick.
///
/// # Errors
/// [`PipelineError::InvalidParameter`] if `material` is not an element symbol, the thickness
/// is not finite and above 0, or the element has no tabulated density, no tabulated phonon
/// spectrum or no isotope of [`MIN_ABUNDANCE`] or more.
pub fn plan(material: &str, thickness_mm: f64) -> Result<FoilPlan, PipelineError> {
    // The lookup reads a lower-case "n" as the neutron.
    let z = symbol_to_z(&material.to_uppercase())
        .filter(|&z| z > 0)
        .ok_or_else(|| invalid(format!("'{material}' is not an element symbol")))?;
    if !(thickness_mm.is_finite() && thickness_mm > 0.0) {
        return Err(invalid(format!(
            "the thickness must be finite and above 0 mm, got {}",
            plain(thickness_mm)
        )));
    }
    let density = foil_areal_density(z, thickness_mm).ok_or_else(|| {
        invalid(format!(
            "no areal density for {material} at {} mm: the element has no tabulated density",
            plain(thickness_mm)
        ))
    })?;
    let debye_temperature_k = debye_temperature(z)
        .ok_or_else(|| invalid(format!("no phonon spectrum is tabulated for {material}")))?;
    let natural = natural_isotopes(z);
    // The expansion law is found by the name's symbol, so "ta" is named as "Ta" is.
    let symbol = element_symbol(z).unwrap_or(material);
    let name = |isotope: &Isotope| format!("{symbol}-{}", isotope.a());
    let isotopes: Vec<(Isotope, String, f64)> = natural
        .iter()
        .filter(|(_, share)| *share >= MIN_ABUNDANCE)
        .map(|(isotope, share)| (*isotope, name(isotope), density * share))
        .collect();
    if isotopes.is_empty() {
        return Err(invalid(format!(
            "{material} has no isotope of natural abundance {} or more",
            general(MIN_ABUNDANCE, 6)
        )));
    }
    let left_out = natural
        .iter()
        .filter(|(_, share)| *share < MIN_ABUNDANCE)
        .map(|(isotope, _)| name(isotope))
        .collect();
    Ok(FoilPlan {
        material: material.to_string(),
        z,
        isotopes,
        left_out,
        debye_temperature_k,
    })
}

impl FoilPlan {
    /// The foil with each fitted isotope's resonance `data`, in the plan's order, and its Debye lattice.
    ///
    /// # Errors
    /// [`PipelineError::InvalidParameter`] if `data` does not hold one entry per fitted isotope,
    /// an entry is of another isotope than its name or the plan's, or the Debye spectrum
    /// cannot be made.
    pub fn with_data(self, data: Vec<ResonanceData>) -> Result<Foil, PipelineError> {
        if data.len() != self.isotopes.len() {
            return Err(invalid(format!(
                "{} resonance data for {} isotopes",
                data.len(),
                self.isotopes.len()
            )));
        }
        let lattice = PhononSpectrum::debye(self.debye_temperature_k, DEBYE_POINTS)
            .map_err(|error| invalid(error.to_string()))?;
        let planned: Vec<Isotope> = self.isotopes.iter().map(|entry| entry.0).collect();
        let isotopes: Vec<FoilIsotope> = (self.isotopes.into_iter().zip(data))
            .map(|((_, name, stated_density), data)| FoilIsotope {
                name,
                data,
                stated_density,
            })
            .collect();
        named_by_their_data(&isotopes)?;
        // The names are public, so a renamed entry would pass the check of the names alone.
        for (planned, given) in planned.iter().zip(&isotopes) {
            let of = given.data.isotope;
            if of != *planned {
                return Err(invalid(format!(
                    "the plan holds Z={} A={} where {} and its resonance data are of Z={} A={}",
                    planned.z(),
                    planned.a(),
                    given.name,
                    of.z(),
                    of.a()
                )));
            }
        }
        Ok(Foil {
            material: self.material,
            isotopes,
            left_out: self.left_out,
            debye_temperature_k: self.debye_temperature_k,
            lattice: Some(lattice),
        })
    }
}

/// Refuses an isotope whose name is not its resonance data's element symbol and mass number.
pub(super) fn named_by_their_data(isotopes: &[FoilIsotope]) -> Result<(), PipelineError> {
    for isotope in isotopes {
        let (z, a) = (isotope.data.isotope.z(), isotope.data.isotope.a());
        let named = element_symbol(z).map(|symbol| format!("{symbol}-{a}"));
        if named.as_deref() != Some(isotope.name.as_str()) {
            return Err(invalid(format!(
                "the resonance data given for {} are of Z={z} A={a}",
                isotope.name
            )));
        }
    }
    Ok(())
}

/// The atomic number of the one element that `isotopes`, names such as `Ta-181`, are of.
pub(super) fn element_of<S: AsRef<str>>(isotopes: &[S]) -> Option<u32> {
    let mut elements = isotopes
        .iter()
        .map(|name| name.as_ref().split('-').next().unwrap_or_default());
    let element = elements.next()?;
    if elements.any(|other| other != element) {
        return None;
    }
    symbol_to_z(element).filter(|&z| element_symbol(z) == Some(element))
}

/// Areal density at `temperature_k` over that at [`ROOM_TEMPERATURE_K`].
///
/// `((1 + e(T_room)) / (1 + e(T)))²`, `e` the element's linear expansion. The temperature is
/// not checked: NaN gives NaN, and an infinite one gives 0.
///
/// # Arguments
/// * `isotopes` — Isotope names such as `Ta-181`: the element's symbol, then a hyphen.
/// * `temperature_k` — The foil's temperature in K.
///
/// # Returns
/// `None` when the names are not of one element, or it has no expansion law.
pub fn density_scale<S: AsRef<str>>(isotopes: &[S], temperature_k: f64) -> Option<f64> {
    let law = linear_expansion(element_of(isotopes)?)?;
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
        assert!(density_scale(&["Ta-181"], f64::NAN).unwrap().is_nan());
        assert_eq!(density_scale(&["Ta-181"], f64::INFINITY), Some(0.0));
    }

    #[test]
    fn a_foil_is_its_element_s_abundant_isotopes_at_their_share_of_the_areal_density() {
        let plan = plan("Ta", 0.127).unwrap();
        let density = foil_areal_density(73, 0.127).unwrap();
        let share = natural_isotopes(73)
            .into_iter()
            .find(|(isotope, _)| isotope.a() == 181)
            .map(|(_, share)| share)
            .unwrap();
        assert_eq!(plan.z, 73);
        let [(isotope, name, stated)] = &plan.isotopes[..] else {
            panic!("{:?}", plan.isotopes)
        };
        assert_eq!(
            (isotope.a(), name.as_str(), *stated),
            (181, "Ta-181", density * share)
        );
        assert_eq!(plan.left_out, ["Ta-180"]);
        assert_eq!(Some(plan.debye_temperature_k), debye_temperature(73));
        // A symbol in another case names its isotopes as the element's own symbol does.
        let lower = super::plan("ta", 0.127).unwrap();
        assert_eq!(
            (lower.material.as_str(), &lower.isotopes, &lower.left_out),
            ("ta", &plan.isotopes, &plan.left_out)
        );
        let refused = |material: &str, thickness_mm: f64| match super::plan(material, thickness_mm)
            .unwrap_err()
        {
            PipelineError::InvalidParameter(text) => text,
            other => panic!("{other}"),
        };
        assert_eq!(refused("Xx", 0.1), "'Xx' is not an element symbol");
        for thickness in [0.0, -0.1, f64::NAN, f64::INFINITY] {
            let text = refused("Ta", thickness);
            assert!(
                text.starts_with("the thickness must be finite and above 0 mm, got"),
                "{text}"
            );
        }
        assert!(refused("At", 0.1).ends_with("the element has no tabulated density"));
        assert_eq!(refused("Fe", 0.1), "no phonon spectrum is tabulated for Fe");
        // The data are taken in the plan's order, one per fitted isotope.
        let data =
            nereids_endf::resonance::test_support::synthetic_isotope(73, 181, 10.0, 0.01, 0.05);
        let short = plan.clone().with_data(Vec::new()).unwrap_err();
        assert!(
            short
                .to_string()
                .contains("0 resonance data for 1 isotopes")
        );
        let tungsten =
            nereids_endf::resonance::test_support::synthetic_isotope(74, 184, 10.0, 0.01, 0.05);
        let other = plan.clone().with_data(vec![tungsten.clone()]).unwrap_err();
        let text = "the resonance data given for Ta-181 are of Z=74 A=184";
        assert!(other.to_string().contains(text), "{other}");
        // An entry given another isotope's name does not take that isotope's data.
        let mut renamed = plan.clone();
        renamed.isotopes[0].1 = "W-184".to_string();
        let other = renamed.with_data(vec![tungsten]).unwrap_err();
        let text = "the plan holds Z=73 A=181 where W-184 and its resonance data are of Z=74 A=184";
        assert!(other.to_string().contains(text), "{other}");
        let foil = plan.with_data(vec![data]).unwrap();
        assert_eq!(
            (foil.material.as_str(), foil.isotopes[0].name.as_str()),
            ("Ta", "Ta-181")
        );
        assert_eq!(foil.isotopes[0].stated_density, density * share);
        assert!(foil.lattice.is_some() && foil.left_out == ["Ta-180"]);
    }
}

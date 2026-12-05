//! Bulk constants of the elements: density, atomic weight and lattice.

use crate::constants::{AVOGADRO, BOLTZMANN_EV_PER_K};

/// `(Z/A, density in g/cm³)` of elements 1 to 92 in NIST SRD 126, Table 1.
const ELEMENTS: [(f64, f64); 92] = [
    (0.99212, 8.375e-5), // H
    (0.49968, 1.663e-4), // He
    (0.43221, 5.340e-1), // Li
    (0.44384, 1.848e0),  // Be
    (0.46245, 2.370e0),  // B
    (0.49954, 1.700e0),  // C
    (0.49976, 1.165e-3), // N
    (0.50002, 1.332e-3), // O
    (0.47372, 1.580e-3), // F
    (0.49555, 8.385e-4), // Ne
    (0.47847, 9.710e-1), // Na
    (0.49373, 1.740e0),  // Mg
    (0.48181, 2.699e0),  // Al
    (0.49848, 2.330e0),  // Si
    (0.48428, 2.200e0),  // P
    (0.49897, 2.000e0),  // S
    (0.47951, 2.995e-3), // Cl
    (0.45059, 1.662e-3), // Ar
    (0.48595, 8.620e-1), // K
    (0.49903, 1.550e0),  // Ca
    (0.46712, 2.989e0),  // Sc
    (0.45948, 4.540e0),  // Ti
    (0.45150, 6.110e0),  // V
    (0.46157, 7.180e0),  // Cr
    (0.45506, 7.440e0),  // Mn
    (0.46556, 7.874e0),  // Fe
    (0.45815, 8.900e0),  // Co
    (0.47708, 8.902e0),  // Ni
    (0.45636, 8.960e0),  // Cu
    (0.45879, 7.133e0),  // Zn
    (0.44462, 5.904e0),  // Ga
    (0.44071, 5.323e0),  // Ge
    (0.44046, 5.730e0),  // As
    (0.43060, 4.500e0),  // Se
    (0.43803, 7.072e-3), // Br
    (0.42959, 3.478e-3), // Kr
    (0.43291, 1.532e0),  // Rb
    (0.43369, 2.540e0),  // Sr
    (0.43867, 4.469e0),  // Y
    (0.43848, 6.506e0),  // Zr
    (0.44130, 8.570e0),  // Nb
    (0.43777, 1.022e1),  // Mo
    (0.43919, 1.150e1),  // Tc
    (0.43534, 1.241e1),  // Ru
    (0.43729, 1.241e1),  // Rh
    (0.43225, 1.202e1),  // Pd
    (0.43572, 1.050e1),  // Ag
    (0.42700, 8.650e0),  // Cd
    (0.42676, 7.310e0),  // In
    (0.42120, 7.310e0),  // Sn
    (0.41889, 6.691e0),  // Sb
    (0.40752, 6.240e0),  // Te
    (0.41764, 4.930e0),  // I
    (0.41130, 5.485e-3), // Xe
    (0.41383, 1.873e0),  // Cs
    (0.40779, 3.500e0),  // Ba
    (0.41035, 6.154e0),  // La
    (0.41395, 6.657e0),  // Ce
    (0.41871, 6.710e0),  // Pr
    (0.41597, 6.900e0),  // Nd
    (0.42094, 7.220e0),  // Pm
    (0.41234, 7.460e0),  // Sm
    (0.41457, 5.243e0),  // Eu
    (0.40699, 7.900e0),  // Gd
    (0.40900, 8.229e0),  // Tb
    (0.40615, 8.550e0),  // Dy
    (0.40623, 8.795e0),  // Ho
    (0.40655, 9.066e0),  // Er
    (0.40844, 9.321e0),  // Tm
    (0.40453, 6.730e0),  // Yb
    (0.40579, 9.840e0),  // Lu
    (0.40338, 1.331e1),  // Hf
    (0.40343, 1.665e1),  // Ta
    (0.40250, 1.930e1),  // W
    (0.40278, 2.102e1),  // Re
    (0.39958, 2.257e1),  // Os
    (0.40058, 2.242e1),  // Ir
    (0.39984, 2.145e1),  // Pt
    (0.40108, 1.932e1),  // Au
    (0.39882, 1.355e1),  // Hg
    (0.39631, 1.172e1),  // Tl
    (0.39575, 1.135e1),  // Pb
    (0.39717, 9.747e0),  // Bi
    (0.40195, 9.320e0),  // Po
    (0.40479, 1.000e1),  // At
    (0.38736, 9.066e-3), // Rn
    (0.39010, 1.000e1),  // Fr
    (0.38934, 5.000e0),  // Ra
    (0.39202, 1.007e1),  // Ac
    (0.38787, 1.172e1),  // Th
    (0.39388, 1.537e1),  // Pa
    (0.38651, 1.895e1),  // U
];

/// Elements whose tabulated density is a placeholder: astatine and francium.
const NO_DENSITY: [u32; 2] = [85, 87];

/// Measured second phonon moments `⟨(hν)²⟩` in eV², by atomic number.
const SECOND_MOMENTS: [(u32, f64); 1] = [(73, 2.24e-4)];

fn tabulated(z: u32) -> Option<(f64, f64)> {
    ELEMENTS.get(z.checked_sub(1)? as usize).copied()
}

/// Density of element `z` in g/cm³.
///
/// Gases are given as gases, and some of the tabulated densities are nominal.
///
/// # Returns
/// `None` for `z` outside 1 to 92, and for astatine and francium, whose
/// tabulated densities are placeholders.
///
/// # References
/// J. H. Hubbell and S. M. Seltzer, NIST Standard Reference Database 126
/// (NISTIR 5632), Table 1, doi:10.18434/T4D01F.
pub fn bulk_density(z: u32) -> Option<f64> {
    let (_, density) = tabulated(z)?;
    (!NO_DENSITY.contains(&z)).then_some(density)
}

/// Atomic weight of element `z` in u, as `Z / (Z/A)` of the density table.
///
/// The table prints `Z/A` to five decimals: 13 parts in 10⁶ of its own
/// weight. Later standard atomic weights differ by more for some elements.
///
/// # Returns
/// `None` for `z` outside 1 to 92.
///
/// # References
/// J. H. Hubbell and S. M. Seltzer, NIST Standard Reference Database 126
/// (NISTIR 5632), Table 1, doi:10.18434/T4D01F.
pub fn atomic_weight(z: u32) -> Option<f64> {
    let (z_over_a, _) = tabulated(z)?;
    Some(f64::from(z) / z_over_a)
}

/// Areal density in atoms/barn of a foil of element `z`, all isotopes counted.
///
/// `ρ·t·N_A / A`, with the tabulated density, in its tabulated phase and
/// with no temperature correction, and the atomic weight of this module. One
/// isotope's share is this times its atom fraction.
///
/// # Arguments
/// * `z` — Atomic number.
/// * `thickness_mm` — Foil thickness in mm; finite and above 0.
///
/// # Returns
/// `None` if the element has no tabulated density or the thickness is not
/// finite and above 0.
pub fn foil_areal_density(z: u32, thickness_mm: f64) -> Option<f64> {
    if !(thickness_mm.is_finite() && thickness_mm > 0.0) {
        return None;
    }
    // g/cm² over g/mol is mol/cm²; 1 b = 1e-24 cm².
    let grams_per_cm2 = bulk_density(z)? * thickness_mm * 0.1;
    Some(grams_per_cm2 / atomic_weight(z)? * (AVOGADRO * 1e-24))
}

/// Debye temperature in K whose spectrum has element `z`'s measured second
/// phonon moment.
///
/// `θ = √(5⟨(hν)²⟩/3) / k`, since a Debye spectrum has `⟨(hν)²⟩ = 3(kθ)²/5`.
///
/// # Returns
/// `None` for an element with no tabulated moment; only tantalum has one.
///
/// # References
/// J. E. Lynn, W. J. Trela and K. Meggers, Nucl. Instrum. Methods Phys. Res.
/// B 192 (2002) 318–330: `⟨(hν)²⟩ = (2.24 ± 0.14) × 10⁻⁴` eV² for tantalum,
/// p. 324.
pub fn debye_temperature(z: u32) -> Option<f64> {
    let (_, moment) = SECOND_MOMENTS.iter().find(|(element, _)| *element == z)?;
    Some((5.0 * moment / 3.0).sqrt() / BOLTZMANN_EV_PER_K)
}

/// Linear thermal expansion of an element, `ΔL/L = a·(T − T₀) + b·(T − T₀)²`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinearExpansion {
    /// `T₀` in K, where the expansion is 0.
    pub origin_k: f64,
    /// `a` in 1/K.
    pub linear_per_k: f64,
    /// `b` in 1/K².
    pub quadratic_per_k2: f64,
}

impl LinearExpansion {
    /// `ΔL/L` at `temperature_k`.
    pub fn strain(&self, temperature_k: f64) -> f64 {
        let dt = temperature_k - self.origin_k;
        self.linear_per_k * dt + self.quadratic_per_k2 * (dt * dt)
    }
}

/// Linear thermal expansion of element `z`.
///
/// # Returns
/// `None` for an element with no tabulated law; only tantalum has one, for 300–2700 K.
///
/// # References
/// A. G. Worthing, Phys. Rev. 28 (1926) 190, as tabulated by P. Hidnert,
/// Bur. Stand. J. Res. 2 (1929) 887, Table 1.
pub fn linear_expansion(z: u32) -> Option<LinearExpansion> {
    (z == 73).then_some(LinearExpansion {
        origin_k: 300.0,
        linear_per_k: 6.60e-6,
        quadratic_per_k2: 5.2e-10,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn densities_are_the_tabulated_ones() {
        let tabulated = [
            (13, 2.699),
            (26, 7.874),
            (47, 10.50),
            (72, 13.31),
            (73, 16.65),
            (74, 19.30),
            (79, 19.32),
            (92, 18.95),
        ];
        for (z, density) in tabulated {
            assert_eq!(bulk_density(z), Some(density), "Z = {z}");
        }
        assert_eq!(bulk_density(1), Some(8.375e-5));
        for z in [0, 85, 87, 93, 118] {
            assert_eq!(bulk_density(z), None, "Z = {z}");
        }
        // The column's sum, 659.116924, less the two placeholders of 10.
        let total: f64 = (1..=92).filter_map(bulk_density).sum();
        assert!((total - 639.116924).abs() < 1e-6, "{total}");
        // The page's sums of Z times each column catch two rows exchanged.
        let by_z = |column: fn(&(f64, f64)) -> f64| -> f64 {
            (1..=92)
                .map(|z| f64::from(z) * column(&ELEMENTS[z as usize - 1]))
                .sum()
        };
        assert!((by_z(|row| row.1) - 40179.952257).abs() < 1e-6);
        assert!((by_z(|row| row.0) - 1781.27273).abs() < 1e-5);
    }

    #[test]
    fn atomic_weights_agree_with_the_standard_ones() {
        // Standard atomic weights of four elements whose value has not moved.
        for (z, weight) in [(1, 1.00794), (13, 26.98154), (73, 180.9479), (92, 238.0289)] {
            let ours = atomic_weight(z).unwrap();
            assert!((ours / weight - 1.0).abs() < 2e-5, "Z = {z}: {ours}");
        }
        assert!(atomic_weight(85).is_some());
        assert_eq!(atomic_weight(0), None);
        assert_eq!(atomic_weight(93), None);
    }

    #[test]
    fn a_tantalum_foil_of_0_127_mm_holds_7_04e_4_atoms_per_barn() {
        // 16.65 g/cm³ × 0.0127 cm × 6.02214076e23 / 180.948 g/mol × 1e-24 cm²/b.
        let density = foil_areal_density(73, 0.127).unwrap();
        assert!((density - 7.0374e-4).abs() < 1e-8, "{density}");
        let doubled = foil_areal_density(73, 0.254).unwrap();
        assert!((doubled / density - 2.0).abs() < 1e-12);
        for thickness in [0.0, -0.1, f64::NAN, f64::INFINITY] {
            assert_eq!(foil_areal_density(73, thickness), None);
        }
        assert!(foil_areal_density(73, 1e300).unwrap().is_finite());
        assert_eq!(foil_areal_density(85, 0.1), None);
        assert_eq!(foil_areal_density(0, 0.1), None);
    }

    #[test]
    fn tantalum_s_debye_temperature_has_the_measured_second_moment() {
        let theta = debye_temperature(73).unwrap();
        assert!((theta - 224.22).abs() < 0.01, "{theta}");
        let moment = 0.6 * (BOLTZMANN_EV_PER_K * theta).powi(2);
        assert!((moment - 2.24e-4).abs() < 1e-12, "{moment}");
        assert_eq!(debye_temperature(74), None);
        assert_eq!(debye_temperature(0), None);
    }
}

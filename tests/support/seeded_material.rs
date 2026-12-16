use nereids_core::types::Isotope;
use nereids_endf::resonance::{
    LGroup, Resonance, ResonanceData, ResonanceFormalism, ResonanceRange,
};

pub fn seeded_material() -> ResonanceData {
    let awr = 179.4;
    let mut resonances = Vec::new();
    let mut seed = 0x6d38_e7b5_14ac_e910_u64;
    let mut random = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 11) as f64 / (1_u64 << 53) as f64
    };
    let mut centre = 4.;
    for _ in 0..400 {
        let gg = 0.045 + 0.01 * random();
        let gn = 0.004 + 0.014 * random();
        resonances.push(Resonance {
            energy: centre,
            j: 0.5,
            gn,
            gg,
            gfa: 0.,
            gfb: 0.,
        });
        centre += 2. + 4. * random();
    }
    ResonanceData {
        evaluation: Default::default(),
        isotope: Isotope::new(73, 181).unwrap(),
        za: 73181,
        awr,
        smooth: Default::default(),
        ranges: vec![ResonanceRange {
            energy_low: 1e-5,
            energy_high: 2500.,
            resolved: true,
            formalism: ResonanceFormalism::ReichMoore,
            target_spin: 0.,
            scattering_radius: 7.64,
            naps: 1,
            ap_table: None,
            rml: None,
            urr: None,
            r_external: vec![],
            l_groups: vec![LGroup {
                l: 0,
                awr,
                apl: 7.64,
                qx: 0.,
                lrx: 0,
                resonances,
            }],
        }],
    }
}

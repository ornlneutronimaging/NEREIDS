use super::*;

pub(super) fn resonance() -> ResonanceData {
    let mut m = flat(0.);
    m.ranges = vec![ResonanceRange {
        energy_low: 1.,
        energy_high: 100.,
        resolved: true,
        formalism: ResonanceFormalism::SLBW,
        target_spin: 0.,
        scattering_radius: 5.,
        naps: 1,
        ap_table: None,
        l_groups: vec![LGroup {
            l: 0,
            awr: m.awr,
            apl: 0.,
            qx: 0.,
            lrx: 0,
            resonances: vec![Resonance {
                energy: 10.,
                j: 0.5,
                gn: 0.01,
                gg: 0.05,
                gfa: 0.,
                gfb: 0.,
            }],
        }],
        rml: None,
        urr: None,
        r_external: vec![],
    }];
    m
}

pub(super) fn thermometry() -> Layout {
    let mut l = layout();
    l.temperature_k = Free {
        start: 280.,
        lower: 100.,
        upper: 600.,
    };
    l.densities[0] = Parameter::density(0.00009);
    l
}

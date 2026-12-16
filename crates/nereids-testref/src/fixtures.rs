use nereids_core::types::Isotope;
use nereids_endf::resonance::{
    LGroup, Resonance, ResonanceData, ResonanceFormalism, ResonanceRange,
};

pub struct SingleResonanceParams {
    pub energy: f64,
    pub gamma_n: f64,
    pub gamma_g: f64,
    pub j: f64,
    pub l: u32,
    pub awr: f64,
    pub target_spin: f64,
    pub scattering_radius: f64,
}

#[allow(clippy::too_many_arguments)]
fn make_range(
    energy_low: f64,
    energy_high: f64,
    formalism: ResonanceFormalism,
    target_spin: f64,
    scattering_radius: f64,
    naps: i32,
    l: u32,
    lgroup_awr: f64,
    apl: f64,
    resonances: Vec<Resonance>,
) -> ResonanceRange {
    ResonanceRange {
        energy_low,
        energy_high,
        resolved: true,
        formalism,
        target_spin,
        scattering_radius,
        naps,
        l_groups: vec![LGroup {
            l,
            awr: lgroup_awr,
            apl,
            qx: 0.0,
            lrx: 0,
            resonances,
        }],
        rml: None,
        urr: None,
        ap_table: None,
        r_external: vec![],
    }
}

fn wrap(z: u32, a: u32, awr: f64, range: ResonanceRange) -> ResonanceData {
    ResonanceData {
        evaluation: Default::default(),
        smooth: Default::default(),
        isotope: Isotope::new(z, a).unwrap(),
        za: z * 1000 + a,
        awr,
        ranges: vec![range],
    }
}

fn res(energy: f64, j: f64, gn: f64, gg: f64) -> Resonance {
    Resonance {
        energy,
        j,
        gn,
        gg,
        gfa: 0.0,
        gfb: 0.0,
    }
}

pub fn u238_single_resonance() -> ResonanceData {
    u238_with_formalism(ResonanceFormalism::ReichMoore)
}

pub fn u238_with_formalism(formalism: ResonanceFormalism) -> ResonanceData {
    wrap(
        92,
        238,
        236.006,
        make_range(
            1e-5,
            1e4,
            formalism,
            0.0,
            9.4285,
            1,
            0,
            236.006,
            0.0,
            vec![res(6.674, 0.5, 1.493e-3, 23.0e-3)],
        ),
    )
}

pub fn u238_with_formalism_wide_range(formalism: ResonanceFormalism) -> ResonanceData {
    wrap(
        92,
        238,
        236.006,
        make_range(
            1e-6,
            1e5,
            formalism,
            0.0,
            9.4285,
            1,
            0,
            236.006,
            0.0,
            vec![res(6.674, 0.5, 1.493e-3, 23.0e-3)],
        ),
    )
}

pub fn u238_three_resonances() -> ResonanceData {
    wrap(
        92,
        238,
        236.006,
        make_range(
            1e-6,
            1e5,
            ResonanceFormalism::ReichMoore,
            0.0,
            9.4285,
            1,
            0,
            236.006,
            0.0,
            vec![
                res(6.674, 0.5, 1.493e-3, 23.0e-3),
                res(20.87, 0.5, 10.3e-3, 26.0e-3),
                res(36.68, 0.5, 34.4e-3, 27.0e-3),
            ],
        ),
    )
}

pub fn single_resonance(p: SingleResonanceParams) -> ResonanceData {
    wrap(
        92,
        238,
        p.awr,
        make_range(
            1e-5,
            1e4,
            ResonanceFormalism::ReichMoore,
            p.target_spin,
            p.scattering_radius,
            1,
            p.l,
            p.awr,
            0.0,
            vec![res(p.energy, p.j, p.gamma_n, p.gamma_g)],
        ),
    )
}

pub fn synthetic_single_resonance(z: u32, a: u32, awr: f64, energy: f64) -> ResonanceData {
    wrap(
        z,
        a,
        awr,
        make_range(
            1e-5,
            1e4,
            ResonanceFormalism::ReichMoore,
            0.0,
            5.0,
            1,
            0,
            awr,
            0.0,
            vec![res(energy, 0.5, 1e-3, 1e-2)],
        ),
    )
}

pub fn synthetic_swave_slbw(
    awr: f64,
    e_r_ev: f64,
    gn_ev: f64,
    gg_ev: f64,
    scattering_radius_fm: f64,
) -> ResonanceData {
    wrap(
        92,
        238,
        awr,
        make_range(
            1e-5,
            1e6,
            ResonanceFormalism::SLBW,
            0.0,
            scattering_radius_fm,
            1,
            0,
            awr,
            0.0,
            vec![res(e_r_ev, 0.5, gn_ev, gg_ev)],
        ),
    )
}

pub fn synthetic_isotope(
    z: u32,
    a: u32,
    mass_u: f64,
    res_energy: f64,
    gn: f64,
    gg: f64,
) -> ResonanceData {
    let awr = mass_u / crate::NEUTRON_MASS_U;
    wrap(
        z,
        a,
        awr,
        make_range(
            1e-5,
            1e4,
            ResonanceFormalism::ReichMoore,
            0.0,
            6.0,
            1,
            0,
            awr,
            0.0,
            vec![res(res_energy, 0.5, gn, gg)],
        ),
    )
}

pub fn synthetic_isotope_multi(
    z: u32,
    a: u32,
    mass_u: f64,
    resonances: &[(f64, f64, f64)],
) -> ResonanceData {
    let awr = mass_u / crate::NEUTRON_MASS_U;
    wrap(
        z,
        a,
        awr,
        make_range(
            1e-5,
            1e4,
            ResonanceFormalism::ReichMoore,
            0.0,
            6.0,
            1,
            0,
            awr,
            0.0,
            resonances
                .iter()
                .map(|&(e, gn, gg)| res(e, 0.5, gn, gg))
                .collect(),
        ),
    )
}

pub fn hf178_mlbw_two_resonances() -> ResonanceData {
    wrap(
        72,
        178,
        177.94 / crate::NEUTRON_MASS_U,
        make_range(
            0.0,
            100.0,
            ResonanceFormalism::MLBW,
            0.0,
            9.48,
            0,
            0,
            177.94 / crate::NEUTRON_MASS_U,
            0.0,
            vec![res(7.8, 0.5, 0.002, 0.060), res(16.9, 0.5, 0.004, 0.055)],
        ),
    )
}

pub fn hf177_mlbw_two_resonances_high_j() -> ResonanceData {
    wrap(
        72,
        177,
        175.4232,
        make_range(
            1e-5,
            1e3,
            ResonanceFormalism::MLBW,
            3.5,
            7.0,
            0,
            0,
            175.4232,
            0.0,
            vec![
                res(2.386, 4.0, 2.0e-3, 60.0e-3),
                res(5.89, 4.0, 3.5e-3, 62.0e-3),
            ],
        ),
    )
}

pub fn ex001_hydrogen_single_resonance() -> ResonanceData {
    wrap(
        1,
        10,
        10.0 / crate::NEUTRON_MASS_U,
        make_range(
            0.0,
            100.0,
            ResonanceFormalism::SLBW,
            0.0,
            2.908,
            1,
            0,
            10.0 / crate::NEUTRON_MASS_U,
            2.908,
            vec![res(10.0, 0.5, 0.5e-3, 1.0e-3)],
        ),
    )
}

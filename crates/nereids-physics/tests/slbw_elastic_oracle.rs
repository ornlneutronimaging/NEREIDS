use nereids_endf::resonance::{ResonanceData, ResonanceFormalism, Tab1};
use nereids_physics::xs::CrossSectionPlan;
use nereids_testref::fixtures::synthetic_swave_slbw;
fn oracle_elastic_swave_single_resonance(data: &ResonanceData, energy_ev: f64) -> f64 {
    let awr = data.awr;
    let range = &data.ranges[0];
    let l_group = &range.l_groups[0];
    let res = &l_group.resonances[0];
    let wave_number = |energy: f64| {
        (2.0 * 939.565_420_52e6 * energy).sqrt() * awr
            / (awr + 1.0)
            / (6.582_119_569e-16 * 299_792_458.0 * 1e15)
    };
    let k = wave_number(energy_ev);
    let phi_e = k * range.scattering_radius;
    let gamma_n = res.gn.abs() * (energy_ev / res.energy.abs()).sqrt();
    let gamma_total = gamma_n + res.gg + res.gfa.abs() + res.gfb.abs();

    let de = energy_ev - res.energy;
    let den = de * de + (gamma_total / 2.0).powi(2);
    let inner_re = 1.0 - gamma_n * gamma_total / (2.0 * den);
    let inner_im = -gamma_n * de / den;
    let c2 = (2.0 * phi_e).cos();
    let s2 = (2.0 * phi_e).sin();
    let u_re = c2 * inner_re + s2 * inner_im;
    let u_im = c2 * inner_im - s2 * inner_re;
    let one_minus_u_re = 1.0 - u_re;
    let abs_sq = one_minus_u_re * one_minus_u_re + u_im * u_im;

    let pi_over_k2 = std::f64::consts::PI / (100.0 * k * k);

    pi_over_k2 * abs_sq
}
const REL_TOL: f64 = 1e-10;
#[test]
fn slbw_elastic_matches_u_matrix_oracle_high_rho_at_peak() {
    let data = synthetic_swave_slbw(236.006, 25_000.0, 1.0, 1.0, 9.4285);
    let energy_ev = 25_000.0;

    let nereids = CrossSectionPlan::new(&data)
        .unwrap()
        .evaluate_one(energy_ev)
        .unwrap();
    let oracle = oracle_elastic_swave_single_resonance(&data, energy_ev);

    let rel_err = (nereids.elastic - oracle).abs() / oracle.abs();
    assert!(
        rel_err < REL_TOL,
        "SLBW elastic disagrees with |1 − U_nn|² oracle at high ρ peak:\n  \
             E       = {} eV\n  \
             NEREIDS = {} barns\n  \
             Oracle  = {} barns\n  \
             abs Δ   = {:.6e}\n  \
             rel err = {:.6e}",
        energy_ev,
        nereids.elastic,
        oracle,
        (nereids.elastic - oracle).abs(),
        rel_err
    );
}
#[test]
fn slbw_elastic_matches_u_matrix_oracle_high_rho_off_peak() {
    zirconium_p_wave();
    let data = synthetic_swave_slbw(236.006, 25_000.0, 1.0, 1.0, 9.4285);
    let energy_ev = 25_010.0;

    let nereids = CrossSectionPlan::new(&data)
        .unwrap()
        .evaluate_one(energy_ev)
        .unwrap();
    let oracle = oracle_elastic_swave_single_resonance(&data, energy_ev);

    let rel_err = (nereids.elastic - oracle).abs() / oracle.abs();
    assert!(
        rel_err < REL_TOL,
        "SLBW elastic disagrees with |1 − U_nn|² oracle off-peak, high ρ:\n  \
             E       = {} eV\n  \
             NEREIDS = {} barns\n  \
             Oracle  = {} barns\n  \
             rel err = {:.6e}",
        energy_ev,
        nereids.elastic,
        oracle,
        rel_err
    );
}

fn zirconium_p_wave() {
    let awr = 90.1247_f64;
    let er = 181.73_f64;
    let gn = 0.006_933_333;
    let gg = 0.167;
    let mut data = synthetic_swave_slbw(awr, er, gn, gg, 7.2);
    data.ranges[0].target_spin = 2.5;
    data.ranges[0].naps = 0;
    data.ranges[0].l_groups[0].l = 1;
    data.ranges[0].l_groups[0].resonances[0].j = 4.0;

    // ENDF-102 D.2, D.4, D.9–D.14.
    let k = |e: f64| {
        (2.0 * 939.565_420_52e6 * e).sqrt() * awr
            / (awr + 1.0)
            / (6.582_119_569e-16 * 299_792_458.0 * 1e15)
    };
    let a = 1.23 * awr.cbrt() + 0.8;
    let r = k(er) * a;
    for e in [er - 0.087, er, er + 0.087] {
        let rho = k(e) * a;
        let de = (e - er) * (1.0 + gn / (2.0 * er * r * (1.0 + rho * rho)));
        let n = gn * (e / er).powf(1.5) * (1.0 + r * r) / (1.0 + rho * rho);
        let scale = std::f64::consts::PI / (100.0 * k(e).powi(2));
        let factor = scale * 0.75 * n / (de * de + ((n + gg) / 2.0).powi(2));
        let phi = k(e) * 7.2 - (k(e) * 7.2).atan();
        let elastic = scale * 12.0 * phi.sin().powi(2)
            + factor * (n - 2.0 * (n + gg) * phi.sin().powi(2) + 2.0 * de * (2.0 * phi).sin());
        for mode in [ResonanceFormalism::MLBW, ResonanceFormalism::SLBW] {
            data.ranges[0].formalism = mode;
            let mut tabulated = data.clone();
            tabulated.ranges[0].naps = 2;
            tabulated.ranges[0].scattering_radius = a;
            tabulated.ranges[0].ap_table = Some(Tab1 {
                boundaries: vec![3],
                interp_codes: vec![2],
                points: vec![(e - 1.0, 7.1), (e, 7.2), (e + 1.0, 7.3)],
            });
            for input in [&data, &tabulated] {
                let xs = CrossSectionPlan::new(input)
                    .unwrap()
                    .evaluate_one(e)
                    .unwrap();
                assert!(
                    (xs.capture / (factor * gg) - 1.0).abs() < REL_TOL,
                    "{mode:?} {e} {xs:?}"
                );
                assert!(
                    (xs.elastic / elastic - 1.0).abs() < REL_TOL,
                    "{mode:?} {e} {xs:?}"
                );
            }
        }
    }
}
#[test]
fn slbw_elastic_matches_u_matrix_oracle_low_rho_swave() {
    let data = synthetic_swave_slbw(236.006, 6.674, 0.001, 0.025, 9.4285);
    let energy_ev = 6.674;

    let nereids = CrossSectionPlan::new(&data)
        .unwrap()
        .evaluate_one(energy_ev)
        .unwrap();
    let oracle = oracle_elastic_swave_single_resonance(&data, energy_ev);

    let rel_err = (nereids.elastic - oracle).abs() / oracle.abs();
    assert!(
        rel_err < REL_TOL,
        "SLBW elastic disagrees with |1 − U_nn|² oracle at low ρ:\n  \
             NEREIDS = {} barns\n  \
             Oracle  = {} barns\n  \
             rel err = {:.6e}",
        nereids.elastic,
        oracle,
        rel_err
    );
}

use nereids_core::constants::{DIVISION_FLOOR, PIVOT_FLOOR};

use super::{SpinGroup, TableRangeError, group_resonances};
pub(super) struct PrecomputedSlbwResonance {
    pub(super) energy: f64,
    pub(super) gamma_g: f64,
    pub(super) gamma_f: f64,
    pub(super) gn_abs: f64,
    pub(super) p_at_er: f64,
    s_at_er: f64,
}
impl PrecomputedSlbwResonance {
    fn width_and_detuning(&self, energy: f64, p: f64, s: f64) -> (f64, f64) {
        let de = energy - self.energy;
        if self.p_at_er <= PIVOT_FLOOR {
            return (0.0, de);
        }
        // ENDF-102 D.7, D.9.
        let width = self.gn_abs * p / self.p_at_er;
        let shift = (self.s_at_er - s) * self.gn_abs / (2.0 * self.p_at_er);
        (width, de - shift)
    }
}
pub(super) type PrecomputedSlbwJGroup = SpinGroup<PrecomputedSlbwResonance>;
pub(super) fn precompute_slbw_jgroups(
    resonances: &[nereids_endf::resonance::Resonance],
    l: u32,
    awr_l: f64,
    channel_radius: f64,
    ap_table: Option<&nereids_endf::resonance::Tab1>,
    target_spin: f64,
) -> Result<Vec<PrecomputedSlbwJGroup>, TableRangeError> {
    group_resonances(resonances, target_spin, |res| {
        let e_r = res.energy;
        let (p_at_er, s_at_er) = super::pole_factors(e_r, l, awr_l, channel_radius, ap_table)?;
        Ok(PrecomputedSlbwResonance {
            energy: e_r,
            gamma_g: res.gg,
            gamma_f: res.gfa.abs() + res.gfb.abs(),
            gn_abs: res.gn.abs(),
            p_at_er,
            s_at_er,
        })
    })
}
pub(super) fn single_level(
    jgroups: &[PrecomputedSlbwJGroup],
    energy_ev: f64,
    pi_over_k2: f64,
    p_at_e: f64,
    s_at_e: f64,
    phi: f64,
) -> (f64, f64, f64, f64) {
    let (sin_phi, cos_phi) = phi.sin_cos();
    let sin2_phi = sin_phi.powi(2);
    let mut total = 0.0;
    let mut elastic = 0.0;
    let mut capture = 0.0;
    let mut fission = 0.0;

    for jg in jgroups {
        let g_j = jg.g_j;
        let pot_scatter = pi_over_k2 * g_j * 4.0 * sin2_phi;
        elastic += pot_scatter;
        total += pot_scatter;

        for res in &jg.resonances {
            let (gamma_n, de) = res.width_and_detuning(energy_ev, p_at_e, s_at_e);
            let gamma_total = gamma_n + res.gamma_g + res.gamma_f;
            let denom = de * de + (gamma_total / 2.0).powi(2);

            if denom < DIVISION_FLOOR {
                continue;
            }
            let sigma_c = pi_over_k2 * g_j * gamma_n * res.gamma_g / denom;
            capture += sigma_c;
            total += sigma_c;
            let sigma_f = pi_over_k2 * g_j * gamma_n * res.gamma_f / denom;
            fission += sigma_f;
            total += sigma_f;
            let sigma_e_res = pi_over_k2 * g_j * gamma_n * gamma_n / denom;
            elastic += sigma_e_res;
            total += sigma_e_res;
            let interf = pi_over_k2
                * g_j
                * 2.0
                * gamma_n
                * (de * cos_phi * 2.0 * sin_phi - (gamma_total / 2.0) * 2.0 * sin2_phi)
                / denom;
            elastic += interf;
            total += interf;
        }
    }

    (total, elastic, capture, fission)
}
pub(super) fn multi_level(
    jgroups: &[PrecomputedSlbwJGroup],
    energy_ev: f64,
    pi_over_k2: f64,
    p_at_e: f64,
    s_at_e: f64,
    phi: f64,
) -> (f64, f64, f64, f64) {
    use num_complex::Complex64;
    let phase2 = Complex64::new((2.0 * phi).cos(), -(2.0 * phi).sin());

    let mut elastic = 0.0;
    let mut capture = 0.0;
    let mut fission = 0.0;

    for jg in jgroups {
        let g_j = jg.g_j;
        let mut x_sum = Complex64::new(0.0, 0.0);

        for res in &jg.resonances {
            let (gamma_n, de) = res.width_and_detuning(energy_ev, p_at_e, s_at_e);
            let gamma_total = gamma_n + res.gamma_g + res.gamma_f;
            let denom = de * de + (gamma_total / 2.0).powi(2);

            if denom < DIVISION_FLOOR {
                continue;
            }
            let sigma_c = pi_over_k2 * g_j * gamma_n * res.gamma_g / denom;
            capture += sigma_c;
            let sigma_f = pi_over_k2 * g_j * gamma_n * res.gamma_f / denom;
            fission += sigma_f;
            let x_r = Complex64::new(
                gamma_n * (-de) / denom,
                gamma_n * (gamma_total / 2.0) / denom,
            );
            x_sum += x_r;
        }
        let one_plus_ix = Complex64::new(1.0 - x_sum.im, x_sum.re);
        let u_nn = phase2 * one_plus_ix;
        let one_minus_u = Complex64::new(1.0 - u_nn.re, -u_nn.im);
        let sigma_el = pi_over_k2 * g_j * one_minus_u.norm_sqr();
        elastic += sigma_el;
    }

    let total = elastic + capture + fission;
    (total, elastic, capture, fission)
}

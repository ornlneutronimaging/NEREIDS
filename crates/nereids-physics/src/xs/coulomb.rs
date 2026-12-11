use nereids_core::constants;
/// Sommerfeld parameter for a pair of particles.
///
/// # Arguments
/// * `za`, `zb` — Charge numbers Z of the two particles (from `ParticlePair.za`/`.zb`).
///   A neutron or photon has zero charge.
/// * `ma`, `mb` — Particle masses in neutron mass units.
/// * `e_cm_ev` — CM kinetic energy in eV (positive).
pub(crate) fn sommerfeld_eta(za: f64, zb: f64, ma: f64, mb: f64, e_cm_ev: f64) -> f64 {
    if e_cm_ev <= 0.0 {
        return 0.0;
    }
    if za == 0.0 || zb == 0.0 {
        return 0.0;
    }
    let alpha = 1.0 / 137.035_999_084;
    let mn_ev = constants::NEUTRON_MASS_MEV * 1e6;
    let reduced_mass = ma * mb / (ma + mb);
    za * zb * alpha * (mn_ev * reduced_mass / (2.0 * e_cm_ev)).sqrt()
}
/// Evaluate the regular and irregular Coulomb waves and their radial derivatives.
///
/// Barnett (1981), Comput. Phys. Commun. 21, 297–314. Derivatives are with respect to the dimensionless channel radius.
///
/// # Arguments
/// * `l`   — Orbital angular momentum quantum number L.
/// * `eta` — Sommerfeld parameter η (0 for neutral particles).
/// * `rho` — Dimensionless channel parameter ρ = k·a (must be > 0).
///
/// # Returns
/// `Some((F_L, G_L, F'_L, G'_L))` on success, `None` if ρ is too small or
/// the continued fractions diverge.
pub(crate) fn coulomb_wave_functions(l: u32, eta: f64, rho: f64) -> Option<(f64, f64, f64, f64)> {
    const ACCUR: f64 = 1e-16;
    const ABORT: f64 = 2e4;
    const TM30: f64 = 1e-30;
    let acc = ACCUR;
    let acch = ACCUR.sqrt();
    if rho <= acch {
        return None;
    }

    let lll = l as usize;
    let llmax = lll + 2;
    let n = llmax + 1;
    let xi = 1.0 / rho;
    let xll = llmax as f64;
    let mut fc = vec![0.0f64; n];
    let mut fcp = vec![0.0f64; n];
    let mut rl_store = vec![0.0f64; n];
    let mut fcl = 1.0f64;
    let mut pk = xll + 1.0;
    let px = pk + ABORT;
    let ek0 = eta / pk;
    let mut f = (ek0 + pk * xi) * fcl + (fcl - 1.0) * xi;
    let mut pk1 = pk + 1.0;

    let (mut d, mut df) = if (eta * rho + pk * pk1).abs() <= acc {
        fcl = (1.0 + ek0 * ek0) / (1.0 + (eta / pk1) * (eta / pk1));
        pk += 2.0;
        pk1 = pk + 1.0;
        let ek = eta / pk;
        let d = 1.0 / ((pk + pk1) * (xi + ek / pk1));
        let df = -fcl * (1.0 + ek * ek) * d;
        (d, df)
    } else {
        let d = 1.0 / ((pk + pk1) * (xi + ek0 / pk1));
        let df = -fcl * (1.0 + ek0 * ek0) * d;
        if fcl != 1.0 {
            fcl = -1.0;
        }
        if d < 0.0 {
            fcl = -fcl;
        }
        (d, df)
    };
    f += df;
    let mut p_count: u32 = 0;
    loop {
        pk = pk1;
        pk1 = pk + 1.0;
        let ek = eta / pk;
        let tk = (pk + pk1) * (xi + ek / pk1);
        d = tk - d * (1.0 + ek * ek);
        if d.abs() <= acch {
            p_count += 1;
            if p_count > 2 {
                return None;
            }
        } else {
            p_count = 0;
        }
        d = 1.0 / d;
        if d < 0.0 {
            fcl = -fcl;
        }
        df *= d * tk - 1.0;
        f += df;
        if pk > px {
            return None;
        }
        if df.abs() < f.abs() * acc {
            break;
        }
    }
    fcl *= TM30;
    let mut fpl = fcl * f;
    fcp[llmax] = fpl;
    fc[llmax] = fcl;

    let mut xl = xll;
    for lp in 1..=llmax {
        let el = eta / xl;
        let rl = (1.0 + el * el).sqrt();
        let sl = el + xl * xi;
        let l_idx = llmax - lp;
        let fcl1 = (fcl * sl + fpl) / rl;
        fpl = fcl1 * sl - fcl * rl;
        fcl = fcl1;
        fc[l_idx] = fcl;
        fcp[l_idx] = fpl;
        rl_store[xl as usize] = rl;
        xl -= 1.0;
    }
    if fcl == 0.0 {
        fcl = acc;
    }
    f = fpl / fcl;
    let wi = 2.0 * eta;
    let mut pk = 0.0f64;
    let mut p = 0.0f64;
    let mut q = 1.0 - eta * xi;
    let mut ar = -(eta * eta);
    let mut ai = eta;
    let br = 2.0 * (rho - eta);
    let bi0 = 2.0;
    let mut bi = bi0;
    let denom0 = br * br + bi0 * bi0;
    let mut dr = br / denom0;
    let mut di = -bi0 / denom0;
    let mut dp = -xi * (ar * di + ai * dr);
    let mut dq = xi * (ar * dr - ai * di);

    loop {
        p += dp;
        q += dq;
        pk += 2.0;
        ar += pk;
        ai += wi;
        bi += 2.0;
        let d_re = ar * dr - ai * di + br;
        let d_im = ai * dr + ar * di + bi;
        let c = 1.0 / (d_re * d_re + d_im * d_im);
        dr = c * d_re;
        di = -c * d_im;
        let a = br * dr - bi * di - 1.0;
        let b = bi * dr + br * di;
        let c2 = dp * a - dq * b;
        dq = dp * b + dq * a;
        dp = c2;
        if pk > 2.0 * ABORT {
            return None;
        }
        if dp.abs() + dq.abs() < (p.abs() + q.abs()) * acc {
            break;
        }
    }
    let acc4 = acc * 1e3;
    if q.abs() <= acc4 * p.abs() {
        return None;
    }
    let gam = (f - p) / q;
    let w = 1.0 / ((f - p) * gam + q).abs().sqrt();
    let fcm = w.copysign(fcl);
    let gcl0 = fcm * gam;
    let gpl0 = gcl0 * (p - q / gam);
    let fcp0 = fcm * f;
    fc[0] = fcm;
    fcp[0] = fcp0;
    if lll == 0 {
        return Some((fcm, gcl0, fcp0, gpl0));
    }
    let w_f = w / fcl.abs();

    let mut gcl = gcl0;
    let mut gpl = gpl0;
    for k in 1..=lll {
        let xl_k = k as f64;
        let el = eta / xl_k;
        let rl = rl_store[k];
        let sl = el + xl_k * xi;
        let gcl_new = (sl * gcl - gpl) / rl;
        gpl = rl * gcl - sl * gcl_new;
        gcl = gcl_new;
        fc[k] *= w_f;
        fcp[k] *= w_f;
    }

    Some((fc[lll], gcl, fcp[lll], gpl))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn coulomb_zero_eta_l0_matches_hard_sphere() {
        for &rho in &[0.5f64, 1.0, 2.0, 5.0, 10.0] {
            let (fl, gl, _, _) =
                coulomb_wave_functions(0, 0.0, rho).expect("Should compute for rho > 0");
            let f_exact = rho.sin();
            let g_exact = rho.cos();
            assert!(
                (fl - f_exact).abs() < 1e-7,
                "F_0(η=0, ρ={rho}): got {fl}, expected {f_exact}"
            );
            assert!(
                (gl - g_exact).abs() < 1e-7,
                "G_0(η=0, ρ={rho}): got {gl}, expected {g_exact}"
            );
        }
    }
    #[test]
    fn sommerfeld_eta_neutral_is_zero() {
        let eta = sommerfeld_eta(0.0, 92.0, 1.0, 236.006, 1e4);
        assert_eq!(eta, 0.0, "Neutral particle should give η=0");
    }
    #[test]
    fn sommerfeld_eta_proton_oxygen_known_value() {
        let za_proton = 1.0f64;
        let zb_oxygen = 8.0f64;
        let ma = 1.0f64;
        let mb = 16.0f64;
        let e_cm_ev = 1.0e6f64;
        let eta = sommerfeld_eta(za_proton, zb_oxygen, ma, mb, e_cm_ev);
        assert!(
            (eta - 1.22).abs() < 0.05,
            "p+O-16 at 1 MeV: η={eta}, expected ~1.22"
        );
    }
    #[test]
    fn coulomb_wronskian_identity() {
        for &l in &[0u32, 1, 2, 3] {
            for &eta in &[0.0f64, 0.5, 2.0, 5.0] {
                for &rho in &[0.5f64, 1.0, 5.0, 20.0] {
                    if let Some((fl, gl, flp, glp)) = coulomb_wave_functions(l, eta, rho) {
                        let wronskian = fl * glp - gl * flp;
                        assert!(
                            (wronskian.abs() - 1.0).abs() < 1e-8,
                            "Wronskian at L={l}, η={eta}, ρ={rho}: |W|={}, expected 1",
                            wronskian.abs()
                        );
                    }
                }
            }
        }
    }
}

use nereids_core::constants::NEAR_ZERO_FLOOR;
pub(crate) fn penetrability(l: u32, rho: f64) -> f64 {
    let rho2 = rho * rho;
    match l {
        0 => rho,
        1 => {
            let denom = 1.0 + rho2;
            rho2 * rho / denom
        }
        2 => {
            let rho4 = rho2 * rho2;
            let denom = 9.0 + 3.0 * rho2 + rho4;
            rho4 * rho / denom
        }
        3 => {
            let rho4 = rho2 * rho2;
            let rho6 = rho4 * rho2;
            let denom = 225.0 + 45.0 * rho2 + 6.0 * rho4 + rho6;
            rho6 * rho / denom
        }
        4 => {
            let rho4 = rho2 * rho2;
            let rho6 = rho4 * rho2;
            let rho8 = rho4 * rho4;
            let denom = 11025.0 + 1575.0 * rho2 + 135.0 * rho4 + 10.0 * rho6 + rho8;
            rho8 * rho / denom
        }
        _ => penetrability_general(l, rho),
    }
}
pub(crate) fn shift_factor(l: u32, rho: f64) -> f64 {
    let rho2 = rho * rho;
    match l {
        0 => 0.0,
        1 => {
            let denom = 1.0 + rho2;
            -1.0 / denom
        }
        2 => {
            let rho4 = rho2 * rho2;
            let denom = 9.0 + 3.0 * rho2 + rho4;
            -(18.0 + 3.0 * rho2) / denom
        }
        3 => {
            let rho4 = rho2 * rho2;
            let rho6 = rho4 * rho2;
            let denom = 225.0 + 45.0 * rho2 + 6.0 * rho4 + rho6;
            -(675.0 + 90.0 * rho2 + 6.0 * rho4) / denom
        }
        4 => {
            let rho4 = rho2 * rho2;
            let rho6 = rho4 * rho2;
            let rho8 = rho4 * rho4;
            let denom = 11025.0 + 1575.0 * rho2 + 135.0 * rho4 + 10.0 * rho6 + rho8;
            -(44100.0 + 4725.0 * rho2 + 270.0 * rho4 + 10.0 * rho6) / denom
        }
        _ => shift_factor_general(l, rho),
    }
}
pub(crate) fn phase_shift(l: u32, rho: f64) -> f64 {
    let rho2 = rho * rho;
    match l {
        0 => rho,
        1 => phase_shift_rational(rho, rho, 1.0),
        2 => phase_shift_rational(rho, 3.0 * rho, 3.0 - rho2),
        3 => phase_shift_rational(rho, rho * (15.0 - rho2), 15.0 - 6.0 * rho2),
        4 => {
            let rho4 = rho2 * rho2;
            phase_shift_rational(rho, rho * (105.0 - 10.0 * rho2), 105.0 - 45.0 * rho2 + rho4)
        }
        _ => phase_shift_general(l, rho),
    }
}
#[inline]
fn phase_shift_rational(rho: f64, x: f64, y: f64) -> f64 {
    let (s, c) = rho.sin_cos();
    (s * y - c * x).atan2(c * y + s * x)
}
pub(crate) fn shift_factor_closed(l: u32, kappa: f64) -> f64 {
    let k2 = kappa * kappa;
    match l {
        0 => 0.0,
        1 => -1.0 / (1.0 - k2),
        2 => {
            let k4 = k2 * k2;
            let denom = 9.0 - 3.0 * k2 + k4;
            -(18.0 - 3.0 * k2) / denom
        }
        3 => {
            let k4 = k2 * k2;
            let k6 = k4 * k2;
            let denom = 225.0 - 45.0 * k2 + 6.0 * k4 - k6;
            -(675.0 - 90.0 * k2 + 6.0 * k4) / denom
        }
        4 => {
            let k4 = k2 * k2;
            let k6 = k4 * k2;
            let k8 = k4 * k4;
            let denom = 11025.0 - 1575.0 * k2 + 135.0 * k4 - 10.0 * k6 + k8;
            -(44100.0 - 4725.0 * k2 + 270.0 * k4 - 10.0 * k6) / denom
        }
        _ => shift_factor_closed_general(l, kappa),
    }
}
fn shift_factor_closed_general(l: u32, kappa: f64) -> f64 {
    if kappa < NEAR_ZERO_FLOOR {
        return 0.0;
    }

    let (f, g) = bessel_fg_imaginary(l, kappa);
    let h = kappa * 1e-6 + 1e-12;
    let (fp, gp) = bessel_fg_imaginary(l, kappa + h);
    let (fm, gm) = bessel_fg_imaginary(l, kappa - h);
    let df_re = (fp.0 - fm.0) / (2.0 * h);
    let df_im = (fp.1 - fm.1) / (2.0 * h);
    let dg_re = (gp.0 - gm.0) / (2.0 * h);
    let dg_im = (gp.1 - gm.1) / (2.0 * h);
    let num_im = (f.1 * df_im - f.0 * df_re) + (g.1 * dg_im - g.0 * dg_re);
    let numerator = -kappa * num_im;
    let denom = f.0 * f.0 - f.1 * f.1 + g.0 * g.0 - g.1 * g.1;
    if denom.abs() < NEAR_ZERO_FLOOR {
        return 0.0;
    }
    numerator / denom
}
fn bessel_fg_imaginary(l: u32, kappa: f64) -> ((f64, f64), (f64, f64)) {
    let sh = kappa.sinh();
    let ch = kappa.cosh();
    let inv_k = 1.0 / kappa;

    let mut f_prev = (0.0_f64, sh);
    let mut g_prev = (ch, 0.0_f64);

    if l == 0 {
        return (f_prev, g_prev);
    }
    let mut f_curr = (sh * inv_k - ch, 0.0);
    let mut g_curr = (0.0, sh - ch * inv_k);

    if l == 1 {
        return (f_curr, g_curr);
    }
    for n in 1..(l as usize) {
        let a = -((2 * n + 1) as f64) * inv_k;
        let f_next = (-a * f_curr.1 - f_prev.0, a * f_curr.0 - f_prev.1);
        let g_next = (-a * g_curr.1 - g_prev.0, a * g_curr.0 - g_prev.1);
        f_prev = f_curr;
        g_prev = g_curr;
        f_curr = f_next;
        g_curr = g_next;
    }

    (f_curr, g_curr)
}
fn penetrability_general(l: u32, rho: f64) -> f64 {
    let (fl, gl) = bessel_fg(l, rho);
    rho / (fl * fl + gl * gl)
}
fn shift_factor_general(l: u32, rho: f64) -> f64 {
    let (fl, gl) = bessel_fg(l, rho);
    let denom = fl * fl + gl * gl;
    let h = rho * 1e-6 + 1e-12;
    let (fl_p, gl_p) = bessel_fg(l, rho + h);
    let (fl_m, gl_m) = bessel_fg(l, rho - h);
    let p_p = (rho + h) / (fl_p * fl_p + gl_p * gl_p);
    let p_m = (rho - h) / (fl_m * fl_m + gl_m * gl_m);
    let _dp_drho = (p_p - p_m) / (2.0 * h);
    let dfl = (fl_p - fl_m) / (2.0 * h);
    let dgl = (gl_p - gl_m) / (2.0 * h);
    rho * (fl * dfl + gl * dgl) / denom
}
fn phase_shift_general(l: u32, rho: f64) -> f64 {
    let (fl, gl) = bessel_fg(l, rho);
    fl.atan2(gl)
}
fn bessel_fg(l: u32, rho: f64) -> (f64, f64) {
    if rho.abs() < NEAR_ZERO_FLOOR {
        return if l == 0 {
            (0.0, -1.0)
        } else {
            (0.0, f64::NEG_INFINITY)
        };
    }
    let mut f_prev = rho.sin();
    let mut g_prev = rho.cos();

    if l == 0 {
        return (f_prev, g_prev);
    }
    let mut f_curr = f_prev / rho - g_prev;
    let mut g_curr = g_prev / rho + f_prev;

    if l == 1 {
        return (f_curr, g_curr);
    }
    for n in 1..(l as i64) {
        let factor = (2 * n + 1) as f64 / rho;
        let f_next = factor * f_curr - f_prev;
        let g_next = factor * g_curr - g_prev;
        f_prev = f_curr;
        g_prev = g_curr;
        f_curr = f_next;
        g_curr = g_next;
    }

    (f_curr, g_curr)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_penetrability_l0() {
        assert!((penetrability(0, 0.5) - 0.5).abs() < 1e-15);
        assert!((penetrability(0, 1.0) - 1.0).abs() < 1e-15);
        assert!((penetrability(0, 0.001) - 0.001).abs() < 1e-15);
    }

    #[test]
    fn test_penetrability_l1() {
        let rho = 0.5;
        let expected = 0.5_f64.powi(3) / (1.0 + 0.25);
        assert!((penetrability(1, rho) - expected).abs() < 1e-15);

        let rho = 1.0;
        let expected = 1.0 / 2.0;
        assert!((penetrability(1, rho) - expected).abs() < 1e-15);
    }

    #[test]
    fn test_penetrability_l2() {
        let rho = 1.0;
        let expected = 1.0 / (9.0 + 3.0 + 1.0);
        assert!((penetrability(2, rho) - expected).abs() < 1e-15);
    }

    #[test]
    fn test_shift_factor_l0() {
        assert!((shift_factor(0, 0.5)).abs() < 1e-15);
        assert!((shift_factor(0, 5.0)).abs() < 1e-15);
    }

    #[test]
    fn test_shift_factor_l1() {
        let rho = 1.0;
        assert!((shift_factor(1, rho) - (-0.5)).abs() < 1e-15);
        let rho = 0.0;
        assert!((shift_factor(1, rho) - (-1.0)).abs() < 1e-15);
    }

    #[test]
    fn test_phase_shift_l0() {
        assert!((phase_shift(0, 0.5) - 0.5).abs() < 1e-15);
        assert!((phase_shift(0, 1.0) - 1.0).abs() < 1e-15);
    }

    #[test]
    fn test_phase_shift_l1() {
        let rho = 1.0;
        let expected = 1.0 - 1.0_f64.atan();
        assert!((phase_shift(1, rho) - expected).abs() < 1e-14);
    }

    #[test]
    fn test_phase_shift_small_rho() {
        assert!((phase_shift(0, 0.01) - 0.01).abs() < 1e-10);
        let expected = 0.01 - 0.01_f64.atan();
        assert!((phase_shift(1, 0.01) - expected).abs() < 1e-15);
    }

    #[test]
    fn test_shift_factor_closed_l0() {
        assert_eq!(shift_factor_closed(0, 0.0), 0.0);
        assert_eq!(shift_factor_closed(0, 2.0), 0.0);
    }

    #[test]
    fn test_shift_factor_closed_l1_continuity() {
        let s = shift_factor_closed(1, 1e-10);
        assert!((s - (-1.0)).abs() < 1e-8, "got {s}");
    }

    #[test]
    fn test_shift_factor_closed_l1_exact() {
        let expected = -4.0 / 3.0;
        let got = shift_factor_closed(1, 0.5);
        assert!(
            (got - expected).abs() < 1e-12,
            "got {got}, expected {expected}"
        );
    }

    #[test]
    fn test_shift_factor_closed_l2_exact() {
        let expected = -17.25 / 8.3125;
        let got = shift_factor_closed(2, 0.5);
        assert!(
            (got - expected).abs() < 1e-12,
            "got {got}, expected {expected}"
        );
    }

    #[test]
    fn test_phase_shift_continuous_across_pole() {
        let poles = [
            (2u32, 3.0_f64.sqrt()),
            (3u32, 2.5_f64.sqrt()),
            (4u32, ((45.0 - 1605.0_f64.sqrt()) / 2.0).sqrt()),
            (4u32, ((45.0 + 1605.0_f64.sqrt()) / 2.0).sqrt()),
        ];
        for (l, rho_pole) in poles {
            let delta = 1e-6;
            let below = phase_shift(l, rho_pole - delta);
            let above = phase_shift(l, rho_pole + delta);
            let jump = (above - below).abs();
            assert!(
                jump < 1e-3,
                "phase_shift(l={l}) discontinuous at ρ={rho_pole}: \
                 below={below}, above={above}, jump={jump} (expected ≈ 0, not ≈ π)"
            );
        }
    }
}

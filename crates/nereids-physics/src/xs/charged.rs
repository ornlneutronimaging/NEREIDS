use super::CrossSectionError;
use num_complex::Complex64;

const FAILED: CrossSectionError = CrossSectionError::InvalidData("Coulomb wave did not converge");

fn outgoing(l: f64, eta: f64, x: f64) -> Result<Complex64, CrossSectionError> {
    let i = Complex64::i();
    let mut a = Complex64::new(-eta * eta - l * (l + 1.0), eta);
    let mut b = Complex64::new(2.0 * (x - eta), 2.0);
    let mut d = b.inv();
    let mut delta = i * a * d / x;
    let mut value = i * (1.0 - eta / x);
    // Barnett (1981), CF2 for the outgoing logarithmic derivative.
    for n in 1..=100_000 {
        value += delta;
        if delta.norm() <= 4.0 * f64::EPSILON * value.norm() {
            return Ok(value);
        }
        a += Complex64::new(2.0 * f64::from(n), 2.0 * eta);
        b += 2.0 * i;
        d = (a * d + b).inv();
        delta *= b * d - 1.0;
    }
    Err(FAILED)
}

pub(super) fn open(l: u32, eta: f64, rho: f64) -> Result<(f64, f64), CrossSectionError> {
    let l = f64::from(l);
    let angular = l * (l + 1.0);
    let mut x = rho.max(eta + eta.hypot(angular.sqrt()));
    let mut derivative = outgoing(l, eta, x)?;
    if derivative.im <= 0.0 || rho <= 0.0 {
        return Err(FAILED);
    }
    let mut log_norm = -0.5 * derivative.im.ln();
    for _ in 0..100_000 {
        if x <= rho {
            return Ok(((rho.ln() - 2.0 * log_norm).exp(), rho * derivative.re));
        }
        let step = -(x - rho)
            .min(0.125 * x)
            .min(1.0 / (1.0 + (2.0 * eta / x + angular / (x * x)).sqrt()));
        let h = step / x;
        let h2 = h * h;
        let mut terms = [
            Complex64::default(),
            Complex64::default(),
            Complex64::new(1.0, 0.0),
            derivative * step,
        ];
        let mut wave = terms[2] + terms[3];
        let mut slope = derivative;
        // Taylor coefficients of x² H″ + (x² − 2ηx − l(l+1)) H = 0.
        for n in 0..38 {
            let n = f64::from(n);
            let [c0, c1, c2, c3] = terms;
            let next = ((angular + 2.0 * eta * x - x * x - n * (n - 1.0)) * h2 * c2
                + 2.0 * (eta - x) * step * h2 * c1
                - step * step * h2 * c0
                - 2.0 * n * (n + 1.0) * h * c3)
                / ((n + 2.0) * (n + 1.0));
            wave += next;
            slope += (n + 2.0) * next / step;
            terms = [c1, c2, c3, next];
        }
        log_norm += wave.norm().ln();
        derivative = slope / wave;
        if step == -(x - rho) {
            x = rho;
        } else {
            x += step;
        }
    }
    Err(FAILED)
}

pub(super) fn closed(l: u32, rho: f64, eta_rho: f64) -> Result<f64, CrossSectionError> {
    let l = f64::from(l);
    let b = 2.0 * l + 1.0 - 2.0 * rho;
    let c = 2.0 * (rho * (l + 1.0) + eta_rho);
    let root = b.hypot(2.0 * c.sqrt());
    let mode = if b >= 0.0 {
        (root + b) / 2.0
    } else {
        2.0 * c / (root - b)
    };
    let coefficient = 2.0 * (l * rho - eta_rho);
    // DLMF 13.14.3 and 13.4.4, with u = 2ρt in the integral for U.
    let log_weight = |u: f64| {
        let z = 2.0 * rho / u;
        let ratio = if z == 0.0 { 1.0 } else { z.ln_1p() / z };
        (2.0 * l + 1.0) * u.ln() - u + coefficient / u * ratio
    };
    let peak = log_weight(mode);
    let mut previous = f64::INFINITY;
    for refinement in 0..10 {
        let h = 0.5_f64.powi(refinement + 1);
        let mut norm = 1.0;
        let mut sum = coefficient / (mode + 2.0 * rho);
        for sign in [-1.0, 1.0] {
            for n in 1..100_000 {
                let u = mode * (sign * f64::from(n) * h).exp();
                let weight = (log_weight(u) - peak).exp();
                if weight < 1e-20 {
                    break;
                }
                if !weight.is_finite() {
                    return Err(FAILED);
                }
                norm += weight;
                sum += weight * coefficient / (u + 2.0 * rho);
            }
        }
        let shift = -rho - l + sum / norm;
        if (previous - shift).abs() < 2e-14 * (1.0 + shift.abs()) {
            return Ok(shift);
        }
        previous = shift;
    }
    Err(FAILED)
}

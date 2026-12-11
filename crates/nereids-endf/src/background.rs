use serde::{Deserialize, Serialize};

/// R-external (background R-matrix) parameters for a single spin group channel.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ExternalBackground {
    /// Orbital angular momentum L of the spin group.
    pub l: u32,
    /// Signed total angular momentum J.
    pub j: f64,
    /// Lower energy bound (eV).
    pub e_low: f64,
    /// Upper energy bound (eV).
    pub e_up: f64,
    /// Constant term in R-matrix polynomial.
    pub r_con: f64,
    /// Linear coefficient (eV⁻¹).
    pub r_lin: f64,
    /// Constant logarithmic coefficient.
    pub s_con: f64,
    /// Linear logarithmic coefficient (eV⁻¹).
    pub s_lin: f64,
    /// Quadratic coefficient (eV⁻²).
    pub r_quad: f64,
}

impl ExternalBackground {
    /// Evaluate R_ext(E) at the given energy.
    pub fn evaluate(&self, energy_ev: f64) -> f64 {
        let e = energy_ev;
        let mut r = self.r_con + self.r_lin * e + self.r_quad * e * e;

        let e_up_diff = self.e_up - e;
        let e_low_diff = e - self.e_low;
        if e_up_diff > 0.0 && e_low_diff > 0.0 {
            let log_val = (e_up_diff / e_low_diff).ln();
            r -= (self.s_con + self.s_lin * e) * log_val;
            r -= self.s_lin * (self.e_up - self.e_low);
        }

        r
    }
}

use crate::constants::SPEED_OF_LIGHT;

/// Neutron mass in unified atomic mass units (CODATA 2018).
pub const NEUTRON_MASS_AMU: f64 = 1.008_664_915_95;

/// Neutron mass in kg.
const NEUTRON_MASS_KG: f64 = 1.674_927_498_04e-27;

/// Boltzmann constant in eV/K.
pub const BOLTZMANN_EV_PER_K: f64 = 8.617_333_262e-5;

/// 1 eV in joules.
const EV_TO_JOULES: f64 = 1.602_176_634e-19;

/// Detector time origin and source-to-detector distance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EnergyScale {
    pub t0_us: f64,
    pub flight_path_m: f64,
}

impl EnergyScale {
    pub fn nominal(flight_path_m: f64) -> Self {
        Self {
            t0_us: 0.0,
            flight_path_m,
        }
    }

    /// Light transit time in microseconds.
    pub fn light_time_us(self) -> f64 {
        self.flight_path_m * 1e6 / SPEED_OF_LIGHT
    }

    /// Kinetic energy in eV, or NaN for invalid geometry or flight time.
    pub fn energy_ev(self, detector_time_us: f64) -> f64 {
        let time = detector_time_us - self.t0_us;
        if !time.is_finite()
            || time <= self.light_time_us()
            || detector_time_us <= self.t0_us + self.light_time_us()
            || !self.flight_path_m.is_finite()
            || self.flight_path_m <= 0.0
        {
            return f64::NAN;
        }
        let velocity = (self.flight_path_m / time) * 1e6;
        (0.5 * NEUTRON_MASS_KG / EV_TO_JOULES) * velocity * velocity
    }

    /// Detector time in microseconds, or NaN for invalid geometry or energy.
    pub fn tof_us(self, energy_ev: f64) -> f64 {
        if !energy_ev.is_finite()
            || energy_ev <= 0.0
            || !self.t0_us.is_finite()
            || !self.flight_path_m.is_finite()
            || self.flight_path_m <= 0.0
        {
            return f64::NAN;
        }
        let detector = self.t0_us
            + (self.flight_path_m / energy_ev.sqrt())
                * ((0.5 * NEUTRON_MASS_KG / EV_TO_JOULES).sqrt() * 1e6);
        if detector.is_finite()
            && detector - self.t0_us > self.light_time_us()
            && detector > self.t0_us + self.light_time_us()
        {
            detector
        } else {
            f64::NAN
        }
    }

    /// Convert nominal energies to a calibrated grid using their detector times.
    pub fn calibrate_grid(
        energies: &[f64],
        t0_us: f64,
        l_scale: f64,
        flight_path_m: f64,
    ) -> Result<Vec<f64>, &'static str> {
        let nominal = Self::nominal(flight_path_m);
        let fitted = Self {
            t0_us,
            flight_path_m: flight_path_m * l_scale,
        };
        if !t0_us.is_finite()
            || !l_scale.is_finite()
            || l_scale <= 0.0
            || !flight_path_m.is_finite()
            || flight_path_m <= 0.0
        {
            return Err("invalid time origin or flight path");
        }
        if energies.is_empty()
            || energies.iter().any(|e| !e.is_finite() || *e <= 0.0)
            || energies.windows(2).any(|e| e[1] <= e[0])
        {
            return Err("energies must be positive, finite and strictly ascending");
        }
        if fitted == nominal {
            return Ok(energies.to_vec());
        }
        energies
            .iter()
            .map(|&energy| {
                let corrected = fitted.energy_ev(nominal.tof_us(energy));
                if corrected.is_finite() && corrected > 0.0 {
                    Ok(corrected)
                } else {
                    Err("corrected flight time must exceed the light transit time L/c")
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thermal_neutron_with_time_offset() {
        let scale = EnergyScale {
            flight_path_m: 22.0,
            t0_us: 137.0,
        };
        let limit = 137. + 22e6 / 299_792_458.;
        assert!(scale.energy_ev(limit).is_nan());
        assert!(scale.energy_ev(limit.next_down()).is_nan());
        assert!(scale.energy_ev(limit.next_up()).is_finite());
        use crate::records::{Axis, SpectrumUnit, SpectrumValueKind};
        let axis = Axis {
            values: vec![137.05, 137.15],
            unit: SpectrumUnit::TofMicroseconds,
            kind: SpectrumValueKind::BinEdges,
        };
        let error = axis.detector_times(scale).unwrap_err().to_string();
        assert!(error.contains("137.05 µs") && error.contains(&format!("{limit} µs")));
        let e = scale.energy_ev(10137.0);
        assert!((e - 0.0253).abs() < 0.00005);
        assert!((scale.tof_us(e) - 10137.0).abs() < 1e-10);
        for time in [136.0, 137.0, f64::NAN, f64::INFINITY] {
            assert!(scale.energy_ev(time).is_nan());
        }
        for e in [-1.0, 0.0, f64::NAN, f64::INFINITY] {
            assert!(scale.tof_us(e).is_nan());
        }
    }
}

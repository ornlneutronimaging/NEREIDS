use super::ResolutionError;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussianParams {
    pub(super) flight_path_m: f64,
    delta_t_us: f64,
    delta_l_m: f64,
    delta_e_us: f64,
}

const GAUSSIAN_SPAN: f64 = 7.0;
const EXPONENTIAL_SPAN: f64 = 38.0;

impl GaussianParams {
    /// Construct a Gaussian from its timing and path exp(−x²/W²) widths and exponential decay time.
    pub fn new(
        flight_path_m: f64,
        delta_t_us: f64,
        delta_l_m: f64,
        delta_e_us: f64,
    ) -> Result<Self, ResolutionError> {
        if !flight_path_m.is_finite() || flight_path_m <= 0.0 {
            return Err(ResolutionError::InvalidFlightPath);
        }
        for (name, width) in [
            ("delta_t_us", delta_t_us),
            ("delta_l_m", delta_l_m),
            ("delta_e_us", delta_e_us),
        ] {
            if !width.is_finite() || width < 0.0 {
                return Err(ResolutionError::InvalidWidth(name));
            }
        }
        Ok(Self {
            flight_path_m,
            delta_t_us,
            delta_l_m,
            delta_e_us,
        })
    }

    pub fn from_sigma(
        path: f64,
        timing_us: f64,
        length_m: f64,
        decay_us: f64,
    ) -> Result<Self, ResolutionError> {
        Self::new(
            path,
            timing_us * std::f64::consts::SQRT_2,
            length_m * std::f64::consts::SQRT_2,
            decay_us,
        )
    }
    pub fn from_fwhm(
        path: f64,
        timing_us: f64,
        length_m: f64,
        decay_us: f64,
    ) -> Result<Self, ResolutionError> {
        let factor = 2.0 * std::f64::consts::LN_2.sqrt();
        Self::new(path, timing_us / factor, length_m / factor, decay_us)
    }
    pub fn flight_path_m(&self) -> f64 {
        self.flight_path_m
    }
    pub fn delta_t_us(&self) -> f64 {
        self.delta_t_us
    }
    pub fn delta_l_m(&self) -> f64 {
        self.delta_l_m
    }
    pub fn delta_e_us(&self) -> f64 {
        self.delta_e_us
    }
    /// Bound source energies over a detector flight-time interval and a range of flight paths.
    ///
    /// The kernel carries the shortest path and largest widths. Flight times and the maximum quadrature translation are in microseconds. The longest path is in metres.
    pub fn detector_energy_span(
        &self,
        times: [f64; 2],
        longest_path: f64,
        translation: f64,
    ) -> [f64; 2] {
        let (early, late) = self.detector_flight_bounds(times[0], times[1]);
        let (early, late) = (early - translation, late + translation);
        let energy = |path, time| nereids_core::units::EnergyScale::nominal(path).energy_ev(time);
        [
            if late.is_finite() && late > 0. {
                energy(self.flight_path_m, late).next_down().max(0.)
            } else {
                0.
            },
            if early > 0. && longest_path.is_finite() {
                energy(longest_path, early).next_up()
            } else {
                f64::INFINITY
            },
        ]
    }

    pub(super) fn detector_flight_bounds(&self, early: f64, late: f64) -> (f64, f64) {
        let slope = GAUSSIAN_SPAN * self.delta_l_m / self.flight_path_m;
        let low = (early - GAUSSIAN_SPAN * self.delta_t_us - EXPONENTIAL_SPAN * self.delta_e_us)
            / (1.0 + slope);
        let high = if slope < 1.0 {
            (late + GAUSSIAN_SPAN * self.delta_t_us + self.delta_e_us) / (1.0 - slope)
        } else {
            f64::INFINITY
        };
        (low, high)
    }
    pub(super) fn time_width(&self, flight: f64) -> f64 {
        self.delta_t_us
            .hypot(self.delta_l_m / self.flight_path_m * flight)
    }

    pub(super) fn kernel(&self, flight: f64) -> Gaussian {
        Gaussian::new(self.time_width(flight), self.delta_e_us)
    }
}

pub(super) struct Gaussian {
    width: f64,
    decay: f64,
    mode: f64,
}

// Larson, ORNL/TM-9179/R8, III.C.1.c.2.
fn scaled_tail(x: f64, c: f64, decay_units: f64) -> f64 {
    if !x.is_finite() {
        return if x > 0.0 {
            2.0 * (-decay_units).exp()
        } else {
            0.0
        };
    }
    let z = c - x;
    if z > 20.0 {
        let mut sum = 1.0;
        let mut term = 1.0;
        for k in 1.. {
            term *= -((2 * k - 1) as f64) / (2.0 * z * z);
            let next = sum + term;
            if next == sum {
                break;
            }
            sum = next;
        }
        return (-x * x).exp() * sum / (std::f64::consts::PI.sqrt() * z);
    }
    let complement = complementary_error(z);
    if complement == 0.0 {
        return 0.0;
    }
    let exponent = if c < 1.0 {
        c * c - decay_units
    } else {
        (c - 2.0 * x) * c
    };
    (exponent + complement.ln()).exp()
}

pub(super) fn complementary_error(x: f64) -> f64 {
    libm::erfc(x)
}

impl Gaussian {
    fn new(width: f64, decay: f64) -> Self {
        let mut mode = 0.0;
        if width > 0.0 && decay > 0.0 {
            let c = 0.5 * width / decay;
            let mut lo = 0.0;
            let mut hi = decay.min(30.0 * width);
            for _ in 0..52 {
                let mid = 0.5 * (lo + hi);
                let x = mid / width;
                if c * std::f64::consts::PI.sqrt() * scaled_tail(x, c, mid / decay) < (-x * x).exp()
                {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            mode = (lo + hi) * 0.5;
        }
        Self { width, decay, mode }
    }
    pub(super) fn energy_intervals(
        &self,
        center: f64,
        jacobian: f64,
        energies: &[f64],
        quadratic: bool,
        mut visit: impl FnMut(usize, f64, f64, f64),
    ) {
        if self.width == 0.0 && self.decay == 0.0 {
            return;
        }
        let (lo, hi) = self.support();
        let start = energies
            .partition_point(|&e| e < center + jacobian * lo)
            .saturating_sub(1);
        let end = energies
            .partition_point(|&e| e <= center + jacobian * hi)
            .min(energies.len() - 1);
        if quadratic && self.decay == 0. && self.width > 0. {
            let energy_width = self.width * jacobian;
            if energy_width.is_finite() && energy_width > 0. {
                let edge = |e: f64| {
                    let z = (e - center) / energy_width;
                    let tail = 0.5 * complementary_error(z.abs());
                    let density = if z.abs() < 28. {
                        (-z * z).exp() / (2. * std::f64::consts::PI.sqrt())
                    } else {
                        0.
                    };
                    (
                        z,
                        tail,
                        density,
                        if density == 0. { 0. } else { z * density },
                    )
                };
                let mut left = edge(energies[start]);
                for j in start..end {
                    let right = edge(energies[j + 1]);
                    let (a, ta, wa, za_wa) = left;
                    let (b, tb, wb, zb_wb) = right;
                    left = right;
                    let mass = if a >= 0. {
                        ta - tb
                    } else if b <= 0. {
                        tb - ta
                    } else {
                        1. - ta - tb
                    };
                    if mass <= 0. {
                        continue;
                    }
                    let width = energies[j + 1] - energies[j];
                    let r = energy_width / width;
                    let q = (center - energies[j]) / width;
                    let moment = wa - wb;
                    let upper = if r > 1e4 {
                        mass * (0.5 - (a + b) / (12. * r))
                    } else {
                        (q * mass + r * moment).clamp(0., mass)
                    };
                    // Half the Gaussian integral of u(1−u), with u in [0,1].
                    let curve = if r > 1e4 {
                        mass / 12.
                    } else {
                        (0.5 * (q * (1. - q) * mass + r * (1. - 2. * q) * moment
                            - r * r * (0.5 * mass + za_wa - zb_wb)))
                            .clamp(0., mass / 8.)
                    };
                    visit(j, mass, upper, curve);
                }
                return;
            }
        }
        if self.width > 0. {
            let half = self.width / (2. * std::f64::consts::PI.sqrt());
            let edge = |e: f64| {
                let t = (e - center) / jacobian + self.mode;
                let z = t / self.width;
                let tail = if self.decay > 0. {
                    0.5 * scaled_tail(z, 0.5 * self.width / self.decay, t / self.decay)
                } else {
                    0.
                };
                (t, 0.5 * complementary_error(z.abs()), (-z * z).exp(), tail)
            };
            let mut left = edge(energies[start]);
            for j in start..end {
                let right = edge(energies[j + 1]);
                let (a, na, ea, ta) = left;
                let (b, nb, eb, tb) = right;
                left = right;
                let normal = if a >= 0. {
                    na - nb
                } else if b <= 0. {
                    nb - na
                } else {
                    1. - na - nb
                };
                let mass = (normal + ta - tb).clamp(0., 1.);
                if mass == 0. {
                    continue;
                }
                let width = (energies[j + 1] - energies[j]) / jacobian;
                let g1 = half * (ea - eb) - a * normal;
                let m1 = g1 + self.decay * mass - width * tb;
                let upper = (m1 / width).clamp(0., mass);
                let curve = if quadratic {
                    // The ex-Gaussian density satisfies K + τ K′ = G.
                    let g2 = self.width * self.width * 0.5 * normal - width * half * eb - a * g1;
                    let m2 = g2 + 2. * self.decay * m1 - width * width * tb;
                    (0.5 * (upper - m2 / (width * width))).clamp(0., mass / 8.)
                } else {
                    0.
                };
                visit(j, mass, upper, curve);
            }
            return;
        }
        for j in start..end {
            let a = (energies[j] - center) / jacobian;
            let b = (energies[j + 1] - center) / jacobian;
            let mass = self.probability(a, b);
            if mass <= 0. {
                continue;
            }
            let t = a.max(0.);
            let width = b - a;
            let end_mass = (-b / self.decay).exp();
            let m1 = (t - a) * mass + self.decay * mass - (b - t) * end_mass;
            let upper = (m1 / width).clamp(0., mass);
            let curve = if quadratic {
                let m2 = (t - a).powi(2) * (-t / self.decay).exp() + 2. * self.decay * m1
                    - width * width * end_mass;
                (0.5 * (upper - m2 / (width * width))).clamp(0., mass / 8.)
            } else {
                0.
            };
            visit(j, mass, upper, curve);
        }
    }

    pub(super) fn support(&self) -> (f64, f64) {
        (
            -GAUSSIAN_SPAN * self.width - self.mode,
            GAUSSIAN_SPAN * self.width + EXPONENTIAL_SPAN * self.decay - self.mode,
        )
    }
    pub(super) fn probability(&self, lo: f64, hi: f64) -> f64 {
        if self.width == 0.0 && self.decay == 0.0 {
            return f64::from(lo <= 0.0 && hi > 0.0);
        }
        if lo + self.mode > 0.0 {
            return (self.survival(lo) - self.survival(hi)).clamp(0.0, 1.0);
        }
        (self.cdf(hi) - self.cdf(lo)).clamp(0.0, 1.0)
    }

    fn survival(&self, delay: f64) -> f64 {
        let t = delay + self.mode;
        if t == f64::INFINITY {
            return 0.0;
        }
        if self.width == 0.0 {
            return (-t / self.decay).exp();
        }
        let x = t / self.width;
        let normal = 0.5 * complementary_error(x);
        if self.decay == 0.0 {
            return normal;
        }
        (normal + 0.5 * scaled_tail(x, 0.5 * self.width / self.decay, t / self.decay))
            .clamp(0.0, 1.0)
    }

    pub(super) fn cdf(&self, delay: f64) -> f64 {
        let t = delay + self.mode;
        if self.width == 0.0 {
            if t <= 0.0 {
                return 0.0;
            }
            return if self.decay == 0.0 {
                1.0
            } else {
                -(-t / self.decay).exp_m1()
            };
        }
        let x = t / self.width;
        let normal = 0.5 * complementary_error(-x);
        if self.decay == 0.0 {
            return normal;
        }
        (normal - 0.5 * scaled_tail(x, 0.5 * self.width / self.decay, t / self.decay))
            .clamp(0.0, 1.0)
    }
}

use super::ikeda_carpenter::Pulse;
use std::f64::consts::{FRAC_1_SQRT_2, TAU};

pub(super) struct FoldedPulse {
    pub(super) pulse: Pulse,
    pub(super) sigma: f64,
    pub(super) channel: f64,
}

const GAUSS: [(f64, f64); 8] = [
    (0.09501250983763744, 0.1894506104550685),
    (0.2816035507792589, 0.1826034150449236),
    (0.4580167776572274, 0.16915651939500254),
    (0.6178762444026438, 0.14959598881657673),
    (0.755404408355003, 0.12462897125553387),
    (0.8656312023878318, 0.09515851168249278),
    (0.9445750230732326, 0.06225352393864789),
    (0.9894009349916499, 0.027152459411754095),
];

fn integral(f: impl Fn(f64) -> f64, boundaries: &mut [f64]) -> f64 {
    boundaries.sort_unstable_by(f64::total_cmp);
    boundaries
        .windows(2)
        .filter(|w| w[1] > w[0])
        .map(|w| {
            let h = (w[1] - w[0]) / 2.;
            let mid = w[0].midpoint(w[1]);
            h * GAUSS
                .iter()
                .map(|&(x, weight)| weight * (f(mid - h * x) + f(mid + h * x)))
                .sum::<f64>()
        })
        .sum()
}

pub(super) fn tilted_moments(rate: f64, sigma: f64, channel: f64) -> [f64; 3] {
    let variance = (rate * sigma).powi(2);
    let gaussian = (0.5 * variance).exp();
    let c = rate * channel;
    if c == 0. && variance == 0. {
        return [1., 0., 0.];
    }
    // The triangular moment-generating function has even coefficients 2/(k+2)!.
    let (mut m0, mut m1, mut m2) = (1., 0., 0.);
    let mut term = 1.;
    for k in (2..=96).step_by(2).map(f64::from) {
        term *= c * c / ((k + 1.) * (k + 2.));
        m0 += term;
        m1 += k * term;
        m2 += k * (k - 1.) * term;
    }
    [
        gaussian * m0,
        gaussian * (m1 + variance * m0),
        gaussian * (m2 + 2. * variance * m1 + (variance + variance * variance) * m0),
    ]
}

impl FoldedPulse {
    // Inside the storage tail, alpha*delay >= 120 and all quadrature cuts are constant.
    // The relative drop in exp(-beta*delay) across a bin dwarfs roundoff and prompt terms.
    pub(super) fn storage_bins(&self, t: f64, edges: &[f64], min_width: f64) -> usize {
        let Pulse { alpha, beta, r } = self.pulse;
        if !(16.0..=1e5).contains(&(alpha / beta))
            || !(1e-6..=1e3).contains(&beta)
            || !(1e-3..=1.).contains(&r)
            || beta * (10. * self.sigma + self.channel) > 0.5
            || beta * t > 1e6
            || beta * min_width < 1e-4
        {
            return 0;
        }
        let first = edges.partition_point(|&e| e < t + 8. / beta);
        let end = edges.partition_point(|&e| e <= t + 30. / beta);
        end.saturating_sub(first + 1)
    }

    pub(super) fn support(&self) -> (f64, f64) {
        let margin = 10. * self.sigma + self.channel;
        (-margin, self.pulse.horizon() + margin)
    }

    pub(super) fn survival(&self, time: f64) -> f64 {
        let width = self.channel;
        if width == 0. {
            return self.burst(time);
        }
        let (lo, hi) = self.support();
        if time <= lo {
            return 1.;
        }
        if time >= hi {
            return 0.;
        }
        let cut = |delay: f64| ((time - delay) / width).clamp(-1., 1.);
        let mut points = [
            -1.,
            0.,
            1.,
            cut(0.),
            cut(-8. * self.sigma),
            cut(8. * self.sigma),
            cut(6. / self.pulse.alpha),
            cut(48. / self.pulse.alpha),
            cut(6. / self.pulse.beta),
            cut(48. / self.pulse.beta),
        ];
        integral(
            |x| (1. - x.abs()) * self.burst(time - width * x),
            &mut points,
        )
        .clamp(0., 1.)
    }

    fn burst(&self, t: f64) -> f64 {
        let s = self.sigma;
        if s == 0. {
            return self.pulse.survival(t);
        }
        let z = t / s;
        if z <= -10. {
            return 1.;
        }
        let a = self.pulse.alpha;
        let b = self.pulse.beta;
        let r = self.pulse.r;
        if t >= self.pulse.horizon() + 10. * s {
            return 0.;
        }
        if a * s > 12. || (r > 0. && (b * s > 12. || (a - b).abs() < 0.2 * a)) {
            let cut = |y: f64| ((t - y) / s).clamp(-10., 10.);
            let mut points = [
                -10.,
                -6.,
                -3.,
                0.,
                3.,
                6.,
                10.,
                cut(0.),
                cut(6. / a),
                cut(48. / a),
                cut(6. / b),
                cut(48. / b),
            ];
            return integral(
                |x| (-0.5 * x * x).exp() * self.pulse.survival(t - s * x),
                &mut points,
            ) / TAU.sqrt();
        }
        let tail = 0.5 * libm::erfc(z * FRAC_1_SQRT_2);
        let density = (-0.5 * z * z).exp() / TAU.sqrt();
        let exponential = |rate: f64| {
            let ks = rate * s;
            (ks * ks / 2. - rate * t).exp() * (0.5 * libm::erfc((ks - z) * FRAC_1_SQRT_2))
        };
        let m0 = exponential(a);
        if m0 == 0. && r == 0. {
            return tail;
        }
        let q = a.mul_add(t, -(a * s).powi(2));
        let (m1, m2) = if m0 == 0. && density == 0. {
            (0., 0.)
        } else {
            let m1 = q * m0 + a * s * density;
            (m1, q * m1 + (a * s).powi(2) * m0)
        };
        if r == 0. {
            return (tail + m0 + m1 + 0.5 * m2).clamp(0., 1.);
        }
        let k = a / (a - b);
        let slow = r * k.powi(3);
        (tail
            + slow * exponential(b)
            + (1. - slow) * m0
            + (1. - r * k * k) * m1
            + 0.5 * (1. - r * k) * m2)
            .clamp(0., 1.)
    }
}

#[cfg(test)]
pub(super) fn check_capacity() {
    use super::{Kernel, detector::exceeds_capacity};
    for (r, capacity) in [(f64::INFINITY, 1), (0.001, 2)] {
        let kernel = |_| {
            Kernel::Folded(FoldedPulse {
                pulse: Pulse {
                    alpha: 16.,
                    beta: 1.,
                    r,
                },
                sigma: 0.,
                channel: 0.5,
            })
        };
        assert!(!exceeds_capacity(
            &[73., 74., 75.],
            &[64.],
            capacity,
            kernel,
            &|| false
        ));
    }
    let mut seed = 17_u64;
    let mut draw = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 32) as u32) as f64 / 4294967296.
    };
    for case in 0..12 {
        let beta = 0.01 + draw();
        let alpha = beta * [16.01, 20. + draw() * 200., 1000., 10.][case % 4];
        let r = [0.001, draw(), 1., 0.][case % 4];
        let sigma = draw() * 0.03 / beta;
        let channel = draw() * 0.12 / beta;
        let kernel = |_| {
            Kernel::Folded(FoldedPulse {
                pulse: Pulse { alpha, beta, r },
                sigma,
                channel,
            })
        };
        let nodes = [1., 2., 3., 4.].map(|t| t / beta);
        let edges: Vec<_> = (0..25)
            .map(|i| (f64::from(i) * 2. + draw()) / beta)
            .collect();
        let mut exact = 0;
        for t in nodes {
            let k = kernel(t);
            let positive = k
                .bin_range(t, &edges)
                .filter(|&i| k.probability(edges[i] - t, edges[i + 1] - t) > 0.)
                .count();
            if let Kernel::Folded(f) = k {
                assert!(f.storage_bins(t, &edges, 1. / beta) <= positive);
            }
            exact += positive;
        }
        for capacity in [exact - 1, exact, exact + 1] {
            assert_eq!(
                exceeds_capacity(&edges, &nodes, capacity, kernel, &|| false),
                exact > capacity
            );
        }
        // An interior lower bound needs only the final cancellation poll.
        if r < 1e-3 {
            continue;
        }
        let polls = std::cell::Cell::new(0);
        assert!(exceeds_capacity(&edges, &nodes, 25, kernel, &|| {
            polls.set(polls.get() + 1);
            false
        }));
        assert_eq!(polls.get(), 1);
    }
}

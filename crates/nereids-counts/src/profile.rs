use crate::{CountsConfig, CountsData, CountsError, Parameter};
use std::sync::Arc;

pub(crate) fn rates(
    edges: &[f64],
    open: &[f64],
    included: impl Fn(usize) -> bool,
) -> Arc<[(f64, f64)]> {
    edges
        .windows(2)
        .enumerate()
        .filter(|(i, _)| included(*i))
        .map(|(i, w)| (w[0].midpoint(w[1]), open[i] / (w[1] - w[0])))
        .collect()
}

impl CountsConfig {
    pub(crate) fn with_rates(&self, data: &CountsData) -> Result<Self, CountsError> {
        data.validate()?;
        let mut config = self.clone();
        if config.uniform_flux && config.incident_flux.is_some() {
            return Err(CountsError::InvalidInput(
                "choose uniform weighting or incident rates",
            ));
        }
        if !config.uniform_flux && config.incident_flux.is_none() {
            let open: Vec<_> = data.open.iter().map(|&x| x as f64).collect();
            config.extend_flux_nearest = true;
            config.incident_flux = Some(rates(&data.bin_edges_us, &open, |i| data.included(i)));
        }
        Ok(config)
    }
}

pub(crate) fn check(
    data: &CountsData,
    parameters: &[Parameter],
    config: &CountsConfig,
) -> Result<(), CountsError> {
    let n = data.informative_bins(config);
    if n == 0 {
        return Err(CountsError::NoCounts);
    }
    crate::fit::check_observations(parameters.iter().map(|p| p.free()), n, || {
        crate::fit::counts_parameter_names(config, data)
    })
}

pub(crate) fn interpolate(points: &[(f64, f64)], t: f64) -> f64 {
    let i = points.partition_point(|&(x, _)| x < t);
    if i == 0 {
        return points[0].1;
    }
    if i == points.len() {
        return points[i - 1].1;
    }
    let (x, a) = points[i - 1];
    let (y, b) = points[i];
    let h = (t - x) / (y - x);
    (1. - h) * a + h * b
}

pub(crate) fn beam(o: f64, s: f64, r: f64, a: f64, d: f64) -> f64 {
    if a == 0. && d == 0. {
        return (o + s) / (1. + r);
    }
    if r == 0. {
        return (o - a).max(0.);
    }
    let observed = |count: f64, mu: f64| if count == 0. { 0. } else { count / mu };
    if observed(o, a) + r * observed(s, d) <= 1. + r {
        return 0.;
    }
    let x = o / (1. + r);
    let y = s / (1. + r);
    let delta = d / r - a;
    if !delta.is_finite() {
        return (x - a).max(0.);
    }
    // In u = b + a the roots have product −xδ. Use the conjugate near cancellation.
    let discriminant = (delta + x - y).hypot(2. * x.sqrt() * y.sqrt());
    let linear = delta - x - y;
    let u = if linear > 0. {
        x * (delta / discriminant) * (2. / (1. + linear / discriminant))
    } else {
        0.5 * (discriminant - linear)
    };
    (u - a).max(0.)
}

pub(crate) struct Pair {
    pub(crate) b: f64,
    pub(crate) r: f64,
    pub(crate) a: f64,
    pub(crate) d: f64,
}

impl Pair {
    pub(crate) fn means(&self) -> (f64, f64) {
        (self.b + self.a, self.b * self.r + self.d)
    }
    pub(crate) fn residual(&self, o: f64, s: f64) -> f64 {
        let (u, v) = self.means();
        let magnitude =
            (2. * (crate::poisson::bin_deviance(o, u) + crate::poisson::bin_deviance(s, v))).sqrt();
        if s - self.d < self.r * (o - self.a) {
            -magnitude
        } else {
            magnitude
        }
    }
    pub(crate) fn project(&self, da: f64, ds: f64) -> (f64, f64) {
        if self.b == 0. {
            return (da, ds);
        }
        // Remove the beam direction in the Poisson metric only for an interior maximum.
        let (u, v) = self.means();
        let den = v + self.r * self.r * u;
        if den == 0. {
            // At zero transmission the interior beam absorbs the entire open derivative.
            return (0., ds);
        }
        let contrast = ds - self.r * da;
        (-self.r * u / den * contrast, v / den * contrast)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pair(o: f64, s: f64, [r, a, d]: [f64; 3]) -> Pair {
        Pair {
            b: beam(o, s, r, a, d),
            r,
            a,
            d,
        }
    }

    #[test]
    fn binomial_limits() {
        for (o, s) in [(0., 0.), (4., 0.), (0., 6.), (13., 8.), (3., 6.)] {
            for r in [0.025, 0.7, 2.] {
                let pair = pair(o, s, [r, 0., 0.]);
                let (u, v) = pair.means();
                let n = s + o;
                let p = r / (1. + r);
                let term = |y: f64, m: f64| if y == 0. { 0. } else { y * (y / m).ln() };
                let expected = 2. * (term(s, n * p) + term(o, n * (1. - p)));
                let residual = pair.residual(o, s);
                assert!((residual * residual - expected).abs() < 1e-12);
                assert_eq!(residual.is_sign_negative(), s < p * n);
                let (du, dv) = pair.project(0., pair.b);
                let gradient = if n == 0. {
                    0.
                } else {
                    du * (1. - o / u) + dv * (1. - s / v)
                };
                assert!((gradient - (n * p - s) / r).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn constrained_background() {
        let mut cfg = CountsConfig::new(Parameter::fixed(300.));
        let mut data = CountsData {
            open: vec![0, 0, 1, 0],
            sample: vec![0, 0, 0, 1],
            background: [Some(vec![0., 1., 0., 0.].into()), None],
            ..Default::default()
        };
        assert_eq!(data.informative_bins(&cfg), 3);
        cfg.background_scales[0] = Parameter::fixed(0.);
        assert_eq!(data.informative_bins(&cfg), 2);
        cfg.background_scales[0].upper = 1.;
        assert_eq!(data.informative_bins(&cfg), 3);
        data.excluded = Some(vec![false, true, false, false].into());
        assert_eq!(data.informative_bins(&cfg), 2);
        for o in [0., 7.] {
            for s in [0., 3.] {
                for a in [0., 2.] {
                    for d in [0., 1.] {
                        for r in [0., 1e-12, 0.5] {
                            let p = pair(o, s, [r, a, d]);
                            let (u, v) = p.means();
                            if v == 0. && s > 0. {
                                continue;
                            }
                            if p.b == 0. {
                                assert_eq!(p.project(a, d), (a, d));
                                continue;
                            }
                            if r == 0. {
                                assert_eq!(p.project(1., 0.), (0., 0.));
                            }
                            let inv = |x: f64| if x > 0. { 1. / x } else { 0. };
                            let (w, z) = (inv(u), inv(v));
                            for (x, y) in [(1., 0.), (0., d), (a, d), (0., p.b)] {
                                let (du, dv) = p.project(x, y);
                                let raw = x * x * w + y * y * z;
                                let schur = raw - (x * w + r * y * z).powi(2) / (w + r * r * z);
                                let projected = du * du * w + dv * dv * z;
                                assert!((projected - schur).abs() <= 32. * f64::EPSILON * raw);
                                if r > 0. && d == 0. && x == 1. {
                                    let limit = r / (p.b + r * u);
                                    assert!((projected / limit - 1.).abs() < 32. * f64::EPSILON);
                                }
                            }
                        }
                    }
                }
            }
        }
        let direct = |o: f64, s: f64, [r, a, d]: [f64; 3]| {
            let loss = |b: f64| {
                let u = b + a;
                let v = b * r + d;
                let term = |v: f64, y: f64| if y == 0. { v } else { v - y + y * (y / v).ln() };
                term(u, o) + term(v, s)
            };
            let (mut lo, mut hi) = (0., o + s + 1.);
            for _ in 0..110 {
                let step = (hi - lo) / 3.;
                if loss(lo + step) < loss(hi - step) {
                    hi -= step;
                } else {
                    lo += step;
                }
            }
            loss(lo).min(loss(0.))
        };
        for (o, s, x) in [
            (1., 1., [1., 2., 2.]),
            (3., 1., [1., 2., 2.]),
            (3., 1., [1., 2., 1.99]),
            (3., 1., [1., 2., 2.01]),
            (0., 8., [0.4, 2., 1.]),
            (5., 0., [1.2, 0.2, 3.]),
            (0., 0., [1., 0.5, 0.1]),
            (15., 10., [0.7, 2., 4.]),
        ] {
            let pair = pair(o, s, x);
            let (u, v) = pair.means();
            assert!((0.5 * pair.residual(o, s).powi(2) - direct(o, s, x)).abs() < 1e-12);
            for (j, (a, b)) in [(0., pair.b), (1., 0.), (0., 1.)].into_iter().enumerate() {
                let (du, dv) = pair.project(a, b);
                let grad = du * (1. - o / u) + dv * (1. - s / v);
                let mut up = x;
                let mut down = x;
                up[j] += 1e-6;
                down[j] -= 1e-6;
                let reference = (direct(o, s, up) - direct(o, s, down)) / 2e-6;
                assert!((grad - reference).abs() < 1e-6, "{grad} {reference}");
            }
        }
    }
}

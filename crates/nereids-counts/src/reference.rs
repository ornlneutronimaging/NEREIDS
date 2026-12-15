use crate::poisson::bin_deviance;

/// Mean and variance of the conditional binomial deviance for a pair of counting measurements.
///
/// Supply the observed total and fitted probability for either arm. Totals must be below 2^53.
pub fn binomial_deviance(total: u64, probability: f64) -> Option<(f64, f64)> {
    if total >= 1 << 53 || !(0.0..=1.).contains(&probability) {
        return None;
    }
    let p = probability.min(1. - probability);
    if total == 0 || p == 0. {
        return Some((0., 0.));
    }
    let n = total as f64;
    let q = 1. - p;
    let deviance = |k: u64| {
        let x = k as f64;
        2. * (bin_deviance(x, n * p) + bin_deviance(n - x, n * q))
    };
    let mode = ((n + 1.) * p).floor() as u64;
    let mut mass = 1.;
    let mut mean = deviance(mode);
    let mut centered = 0.;
    let max_deviance = -2. * n * p.ln();
    for up in [false, true] {
        let (mut k, mut weight) = (mode, 1.);
        while if up { k < total } else { k > 0 } {
            let ratio = if up {
                (total - k) as f64 * p / ((k + 1) as f64 * q)
            } else {
                k as f64 * q / ((total - k + 1) as f64 * p)
            };
            weight *= ratio;
            // Outward mass ratios decrease. Bound both omitted raw moments by the geometric tail.
            if weight * max_deviance.powi(2) <= f64::EPSILON * (1. - ratio) {
                break;
            }
            k = if up { k + 1 } else { k - 1 };
            let delta = deviance(k) - mean;
            let factor = weight / (mass + weight);
            centered += delta * delta * mass * factor;
            mean += delta * factor;
            mass += weight;
        }
    }
    Some((mean, centered / mass))
}

#[cfg(test)]
#[test]
#[ignore = "slow: conditional counts reference with fitted group probabilities"]
fn fitted_probabilities() {
    let mut seed = 301_u64;
    let mut poisson = |mean: f64| {
        let mut product = 1.;
        let mut count = 0;
        loop {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            product *= (seed >> 11) as f64 / (1_u64 << 53) as f64;
            if product <= (-mean).exp() {
                break count;
            }
            count += 1;
        }
    };
    let repeats = 512;
    let mut data = Vec::with_capacity(4000);
    let mut differences = [0.; 4];
    let mut informative = 0;
    let mut gains = [0.; 4];
    let mut squared = [0.; 4];
    let mut variance = 0.;
    let mut paired_squared = [0.; 4];
    let mut observed = 0.;
    for _ in 0..repeats {
        data.clear();
        for _ in 0..4000 {
            let (s, o) = (poisson(0.4), poisson(0.5));
            if s + o > 0 {
                informative += 1;
            }
            data.push((s, o));
        }
        let mut known = 0.;
        let mut fixed_difference = 0.;
        for (index, parameters) in [0, 1, 4, 16].into_iter().enumerate() {
            let mut difference = 0.;
            let mut fitted = 0.;
            for bins in data.chunks(4000 / parameters.max(1)) {
                let sum = bins.iter().fold((0, 0), |(s, o), (x, y)| (s + x, o + y));
                let p = if parameters == 0 {
                    4. / 9.
                } else {
                    sum.0 as f64 / (sum.0 + sum.1) as f64
                };
                let mut expected = 0.;
                let mut deviance = 0.;
                let mut frequencies = [0; 32];
                for &(s, o) in bins {
                    let n = s + o;
                    frequencies[n] += 1;
                    for (x, r) in [(s, p), (o, 1. - p)] {
                        if x > 0 {
                            deviance += 2. * x as f64 * (x as f64 / (n as f64 * r)).ln();
                        }
                    }
                }
                for (n, &times) in frequencies.iter().enumerate().filter(|(_, c)| **c > 0) {
                    let (m, v) = binomial_deviance(n as u64, p).unwrap();
                    expected += times as f64 * m;
                    if parameters == 0 {
                        variance += times as f64 * v;
                    }
                }
                if parameters == 0 {
                    observed += deviance;
                }
                fitted += deviance;
                difference += deviance - expected;
            }
            if parameters == 0 {
                known = fitted;
                fixed_difference = difference;
            }
            paired_squared[index] += (difference - fixed_difference).powi(2) / repeats as f64;
            gains[index] += (known - fitted) / repeats as f64;
            differences[index] += difference / repeats as f64;
            squared[index] += difference.powi(2) / repeats as f64;
        }
    }
    let mean = observed / informative as f64;
    eprintln!(
        "Mean per informative pair {mean}, mean deviance minus reference for 0, 1, 4 and 16 fitted probabilities {differences:?}"
    );
    assert!((mean - 1.36472).abs() < 0.004);
    let se: [f64; 4] = std::array::from_fn(|i| {
        ((squared[i] - differences[i].powi(2)) / (repeats - 1) as f64).sqrt()
    });
    eprintln!("Monte Carlo standard errors {se:?}, likelihood gains {gains:?}");
    for i in 1..4 {
        let delta = differences[i] - differences[0];
        let error = ((paired_squared[i] - delta.powi(2)) / (repeats - 1) as f64).sqrt();
        eprintln!("Difference relative to fixed probability {delta} ± {error}");
    }
    assert!(differences[0].abs() < 4. * se[0]);
    assert!((squared[0] * repeats as f64 / variance - 1.).abs() < 0.2);
    for (gain, k) in gains.into_iter().zip([0., 1., 4., 16.]) {
        assert!((gain - k).abs() < 1.);
    }
}

#[cfg(test)]
pub(crate) fn enumeration() {
    let d = [
        4. * (4_f64 / 3.).ln(),
        2. * (4_f64 / 3.).ln(),
        4. * 4_f64.ln(),
    ];
    let mean = (9. * d[0] + 6. * d[1] + d[2]) / 16.;
    let variance =
        (9. * (d[0] - mean).powi(2) + 6. * (d[1] - mean).powi(2) + (d[2] - mean).powi(2)) / 16.;
    for p in [0.25, 0.75] {
        let (m, v) = binomial_deviance(2, p).unwrap();
        assert!((m - mean).abs() < 1e-14 && (v - variance).abs() < 1e-14);
    }
    assert_eq!(binomial_deviance(0, 0.4), Some((0., 0.)));
    assert_eq!(binomial_deviance(50, 1.), Some((0., 0.)));
    let (m, v) = binomial_deviance(1_000_000, 0.5).unwrap();
    assert!((m - 1.).abs() < 1e-6 && (v - 2.).abs() < 5e-6);
    let mut mass = (-0.9_f64).exp();
    let mut expected = 0.;
    for n in 1..=24 {
        mass *= 0.9 / n as f64;
        expected += mass * binomial_deviance(n, 4. / 9.).unwrap().0;
    }
    assert!((expected / (-(-0.9_f64).exp_m1()) - 1.36472).abs() < 5e-6);
}

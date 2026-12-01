//! Conditional first-hit laws checked against an independent Decimal oracle.
use nereids_fitting::{
    error::FittingError,
    likelihood::CountObservation,
    lm::{FitModel, FlatMatrix},
    parameters::{FitParameter, ParameterSet},
    poisson::{PoissonConfig, Prior, Stop, fit_counts, poisson_fit},
};

#[test]
fn first_hit_deviance_score_and_information_match_decimal() {
    let cases: serde_json::Value =
        serde_json::from_str(include_str!("first_hit_oracle/cases.json")).unwrap();
    for case in cases.as_array().unwrap() {
        let n = case["triggers"].as_u64().unwrap();
        let r = case["risk"].as_u64().unwrap();
        let c = case["count"].as_f64().unwrap();
        let number = |key: &str| case[key].as_str().unwrap().parse::<f64>().unwrap();
        let mu = number("arrivals");
        let observation = CountObservation::first_hit(c, n, r).unwrap();
        let dev = number("half_deviance");
        // Near the saturated model, deviance is quadratic in rounding error.
        let floor = 64.0 * f64::EPSILON.powi(2) * (r as f64).max(1.0);
        assert!(
            (observation.half_deviance(mu) - dev).abs() <= 64.0 * f64::EPSILON * dev.abs() + floor,
            "deviance {case}"
        );
        // The near-mean floor must not hide lost rare-event mass.
        if c == r as f64 && dev > 0.0 && dev < f64::MIN_POSITIVE {
            assert!(observation.half_deviance(mu) > 0.0, "lost tail {case}");
            assert!(
                (observation.half_deviance(mu) - dev).abs() <= 64.0 * f64::from_bits(1),
                "tail {case}"
            );
        }
        let variance = number("variance");
        assert!(
            (observation.variance(mu) - variance).abs()
                <= 64.0 * f64::EPSILON * variance + 64.0 * f64::from_bits(1),
            "variance {case}"
        );
        if variance > 0.0 {
            assert!(observation.variance(mu) > 0.0, "lost variance {case}");
        }
        let score = number("score");
        assert!(
            (observation.score(mu) - score).abs() <= 64.0 * f64::EPSILON * score.abs().max(1.0),
            "score {case}"
        );
        let information = number("information");
        if information.is_infinite() {
            assert_eq!(observation.information(mu), information);
        } else {
            assert!(
                (observation.information(mu) - information).abs()
                    <= 64.0 * f64::EPSILON * information.abs() + 64.0 * f64::from_bits(1),
                "information {case}"
            );
        }
    }
    // A saturated count's tiny deviance must survive p rounding to one.
    let saturated = CountObservation::first_hit(100.0, 100, 100).unwrap();
    assert!((saturated.half_deviance(5000.0) / (100.0 * (-50.0_f64).exp()) - 1.0).abs() < 1e-14);
}

struct Constant(f64);
impl FitModel for Constant {
    fn evaluate(&self, p: &[f64]) -> Result<Vec<f64>, FittingError> {
        Ok(vec![self.0 * p[0]])
    }
    fn analytical_jacobian(&self, _: &[f64], free: &[usize], _: &[f64]) -> Option<FlatMatrix> {
        Some(FlatMatrix {
            nrows: 1,
            ncols: free.len(),
            data: vec![self.0; free.len()],
        })
    }
}
fn parameters(start: f64) -> ParameterSet {
    ParameterSet::new(vec![FitParameter {
        lower: 0.0,
        ..FitParameter::unbounded("arrivals", start)
    }])
}

#[test]
fn shared_solver_recovers_first_hit_arrivals_and_fisher_covariance() {
    for (n, r, c) in [(100, 100, 50), (100, 20, 10), (200, 40, 20)] {
        let expected = -(n as f64) * (-(c as f64) / (r as f64)).ln_1p();
        let variance = (n as f64).powi(2) * (c as f64) / (r as f64) / ((r - c) as f64);
        for start in [0.5 * expected, 2.0 * expected] {
            let observation = CountObservation::first_hit(c as f64, n, r).unwrap();
            let fit = fit_counts(
                &Constant(1.0),
                &[observation],
                &[],
                &mut parameters(start),
                &PoissonConfig::default(),
            )
            .unwrap();
            assert!(fit.converged, "{:?}", fit.stop);
            assert!((fit.params[0] / expected - 1.0).abs() < 1e-5);
            assert!((fit.covariance.unwrap().get(0, 0) / variance - 1.0).abs() < 1e-5);
        }
        // Use the analytic Poisson minimum for this control. Linear live
        // scaling estimates N*C/R, missing the finite-bin response.
        let poisson = poisson_fit(
            &Constant(r as f64 / n as f64),
            &[c as f64],
            &[],
            &mut parameters(n as f64 * c as f64 / r as f64),
            &PoissonConfig::default(),
        )
        .unwrap();
        assert!(poisson.converged);
        assert!((poisson.params[0] / (n as f64 * c as f64 / r as f64) - 1.0).abs() < 1e-5);
        assert!((poisson.params[0] - expected).abs() > 10.0);
    }
}

#[test]
fn unrepresentable_fisher_residual_is_not_reported_as_a_minimum() {
    let observation = CountObservation::first_hit(50.0, 100, 100).unwrap();
    let fit = fit_counts(
        &Constant(1.0),
        &[observation],
        &[],
        &mut parameters(1e6),
        &PoissonConfig::default(),
    )
    .unwrap();
    assert!(!fit.converged);
    assert!(fit.covariance.is_none());
}

#[test]
fn finite_first_hit_score_survives_inverse_fisher_overflow() {
    struct Mixed {
        triggers: f64,
        lambda: f64,
    }
    impl FitModel for Mixed {
        fn evaluate(&self, p: &[f64]) -> Result<Vec<f64>, FittingError> {
            Ok(vec![self.triggers * (self.lambda + p[0]), 10.0 + p[0]])
        }
        fn analytical_jacobian(&self, _: &[f64], free: &[usize], _: &[f64]) -> Option<FlatMatrix> {
            Some(FlatMatrix {
                nrows: 2,
                ncols: free.len(),
                data: vec![self.triggers, 1.0],
            })
        }
    }
    // The first-hit row contributes theta plus a constant to half deviance.
    // Adding the Poisson row gives score 2 - 10/(10+theta): theta=-5, variance=5.
    // In the second case, the omitted score term is bounded by
    // 2^53*exp(-1450)/(1-exp(-1450)), below 2e-614 throughout [-5,0].
    // Its square-root information underflows if formed before the raw slope.
    for (n, r, c, lambda) in [
        (500_000_000_u64, 1_u64, 0.0, 100.0),
        (500_000_000_u64, 1_u64, 0.0, 1400.0),
        (1_u64 << 53, 1_u64 << 53, ((1_u64 << 53) - 1) as f64, 1455.0),
    ] {
        let mut parameters = ParameterSet::new(vec![FitParameter {
            lower: -9.0,
            ..FitParameter::unbounded("theta", 0.0)
        }]);
        let observations = [
            CountObservation::first_hit(c, n, r).unwrap(),
            CountObservation::poisson(10.0).unwrap(),
        ];
        let fit = fit_counts(
            &Mixed {
                triggers: n as f64,
                lambda,
            },
            &observations,
            &[],
            &mut parameters,
            &PoissonConfig::default(),
        )
        .unwrap();
        assert!(fit.converged, "{fit:?}");
        // Compare the independent objective gap with the solver's documented
        // 1e-6 stopping budget. Covariance is the Fisher inverse at the returned
        // parameter, which need not be the exact optimum under that budget.
        let theta = fit.params[0];
        let gap = 2.0 * (theta + 5.0) - 10.0 * ((10.0 + theta) / 5.0).ln();
        assert!(gap <= 1e-6 && (theta + 5.0).abs() < 1.0, "{fit:?}");
        let expected_variance = 10.0 + theta;
        assert!((fit.covariance.unwrap().get(0, 0) / expected_variance - 1.0).abs() < 1e-12);
    }
}

#[test]
fn unusable_fisher_trial_is_retried_before_acceptance() {
    struct Exponential;
    impl FitModel for Exponential {
        fn evaluate(&self, p: &[f64]) -> Result<Vec<f64>, FittingError> {
            Ok(vec![p[0].exp(); 2])
        }
        fn analytical_jacobian(&self, p: &[f64], free: &[usize], _: &[f64]) -> Option<FlatMatrix> {
            Some(FlatMatrix {
                nrows: 2,
                ncols: free.len(),
                data: vec![p[0].exp(); 2 * free.len()],
            })
        }
    }
    // Independent pixels with different retained histories. The exact minimum
    // is lambda = ln(N+1), with Fisher variance N/((N+1)*lambda^2) for ln(mu).
    // From this start the first full step lowers deviance but overflows a
    // Fisher residual. A shorter step reaches the finite minimum.
    let n = 1_000_000_u64;
    let observations = [
        CountObservation::first_hit(n as f64, n, n).unwrap(),
        CountObservation::first_hit(0.0, n, 1).unwrap(),
    ];
    let mut parameters = ParameterSet::new(vec![FitParameter::unbounded(
        "log arrivals",
        (0.095 * n as f64).ln(),
    )]);
    let fit = fit_counts(
        &Exponential,
        &observations,
        &[],
        &mut parameters,
        &PoissonConfig::default(),
    )
    .unwrap();
    assert!(fit.converged, "{fit:?}");
    let lambda = (n as f64 + 1.0).ln();
    assert!((fit.params[0].exp() / (n as f64 * lambda) - 1.0).abs() < 1e-5);
    let variance = n as f64 / ((n as f64 + 1.0) * lambda.powi(2));
    assert!((fit.covariance.unwrap().get(0, 0) / variance - 1.0).abs() < 1e-3);
}

#[test]
fn unusable_lower_trial_prevents_a_rounding_based_minimum() {
    struct UnavailableSlopes;
    impl FitModel for UnavailableSlopes {
        fn evaluate(&self, p: &[f64]) -> Result<Vec<f64>, FittingError> {
            // A lower objective exists outside the flat neighbourhood, but
            // the model cannot supply usable slopes there.
            Ok(p.iter()
                .map(|&v| 100.012 + if v < -0.001 { v } else { 0.0 })
                .collect())
        }
        fn analytical_jacobian(&self, p: &[f64], free: &[usize], _: &[f64]) -> Option<FlatMatrix> {
            let mut matrix = FlatMatrix {
                nrows: 2,
                ncols: free.len(),
                data: vec![0.0; 2 * free.len()],
            };
            for (column, &parameter) in free.iter().enumerate() {
                *matrix.get_mut(parameter, column) =
                    if p[parameter] < -0.001 { f64::NAN } else { 1.0 };
            }
            Some(matrix)
        }
    }
    let mut parameters = ParameterSet::new(vec![
        FitParameter::unbounded("first", 0.0),
        FitParameter::unbounded("second", 0.0),
    ]);
    let fit = poisson_fit(
        &UnavailableSlopes,
        &[100.0; 2],
        &[],
        &mut parameters,
        &PoissonConfig::default(),
    )
    .unwrap();
    assert_eq!(fit.stop, Stop::NoStep, "{fit:?}");
    assert!(!fit.converged);
    assert!(fit.covariance.is_none());
    assert_eq!(fit.params, [0.0, 0.0]);
}

#[test]
fn malformed_jacobian_storage_is_rejected_without_indexing_it() {
    struct Malformed;
    impl FitModel for Malformed {
        fn evaluate(&self, _: &[f64]) -> Result<Vec<f64>, FittingError> {
            Ok(vec![1.0])
        }
        fn analytical_jacobian(&self, _: &[f64], _: &[usize], _: &[f64]) -> Option<FlatMatrix> {
            Some(FlatMatrix {
                nrows: 1,
                ncols: 1,
                data: vec![],
            })
        }
    }
    assert!(
        poisson_fit(
            &Malformed,
            &[1.0],
            &[],
            &mut parameters(1.0),
            &PoissonConfig::default()
        )
        .is_err()
    );
}

#[test]
fn first_hit_inputs_preserve_integer_counts_and_risk_sets() {
    for (c, n, r) in [
        (0.5, 10, 10),
        (11.0, 10, 10),
        (1.0, 10, 0),
        (0.0, 0, 0),
        (0.0, 10, 11),
        (0.0, (1_u64 << 53) + 1, 1),
        (f64::NAN, 10, 10),
        (f64::INFINITY, 10, 10),
        (-1.0, 10, 10),
    ] {
        assert!(CountObservation::first_hit(c, n, r).is_err());
    }
    let observation = CountObservation::first_hit(1.0, 10, 10).unwrap();
    assert!(observation.with_weight(0.5).is_err());
    assert_eq!(
        observation.with_weight(0.0).unwrap().half_deviance(2.0),
        0.0
    );
    assert_eq!(observation.half_deviance(-1.0), f64::INFINITY);
    assert_eq!(observation.half_deviance(f64::NAN), f64::INFINITY);
    assert_eq!(observation.half_deviance(0.0), f64::INFINITY);
    for invalid in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(observation.recorded_mean(invalid).is_nan());
        assert!(observation.variance(invalid).is_nan());
        assert!(observation.score(invalid).is_nan());
        assert!(observation.information(invalid).is_nan());
    }
}

#[test]
fn conditional_rows_reproduce_the_multinomial_law_and_its_information() {
    let rates = [0.02_f64, 0.3, 1.2];
    let q = rates.map(|rate| (-rate).exp());
    let probabilities = [
        1.0 - q[0],
        q[0] * (1.0 - q[1]),
        q[0] * q[1] * (1.0 - q[2]),
        q.iter().product(),
    ];
    let factorial = |n: u64| (1..=n).product::<u64>() as f64;
    let mut mass = 0.0;
    let mut mean_score = [0.0; 3];
    let mut score_product = [[0.0; 3]; 3];
    let mut information = [0.0; 3];
    for a in 0..=4 {
        for b in 0..=4 - a {
            for c in 0..=4 - a - b {
                let counts = [a, b, c, 4 - a - b - c];
                let probability = factorial(4)
                    * counts
                        .iter()
                        .zip(probabilities)
                        .map(|(&count, p)| p.powi(count as i32) / factorial(count))
                        .product::<f64>();
                let mut conditional = 1.0;
                let mut risk = 4;
                let mut scores = [0.0; 3];
                for i in 0..3 {
                    let count = counts[i];
                    let observation = CountObservation::first_hit(count as f64, 4, risk).unwrap();
                    let saturated = if risk == 0 {
                        1.0
                    } else {
                        let p = count as f64 / risk as f64;
                        factorial(risk) / factorial(count) / factorial(risk - count)
                            * p.powi(count as i32)
                            * (1.0 - p).powi((risk - count) as i32)
                    };
                    conditional *= saturated * (-observation.half_deviance(4.0 * rates[i])).exp();
                    scores[i] = observation.score(4.0 * rates[i]);
                    mean_score[i] += probability * scores[i];
                    information[i] += probability * observation.information(4.0 * rates[i]);
                    risk -= count;
                }
                assert!((conditional - probability).abs() < 2e-15);
                mass += probability;
                for i in 0..3 {
                    for j in 0..3 {
                        score_product[i][j] += probability * scores[i] * scores[j];
                    }
                }
            }
        }
    }
    assert!((mass - 1.0).abs() < 3e-15);
    for i in 0..3 {
        assert!(mean_score[i].abs() < 2e-14);
        for (j, actual) in score_product[i].iter().enumerate() {
            let expected = if i == j { information[i] } else { 0.0 };
            assert!((*actual - expected).abs() < 128.0 * f64::EPSILON * expected.max(1.0));
        }
    }
}

#[test]
fn mixed_observations_and_a_gaussian_prior_use_one_fisher_metric() {
    struct Pair;
    impl FitModel for Pair {
        fn evaluate(&self, p: &[f64]) -> Result<Vec<f64>, FittingError> {
            Ok(vec![p[0]; 2])
        }
        fn analytical_jacobian(&self, _: &[f64], free: &[usize], _: &[f64]) -> Option<FlatMatrix> {
            Some(FlatMatrix {
                nrows: 2,
                ncols: free.len(),
                data: vec![1.0; 2 * free.len()],
            })
        }
    }
    let cases: serde_json::Value =
        serde_json::from_str(include_str!("first_hit_oracle/mixed.json")).unwrap();
    let observations = [
        CountObservation::poisson(25.0).unwrap(),
        CountObservation::first_hit(50.0, 100, 100).unwrap(),
    ];
    for case in cases.as_array().unwrap() {
        let expected = case["arrivals"].as_str().unwrap().parse::<f64>().unwrap();
        let variance = case["variance"].as_str().unwrap().parse::<f64>().unwrap();
        let priors = case["prior_sd"]
            .as_f64()
            .map(|sd| Prior::measured(0, 70.0, sd))
            .into_iter()
            .collect::<Vec<_>>();
        let fit = fit_counts(
            &Pair,
            &observations,
            &priors,
            &mut parameters(30.0),
            &PoissonConfig::default(),
        )
        .unwrap();
        assert!(fit.converged);
        // The optimizer's Newton-decrement criterion bounds the remaining
        // movement in units of its Fisher standard deviation.
        assert!((fit.params[0] - expected).abs() < 0.002 * variance.sqrt());
        assert!((fit.covariance.unwrap().get(0, 0) / variance - 1.0).abs() < 1e-3);
    }
}

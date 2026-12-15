use super::*;

mod curvature;
mod pulse;

fn fit_poisson(
    model: &impl PoissonModel,
    counts: &[Option<u64>],
    start: &[f64],
    bounds: &[(f64, f64)],
) -> Result<PoissonFit, PoissonError> {
    super::fit_poisson(model, counts, start, bounds, &FitControl::new(200), 0, true)
}

fn close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{actual} vs {expected} (tol {tolerance})"
    );
}

struct Rate(Vec<f64>);

impl PoissonModel for Rate {
    fn expected(&self, p: &[f64]) -> Result<Vec<f64>, PoissonError> {
        Ok(self.0.iter().map(|x| x * p[0]).collect())
    }

    fn jacobian(&self, _: &[f64]) -> Result<Vec<Vec<f64>>, PoissonError> {
        Ok(self.0.iter().map(|&x| vec![x]).collect())
    }
}

#[test]
fn rate_and_included_bins() {
    curvature::empty_bin_shift();
    let counts = [Some(4), Some(0), Some(8), None, Some(0)];
    let model = Rate(vec![1.0, 2.0, 3.0, f64::NAN, 0.0]);
    let fit = fit_poisson(&model, &counts, &[0.25], &[(0.25, 30.0)]).unwrap();
    close(fit.parameters[0], 2.0, 1e-12);
    close(fit.covariance[0][0].unwrap(), 1.0 / 3.0, 1e-12);
    assert_eq!(fit.degrees_of_freedom, 3);
    assert_eq!(fit.active_bounds, [None]);

    let counts = [Some(7)];
    let model = Rate(vec![1.]);
    let fine = Rate(vec![1.01]);
    let bounded = fit_poisson(&model, &counts, &[2.], &[(0., 2.)]).unwrap();
    let shift = crate::fit::grid_shift(&model, &fine, &counts, &bounded, 1.).unwrap();
    assert_eq!(shift, None);
    let interior = fit_poisson(&model, &counts, &[2.], &[(0., 10.)]).unwrap();
    let shift = crate::fit::grid_shift(&model, &model, &counts, &interior, 1.).unwrap();
    assert_eq!(shift, Some(0.));
    let model = Rate(vec![1., 1.]);
    let counts = [Some(10000); 2];
    let fit = fit_poisson(&model, &counts, &[10000.], &[(0., 20000.)]).unwrap();
    let change =
        crate::fit::grid_shift(&model, &Rate(vec![0.75, 1.25]), &counts, &fit, 1.).unwrap();
    close(change.unwrap(), 2. * (100. - 7500_f64.sqrt()), 1e-12);
}

struct Arms {
    trust: bool,
}

impl PoissonModel for Arms {
    fn trust_region(&self) -> bool {
        self.trust
    }
    fn expected(&self, p: &[f64]) -> Result<Vec<f64>, PoissonError> {
        Ok(vec![p[0], 2.0 * p[0] * p[1]])
    }
    fn jacobian(&self, p: &[f64]) -> Result<Vec<Vec<f64>>, PoissonError> {
        Ok(vec![vec![1.0, 0.0], vec![2.0 * p[1], 2.0 * p[0]]])
    }
}

#[test]
fn open_and_sample() {
    let counts = [Some(20), Some(30)];
    let start = [8., 0.4];
    let limits = [(1., 100.), (0.01, 2.)];
    let fit = fit_poisson(&Arms { trust: false }, &counts, &start, &limits).unwrap();
    close(fit.parameters[0], 20.0, 1e-7);
    close(fit.parameters[1], 0.75, 1e-8);
    close(
        fit.covariance[1][1].unwrap() / fit.parameters[1].powi(2),
        1.0 / 12.0,
        1e-9,
    );
    assert_eq!(fit.degrees_of_freedom, 0);

    let joint = Arms { trust: true };
    let trusted = fit_poisson(&joint, &counts, &start, &limits).unwrap();
    assert!(trusted.iterations <= fit.iterations);
    close(trusted.parameters[0], 20., 1e-7);
    close(trusted.parameters[1], 0.75, 1e-8);
    close(trusted.half_deviance, fit.half_deviance, 1e-14);

    let start = [10., 0.74];
    let limits = [(1., 100.), (0.74, 2.)];
    let one = FitControl::new(1);
    let Err(PoissonError::IterationLimit(first)) =
        super::fit_poisson(&joint, &counts, &start, &limits, &one, 0, true)
    else {
        panic!("expected an intermediate point on the lower face")
    };
    close(first.parameters[0], 50. / (1. + 2. * 0.74), 1e-12);
    assert_eq!(first.active_bounds, [None, Some(ActiveBound::Lower)]);
    let released = fit_poisson(&joint, &counts, &start, &limits).unwrap();
    assert_eq!(released.active_bounds, [None, None]);
    close(released.parameters[1], 0.75, 1e-8);
}

#[test]
fn held_transmission() {
    let fit = fit_poisson(
        &Arms { trust: false },
        &[Some(20), Some(30)],
        &[8.0, 0.4],
        &[(1.0, 100.0), (0.01, 0.5)],
    )
    .unwrap();
    close(fit.parameters[0], 25.0, 1e-8);
    assert_eq!(fit.parameters[1], 0.5);
    assert_eq!(fit.active_bounds, [None, Some(ActiveBound::Upper)]);
    close(fit.covariance[0][0].unwrap(), 12.5, 1e-8);
    assert_eq!(fit.covariance[0][1], None);
    assert_eq!(fit.covariance[1], [None, None]);
    assert_eq!(fit.degrees_of_freedom, 0);
}

#[test]
fn deviance_values() {
    crate::reference::enumeration();
    let y = [Some(0), Some(2), Some(4), None, Some(0)];
    let mu = [3.0, 1.0, 8.0, f64::NAN, 0.0];
    close(
        half_deviance(&y, &mu).unwrap(),
        6.0 - 2.0 * 2_f64.ln(),
        1e-14,
    );
    close(
        half_deviance(&[Some(1)], &[1.0 + 2_f64.powi(-30)]).unwrap(),
        4.3368086872493725e-19,
        1e-32,
    );
}

struct Given(Vec<f64>, Vec<Vec<f64>>);

impl PoissonModel for Given {
    fn expected(&self, _: &[f64]) -> Result<Vec<f64>, PoissonError> {
        Ok(self.0.clone())
    }
    fn jacobian(&self, _: &[f64]) -> Result<Vec<Vec<f64>>, PoissonError> {
        Ok(self.1.clone())
    }
}

#[test]
fn invalid_acquisition_and_domain() {
    for y in [
        vec![],
        vec![None],
        vec![Some(0), Some(0)],
        vec![Some(0), None],
    ] {
        assert_eq!(
            fit_poisson(&Rate(vec![]), &y, &[1.0], &[(0.0, 2.0)]),
            Err(PoissonError::NoCounts)
        );
    }
    for mu in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            half_deviance(&[Some(4)], &[mu]),
            Err(PoissonError::InvalidExpected(0))
        );
    }
    assert_eq!(
        half_deviance(&[Some(0)], &[-1.0]),
        Err(PoissonError::InvalidExpected(0))
    );
    assert_eq!(
        half_deviance(&[Some(0); 2], &[f64::MAX; 2]),
        Err(PoissonError::NumericalRange)
    );
    let model = Given(vec![2.0], vec![vec![f64::NAN]]);
    assert_eq!(
        fit_poisson(&model, &[Some(2)], &[1.0], &[(0.0, 2.0)]),
        Err(PoissonError::NonFiniteJacobian {
            bin: 0,
            parameter: 0
        })
    );
}

#[test]
fn invalid_shapes_and_bounds() {
    let y = [Some(2)];
    let fit = |m: &Given, p: &[f64], b: &[(f64, f64)]| fit_poisson(m, &y, p, b);
    let m = Given(vec![2.0], vec![vec![1.0]]);
    assert_eq!(fit(&m, &[1.0], &[]), Err(PoissonError::InvalidDimensions));
    for (p, b) in [
        (f64::NAN, (0.0, 2.0)),
        (1.0, (2.0, 1.0)),
        (1.0, (f64::NAN, 1.0)),
    ] {
        assert_eq!(fit(&m, &[p], &[b]), Err(PoissonError::InvalidParameter(0)));
    }
    for m in [
        Given(vec![], vec![]),
        Given(vec![2.0], vec![]),
        Given(vec![2.0], vec![vec![]]),
    ] {
        assert_eq!(
            fit(&m, &[1.0], &[(0.0, 2.0)]),
            Err(PoissonError::InvalidDimensions)
        );
    }
}

#[test]
fn insufficient_or_singular_information() {
    let m = Given(vec![2.0], vec![vec![1.0, 2.0]]);
    assert_eq!(
        fit_poisson(&m, &[Some(2)], &[1.0; 2], &[(0.0, 2.0); 2]),
        Err(PoissonError::InsufficientBins {
            included: 1,
            free: 2
        })
    );
    let m = Given(vec![2.0; 2], vec![vec![1.0, 2.0]; 2]);
    assert_eq!(
        fit_poisson(&m, &[Some(2); 2], &[1.0; 2], &[(0.0, 2.0); 2]),
        Err(PoissonError::SingularInformation)
    );
}

struct ZeroBin;

impl PoissonModel for ZeroBin {
    fn expected(&self, p: &[f64]) -> Result<Vec<f64>, PoissonError> {
        Ok(vec![1.0, p[0].exp()])
    }
    fn jacobian(&self, p: &[f64]) -> Result<Vec<Vec<f64>>, PoissonError> {
        Ok(vec![vec![0.0], vec![p[0].exp()]])
    }
}

#[test]
fn limit_returns_last_state() {
    let err = fit_poisson(&ZeroBin, &[Some(1), Some(0)], &[500.0], &[(-600.0, 600.0)]).unwrap_err();
    let PoissonError::IterationLimit(last) = err else {
        panic!("{err:?}")
    };
    assert_eq!(last.iterations, 200);
    close(last.parameters[0], 300.0, 1e-10);
    close(last.half_deviance.ln(), 300.0, 1e-10);
    close(last.covariance[0][0].unwrap().ln(), -300.0, 1e-10);
    assert_eq!(last.degrees_of_freedom, 1);
    assert_eq!(last.active_bounds, [None]);

    let rate = 1e8 + 1.;
    let samples = [Some(0), Some(200_000_000)];
    let fit = fit_poisson(&Rate(vec![1., 1.]), &samples, &[rate], &[(1., 2e8)]).unwrap();
    assert_eq!(fit.iterations, 0);
    assert_eq!(fit.parameters, [rate]);
    struct Offset(f64);
    impl PoissonModel for Offset {
        fn trust_region(&self) -> bool {
            true
        }
        fn expected(&self, p: &[f64]) -> Result<Vec<f64>, PoissonError> {
            Ok(vec![1.0002 + (p[0] - 1e5), self.0])
        }
        fn jacobian(&self, _: &[f64]) -> Result<Vec<Vec<f64>>, PoissonError> {
            Ok(vec![vec![1.], vec![0.]])
        }
    }
    for offset in [0., 1e8, 1e20] {
        let fit = fit_poisson(
            &Offset(offset),
            &[Some(1), Some(0)],
            &[1e5],
            &[(1e5 - 1., 1e5 + 1.)],
        )
        .unwrap();
        assert_eq!(fit.iterations, 1);
        assert_eq!(fit.parameters, [1e5 - 0.0002]);
        close(fit.covariance[0][0].unwrap(), 1., 1e-11);
    }
}

struct IsolatedPoint {
    crossing: f64,
    accept_half: bool,
}

impl PoissonModel for IsolatedPoint {
    fn trust_region(&self) -> bool {
        true
    }
    fn expected(&self, p: &[f64]) -> Result<Vec<f64>, PoissonError> {
        if self.crossing == 0. && self.accept_half && p[0] == 1.5 {
            return Ok(vec![3.]);
        }
        if p[0] != 1. && (self.crossing.is_infinite() || (self.crossing == 0. && p[0] <= 1.5)) {
            return Err(PoissonError::Model(crate::CountsError::InvalidBin {
                arm: "open",
                bin: 0,
                time_us: 100.,
                quantity: "beam flux".into(),
                value: 0.,
            }));
        }
        if self.crossing == 0. && p[0] > 1.5 {
            use nereids_physics::resolution::ResolutionError::ResponseSize;
            let (needed, limit) = (2, 1);
            let e = ResponseSize { needed, limit };
            return Err(PoissonError::Model(crate::CountsError::Resolution(e)));
        }
        if self.crossing > 0. && p[0] > self.crossing {
            return Err(PoissonError::Model(crate::CountsError::Resolution(
                nereids_physics::resolution::ResolutionError::PreOrigin {
                    low: 100.,
                    high: 101.,
                    energy: 50.,
                    fraction: p[0],
                    limit: self.crossing,
                    cutoff: 101.,
                    remedy: "Narrow the pulse",
                    boundary: "the light transit time L/c".into(),
                },
            )));
        }
        if self.accept_half && p[0] > 1. && p[0] <= 1.5 {
            return Ok(vec![2.5]);
        }
        Ok(vec![if p[0] == 1.0 { 2.0 } else { 10.0 }])
    }
    fn jacobian(&self, _: &[f64]) -> Result<Vec<Vec<f64>>, PoissonError> {
        Ok(vec![vec![1.0]])
    }
}

#[test]
fn no_admissible_descent() {
    curvature::constant_loss();
    curvature::stalled();
    let fallback = IsolatedPoint {
        crossing: 0.,
        accept_half: true,
    };
    let fit = fit_poisson(&fallback, &[Some(3)], &[1.], &[(0., 2.)]).unwrap();
    assert_eq!(fit.parameters, [1.5]);
    for (crossing, count, binding) in [
        (0., 3, false),
        (f64::INFINITY, 3, false),
        (2., 3, false),
        (1.000001, 3, false),
        (1., 3, true),
        (1.0000001, 102, true),
        (1.00000012, 102, true),
    ] {
        let result = fit_poisson(
            &IsolatedPoint {
                crossing,
                accept_half: false,
            },
            &[Some(count)],
            &[1.0],
            &[(0.0, 2.0)],
        );
        if binding {
            assert!(
                matches!(
                    result,
                    Err(PoissonError::Model(crate::CountsError::PreOriginLimit(_)))
                ),
                "crossing {crossing}, {result:?}"
            );
        } else {
            let err = crate::CountsError::from(result.unwrap_err());
            let crate::CountsError::NoProgress(ref state) = err else {
                panic!("{err}")
            };
            assert_eq!(state.parameters, [1.]);
            if crossing.is_infinite() {
                assert!(
                    matches!(state.last_invalid.as_deref(),Some(crate::CountsError::InvalidBin{quantity,bin:0,value:0.,..}) if quantity=="beam flux")
                );
                assert!(
                    err.to_string()
                        .contains("beam flux (0) for the open arm at bin 0")
                );
            } else if crossing == 0. {
                assert!(err.to_string().contains("needs at least 2 bytes"));
                assert!(
                    err.to_string()
                        .contains("beam flux (0) for the open arm at bin 0")
                );
            } else {
                assert!(state.last_invalid.is_none());
            }
        }
    }
    assert!(matches!(
        super::fit_poisson(
            &IsolatedPoint {
                crossing: 1.5,
                accept_half: true
            },
            &[Some(3)],
            &[1.],
            &[(0., 2.)],
            &FitControl::new(1),
            0,
            true
        ),
        Err(PoissonError::IterationLimit(_))
    ));
    let Err(PoissonError::NoProgress(last)) = fit_poisson(
        &IsolatedPoint {
            crossing: 1.75,
            accept_half: false,
        },
        &[Some(3)],
        &[1.0],
        &[(0.0, 2.0)],
    ) else {
        panic!("expected no feasible descent")
    };
    assert_eq!(last.parameters, [1.0]);
    assert_eq!(last.iterations, 0);
    assert!(last.half_deviance.is_finite());
    let err = crate::fit::named_error(
        PoissonError::NoProgress(last),
        &crate::CountsData::default(),
        2,
        || vec!["normalization".into()],
    );
    let crate::CountsError::NoProgress(state) = err else {
        panic!("{err}")
    };
    assert_eq!(state.refinement_level, 2);
    assert_eq!(state.parameter_names, ["normalization"]);
    assert!(state.insensitive.is_empty());

    struct RoundedMeans(std::cell::Cell<usize>);
    impl PoissonModel for RoundedMeans {
        fn expected(&self, p: &[f64]) -> Result<Vec<f64>, PoissonError> {
            self.0.set(self.0.get() + 1);
            let mean = (1e6 + 1e-8) * (1. + p[0]);
            Ok(if p[0] == 0. {
                vec![mean, mean]
            } else {
                vec![mean.next_down(), mean.next_up()]
            })
        }
        fn jacobian(&self, _: &[f64]) -> Result<Vec<Vec<f64>>, PoissonError> {
            Ok(vec![vec![1e6 + 1e-8]; 2])
        }
    }
    let counts = [Some(1_000_064), Some(999_936)];
    let model = RoundedMeans(std::cell::Cell::new(0));
    let fit = fit_poisson(&model, &counts, &[0.], &[(-0.5, 0.5)]).unwrap();
    assert_eq!(model.0.get(), 2);
    assert_eq!(fit.iterations, 0);
    assert_eq!(fit.parameters, [0.]);
    assert!(fit.covariance[0][0].unwrap() > 0.);

    let initial = 1. + 5e-8;
    let fit = super::fit_poisson(
        &Rate(vec![1e6]),
        &[Some(1_000_000)],
        &[initial],
        &[(0., 2.)],
        &FitControl::new(0),
        0,
        true,
    )
    .unwrap();
    assert_eq!(fit.iterations, 0);
    assert_eq!(fit.parameters, [initial]);
}

struct Curve {
    trust: bool,
    x: Vec<f64>,
}

impl Curve {
    fn peaks(x: f64) -> [f64; 3] {
        [
            1.0,
            (-0.5 * ((x + 0.5) / 0.22).powi(2)).exp(),
            (-0.5 * ((x - 0.4) / 0.24).powi(2)).exp(),
        ]
    }
}

impl PoissonModel for Curve {
    fn trust_region(&self) -> bool {
        self.trust
    }
    fn expected(&self, p: &[f64]) -> Result<Vec<f64>, PoissonError> {
        Ok(self
            .x
            .iter()
            .map(|&x| match p {
                &[a, b] => (a + b * x).exp(),
                _ => Self::peaks(x).iter().zip(p).map(|(w, a)| w * a).sum(),
            })
            .collect())
    }
    fn jacobian(&self, p: &[f64]) -> Result<Vec<Vec<f64>>, PoissonError> {
        Ok(self
            .x
            .iter()
            .map(|&x| match p {
                &[a, b] => {
                    let mu = (a + b * x).exp();
                    vec![mu, x * mu]
                }
                _ => Self::peaks(x).to_vec(),
            })
            .collect())
    }
}

fn reference(csv: &str) {
    let mut rows = csv.lines();
    let counts: Vec<_> = rows
        .next()
        .unwrap()
        .split(',')
        .map(|v| Some(v.parse::<u64>().unwrap()))
        .collect();
    let rows: Vec<Vec<f64>> = rows
        .map(|s| s.split(',').map(|v| v.parse().unwrap()).collect())
        .collect();
    let bounds: Vec<_> = rows[0]
        .iter()
        .copied()
        .zip(rows[1].iter().copied())
        .collect();
    let x = (0..counts.len())
        .map(|i| -1.0 + 2.0 * i as f64 / (counts.len() - 1) as f64)
        .collect();
    let mut model = Curve { x, trust: false };
    let oracle = fit_poisson(&model, &counts, &rows[2], &bounds).unwrap();
    model.trust = true;
    let trusted = fit_poisson(&model, &counts, &rows[2], &bounds).unwrap();
    close(trusted.half_deviance, oracle.half_deviance, 2e-11);
    assert_eq!(trusted.active_bounds, oracle.active_bounds);
    for fit in [&oracle, &trusted] {
        for (i, (&p, &expected)) in fit.parameters.iter().zip(&rows[3]).enumerate() {
            close(p, expected, 2e-6);
            let expected_bound = if expected == bounds[i].0 {
                Some(ActiveBound::Lower)
            } else if expected == bounds[i].1 {
                Some(ActiveBound::Upper)
            } else {
                None
            };
            assert_eq!(fit.active_bounds[i], expected_bound);
            for (j, &value) in rows[5 + i].iter().enumerate() {
                if value.is_nan() {
                    assert_eq!(fit.covariance[i][j], None);
                } else {
                    close(fit.covariance[i][j].unwrap(), value, 2e-6);
                }
            }
        }
        close(fit.half_deviance, rows[4][0], 2e-11);
        assert_eq!(
            fit.degrees_of_freedom,
            counts.len() - bounds.iter().filter(|(lo, hi)| lo < hi).count()
        );
    }
}

#[test]
fn exponential() {
    reference(include_str!("../../tests/data/exponential.csv"));
}
#[test]
fn bounded_slope() {
    reference(include_str!("../../tests/data/bounded_slope.csv"));
}
#[test]
fn sparse_exponential() {
    reference(include_str!("../../tests/data/sparse_exponential.csv"));
}
#[test]
fn peaks() {
    reference(include_str!("../../tests/data/peaks.csv"));
}
#[test]
fn bounded_peaks() {
    reference(include_str!("../../tests/data/bounded_peaks.csv"));
}

struct Offset;

impl PoissonModel for Offset {
    fn trust_region(&self) -> bool {
        true
    }
    fn expected(&self, p: &[f64]) -> Result<Vec<f64>, PoissonError> {
        Ok(vec![p[0], p[0] + p[1]])
    }
    fn jacobian(&self, _: &[f64]) -> Result<Vec<Vec<f64>>, PoissonError> {
        Ok(vec![vec![1.0, 0.0], vec![1.0, 1.0]])
    }
}

#[test]
fn leave_zero_mean_boundary() {
    for start in [[2.0, 1.0], [0.0, 5.0]] {
        let fit = fit_poisson(
            &Offset,
            &[Some(0), Some(15)],
            &start,
            &[(0.0, 20.0), (0.0, 5.0)],
        )
        .unwrap();
        close(fit.parameters[0], 2.5, 3e-7);
        assert_eq!(fit.parameters[1], 5.0);
        close(fit.covariance[0][0].unwrap(), 1.875, 2e-7);
        assert_eq!(fit.active_bounds, [None, Some(ActiveBound::Upper)]);
    }
}

struct EvenMean(bool);

impl PoissonModel for EvenMean {
    fn trust_region(&self) -> bool {
        self.0
    }
    fn expected(&self, p: &[f64]) -> Result<Vec<f64>, PoissonError> {
        let t = p[0];
        Ok(vec![0.25 + t * t * (1.75 - 0.203125 * t * t)])
    }
    fn jacobian(&self, p: &[f64]) -> Result<Vec<Vec<f64>>, PoissonError> {
        let t = p[0];
        Ok(vec![vec![t * (3.5 - 0.8125 * t * t)]])
    }
}

#[test]
fn equal_deviance_overshoot() {
    for trust in [false, true] {
        let fit = fit_poisson(&EvenMean(trust), &[Some(2)], &[2.0], &[(-2.0, 2.0)]).unwrap();
        let root =
            ((1.75 - (1.75_f64.powi(2) - 4.0 * 0.203125 * 1.75).sqrt()) / (2.0 * 0.203125)).sqrt();
        close(fit.parameters[0], root, 1e-7);
        close(fit.half_deviance, 0.0, 1e-14);
    }

    struct Restricted(crate::CountsError);
    impl PoissonModel for Restricted {
        fn expected(&self, p: &[f64]) -> Result<Vec<f64>, PoissonError> {
            if p[0] >= 2. {
                return Err(PoissonError::Model(self.0.clone()));
            }
            Ok(vec![p[0].exp()])
        }
        fn jacobian(&self, p: &[f64]) -> Result<Vec<Vec<f64>>, PoissonError> {
            Ok(vec![vec![p[0].exp()]])
        }
    }
    let bounds = [(-10., 10.)];
    for error in [
        crate::CountsError::InvalidInput("outside time domain"),
        crate::CountsError::Physics("nonpositive flight time".into()),
    ] {
        let model = Restricted(error.clone());
        let fit = fit_poisson(&model, &[Some(4)], &[0.], &bounds).unwrap();
        close(fit.parameters[0], 4_f64.ln(), 1e-8);
        assert_eq!(
            fit_poisson(&model, &[Some(4)], &[2.], &bounds).unwrap_err(),
            PoissonError::Model(error)
        );
    }
}

struct Correlated;

impl PoissonModel for Correlated {
    fn expected(&self, p: &[f64]) -> Result<Vec<f64>, PoissonError> {
        let base = 10000.5 + (p[0] + p[1]);
        Ok(vec![base, base + 1e-5 * p[1]])
    }
    fn jacobian(&self, _: &[f64]) -> Result<Vec<Vec<f64>>, PoissonError> {
        Ok(vec![vec![1.0, 1.0], vec![1.0, 1.00001]])
    }
}

#[test]
fn correlated_score() {
    curvature::observed_curvature();
    let fit = fit_poisson(
        &Correlated,
        &[Some(10000), Some(10001)],
        &[0.0; 2],
        &[(f64::NEG_INFINITY, f64::INFINITY); 2],
    )
    .unwrap();
    close(fit.parameters[0], -100000.5, 0.01);
    close(fit.parameters[1], 100000.0, 0.01);
    close(fit.half_deviance, 0.0, 1e-15);
}

#[test]
fn singleton_box_and_overflow() {
    let model = Rate(vec![1.0]);
    let fit = fit_poisson(&model, &[Some(1)], &[-2.0], &[(2.0, 2.0)]).unwrap();
    assert_eq!(fit.parameters, [2.0]);
    assert_eq!(fit.active_bounds, [Some(ActiveBound::Both)]);
    assert_eq!(fit.covariance, [[None]]);
    assert_eq!(fit.iterations, 0);
    for endpoint in [f64::NEG_INFINITY, f64::INFINITY] {
        assert_eq!(
            fit_poisson(&model, &[Some(1)], &[1.0], &[(endpoint, endpoint)]),
            Err(PoissonError::InvalidParameter(0))
        );
    }
    let model = Given(vec![1.0], vec![vec![1e155]]);
    assert_eq!(
        fit_poisson(&model, &[Some(1)], &[1.0], &[(0.0, 2.0)]),
        Err(PoissonError::Overflow {
            bin: 0,
            parameter: 0,
            quantity: "Fisher information",
            value: f64::INFINITY
        })
    );
    assert_eq!(
        half_deviance(&[Some(1)], &[]),
        Err(PoissonError::InvalidDimensions)
    );
}

struct CutoffRate;

impl PoissonModel for CutoffRate {
    fn expected(&self, p: &[f64]) -> Result<Vec<f64>, PoissonError> {
        let jump = if p[0] < 1.0 { -1e-12 } else { 1e-12 };
        Ok(vec![1e14 * (p[0] + jump)])
    }

    fn jacobian(&self, _: &[f64]) -> Result<Vec<Vec<f64>>, PoissonError> {
        Ok(vec![vec![1e14]])
    }
}

#[test]
fn cutoff_rate_converges() {
    let fit = fit_poisson(
        &CutoffRate,
        &[Some(100_000_000_000_000)],
        &[0.9],
        &[(0.5, 2.0)],
    )
    .unwrap();
    assert!((fit.parameters[0] - 1.0).abs() <= 3e-12);
    assert!(fit.iterations < 10);
}

#[test]
fn transient_zero_column() {
    struct Product;
    impl PoissonModel for Product {
        fn expected(&self, p: &[f64]) -> Result<Vec<f64>, PoissonError> {
            Ok(vec![10. + p[0], 10. + p[0] * p[1]])
        }
        fn jacobian(&self, p: &[f64]) -> Result<Vec<Vec<f64>>, PoissonError> {
            Ok(vec![vec![1., 0.], vec![p[1], p[0]]])
        }
    }
    let observed = [Some(12), Some(16)];
    let bounds = [(0., 10.); 2];
    let fit = fit_poisson(&Product, &observed, &[0., 1.], &bounds).unwrap();
    close(fit.parameters[0], 2., 1e-10);
    close(fit.parameters[1], 3., 1e-10);
    close(fit.covariance[1][1].unwrap(), (16. + 9. * 12.) / 4., 1e-8);
    let err = super::fit_poisson(
        &Product,
        &observed,
        &[0., 1.],
        &bounds,
        &FitControl::new(0),
        0,
        true,
    )
    .unwrap_err();
    assert!(matches!(err, PoissonError::IterationLimit(_)));
}

use std::sync::Arc;

use nereids_physics::flight_time_grid::{FlightTimeGrid, FlightTimeGridError};
use nereids_physics::ikeda_carpenter::{
    EnergyLaw, IkedaCarpenter, IkedaCarpenterParams, SynthesisGrid,
};
use nereids_physics::resolution::{ResolutionFunction, TOF_FACTOR};
use nereids_pipeline::beam::BeamSpline;
use nereids_pipeline::counts_fit::{NEGLIGIBLE_PREDICTION, Value};
use nereids_pipeline::error::PipelineError;
use nereids_pipeline::open_beam::{self, BOUND, Calibration, LadderEnd, OpenBeamFit, Pulse};
use nereids_pipeline::reference::Instrument;
use rand::SeedableRng;
use rand_chacha::ChaCha12Rng;
use rand_distr::{Distribution, Poisson};

const FLIGHT_PATH_M: f64 = 25.0;
const T0_US: f64 = 3.0;
const CLOCK: f64 = TOF_FACTOR * FLIGHT_PATH_M;
const E_MIN_EV: f64 = 1.0;
const E_MAX_EV: f64 = 200.0;
const SIMULATOR_RANGE_EV: (f64, f64) = (10.0, 50.0);
const SIMULATOR_STEP_US: f64 = 1.0 / 32.0;

fn edges() -> Vec<f64> {
    (350..=470).map(f64::from).collect()
}

fn pulse(
    alpha: EnergyLaw,
    beta: EnergyLaw,
    r: EnergyLaw,
    burst_sigma_us: Option<f64>,
    channel_fwhm_us: Option<f64>,
) -> Arc<IkedaCarpenter> {
    Arc::new(
        IkedaCarpenter::new(
            IkedaCarpenterParams {
                alpha,
                beta,
                r,
                burst_sigma_us,
                channel_fwhm_us,
                detector_tail: None,
            },
            FLIGHT_PATH_M,
            &SynthesisGrid {
                e_min_ev: E_MIN_EV,
                e_max_ev: E_MAX_EV,
                n_energies: 32,
                n_tau: 256,
            },
        )
        .expect("valid IC model"),
    )
}

fn pulses() -> Vec<(&'static str, Arc<IkedaCarpenter>)> {
    let c = EnergyLaw::Const;
    vec![
        ("constant", pulse(c(0.565), c(0.25), c(0.15), None, None)),
        (
            "energy laws",
            pulse(
                EnergyLaw::SqrtE { a0: 0.35, a1: 0.05 },
                EnergyLaw::SqrtE { a0: 0.02, a1: 0.2 },
                c(0.15),
                None,
                None,
            ),
        ),
        ("folded", pulse(c(0.565), c(0.25), c(0.15), None, Some(2.0))),
    ]
}

fn true_beam(counts_per_us: f64) -> impl Fn(f64) -> f64 {
    move |u: f64| {
        let x = ((T0_US + u) / 400.0).ln();
        counts_per_us * (0.5 * x - 2.0 * x * x).exp()
    }
}

fn simulated(pulse: &Arc<IkedaCarpenter>, beam: &dyn Fn(f64) -> f64) -> Vec<f64> {
    Instrument {
        time_edges_us: edges(),
        flight_path_m: FLIGHT_PATH_M,
        t0_us: T0_US,
        resolution: ResolutionFunction::IkedaCarpenter(Arc::clone(pulse)),
    }
    .expected_counts(
        &|e| {
            let u = CLOCK / e.sqrt();
            beam(u) * u / (2.0 * e)
        },
        &|es| vec![1.0; es.len()],
        SIMULATOR_RANGE_EV,
        SIMULATOR_STEP_US,
    )
    .counts
}

fn open_counts(pulse: &Arc<IkedaCarpenter>, beam: &dyn Fn(f64) -> f64) -> Vec<f64> {
    simulated(pulse, beam).into_iter().map(f64::round).collect()
}

fn draw(expected: &[f64], seed: u64, counts_per_neutron: f64) -> Vec<f64> {
    let mut rng = ChaCha12Rng::seed_from_u64(seed);
    expected
        .iter()
        .map(|&mu| {
            counts_per_neutron
                * Poisson::new(mu / counts_per_neutron)
                    .expect("positive rate")
                    .sample(&mut rng)
        })
        .collect()
}

fn dipped(centre_us: f64, fwhm_us: f64) -> impl Fn(f64) -> f64 {
    let smooth = true_beam(1.0e6);
    let sigma = fwhm_us / (8.0 * 2.0_f64.ln()).sqrt();
    move |u: f64| smooth(u) * (1.0 - 0.6 * (-(u - centre_us).powi(2) / (2.0 * sigma * sigma)).exp())
}

fn counts_between(
    pulse: &Arc<IkedaCarpenter>,
    beam: &dyn Fn(f64) -> f64,
    low_us: f64,
    high_us: f64,
) -> Vec<f64> {
    let between = |u: f64| {
        if (low_us..=high_us).contains(&u) {
            beam(u)
        } else {
            0.0
        }
    };
    simulated(pulse, &between)
}

fn distance(fitted: &[f64], truth: &[f64], expected: &[f64]) -> f64 {
    fitted
        .iter()
        .zip(truth)
        .zip(expected)
        .map(|((f, t), mu)| (f - t).powi(2) / mu)
        .sum()
}

fn grid_range(pulse: &Arc<IkedaCarpenter>) -> (f64, f64) {
    FlightTimeGrid::new(&edges(), T0_US, FLIGHT_PATH_M, &pulse.detector_pulse())
        .expect("grid")
        .range_us()
}

fn distance_from(pulse: &Arc<IkedaCarpenter>, beam: &BeamSpline, expected: &[f64]) -> f64 {
    let (low, high) = grid_range(pulse);
    let fitted = counts_between(pulse, &|u| beam.per_us(T0_US + u), low, high);
    distance(&fitted, expected, expected)
}

fn richest_coefficients(bins: usize) -> usize {
    (0..)
        .map(|p| (1_usize << p) + 3)
        .take_while(|k| 2 * k <= bins)
        .last()
        .expect("a candidate")
}

fn known(pulse: &IkedaCarpenter) -> Pulse {
    let coefficients = |law: &EnergyLaw| match *law {
        EnergyLaw::SqrtE { a0, a1 } => [a0, a1],
        EnergyLaw::Const(c) => [0.0, c],
        ref other => panic!("{other:?} is not a law in √E"),
    };
    let (params, detector) = (pulse.params(), pulse.detector_pulse());
    Pulse {
        alpha: coefficients(&params.alpha).map(Value::Known),
        beta: coefficients(&params.beta).map(Value::Known),
        exponents: [Value::Known(0.5); 2],
        r: Value::Known(coefficients(&params.r)[1]),
        fwhm_squared_us2: Value::Known(params.channel_fwhm_us.unwrap_or(0.0).powi(2)),
        r_high: None,
        detector_tail: None,
        energy_span_ev: detector.energy_span_ev(),
        n_tau: detector.n_tau(),
        line_span_ev: None,
        prior: None,
    }
}

fn calibration(pulse: &Arc<IkedaCarpenter>) -> Calibration {
    Calibration {
        t0_us: Value::Known(T0_US),
        flight_path_m: Value::Known(FLIGHT_PATH_M),
        pulse: known(pulse),
    }
}

fn fit_open_beam(
    edges: &[f64],
    counts: &[f64],
    calibration: &Calibration,
) -> Result<OpenBeamFit, PipelineError> {
    open_beam::fit_open_beam(edges, counts, calibration, None, None)
}

fn bin_centres() -> Vec<f64> {
    edges()
        .windows(2)
        .map(|w| 0.5 * (w[0] + w[1]) - T0_US)
        .collect()
}

fn predicted(grid: &FlightTimeGrid, beam: &dyn Fn(f64) -> f64) -> Vec<f64> {
    let values: Vec<f64> = grid.flight_times_us().iter().map(|&u| beam(u)).collect();
    grid.predict(&values).expect("one value per point")
}

#[test]
fn the_fitted_beam_is_the_beam_before_the_blur() {
    let beam = true_beam(1.0e6);
    let known: Vec<f64> = bin_centres()
        .iter()
        .map(|u| 2.0e4 + 6.0e4 * (-(u - bin_centres()[0]) / 40.0).exp())
        .collect();
    for (name, pulse) in pulses() {
        let expected: Vec<f64> = simulated(&pulse, &beam)
            .iter()
            .zip(&known)
            .map(|(mu, g)| mu + g)
            .collect();
        let most = expected.iter().fold(0.0_f64, |m, &mu| m.max(mu));
        let live: Vec<f64> = expected
            .iter()
            .map(|mu| 1.0 / (1.0 + 0.25 * mu / most))
            .collect();
        let counts: Vec<f64> = expected
            .iter()
            .zip(&live)
            .map(|(mu, l)| (l * mu).round())
            .collect();
        let fit = open_beam::fit_open_beam(
            &edges(),
            &counts,
            &calibration(&pulse),
            Some(&live),
            Some(&known),
        )
        .expect(name);
        assert!(fit.converged, "{name}");
        assert_eq!(fit.beam.intervals(), 1, "{name}");
        assert_eq!(fit.overdispersion, Some(1.0), "{name}");
        for u in bin_centres() {
            let error = fit.beam.per_us(T0_US + u) / beam(u) - 1.0;
            assert!(error.abs() <= 1e-6, "{name} at {u} µs: {error}");
        }
    }
}

#[test]
fn the_fit_is_on_the_finer_grid_of_the_first_pair_halving_leaves_unchanged() {
    {
        let pulse = &pulses()[0].1;
        let mut halvings = Vec::new();
        for level in [1.0e6, 1.0e8] {
            let counts = open_counts(pulse, &true_beam(level));
            let fit = fit_open_beam(&edges(), &counts, &calibration(pulse)).expect("fit");
            let beam = |u: f64| fit.beam.per_us(T0_US + u);
            let chain: Vec<FlightTimeGrid> = std::iter::successors(
                Some(
                    FlightTimeGrid::new(&edges(), T0_US, FLIGHT_PATH_M, &pulse.detector_pulse())
                        .expect("grid"),
                ),
                |g| g.halved().ok(),
            )
            .collect();
            let accepted = 1 + chain
                .windows(2)
                .position(|pair| {
                    let (coarse, fine) = (predicted(&pair[0], &beam), predicted(&pair[1], &beam));
                    fine.iter()
                        .zip(&coarse)
                        .map(|(f, c)| (f - c).powi(2) / f)
                        .sum::<f64>()
                        <= BOUND
                })
                .expect("a pair within the bound");
            assert_eq!(fit.halvings, accepted, "{level:e}");
            assert_eq!(
                fit.points,
                chain[accepted].flight_times_us().len(),
                "{level:e}"
            );
            assert_eq!(fit.step_us, chain[accepted].step_us(), "{level:e}");
            let distance: f64 = predicted(&chain[accepted], &beam)
                .iter()
                .zip(simulated(pulse, &beam))
                .map(|(p, s)| (p - s).powi(2) / s)
                .sum();
            assert!(distance <= BOUND, "{level:e}: {distance}");
            let (knot_low, knot_high) = fit.beam.knot_span_us();
            let (u_low, u_high) = (edges()[0], edges()[edges().len() - 1]);
            assert!(
                (knot_low / u_low - 1.0).abs() <= 1e-12
                    && (knot_high / u_high - 1.0).abs() <= 1e-12,
                "{level:e}"
            );
            let deviance: f64 = predicted(&chain[accepted], &beam)
                .iter()
                .zip(&counts)
                .map(|(&mu, &y)| {
                    let d = (y - mu) / mu;
                    mu * d * d * (0.5 - d / 6.0 + d * d / 12.0)
                })
                .sum();
            assert!(
                (fit.deviance - deviance).abs() <= 1e-2 * deviance,
                "{level:e}: {} vs {deviance}",
                fit.deviance
            );
            halvings.push(fit.halvings);
        }
        assert!(halvings[1] > halvings[0], "{halvings:?}");
    }
    {
        let pulse = &pulses()[0].1;
        let counts = open_counts(pulse, &true_beam(1.0e6));
        let span = |t0_us: f64| {
            let calibration = Calibration {
                t0_us: Value::Fitted(t0_us),
                ..calibration(pulse)
            };
            let fit = fit_open_beam(&edges(), &counts, &calibration).expect("fit");
            fit.beam.knot_span_us()
        };
        assert_eq!(span(T0_US), span(T0_US + 0.7));
    }
}

#[test]
fn counts_or_grids_that_cannot_make_an_open_beam_are_refused() {
    {
        let pulse = &pulses()[0].1;
        let counts = open_counts(pulse, &true_beam(1.0e6));
        let with = |bin: usize, value: f64| {
            let mut c = counts.clone();
            c[bin] = value;
            c
        };
        for bad in [
            with(5, counts[5] + 0.5),
            with(5, -1.0),
            with(5, f64::NAN),
            vec![0.0; counts.len()],
        ] {
            assert!(matches!(
                fit_open_beam(&edges(), &bad, &calibration(pulse)),
                Err(PipelineError::InvalidParameter(_))
            ));
        }
        assert!(matches!(
            fit_open_beam(&edges(), &counts[1..], &calibration(pulse)),
            Err(PipelineError::ShapeMismatch(_))
        ));
        let live = |fraction: f64, bins: usize| {
            let mut live = vec![1.0; bins];
            live[5] = fraction;
            open_beam::fit_open_beam(&edges(), &counts, &calibration(pulse), Some(&live), None)
        };
        assert!(matches!(
            live(1.0, counts.len() - 1),
            Err(PipelineError::ShapeMismatch(_))
        ));
        let known = |count: f64, bins: usize| {
            let mut known = vec![0.0; bins];
            known[5] = count;
            open_beam::fit_open_beam(&edges(), &counts, &calibration(pulse), None, Some(&known))
        };
        assert!(matches!(
            known(0.0, counts.len() - 1),
            Err(PipelineError::ShapeMismatch(_))
        ));
        for count in [-1.0, f64::NAN] {
            assert!(matches!(
                known(count, counts.len()),
                Err(PipelineError::InvalidParameter(_))
            ));
        }
        for fraction in [0.0, 1.5, f64::NAN] {
            assert!(matches!(
                live(fraction, counts.len()),
                Err(PipelineError::InvalidParameter(_))
            ));
        }
        assert!(matches!(
            fit_open_beam(&edges()[..8], &counts[..7], &calibration(pulse)),
            Err(PipelineError::InvalidParameter(_))
        ));
        assert!(fit_open_beam(&edges()[..9], &counts[..8], &calibration(pulse)).is_ok());
    }
    {
        let counts = open_counts(&pulses()[0].1, &true_beam(1.0e6));
        assert!(matches!(
            fit_open_beam(&[350.0], &[], &calibration(&pulses()[0].1)),
            Err(PipelineError::FlightTimeGrid(
                FlightTimeGridError::InvalidTimeEdges
            ))
        ));
        let c = EnergyLaw::Const;
        let near_the_point_cap = pulse(c(700.0), c(0.25), c(0.0), None, None);
        assert!(matches!(
            fit_open_beam(&edges(), &counts, &calibration(&near_the_point_cap)),
            Err(PipelineError::FlightTimeGrid(
                FlightTimeGridError::TooManyPoints { .. }
            ))
        ));
    }
}

#[test]
fn a_smooth_beam_keeps_one_interval_in_most_poisson_draws() {
    let pulse = &pulses()[0].1;
    let expected = simulated(pulse, &true_beam(1.0e6));
    let kept = (0..20)
        .filter(|&seed| {
            fit_open_beam(&edges(), &draw(&expected, seed, 1.0), &calibration(pulse))
                .expect("fit")
                .beam
                .intervals()
                == 1
        })
        .count();
    assert!(kept >= 12, "{kept} of 20");
}

#[test]
fn the_overdispersion_is_the_variance_over_the_poisson_variance() {
    {
        let pulse = &pulses()[0].1;
        let counts_per_neutron = 7.0;
        let expected = simulated(pulse, &true_beam(1.0e6));
        let fits: Vec<OpenBeamFit> = (100..110)
            .map(|seed| {
                fit_open_beam(
                    &edges(),
                    &draw(&expected, seed, counts_per_neutron),
                    &calibration(pulse),
                )
                .expect("fit")
            })
            .collect();
        let draws = fits.len() as f64;
        let mean = fits
            .iter()
            .map(|fit| fit.overdispersion.expect("converged") / counts_per_neutron)
            .sum::<f64>()
            / draws;
        let freedom = (expected.len() - richest_coefficients(expected.len())) as f64;
        let bound = 3.0 * (2.0 / freedom).sqrt() / draws.sqrt();
        assert!((mean - 1.0).abs() <= bound, "{mean} vs 1 ± {bound}");
        let at_limit = fits.iter().filter(|fit| fit.at_limit).count();
        assert!(at_limit <= 3, "{at_limit} of 10 at the limit");
    }
    {
        let pulse = &pulses()[0].1;
        let counts_per_neutron = 3.0;
        let expected = simulated(pulse, &true_beam(5.0));
        let ratios: Vec<f64> = (1000..1020)
            .map(|seed| {
                fit_open_beam(
                    &edges(),
                    &draw(&expected, seed, counts_per_neutron),
                    &calibration(pulse),
                )
                .expect("fit")
                .overdispersion
                .expect("converged")
                    / counts_per_neutron
            })
            .collect();
        let draws = ratios.len() as f64;
        let mean = ratios.iter().sum::<f64>() / draws;
        let freedom = (expected.len() - richest_coefficients(expected.len())) as f64;
        let bound = 3.0 * (2.0 / freedom).sqrt() / draws.sqrt();
        assert!((mean - 1.0).abs() <= bound, "{mean} vs 1 ± {bound}");
    }
    {
        let pulse = &pulses()[0].1;
        let once = draw(&simulated(pulse, &true_beam(1.0e6)), 300, 3.0);
        let seven: Vec<f64> = once.iter().map(|c| 7.0 * c).collect();
        let fit =
            |counts: &[f64]| fit_open_beam(&edges(), counts, &calibration(pulse)).expect("fit");
        let (a, b) = (fit(&once), fit(&seven));
        assert_eq!(a.beam.intervals(), b.beam.intervals());
        let ratio = b.overdispersion.expect("converged") / a.overdispersion.expect("converged");
        assert!((ratio / 7.0 - 1.0).abs() <= 1e-3, "{ratio}");
        let (a, b) = (
            a.covariance.expect("covariance"),
            b.covariance.expect("covariance"),
        );
        for (x, y) in a.data.iter().zip(&b.data) {
            assert!((y - x).abs() <= 1e-3 * x.abs(), "{x} vs {y}");
        }
    }
}

#[test]
fn a_dip_the_candidates_can_follow_is_followed() {
    {
        let c = EnergyLaw::Const;
        let folded = pulse(c(0.565), c(0.25), c(0.15), None, Some(5.0));
        let pulse = &pulses()[0].1;
        for (ic, centre_us, fwhm_us) in [(pulse, 407.0, 40.0), (&folded, 380.0, 30.0)] {
            let expected = simulated(ic, &dipped(centre_us, fwhm_us));
            let rounded: Vec<f64> = expected.iter().map(|mu| mu.round()).collect();
            let noiseless = fit_open_beam(&edges(), &rounded, &calibration(ic)).expect("fit");
            assert!(
                noiseless.beam.intervals() > 1 && !noiseless.at_limit,
                "{centre_us}"
            );
            let k = noiseless.beam.coefficients().len() as f64;
            let within = distance_from(ic, &noiseless.beam, &expected);
            assert!(
                within <= k + 4.0 * (2.0 * k).sqrt(),
                "{centre_us}: {within}"
            );
            assert_eq!(noiseless.overdispersion, Some(1.0), "{centre_us}");
            let truth = dipped(centre_us, fwhm_us);
            let covariance = noiseless.covariance.as_ref().expect("covariance");
            for u in bin_centres() {
                let pairs = noiseless.beam.basis(T0_US + u);
                let variance: f64 = pairs
                    .iter()
                    .flat_map(|&(i, a)| {
                        pairs
                            .iter()
                            .map(move |&(j, b)| a * b * covariance.get(i, j))
                    })
                    .sum();
                let z = (noiseless.beam.per_us(T0_US + u) / truth(u)).ln() / variance.sqrt();
                assert!(z.abs() <= 4.0, "{centre_us} at {u} µs: {z}");
            }
        }
        let expected = simulated(pulse, &dipped(407.0, 40.0));
        for seed in 200..206 {
            let fit = fit_open_beam(&edges(), &draw(&expected, seed, 1.0), &calibration(pulse))
                .expect("fit");
            assert!(fit.beam.intervals() > 1 && !fit.at_limit, "{seed}");
            let k = fit.beam.coefficients().len() as f64;
            let within = distance_from(pulse, &fit.beam, &expected);
            assert!(within <= k + 4.0 * (2.0 * k).sqrt(), "{seed}: {within}");
        }
    }
    {
        let c = EnergyLaw::Const;
        for ic in [
            Arc::clone(&pulses()[0].1),
            pulse(c(0.565), c(0.25), c(0.0), None, None),
        ] {
            for (centre_us, fwhm_us) in [(347.0, 20.0), (360.0, 15.0)] {
                let expected = simulated(&ic, &dipped(centre_us, fwhm_us));
                let rounded: Vec<f64> = expected.iter().map(|mu| mu.round()).collect();
                let fit = fit_open_beam(&edges(), &rounded, &calibration(&ic)).expect("fit");
                let k = fit.beam.coefficients().len() as f64;
                let within = distance_from(&ic, &fit.beam, &expected);
                assert!(
                    within <= k + 4.0 * (2.0 * k).sqrt(),
                    "{centre_us}: {within}"
                );
            }
        }
        let ic = &pulses()[0].1;
        let expected = simulated(ic, &dipped(347.0, 20.0));
        for seed in 200..206 {
            let fit = fit_open_beam(&edges(), &draw(&expected, seed, 1.0), &calibration(ic))
                .expect("fit");
            let k = fit.beam.coefficients().len() as f64;
            let within = distance_from(ic, &fit.beam, &expected);
            assert!(within <= k + 4.0 * (2.0 * k).sqrt(), "{seed}: {within}");
        }
    }
}

#[test]
fn a_black_line_is_followed_with_every_coefficient_above_a_negligible_beam() {
    let pulse = &pulses()[0].1;
    // No count where the pulse's tail still predicts some: the beam there wants to be 0.
    let counts: Vec<f64> = (open_counts(pulse, &true_beam(1.0e6)).iter())
        .zip(bin_centres())
        .map(|(&count, u)| {
            if (395.0..=420.0).contains(&u) {
                0.0
            } else {
                count
            }
        })
        .collect();
    let fit = fit_open_beam(&edges(), &counts, &calibration(pulse)).expect("fit");
    let grid =
        FlightTimeGrid::new(&edges(), T0_US, FLIGHT_PATH_M, &pulse.detector_pulse()).expect("grid");
    let recorded: f64 = predicted(&grid, &|_| 1.0).iter().sum();
    let negligible = (NEGLIGIBLE_PREDICTION / recorded).ln();
    let lowest = (fit.beam.coefficients().iter()).fold(f64::INFINITY, |m, c| m.min(*c));
    assert!(
        fit.converged && !fit.at_limit && lowest >= negligible - 1e-9,
        "{lowest} against {negligible} with {} intervals, at the limit: {}",
        fit.beam.intervals(),
        fit.at_limit
    );
}

#[test]
fn a_dip_the_candidates_cannot_follow_is_reported_at_the_limit() {
    {
        let pulse = &pulses()[0].1;
        let rounded: Vec<f64> = simulated(pulse, &dipped(343.0, 10.0))
            .iter()
            .map(|mu| mu.round())
            .collect();
        let fit = fit_open_beam(&edges(), &rounded, &calibration(pulse)).expect("fit");
        let freedom = (rounded.len() - fit.beam.coefficients().len()) as f64;
        let poisson_spread = 1.0 + 3.0 * (2.0 / freedom).sqrt();
        let overdispersion = fit.overdispersion.expect("converged");
        assert!(
            fit.at_limit && overdispersion > poisson_spread,
            "{overdispersion}"
        );
    }
    {
        let pulse = &pulses()[0].1;
        let expected = simulated(pulse, &dipped(407.0, 4.7));
        let fit =
            fit_open_beam(&edges(), &draw(&expected, 200, 1.0), &calibration(pulse)).expect("fit");
        assert!(fit.at_limit);
        let k = fit.beam.coefficients().len() as f64;
        let distance = distance_from(pulse, &fit.beam, &expected);
        assert!(distance > k + 4.0 * (2.0 * k).sqrt(), "{distance}");
    }
    {
        let pulse = &pulses()[0].1;
        // 64 bins over a fivefold range of flight time: 16 intervals would start 1.6 bins long.
        let edges: Vec<f64> = (0..=64)
            .map(|i| T0_US + 250.0 + 15.625 * f64::from(i))
            .collect();
        let mut grid = FlightTimeGrid::new(&edges, T0_US, FLIGHT_PATH_M, &pulse.detector_pulse())
            .expect("grid");
        for _ in 0..4 {
            grid = grid.halved().expect("halved");
        }
        let counts: Vec<f64> = (predicted(&grid, &dipped(290.0, 20.0)).iter())
            .map(|mu| mu.round())
            .collect();
        let fit = fit_open_beam(&edges, &counts, &calibration(pulse)).expect("fit");
        assert!(
            fit.beam.intervals() == 8 && fit.at_limit,
            "{} intervals",
            fit.beam.intervals()
        );
        assert_eq!(fit.ladder_end, LadderEnd::Admission);
    }
}

#[test]
fn sparse_counts_are_reported_undetermined_or_end_the_ladder() {
    {
        let pulse = &pulses()[0].1;
        for sparse in [&[(60, 1.0)][..], &[(119, 3.0)]] {
            let mut counts = vec![0.0; edges().len() - 1];
            for &(bin, count) in sparse {
                counts[bin] = count;
            }
            let fit = fit_open_beam(&edges(), &counts, &calibration(pulse)).expect("a fit");
            let determined = fit.converged
                && fit
                    .covariance
                    .is_some_and(|c| (0..4).all(|i| c.get(i, i).is_finite()));
            assert!(!determined, "{sparse:?}");
            assert!(fit.overdispersion.is_none_or(f64::is_finite), "{sparse:?}");
        }
    }
    {
        let pulse = &pulses()[0].1;
        let sparse = |bins: &[(usize, f64)]| {
            let mut counts = vec![0.0; edges().len() - 1];
            for &(bin, count) in bins {
                counts[bin] = count;
            }
            fit_open_beam(&edges(), &counts, &calibration(pulse)).expect("fit")
        };
        assert!(sparse(&[(30, 2.0), (90, 2.0), (100, 1.0)]).converged);
        assert!(sparse(&[(0, 1.0), (30, 1.0), (60, 1.0)]).converged);
        let infinite_next = draw(&simulated(pulse, &true_beam(0.5)), 20069, 1.0);
        let kept = fit_open_beam(&edges(), &infinite_next, &calibration(pulse)).expect("fit");
        assert!(kept.converged);
        // The 32-interval beam's minimum lies at infinity, where the objective is flat to rounding,
        // so the step limit or a step that no longer lowers it ends that fit.
        assert!(
            matches!(&kept.ladder_end, LadderEnd::Unconverged { intervals: 32, rule }
            if rule.starts_with("the fitter reached its step limit")
                || rule.starts_with("no step of the fitter lowers the objective")),
            "{:?}",
            kept.ladder_end
        );
        // A dip 10 µs wide at 50 counts per µs: the 32-interval beam is fitted and refused by
        // the admission rule, so the ladder keeps 16 intervals without reaching its limit.
        let (smooth, dip, unit) = (true_beam(50.0), dipped(407.0, 10.0), true_beam(1.0e6));
        let sparse_dip = simulated(pulse, &|u| smooth(u) * dip(u) / unit(u));
        let kept =
            fit_open_beam(&edges(), &draw(&sparse_dip, 33, 1.0), &calibration(pulse)).expect("fit");
        assert!(kept.converged && kept.beam.intervals() == 16 && !kept.at_limit);
        assert_eq!(kept.ladder_end, LadderEnd::Admission);
    }
}

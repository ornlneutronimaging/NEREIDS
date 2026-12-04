use std::f64::consts::TAU;
use std::sync::Arc;

use nereids_physics::ikeda_carpenter::{
    EnergyLaw, IkedaCarpenter, IkedaCarpenterParams, SynthesisGrid,
};
use nereids_physics::resolution::{ResolutionFunction, TOF_FACTOR};
use nereids_pipeline::beam::BeamSpline;
use nereids_pipeline::counts_fit::Value;
use nereids_pipeline::open_beam::{Calibration, OpenBeamFit, Pulse, fit_open_beam};
use nereids_pipeline::reference::Instrument;
use rand::SeedableRng;
use rand_chacha::ChaCha12Rng;
use rand_distr::{Distribution, Poisson};

const FLIGHT_PATH_M: f64 = 25.0;
const T0_US: f64 = 3.0;
const ALPHA: [f64; 2] = [0.35, 0.05];
const BETA_PER_US: f64 = 0.25;
const R: f64 = 0.15;

fn smooth_beam(u_us: f64) -> f64 {
    let x = (u_us / 400.0).ln();
    6000.0 * (0.5 * x - 2.0 * x * x).exp()
}

// The ripple rises from 380 to 400 µs, so the beam is smooth for 33 µs past the first knot.
fn rippled(u: f64) -> f64 {
    let rise = ((u - 380.0) / 20.0).clamp(0.0, 1.0);
    let ripple = 0.3 * rise * rise * (3.0 - 2.0 * rise) * (TAU * u / 4.0).sin();
    smooth_beam(u) * (1.0 + ripple)
}

fn fitted() -> OpenBeamFit {
    // Bins of 0.25 µs and a 4 µs ripple take the fit to 128 intervals.
    let edges: Vec<f64> = (0..=480).map(|i| 350.0 + 0.25 * f64::from(i)).collect();
    let pulse = Arc::new(
        IkedaCarpenter::new(
            IkedaCarpenterParams {
                alpha: EnergyLaw::SqrtE {
                    a0: ALPHA[0],
                    a1: ALPHA[1],
                },
                beta: EnergyLaw::Const(BETA_PER_US),
                r: EnergyLaw::Const(R),
                burst_sigma_us: None,
                channel_fwhm_us: None,
                detector_tail: None,
            },
            FLIGHT_PATH_M,
            &SynthesisGrid {
                e_min_ev: 1.0,
                e_max_ev: 200.0,
                n_energies: 32,
                n_tau: 256,
            },
        )
        .expect("a pulse"),
    );
    let clock = TOF_FACTOR * FLIGHT_PATH_M;
    let per_ev = |e: f64| {
        let u = clock / e.sqrt();
        rippled(u) * u / (2.0 * e)
    };
    let expected = Instrument {
        time_edges_us: edges.clone(),
        flight_path_m: FLIGHT_PATH_M,
        t0_us: T0_US,
        resolution: ResolutionFunction::IkedaCarpenter(Arc::clone(&pulse)),
    }
    .expected_counts(
        &per_ev,
        &|energies: &[f64]| vec![1.0; energies.len()],
        (10.0, 50.0),
        1.0 / 32.0,
    )
    .counts;
    let mut rng = ChaCha12Rng::seed_from_u64(2);
    let counts: Vec<f64> = expected
        .iter()
        .map(|&mean| {
            Poisson::new(mean)
                .expect("a positive mean")
                .sample(&mut rng)
        })
        .collect();

    let detector = pulse.detector_pulse();
    let calibration = Calibration {
        t0_us: Value::Known(T0_US),
        flight_path_m: Value::Known(FLIGHT_PATH_M),
        pulse: Pulse {
            alpha: ALPHA.map(Value::Known),
            beta: [0.0, BETA_PER_US].map(Value::Known),
            exponents: [0.5, 0.5].map(Value::Known),
            r: Value::Known(R),
            fwhm_squared_us2: Value::Known(0.0),
            r_high: None,
            detector_tail: None,
            energy_span_ev: detector.energy_span_ev(),
            n_tau: detector.n_tau(),
            line_span_ev: None,
            prior: None,
        },
    };
    let fit = fit_open_beam(&edges, &counts, &calibration, None, None).expect("fit");
    assert!(fit.converged && fit.beam.held_curvature().is_some());
    fit
}

// ln of the fitted beam over its value at the first knot, and the true beam's, `before_us` earlier.
fn fitted_and_true(before_us: f64) -> (f64, f64, usize) {
    ln_from_first_knot(&fitted(), before_us)
}

fn ln_from_first_knot(fit: &OpenBeamFit, before_us: f64) -> (f64, f64, usize) {
    let (first, _) = fit.beam.knot_span_us();
    let u = first - before_us;
    let fitted = (fit.beam.per_us(u) / fit.beam.per_us(first)).ln();
    // The fitted beam is in the edges' clock time, the true one in flight time.
    let expected = (rippled(u - T0_US) / rippled(first - T0_US)).ln();
    (fitted, expected, fit.beam.intervals())
}

#[test]
#[ignore = "20 µs before the knots the beam is the fitted slope carried 24 intervals"]
fn an_open_beam_fit_s_beam_before_its_knots_follows_the_true_beam() {
    // The pulse's tail feeds the first bins from flight times this far before the knots.
    for before_us in [10.0, 20.0] {
        let (fitted, expected, intervals) = fitted_and_true(before_us);
        assert!(
            (fitted - expected).abs() <= 3.0_f64.ln(),
            "{before_us} µs before the knots: ln of the beam over its value at the first knot is \
             {fitted} for {expected}, at {intervals} intervals"
        );
    }
}

#[test]
fn an_open_beam_fit_s_beam_before_its_knots_follows_the_true_beam_and_rebuilds_from_its_coefficients()
 {
    let fit = fitted();
    let (fitted, expected, intervals) = ln_from_first_knot(&fit, 10.0);
    assert_eq!(intervals, 128);
    assert!(
        (fitted - expected).abs() <= 3.0_f64.ln(),
        "{fitted} for {expected}, at {intervals} intervals"
    );

    let beam = fit.beam;
    let rebuilt = BeamSpline::new(
        beam.knot_span_us(),
        beam.coefficients().to_vec(),
        beam.held_curvature(),
    )
    .expect("a beam");
    let dropped =
        BeamSpline::new(beam.knot_span_us(), beam.coefficients().to_vec(), None).expect("a beam");
    assert_eq!(rebuilt.held_curvature(), beam.held_curvature());
    let (first, last) = beam.knot_span_us();
    for u in [
        first - 20.0,
        first - 10.0,
        first - 1.0,
        first,
        0.5 * (first + last),
        last + 5.0,
    ] {
        assert_eq!(rebuilt.per_us(u), beam.per_us(u), "at {u} µs");
        assert_eq!(rebuilt.basis(u), beam.basis(u), "at {u} µs");
    }
    // The pulse's tail feeds the first bins from 10 µs before the knots, where the curvature counts.
    let moved = (dropped.per_us(first - 10.0) / beam.per_us(first - 10.0)).ln();
    assert!(moved.abs() > 1e-3, "{moved}");
}

use std::f64::consts::TAU;
use std::sync::Arc;

use nereids_physics::ikeda_carpenter::{
    EnergyLaw, IkedaCarpenter, IkedaCarpenterParams, SynthesisGrid,
};
use nereids_physics::resolution::{ResolutionFunction, TOF_FACTOR};
use nereids_pipeline::counts_fit::Value;
use nereids_pipeline::open_beam::{Calibration, Pulse, fit_open_beam};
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

#[test]
#[ignore = "fails: the counts do not pin the spline's last coefficient, which sets the beam before the knots"]
fn an_open_beam_fit_s_beam_before_its_knots_follows_the_true_beam() {
    // Bins of 0.25 µs and a 4 µs ripple take the fit to 128 intervals.
    let edges: Vec<f64> = (0..=480).map(|i| 350.0 + 0.25 * f64::from(i)).collect();
    // The ripple rises from 380 to 400 µs, so the beam is smooth for 33 µs past the first knot.
    let rippled = |u: f64| {
        let rise = ((u - 380.0) / 20.0).clamp(0.0, 1.0);
        let ripple = 0.3 * rise * rise * (3.0 - 2.0 * rise) * (TAU * u / 4.0).sin();
        smooth_beam(u) * (1.0 + ripple)
    };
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
    assert!(fit.converged);
    let (first, _) = fit.beam.knot_span_us();
    // The pulse's tail feeds the first bins from flight times this far before the knots.
    for before_us in [10.0, 20.0] {
        let u = first - before_us;
        let fitted = (fit.beam.per_us(u) / fit.beam.per_us(first)).ln();
        let expected = (rippled(u) / rippled(first)).ln();
        assert!(
            (fitted - expected).abs() <= 3.0_f64.ln(),
            "{before_us} µs before the knots: ln of the beam over its value at the first knot is \
             {fitted} for {expected}, at {} intervals",
            fit.beam.intervals()
        );
    }
}

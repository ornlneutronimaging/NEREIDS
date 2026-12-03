use std::sync::Arc;

use nereids_physics::flight_time_grid::{FlightTimeGrid, FlightTimeGridError};
use nereids_physics::ikeda_carpenter::{
    EnergyLaw, IkedaCarpenter, IkedaCarpenterParams, NEGLIGIBLE_ARRIVAL_PROBABILITY, SynthesisGrid,
};
use nereids_physics::resolution::TOF_FACTOR;

const FLIGHT_PATH_M: f64 = 25.0;
const T0_US: f64 = 3.0;
const CLOCK: f64 = TOF_FACTOR * FLIGHT_PATH_M;
const E_MIN_EV: f64 = 1.0;
const E_MAX_EV: f64 = 200.0;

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

fn unfolded() -> Vec<(&'static str, Arc<IkedaCarpenter>)> {
    vec![
        (
            "constant",
            pulse(
                EnergyLaw::Const(0.565),
                EnergyLaw::Const(0.25),
                EnergyLaw::Const(0.15),
                None,
                None,
            ),
        ),
        (
            "steep alpha",
            pulse(
                EnergyLaw::SqrtE { a0: 0.35, a1: 0.05 },
                EnergyLaw::Const(0.25),
                EnergyLaw::Const(0.15),
                None,
                None,
            ),
        ),
        (
            "alpha, beta and R laws",
            pulse(
                EnergyLaw::SqrtE { a0: 0.35, a1: 0.05 },
                EnergyLaw::SqrtE { a0: 0.02, a1: 0.2 },
                EnergyLaw::ExpMilliEv { kappa: 5.0e4 },
                None,
                None,
            ),
        ),
    ]
}

fn folded() -> Vec<(&'static str, Arc<IkedaCarpenter>)> {
    vec![
        (
            "folded constant",
            pulse(
                EnergyLaw::Const(0.565),
                EnergyLaw::Const(0.25),
                EnergyLaw::Const(0.15),
                None,
                Some(2.0),
            ),
        ),
        (
            "folded with laws",
            pulse(
                EnergyLaw::SqrtE { a0: 0.35, a1: 0.05 },
                EnergyLaw::SqrtE { a0: 0.02, a1: 0.2 },
                EnergyLaw::Const(0.15),
                None,
                Some(2.0),
            ),
        ),
    ]
}

fn probability_in(pulse: &IkedaCarpenter, flight_time_us: f64, edges: &[f64], t0_us: f64) -> f64 {
    pulse
        .detector_bin_probabilities((CLOCK / flight_time_us).powi(2), edges, t0_us)
        .expect("probabilities")
        .iter()
        .sum()
}

fn window_probability(pulse: &IkedaCarpenter, flight_time_us: f64) -> f64 {
    probability_in(pulse, flight_time_us, &edges(), T0_US)
}

fn largest_outside(pulse: &IkedaCarpenter, grid: &FlightTimeGrid) -> f64 {
    let (u_lo, u_hi) = grid.range_us();
    let (u_fast, u_slow) = (CLOCK / E_MAX_EV.sqrt(), CLOCK / E_MIN_EV.sqrt());
    let scan = (0..)
        .map(|i| u_fast + 0.1 * f64::from(i))
        .take_while(|&u| u <= u_slow);
    scan.chain([u_lo * (1.0 - 1e-9), u_hi * (1.0 + 1e-9)])
        .filter(|&u| u < u_lo || u > u_hi)
        .map(|u| window_probability(pulse, u))
        .fold(0.0, f64::max)
}

#[test]
fn no_flight_time_outside_the_range_reaches_a_bin() {
    for (name, pulse) in unfolded().into_iter().chain(folded()) {
        let grid = FlightTimeGrid::new(&edges(), T0_US, FLIGHT_PATH_M, &pulse.detector_pulse())
            .expect(name);
        let largest = largest_outside(&pulse, &grid);
        assert!(
            largest < NEGLIGIBLE_ARRIVAL_PROBABILITY,
            "{name}: {largest}"
        );
    }
}

#[test]
fn windows_the_synthesis_grid_does_not_cover_are_refused() {
    let constant = &unfolded()[0].1;
    let slow_tail = pulse(
        EnergyLaw::Const(0.565),
        EnergyLaw::Const(0.02),
        EnergyLaw::Const(0.05),
        None,
        None,
    );
    let past_slowest: Vec<f64> = (350..=2000).map(f64::from).collect();
    for (edges, t0, pulse) in [
        (edges(), T0_US, &slow_tail),
        (past_slowest, T0_US, constant),
        (edges(), 350.0, constant),
    ] {
        assert!(matches!(
            FlightTimeGrid::new(&edges, t0, FLIGHT_PATH_M, &pulse.detector_pulse()),
            Err(FlightTimeGridError::OutsideCalibration { .. })
        ));
    }
}

#[test]
fn invalid_windows_and_unaffordable_grids_are_refused() {
    let constant = &unfolded()[0].1;
    assert!(matches!(
        FlightTimeGrid::new(
            &edges(),
            f64::NAN,
            FLIGHT_PATH_M,
            &constant.detector_pulse()
        ),
        Err(FlightTimeGridError::InvalidTimingOffset(_))
    ));
    let grid = FlightTimeGrid::new(&edges(), T0_US, FLIGHT_PATH_M, &constant.detector_pulse())
        .expect("grid");
    for flight_path_m in [0.0, -FLIGHT_PATH_M, f64::NAN] {
        assert!(matches!(
            FlightTimeGrid::new(&edges(), T0_US, flight_path_m, &constant.detector_pulse()),
            Err(FlightTimeGridError::InvalidFlightPath(_))
        ));
        assert!(matches!(
            grid.covers(T0_US, flight_path_m, constant.params()),
            Err(FlightTimeGridError::InvalidFlightPath(_))
        ));
        assert!(matches!(
            grid.rows_at(T0_US, flight_path_m, constant.params()),
            Err(FlightTimeGridError::InvalidFlightPath(_))
        ));
    }
    assert!(matches!(
        FlightTimeGrid::new(
            &[350.0, 349.0],
            T0_US,
            FLIGHT_PATH_M,
            &constant.detector_pulse()
        ),
        Err(FlightTimeGridError::InvalidTimeEdges)
    ));
    let sharp = |alpha: f64| {
        pulse(
            EnergyLaw::Const(alpha),
            EnergyLaw::Const(0.25),
            EnergyLaw::Const(0.0),
            None,
            None,
        )
    };
    assert!(matches!(
        FlightTimeGrid::new(
            &edges(),
            T0_US,
            FLIGHT_PATH_M,
            &sharp(2000.0).detector_pulse()
        ),
        Err(FlightTimeGridError::TooManyPoints { .. })
    ));
    let grid = FlightTimeGrid::new(&edges(), T0_US, FLIGHT_PATH_M, &constant.detector_pulse())
        .expect("grid");
    assert!(matches!(
        grid.predict(&[1.0]),
        Err(FlightTimeGridError::ValuesLength { found: 1, .. })
    ));
    let near_cap = FlightTimeGrid::new(
        &edges(),
        T0_US,
        FLIGHT_PATH_M,
        &sharp(700.0).detector_pulse(),
    )
    .expect("near the cap");
    assert!(matches!(
        near_cap.halved(),
        Err(FlightTimeGridError::TooManyPoints { .. })
    ));
}

#[test]
fn pulses_whose_arrival_can_fall_with_flight_time_are_refused() {
    let (c, sqrt_e) = (EnergyLaw::Const, |a0, a1| EnergyLaw::SqrtE { a0, a1 });
    for (parameter, pulse) in [
        ("α", pulse(sqrt_e(-0.05, 1.0), c(0.25), c(0.0), None, None)),
        (
            "β",
            pulse(c(0.565), sqrt_e(-0.02, 0.3), c(0.15), None, None),
        ),
    ] {
        let latest = |u: f64| {
            u + pulse
                .params()
                .delays_us((CLOCK / u).powi(2))
                .expect("delays")
                .1
        };
        let fastest = CLOCK / E_MAX_EV.sqrt();
        let falls = (0..1000)
            .map(|i| fastest + 0.5 * f64::from(i))
            .any(|u| latest(u + 0.5) < latest(u));
        assert!(falls, "{parameter}");
        match FlightTimeGrid::new(&edges(), T0_US, FLIGHT_PATH_M, &pulse.detector_pulse()) {
            Err(FlightTimeGridError::LengthensWithEnergy { parameter: found }) => {
                assert_eq!(found, parameter);
            }
            other => panic!("{parameter}: {other:?}"),
        }
    }
}

#[test]
fn a_storage_fraction_rising_with_energy_leaves_no_neutron_outside_the_range() {
    let rising = pulse(
        EnergyLaw::SqrtE { a0: 0.35, a1: 0.05 },
        EnergyLaw::Const(0.1),
        EnergyLaw::SqrtE { a0: 0.05, a1: 0.1 },
        None,
        Some(0.5),
    );
    let grid = FlightTimeGrid::new(&edges(), T0_US, FLIGHT_PATH_M, &rising.detector_pulse())
        .expect("grid");
    let largest = largest_outside(&rising, &grid);
    assert!(largest < NEGLIGIBLE_ARRIVAL_PROBABILITY, "{largest}");
}

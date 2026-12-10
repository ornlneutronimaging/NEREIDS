use std::cell::RefCell;
use std::collections::HashMap;
use std::ops::Range;
use std::sync::{Arc, LazyLock, Mutex};

use ndarray::{Array2, Array3, s};
use nereids_endf::parser::{parse_endf_file2, parse_resonance_covariance};
use nereids_endf::resonance::test_support::{synthetic_isotope, synthetic_isotope_multi};
use nereids_endf::resonance::{ResonanceCovariance, ResonanceData};
use nereids_endf::retrieval::EndfLibrary;
use nereids_fitting::lm::FlatMatrix;
use nereids_fitting::poisson::{Prior, Unbounded, half_deviance};
use nereids_fitting::statistics::{self, Consistency};
use nereids_physics::continuous_doppler::{Channel, SUPPORT_X, broaden_channel};
use nereids_physics::doppler::DopplerParams;
use nereids_physics::flight_time_grid::{FlightTimeGrid, MAX_POINTS};
use nereids_physics::ikeda_carpenter::{
    EnergyLaw, IkedaCarpenter, IkedaCarpenterParams, SynthesisGrid, ic_pulse,
};
use nereids_physics::lattice_doppler::{PhononSpectrum, broaden_in_lattice};
use nereids_physics::resolution::{ResolutionFunction, TOF_FACTOR};
use nereids_physics::transmission::broadened_cross_sections;
use nereids_pipeline::beam::BeamSpline;
use nereids_pipeline::counts_fit::{
    CountsFit, EnvironmentScatter, ExcludedRange, Filter, Material, Measurement,
    NEGLIGIBLE_PREDICTION, NO_TIME_BACKGROUND, Region, RegionFit, RoomBackground, ScatterSource,
    Spread, Value, expected_counts, fit_counts, fit_counts_with_beam_at_most,
};
use nereids_pipeline::counts_map::{
    CountsMap, MapFirstHit, MapMeasurement, MapProgress, Patch, Sweep, fit_map, fit_map_as_started,
    fit_map_reporting, region_live,
};
use nereids_pipeline::error::PipelineError;
use nereids_pipeline::first_hit::{FirstHit, Shutter};
use nereids_pipeline::open_beam::{BOUND, Calibration, LadderEnd, Pulse, fit_open_beam};
use nereids_pipeline::pulse_calibration::{Provenance, PulseCalibration};
use nereids_pipeline::reference::Instrument;
use rand::SeedableRng;
use rand_chacha::ChaCha12Rng;
use rand_distr::{Distribution, Normal, Poisson};

const FLIGHT_PATH_M: f64 = 25.0;
const T0_US: f64 = 3.0;
const CLOCK: f64 = TOF_FACTOR * FLIGHT_PATH_M;
const TEMPERATURE_K: f64 = 300.0;
const CHARGE_RATIO: f64 = 1.2;
const THIN: f64 = 7.687e-4;
const SATURATED: f64 = 3.844e-2;
const TERMS: [f64; 4] = [0.93, 0.05, 0.5, 0.01];
const T0_STEP_US: f64 = 3e-3;
const PATH_STEP_M: f64 = 1e-4;

struct Setup {
    edges: Vec<f64>,
    pulse: Arc<IkedaCarpenter>,
    energy_range_ev: (f64, f64),
    simulator_step_us: f64,
    t0_us: f64,
    flight_path_m: f64,
}

fn pulse(r: f64, e_max_ev: f64) -> Arc<IkedaCarpenter> {
    Arc::new(
        IkedaCarpenter::new(
            IkedaCarpenterParams {
                alpha: EnergyLaw::SqrtE { a0: 0.35, a1: 0.05 },
                beta: EnergyLaw::Const(0.25),
                r: EnergyLaw::Const(r),
                burst_sigma_us: None,
                channel_fwhm_us: None,
                detector_tail: None,
            },
            FLIGHT_PATH_M,
            &SynthesisGrid {
                e_min_ev: 1.0,
                e_max_ev,
                n_energies: 32,
                n_tau: 256,
            },
        )
        .expect("valid IC model"),
    )
}

fn standard() -> Setup {
    Setup {
        edges: (350..=470).map(f64::from).collect(),
        pulse: pulse(0.15, 200.0),
        energy_range_ev: (10.0, 50.0),
        simulator_step_us: 1.0 / 32.0,
        t0_us: T0_US,
        flight_path_m: FLIGHT_PATH_M,
    }
}

fn hafnium_like(energy_ev: f64) -> ResonanceData {
    synthetic_isotope(72, 180, energy_ev, 0.01, 0.06)
}

fn beam(level: f64) -> impl Fn(f64) -> f64 {
    move |u: f64| {
        let x = (u / 400.0).ln();
        level * (0.5 * x - 2.0 * x * x).exp()
    }
}

fn expected(
    setup: &Setup,
    beam: &dyn Fn(f64) -> f64,
    sample: &[(ResonanceData, f64)],
) -> (Vec<f64>, Vec<f64>) {
    expected_at(setup, beam, sample, TEMPERATURE_K)
}

fn expected_at(
    setup: &Setup,
    beam: &dyn Fn(f64) -> f64,
    sample: &[(ResonanceData, f64)],
    temperature_k: f64,
) -> (Vec<f64>, Vec<f64>) {
    (
        run(setup, 1.0, beam, &[], temperature_k),
        run(setup, CHARGE_RATIO, beam, sample, temperature_k),
    )
}

fn run(
    setup: &Setup,
    scale: f64,
    beam: &dyn Fn(f64) -> f64,
    sample: &[(ResonanceData, f64)],
    temperature_k: f64,
) -> Vec<f64> {
    let isotopes: Vec<ResonanceData> = sample.iter().map(|(data, _)| data.clone()).collect();
    run_through(setup, scale, beam, &|energies: &[f64]| {
        let sigma = cross_sections(energies, &isotopes, temperature_k);
        (0..energies.len())
            .map(|j| {
                let depth: f64 = sample.iter().zip(&sigma).map(|((_, n), s)| n * s[j]).sum();
                (-depth).exp()
            })
            .collect()
    })
}

fn run_through(
    setup: &Setup,
    scale: f64,
    beam: &dyn Fn(f64) -> f64,
    transmission: &dyn Fn(&[f64]) -> Vec<f64>,
) -> Vec<f64> {
    let instrument = Instrument {
        time_edges_us: setup.edges.clone(),
        flight_path_m: setup.flight_path_m,
        t0_us: setup.t0_us,
        resolution: ResolutionFunction::IkedaCarpenter(Arc::clone(&setup.pulse)),
    };
    let clock = TOF_FACTOR * setup.flight_path_m;
    let per_ev = |e: f64| {
        let u = clock / e.sqrt();
        beam(u) * u / (2.0 * e)
    };
    instrument
        .expected_counts(
            &|e| scale * per_ev(e),
            transmission,
            setup.energy_range_ev,
            setup.simulator_step_us,
        )
        .counts
}

fn cross_sections(energies: &[f64], isotopes: &[ResonanceData], kelvin: f64) -> Vec<Vec<f64>> {
    thread_local! {
        static COMPUTED: RefCell<HashMap<String, Vec<Vec<f64>>>> = RefCell::default();
    }
    let grid = (energies.len(), energies.first(), energies.last());
    let key = format!("{kelvin:?} {grid:?} {isotopes:?}");
    if let Some(sigma) = COMPUTED.with_borrow(|computed| computed.get(&key).cloned()) {
        return sigma;
    }
    let sigma =
        broadened_cross_sections(energies, isotopes, kelvin, None, None).expect("cross sections");
    COMPUTED.with_borrow_mut(|computed| computed.insert(key, sigma.clone()));
    sigma
}

fn with_background(
    setup: &Setup,
    beam: &dyn Fn(f64) -> f64,
    sample: &[(ResonanceData, f64)],
    temperature_k: f64,
    [a, b0, b1, b2]: [f64; 4],
) -> (Vec<f64>, Vec<f64>) {
    let (open, transmitted) = expected_at(setup, beam, sample, temperature_k);
    let clock = TOF_FACTOR * setup.flight_path_m;
    let scattered = |u: f64| a * beam(u) * (b0 + b1 * u / clock + b2 * clock / u);
    let scattered = run(setup, CHARGE_RATIO, &scattered, &[], temperature_k);
    let sample = transmitted.iter().zip(&scattered).map(|(t, b)| a * t + b);
    (open, sample.collect())
}

fn padded([b0, b1, b2]: [Value; 3]) -> [Value; 5] {
    [b0, b1, b2, Value::Known(0.0), Value::Known(0.0)]
}

fn rounded(counts: &[f64]) -> Vec<f64> {
    counts.iter().map(|c| c.round()).collect()
}

fn recorded(
    setup: &Setup,
    (open, sample): (Vec<f64>, Vec<f64>),
    isotopes: &[(ResonanceData, f64)],
) -> Measurement {
    let live = |mu: &[f64]| -> Vec<f64> {
        let most = mu.iter().fold(0.0_f64, |m, &c| m.max(c));
        mu.iter().map(|c| 1.0 / (1.0 + 0.25 * c / most)).collect()
    };
    let (open_live, sample_live) = (live(&open), live(&sample));
    let times =
        |mu: &[f64], live: &[f64]| mu.iter().zip(live).map(|(c, l)| (l * c).round()).collect();
    let counts = (times(&open, &open_live), times(&sample, &sample_live));
    let mut m = measurement(setup, counts, isotopes);
    m.regions[0].open_live = Some(open_live);
    m.regions[0].sample_live = Some(sample_live);
    m
}

fn known(pulse: &IkedaCarpenter) -> Pulse {
    let coefficients = |law: &EnergyLaw| match *law {
        EnergyLaw::SqrtE { a0, a1 } => [a0, a1, 0.5],
        EnergyLaw::PowerE { a0, a1, exponent } => [a0, a1, exponent],
        EnergyLaw::Const(c) => [0.0, c, 0.5],
        ref other => panic!("{other:?} is not a power law"),
    };
    let (params, detector) = (pulse.params(), pulse.detector_pulse());
    let [alpha, beta] = [&params.alpha, &params.beta].map(coefficients);
    Pulse {
        alpha: [alpha[0], alpha[1]].map(Value::Known),
        beta: [beta[0], beta[1]].map(Value::Known),
        exponents: [alpha[2], beta[2]].map(Value::Known),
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

fn calibration(setup: &Setup) -> Calibration {
    Calibration {
        t0_us: Value::Known(setup.t0_us),
        flight_path_m: Value::Known(setup.flight_path_m),
        pulse: known(&setup.pulse),
    }
}

fn measurement(
    setup: &Setup,
    (open, sample): (Vec<f64>, Vec<f64>),
    isotopes: &[(ResonanceData, f64)],
) -> Measurement {
    Measurement {
        time_edges_us: setup.edges.clone(),
        charge_ratio: CHARGE_RATIO,
        normalization: Value::Known(1.0),
        time_background: NO_TIME_BACKGROUND,
        room_background: None,
        spread: None,
        environment_scatter: None,
        filter: None,
        regions: vec![Region {
            open_counts: open,
            sample_counts: sample,
            first_hit: [None, None],
            open_live: None,
            sample_live: None,
            background: [Value::Known(0.0); 5],
            pixels: 1.0,
            gamma_transmission: Value::Known(1.0),
            capture_gammas: Value::Known(0.0),
            in_scatter: Value::Known(0.0),
            timing_offset_us: Value::Known(0.0),
            material: Some(Material {
                covariances: Vec::new(),
                library: EndfLibrary::EndfB8_0,
                excluded_ranges: Vec::new(),
                isotopes: isotopes
                    .iter()
                    .map(|(d, n)| (d.clone(), Value::Fitted(*n)))
                    .collect(),
                temperature_k: Value::Known(TEMPERATURE_K),
                thickness_variance: Value::Known(0.0),
                lattice: None,
            }),
        }],
    }
}

trait OneMaterial {
    fn material_mut(&mut self) -> &mut Material;
}

impl OneMaterial for Measurement {
    fn material_mut(&mut self) -> &mut Material {
        self.regions[0].material.as_mut().expect("a material")
    }
}

trait OneTemperature {
    fn temperature(&self) -> f64;
}

impl OneTemperature for CountsFit {
    fn temperature(&self) -> f64 {
        self.regions[0].temperature_k.expect("a material")
    }
}

fn fitted_from(mut measurement: Measurement, start_k: f64) -> Measurement {
    measurement.material_mut().temperature_k = Value::Fitted(start_k);
    measurement
}

fn error_bar(fit: &CountsFit, i: usize) -> f64 {
    fit.covariance
        .as_ref()
        .expect("covariance")
        .get(i, i)
        .sqrt()
}

fn time_background(edges: &[f64], [c, a, tau, d]: [f64; 4]) -> Vec<f64> {
    let span = edges[edges.len() - 1] - edges[0];
    let rate = |t: f64| c + d * (t - edges[0]) / span + a * (-(t - edges[0]) / tau).exp();
    let steps = 64;
    edges
        .windows(2)
        .map(|w| {
            let h = (w[1] - w[0]) / f64::from(steps);
            (0..steps)
                .map(|i| w[0] + h * f64::from(i))
                .map(|t| h / 6.0 * (rate(t) + 4.0 * rate(t + 0.5 * h) + rate(t + h)))
                .sum()
        })
        .collect()
}

#[test]
fn the_time_background_is_in_both_runs_of_every_region_by_its_pixels_and_gamma_transmission() {
    {
        let setup = standard();
        let numbers = [2000.0, 30000.0, 10.0, -300.0];
        let span = setup.edges[setup.edges.len() - 1] - setup.edges[0];
        let (a, pixels, gammas) = (0.93, [4.0, 9.0], [0.8, 0.6]);
        let lines: Vec<(ResonanceData, f64)> = [(72, 180, 16.0), (74, 182, 20.0), (76, 186, 25.0)]
            .map(|(z, n, e)| (synthetic_isotope(z, n, e, 0.01, 0.06), SATURATED))
            .to_vec();
        let simulated = |numbers: [f64; 4], dip: f64| -> Vec<[(Vec<f64>, Vec<f64>); 2]> {
            let per_pixel = time_background(&setup.edges, numbers);
            (0..2)
                .map(|r| {
                    let sample = if r == 0 { lines.as_slice() } else { &[] };
                    let smooth = beam([1.0e6, 2.0e6][r]);
                    let shape =
                        |u: f64| smooth(u) * (1.0 - dip * (-(u - 407.0).powi(2) / 578.0).exp());
                    let (open, transmitted) = expected(&setup, &shape, sample);
                    let term = |scale: f64| per_pixel.iter().map(move |g| scale * pixels[r] * g);
                    let open: Vec<f64> = open.iter().zip(term(1.0)).map(|(o, g)| o + g).collect();
                    let sample: Vec<f64> = transmitted
                        .iter()
                        .zip(term(CHARGE_RATIO * a * gammas[r]))
                        .map(|(t, g)| a * t + g)
                        .collect();
                    [open, sample].map(|mu| {
                        let most = mu.iter().fold(0.0_f64, |m, &c| m.max(c));
                        let live: Vec<f64> =
                            mu.iter().map(|c| 1.0 / (1.0 + 0.25 * c / most)).collect();
                        (mu.iter().zip(&live).map(|(c, l)| l * c).collect(), live)
                    })
                })
                .collect()
        };
        let runs = simulated(numbers, 0.0);
        let measurement = |runs: &[[(Vec<f64>, Vec<f64>); 2]],
                           numbers: [Value; 4],
                           gamma: Value,
                           sample: fn(f64) -> Value| Measurement {
            time_edges_us: setup.edges.clone(),
            charge_ratio: CHARGE_RATIO,
            normalization: sample(a),
            time_background: numbers,
            room_background: None,
            spread: None,
            environment_scatter: None,
            filter: None,
            regions: (0..2)
                .map(|r| Region {
                    open_counts: rounded(&runs[r][0].0),
                    sample_counts: rounded(&runs[r][1].0),
                    first_hit: [None, None],
                    open_live: Some(runs[r][0].1.clone()),
                    sample_live: Some(runs[r][1].1.clone()),
                    background: padded([
                        if r == 0 {
                            sample(0.0)
                        } else {
                            Value::Known(0.0)
                        },
                        Value::Known(0.0),
                        Value::Known(0.0),
                    ]),
                    pixels: pixels[r],
                    gamma_transmission: if r == 0 {
                        gamma
                    } else {
                        Value::Known(gammas[1])
                    },
                    capture_gammas: Value::Known(0.0),
                    in_scatter: Value::Known(0.0),
                    timing_offset_us: Value::Known(0.0),
                    material: (r == 0).then(|| Material {
                        covariances: Vec::new(),
                        library: EndfLibrary::EndfB8_0,
                        excluded_ranges: Vec::new(),
                        isotopes: lines.iter().map(|(d, n)| (d.clone(), sample(*n))).collect(),
                        temperature_k: sample(TEMPERATURE_K),
                        thickness_variance: Value::Known(0.0),
                        lattice: None,
                    }),
                })
                .collect(),
        };
        let known = measurement(
            &runs,
            numbers.map(Value::Known),
            Value::Known(gammas[0]),
            Value::Known,
        );
        let fit = fit_counts(&known, &calibration(&setup)).expect("fit");
        assert!(fit.converged);
        for (r, region) in fit.regions.iter().enumerate() {
            assert_eq!(region.beam.intervals(), 1, "region {r}");
            assert_eq!(region.overdispersion[0], Some(1.0), "region {r}");
            for (run, (mu, _)) in region.predicted.iter().zip(&runs[r]) {
                let spread: f64 = run.iter().zip(mu).map(|(p, m)| (p - m).powi(2) / m).sum();
                assert!(spread <= BOUND, "region {r}: {spread}");
            }
        }

        let dipped = simulated(numbers, 0.6);
        for (runs, dip, within) in [(&runs, false, BOUND.sqrt()), (&dipped, true, 1.0)] {
            let free = measurement(
                runs,
                std::array::from_fn(|i| match i {
                    2 => Value::Within {
                        start: 0.7 * numbers[2],
                        lower: 1.0,
                        upper: 0.5 * span,
                    },
                    _ => Value::Fitted([0.5, 2.0, 0.7, 0.5][i] * numbers[i]),
                }),
                Value::Fitted(0.5),
                |x| Value::Fitted(1.1 * x),
            );
            let fit = fit_counts(&free, &calibration(&setup)).expect("fit");
            assert!(fit.converged);
            for region in &fit.regions {
                assert_eq!(region.beam.intervals() > 1, dip);
                assert_eq!(region.overdispersion[0], Some(1.0));
            }
            if dip {
                // A cap of 3 admits the ladder's rungs of 1 and 2 intervals only.
                let capped = fit_counts_with_beam_at_most(&free, &calibration(&setup), 3);
                let capped = capped.expect("fit");
                assert!(capped.converged);
                for (region, uncapped) in capped.regions.iter().zip(&fit.regions) {
                    assert!(uncapped.beam.intervals() > 3);
                    assert_eq!(region.beam.intervals(), 2);
                    let end = LadderEnd::AtMost { intervals: 3 };
                    assert!(region.beam_ladder_end == end && !end.is_early());
                    assert_ne!(uncapped.beam_ladder_end, end);
                }
            }
            let sample = &fit.regions[0];
            let estimates = sample.densities.iter().chain(&sample.temperature_k).chain(
                [
                    &fit.normalization,
                    &sample.background[0],
                    &sample.gamma_transmission,
                ]
                .into_iter()
                .chain(&fit.time_background),
            );
            let truths = lines
                .iter()
                .map(|(_, n)| *n)
                .chain([TEMPERATURE_K, a, 0.0, gammas[0]])
                .chain(numbers);
            for (i, (x, t)) in estimates.zip(truths).enumerate() {
                let pull = (x - t) / error_bar(&fit, i);
                assert!(pull.abs() <= within, "{dip} {i}: {x} vs {t}, pull {pull}");
            }
        }

        let no_tail = simulated([numbers[0], 0.0, numbers[2], numbers[3]], 0.0);
        let fits = [
            [numbers[0], 0.0, numbers[2], numbers[3]],
            [numbers[0], 10.0 * numbers[1], 40.0, numbers[3]],
        ]
        .map(|start| {
            let m = measurement(
                &no_tail,
                std::array::from_fn(|i| match i {
                    2 => Value::Within {
                        start: start[2],
                        lower: 1.0,
                        upper: 0.5 * span,
                    },
                    _ => Value::Fitted(start[i]),
                }),
                Value::Known(gammas[0]),
                |x| Value::Fitted(1.1 * x),
            );
            let fit = fit_counts(&m, &calibration(&setup)).expect("fit");
            assert!(fit.converged);
            for region in &fit.regions {
                // A start with a tail the counts lack may end on a richer beam.
                if start[1] == 0.0 {
                    assert_eq!(region.beam.intervals(), 1);
                }
                assert_eq!(region.overdispersion[0], Some(1.0));
            }
            let sample = &fit.regions[0];
            let values: Vec<f64> = sample
                .densities
                .iter()
                .chain(&sample.temperature_k)
                .copied()
                .collect();
            (
                values,
                (0..4).map(|i| error_bar(&fit, i)).collect::<Vec<f64>>(),
            )
        });
        let [(near, sd), (far, _)] = &fits;
        for (i, (x, y)) in near.iter().zip(far).enumerate() {
            assert!((x - y).abs() <= BOUND.sqrt() * sd[i], "{i}: {x} vs {y}");
        }

        let mut empty = known.clone();
        empty.regions[1].pixels = 0.0;
        let refused = [
            ([-1.0, 0.0, 1.0, 0.0], 1.0),
            ([0.0, -1.0, 1.0, 0.0], 1.0),
            ([0.0, 0.0, 0.0, 0.0], 1.0),
            ([f64::NAN, 0.0, 1.0, 0.0], 1.0),
            ([0.0, 0.0, 1.0, f64::NAN], 1.0),
            (numbers, 1.5),
        ]
        .map(|(bad, gamma)| {
            measurement(
                &runs,
                bad.map(Value::Known),
                Value::Known(gamma),
                Value::Known,
            )
        });
        for m in refused.iter().chain([&empty]) {
            assert!(matches!(
                fit_counts(m, &calibration(&setup)),
                Err(PipelineError::InvalidParameter(_))
            ));
        }
        let slow = measurement(
            &runs,
            numbers.map(Value::Fitted),
            Value::Known(gammas[0]),
            Value::Known,
        );
        assert!(matches!(
            fit_counts(&slow, &calibration(&setup)),
            Err(PipelineError::InvalidParameter(message)) if message.contains("trade")
        ));
    }
    {
        let setup = standard();
        let [a, tau] = [3.0e4, 10.0];
        let sample = [(hafnium_like(20.0), 5.0e-3)];
        let background = time_background(&setup.edges, [0.0, a, tau, 0.0]);
        let plus = |counts: &[f64], scale: f64| -> Vec<f64> {
            let counts = counts.iter().zip(&background);
            counts.map(|(n, g)| (n + scale * g).round()).collect()
        };
        let (open, transmitted) = expected(&setup, &beam(1.0e5), &sample);
        let runs = (plus(&open, 1.0), plus(&transmitted, CHARGE_RATIO));
        let mut m = measurement(&setup, runs, &sample);
        m.normalization = Value::Fitted(1.3);
        m.time_background = [
            Value::Known(0.0),
            Value::Fitted(1.0e3),
            Value::Fitted(10.0 * tau),
            Value::Known(0.0),
        ];
        let fit = fit_counts(&m, &calibration(&setup)).expect("fit");
        assert_eq!(fit.unconverged, None);
        let truths = [sample[0].1, 1.0, a, tau];
        let fitted = [
            fit.regions[0].densities[0],
            fit.normalization,
            fit.time_background[1],
            fit.time_background[2],
        ];
        for (i, (x, t)) in fitted.into_iter().zip(truths).enumerate() {
            let pull = (x - t) / error_bar(&fit, i);
            assert!(pull.abs() <= BOUND.sqrt(), "{i}: {x} vs {t}, pull {pull}");
        }
    }
}

#[test]
fn densities_normalization_and_background_are_recovered_and_follow_a_density_on_its_bound() {
    let setup = standard();
    for (truth, b2) in [
        (THIN, Value::Known(TERMS[3])),
        (SATURATED, Value::Fitted(0.0)),
    ] {
        let isotope = hafnium_like(20.0);
        let sample = [(isotope.clone(), truth)];
        let counts = with_background(&setup, &beam(1.0e6), &sample, TEMPERATURE_K, TERMS);
        let fit = |(density, a, b0, b1): (Value, f64, f64, f64)| {
            let mut m = recorded(&setup, counts.clone(), &sample);
            m.material_mut().isotopes[0].1 = density;
            m.normalization = Value::Fitted(a);
            m.regions[0].background = padded([Value::Fitted(b0), Value::Fitted(b1), b2]);
            let fit = fit_counts(&m, &calibration(&setup)).expect("fit");
            assert!(fit.converged, "{truth} from {density:?}");
            assert_eq!(
                fit.regions[0].overdispersion,
                [Some(1.0); 2],
                "{truth} from {density:?}"
            );
            fit
        };
        let estimates = |fit: &CountsFit| {
            [
                fit.regions[0].densities[0],
                fit.normalization,
                fit.regions[0].background[0],
                fit.regions[0].background[1],
                fit.regions[0].background[2],
            ]
        };
        let starts = [
            (Value::Fitted(0.5 * truth), 1.0, 0.02, 0.2),
            (Value::Fitted(2.0 * truth), 0.85, 0.12, 0.8),
        ];
        let free = starts.map(fit);
        for fit in &free {
            assert!(!fit.on_bound.contains(&true), "{truth}");
            let pulls: Vec<f64> = estimates(fit)
                .iter()
                .zip([truth, TERMS[0], TERMS[1], TERMS[2], TERMS[3]])
                .take(fit.on_bound.len())
                .enumerate()
                .map(|(i, (x, t))| (x - t) / error_bar(fit, i))
                .collect();
            assert!(
                pulls.iter().all(|p| p.abs() <= BOUND.sqrt()),
                "{truth}: {pulls:?}"
            );
        }

        let free = &free[0];
        let upper = truth - 3.0 * error_bar(free, 0);
        let density = Value::Within {
            start: 0.5 * truth,
            lower: 0.25 * truth,
            upper,
        };
        let bounded = fit((density, 1.0, 0.02, 0.2));
        assert_eq!(bounded.regions[0].densities[0], upper, "{truth}");
        assert!(bounded.on_bound[0], "{truth}");
        assert!(!bounded.on_bound[1..].contains(&true), "{truth}");
        let mut carrying = recorded(&setup, counts.clone(), &sample);
        carrying.material_mut().isotopes[0].1 = density;
        carrying.material_mut().covariances = vec![(0, synthetic_covariance(&isotope, 0.01))];
        carrying.normalization = Value::Fitted(1.0);
        carrying.regions[0].background = padded([Value::Fitted(0.02), Value::Fitted(0.2), b2]);
        let carried = fit_counts(&carrying, &calibration(&setup)).expect("fit");
        let carried = carried.covariance.expect("covariance");
        for i in 0..free.on_bound.len() {
            assert_eq!(carried.get(i, i).is_nan(), i == 0, "{truth} {i}");
        }
        let covariance = free.covariance.as_ref().expect("covariance");
        let (x, x_free) = (estimates(&bounded), estimates(free));
        for i in 1..free.on_bound.len() {
            let regression = covariance.get(i, 0) / covariance.get(0, 0);
            let conditional = x_free[i] + regression * (upper - x_free[0]);
            let pull = (x[i] - conditional) / error_bar(free, i);
            assert!(pull.abs() <= BOUND.sqrt(), "{truth} {i}: {pull}");
        }
    }
}

#[test]
fn an_empty_area_with_a_known_background_adds_its_counts_information_on_the_normalization() {
    let setup = standard();
    let (hot, other) = (
        hafnium_like(20.0),
        synthetic_isotope(74, 182, 20.3, 0.01, 0.06),
    );
    let terms = [TERMS, [TERMS[0], 0.08, 0.0, 0.0], [TERMS[0], 0.0, 0.0, 0.0]];
    let counts = [
        with_background(
            &setup,
            &beam(1.0e6),
            &[(hot.clone(), THIN)],
            1500.0,
            terms[0],
        ),
        with_background(
            &setup,
            &beam(1.5e6),
            &[(other.clone(), 2.0 * THIN)],
            TEMPERATURE_K,
            terms[1],
        ),
        with_background(&setup, &beam(2.0e6), &[], TEMPERATURE_K, terms[2]),
    ];
    let region = |r: usize, material: Option<Material>, background: [Value; 5]| Region {
        background,
        material,
        ..recorded(&setup, counts[r].clone(), &[]).regions.remove(0)
    };
    let regions = [
        region(
            0,
            Some(Material {
                covariances: Vec::new(),
                library: EndfLibrary::EndfB8_0,
                excluded_ranges: Vec::new(),
                isotopes: vec![(hot, Value::Fitted(0.5 * THIN))],
                temperature_k: Value::Fitted(1000.0),
                thickness_variance: Value::Known(0.0),
                lattice: None,
            }),
            padded([
                Value::Fitted(0.02),
                Value::Fitted(0.2),
                Value::Known(TERMS[3]),
            ]),
        ),
        region(
            1,
            Some(Material {
                covariances: Vec::new(),
                library: EndfLibrary::EndfB8_0,
                excluded_ranges: Vec::new(),
                isotopes: vec![(
                    other,
                    Value::Measured {
                        value: 2.0 * THIN,
                        sd: 0.1 * THIN,
                    },
                )],
                temperature_k: Value::Fitted(400.0),
                thickness_variance: Value::Known(0.0),
                lattice: None,
            }),
            padded([Value::Fitted(0.02), Value::Known(0.0), Value::Known(0.0)]),
        ),
        Region {
            open_counts: rounded(&counts[2].0),
            sample_counts: rounded(&counts[2].1),
            first_hit: [None, None],
            open_live: None,
            sample_live: None,
            background: [Value::Known(0.0); 5],
            pixels: 1.0,
            gamma_transmission: Value::Known(1.0),
            capture_gammas: Value::Known(0.0),
            in_scatter: Value::Known(0.0),
            timing_offset_us: Value::Known(0.0),
            material: None,
        },
    ];
    let fit = |regions: &[Region]| {
        let m = Measurement {
            time_edges_us: setup.edges.clone(),
            charge_ratio: CHARGE_RATIO,
            normalization: Value::Fitted(1.0),
            time_background: NO_TIME_BACKGROUND,
            room_background: None,
            spread: None,
            environment_scatter: None,
            filter: None,
            regions: regions.to_vec(),
        };
        let fit = fit_counts(&m, &calibration(&setup)).expect("fit");
        assert!(fit.converged);
        assert!(
            fit.regions
                .iter()
                .all(|r| r.overdispersion == [Some(1.0); 2])
        );
        let truth = [
            THIN,
            1500.0,
            2.0 * THIN,
            TEMPERATURE_K,
            TERMS[0],
            0.05,
            0.5,
            0.08,
        ];
        let estimates = [
            fit.regions[0].densities[0],
            fit.regions[0].temperature_k.expect("a material"),
            fit.regions[1].densities[0],
            fit.regions[1].temperature_k.expect("a material"),
            fit.normalization,
            fit.regions[0].background[0],
            fit.regions[0].background[1],
            fit.regions[1].background[0],
        ];
        let pulls: Vec<f64> = estimates
            .iter()
            .zip(truth)
            .enumerate()
            .map(|(i, (x, t))| (x - t) / error_bar(&fit, i))
            .collect();
        assert!(pulls.iter().all(|p| p.abs() <= BOUND.sqrt()), "{pulls:?}");
        fit
    };
    let (with, without) = (fit(&regions), fit(&regions[..2]));
    let variance = |fit: &CountsFit| fit.covariance.as_ref().expect("covariance").get(4, 4);
    let [n_open, n_sample] = with.regions[2]
        .predicted
        .each_ref()
        .map(|c| c.iter().sum::<f64>());
    let [phi_open, phi_sample] = with.regions[2]
        .overdispersion
        .map(|phi| phi.expect("measured"));
    let a = with.normalization;
    let added = n_open * n_sample / (a * a * (phi_sample * n_open + phi_open * n_sample));
    let gained = 1.0 / variance(&with) - 1.0 / variance(&without);
    assert!(
        (gained - added).abs() <= 1e-2 * added,
        "{gained} vs {added}"
    );
}

#[test]
fn a_map_recovers_each_patch_and_its_covariance_between_patches_is_the_shared_quantities() {
    let setup = Setup {
        pulse: pulse(0.0, 200.0),
        ..standard()
    };
    let isotopes = [
        hafnium_like(20.0),
        synthetic_isotope(74, 182, 24.0, 0.01, 0.06),
    ];
    let truths = [
        ([THIN, THIN], 300.0, 0.05, 1.0e6),
        ([1.5 * THIN, 0.0], 450.0, 0.05, 1.0e6),
        ([SATURATED, THIN], 300.0, 0.0, 2.0e4),
        ([THIN, 2.0 * THIN], 2500.0, 0.05, 1.0e6),
    ];
    let unit: Vec<(Vec<f64>, Vec<f64>)> = truths
        .iter()
        .map(|&(densities, t, b0, level)| {
            let sample: Vec<(ResonanceData, f64)> =
                isotopes.iter().cloned().zip(densities).collect();
            let terms = [TERMS[0], b0, 0.0, 0.0];
            with_background(&setup, &beam(level), &sample, t, terms)
        })
        .chain([with_background(
            &setup,
            &beam(1.0e6),
            &[],
            TEMPERATURE_K,
            [TERMS[0], 0.0, 0.0, 0.0],
        )])
        .collect();
    let bins = setup.edges.len() - 1;
    let most = unit[4].0.iter().fold(0.0_f64, |m, &c| m.max(c));
    // Each patch column loses a different share, so one vector per run cannot fit them all.
    let live = Array3::from_shape_fn((bins, 3, 12), |(k, _, x)| {
        1.0 / (1.0 + (0.1 + 0.08 * (x / 2) as f64) * unit[4].0[k] / most)
    });
    let (hot, broken) = ((0, 2), (1, 7));
    let cube = |run: usize| {
        Array3::from_shape_fn((bins, 3, 12), |(k, y, x)| {
            if y < 2 && x >= 10 {
                return 0.0;
            }
            let (open, sample) = &unit[if y == 2 { 4 } else { x / 2 }];
            let level = [1.0, 1.3, 0.8, 1.1][2 * (y % 2) + x % 2];
            let count = (live[[k, y, x]] * level * [open, sample][run][k]).round();
            match (y, x) {
                pixel if pixel == hot => 100.0 * count,
                pixel if pixel == broken => f64::NAN,
                _ => count,
            }
        })
    };
    let counts = [cube(0), cube(1)];
    let excluded = Array2::from_shape_fn((3, 12), |pixel| pixel == hot || pixel == broken);
    let behind = Array2::from_shape_fn((3, 12), |(y, x)| y < 2 && x != 9);
    let empty = Array2::from_shape_fn((3, 12), |(y, _)| y == 2);
    let map = MapMeasurement {
        time_edges_us: setup.edges.clone(),
        charge_ratio: CHARGE_RATIO,
        normalization: Value::Measured {
            value: TERMS[0],
            sd: 4.0e-5,
        },
        time_background: NO_TIME_BACKGROUND,
        room_background: None,
        open_counts: counts[0].view(),
        sample_counts: counts[1].view(),
        first_hit: [None, None],
        open_live: Some(live.view()),
        sample_live: Some(live.view()),
        excluded: excluded.view(),
        sample: behind.view(),
        empty: empty.view(),
        binning: 2,
        material: Material {
            covariances: Vec::new(),
            library: EndfLibrary::EndfB8_0,
            excluded_ranges: Vec::new(),
            isotopes: isotopes
                .iter()
                .map(|data| (data.clone(), Value::Fitted(THIN)))
                .collect(),
            temperature_k: Value::Within {
                start: 400.0,
                lower: 100.0,
                upper: 2000.0,
            },
            thickness_variance: Value::Known(0.0),
            lattice: None,
        },
        background: padded([
            Value::Within {
                start: 0.02,
                lower: 0.0,
                upper: f64::INFINITY,
            },
            Value::Known(0.0),
            Value::Known(0.0),
        ]),
        gamma_transmission: Value::Known(1.0),
        capture_gammas: Value::Known(0.0),
        in_scatter: Value::Known(0.0),
        empty_background: [Value::Known(0.0); 5],
    };
    let mut shared = calibration(&setup);
    shared.t0_us = Value::Within {
        start: T0_US,
        lower: T0_US,
        upper: T0_US + 1.0,
    };
    shared.flight_path_m = Value::Fitted(FLIGHT_PATH_M);
    let result = fit_map(&map, &shared).expect("map");
    assert!(result.converged);
    assert!(
        result.grid_spread.is_finite() && result.grid_spread <= result.grid_bound,
        "{} against {}",
        result.grid_spread,
        result.grid_bound
    );
    let kinds = [
        Patch::Sample,
        Patch::Sample,
        Patch::Sample,
        Patch::Sample,
        Patch::Mixed,
        Patch::Sample,
    ];
    assert_eq!(
        result.patches,
        Array2::from_shape_fn((2, 6), |(i, j)| if i == 0 {
            kinds[j]
        } else {
            Patch::Outside
        })
    );
    assert_eq!(
        result.identified,
        Array2::from_shape_fn((2, 6), |(i, j)| i == 0 && j < 3)
    );
    assert!(
        result
            .failed
            .indexed_iter()
            .all(|(patch, reason)| reason.is_some() == (patch == (0, 5)))
    );
    assert!(
        result.failed[[0, 5]]
            .as_deref()
            .is_some_and(|reason| reason.contains("has no counts"))
    );
    assert!(result.densities[0][[0, 4]].is_nan());
    assert_eq!(result.shared, ["normalization", "t0", "flight path"]);

    let shared_covariance = result.shared_covariance.as_ref().expect("covariance");
    let shared_sd = |s: usize| shared_covariance.get(s, s).sqrt();
    assert_eq!(result.t0_us, T0_US);
    assert!(shared_sd(1).is_nan());
    let mut pulls = vec![(result.flight_path_m - FLIGHT_PATH_M) / shared_sd(2)];
    let fits: Vec<&RegionFit> = (0..4)
        .map(|j| result.fits[[0, j]].as_ref().expect("a fit"))
        .collect();
    for (j, &(densities, t, _, _)) in truths.iter().enumerate() {
        let patch = result.covariances.covariance[[0, j]]
            .as_ref()
            .expect("covariance");
        let sd = |q: usize| patch.get(q, q).sqrt().to_bits();
        for (m, n) in densities.into_iter().enumerate() {
            let (density, error) = (result.densities[m][[0, j]], result.density_sd[m][[0, j]]);
            assert_eq!(error.to_bits(), sd(m));
            if n == 0.0 {
                assert_eq!(density, 0.0);
            } else if j < 3 {
                pulls.push((density - n) / error);
            }
        }
        let error = result.temperature_sd_k[[0, j]];
        assert_eq!(error.to_bits(), sd(2));
        if j < 3 {
            pulls.push((result.temperature_k[[0, j]] - t) / error);
        }
    }
    assert!(pulls.iter().all(|p| p.abs() <= BOUND.sqrt()), "{pulls:?}");
    assert_eq!(result.temperature_k[[0, 3]], 2000.0);

    let term = |y: f64, mu: f64| {
        if y == 0.0 {
            mu
        } else {
            y * (y / mu).ln() + mu - y
        }
    };
    let empty_fit = result.empty.as_ref().expect("empty pixels");
    let phi = |fit: &RegionFit, run: usize| fit.overdispersion[run].expect("measured");
    for (run, map) in result.overdispersion.iter().enumerate() {
        assert!((0..4).all(|j| map[[0, j]] == phi(fits[j], run)));
    }
    let rows = result.residual_rows().collect::<Vec<_>>();
    assert_eq!(rows.len(), 2);
    assert!(rows[1].iter().all(|run| run.iter().all(|d| d.is_nan())));
    let (mut deviance, mut zeros) = (0.0, 0);
    for (run, residuals) in rows[0].iter().enumerate() {
        for (j, fit) in fits.iter().enumerate() {
            for (k, &mu) in fit.predicted[run].iter().enumerate() {
                let y: f64 = (0..2)
                    .flat_map(|y| (2 * j..2 * j + 2).map(move |x| (y, x)))
                    .filter(|&pixel| !excluded[pixel])
                    .map(|(y, x)| counts[run][[k, y, x]])
                    .sum();
                let d = residuals[[k, j]];
                let expected = 2.0 * term(y, mu);
                assert!(
                    (d * d - expected).abs() <= 1e-12 * (y + mu) && d * (y - mu) >= 0.0,
                    "{run} {j} {k}: {d} for {y} counts, {mu} predicted"
                );
                deviance += d * d / (2.0 * phi(fit, run));
                zeros += usize::from(y == 0.0);
            }
        }
        let empty_deviance: f64 = empty_fit.predicted[run]
            .iter()
            .enumerate()
            .map(|(k, &mu)| term(counts[run].slice(s![k, 2, ..]).sum(), mu))
            .sum();
        deviance += empty_deviance / phi(empty_fit, run);
    }
    assert!(zeros > 0);
    assert!(
        (deviance - result.deviance).abs() <= 1e-9 * result.deviance,
        "{deviance} vs {}",
        result.deviance
    );

    let summed = |run: usize, pixels: &dyn Fn(usize, usize) -> bool| -> Vec<f64> {
        (0..bins)
            .map(|k| {
                (0..3)
                    .flat_map(|y| (0..12).map(move |x| (y, x)))
                    .filter(|&(y, x)| !excluded[[y, x]] && pixels(y, x))
                    .map(|(y, x)| counts[run][[k, y, x]])
                    .sum()
            })
            .collect()
    };
    let region = |pixels: &dyn Fn(usize, usize) -> bool, material: Option<Material>, background| {
        let cells: Vec<[usize; 2]> = (0..3)
            .flat_map(|y| (0..12).map(move |x| [y, x]))
            .filter(|&[y, x]| !excluded[[y, x]] && pixels(y, x))
            .collect();
        let live_of = |run: usize| {
            Some(region_live(counts[run].view(), live.view(), &cells).expect("region live"))
        };
        Region {
            open_counts: summed(0, pixels),
            sample_counts: summed(1, pixels),
            first_hit: [None, None],
            open_live: live_of(0),
            sample_live: live_of(1),
            background,
            pixels: 1.0,
            gamma_transmission: Value::Known(1.0),
            capture_gammas: Value::Known(0.0),
            in_scatter: Value::Known(0.0),
            timing_offset_us: Value::Known(0.0),
            material,
        }
    };
    let joint = fit_counts(
        &Measurement {
            time_edges_us: setup.edges.clone(),
            charge_ratio: CHARGE_RATIO,
            normalization: map.normalization,
            time_background: NO_TIME_BACKGROUND,
            room_background: None,
            spread: None,
            environment_scatter: None,
            filter: None,
            regions: (0..4)
                .map(|j| {
                    region(
                        &move |y, x| y < 2 && x / 2 == j,
                        Some(map.material.clone()),
                        map.background,
                    )
                })
                .chain([region(&|y, _| y == 2, None, map.empty_background)])
                .collect(),
        },
        &shared,
    )
    .expect("joint fit");
    assert!(joint.converged);
    let joint_covariance = joint.covariance.as_ref().expect("covariance");
    let joint_sd = |i: usize| joint_covariance.get(i, i).sqrt();
    let (normalization, flight_path) = (12, 18);
    let [Some(map_pulls), Some(joint_pulls)] = [&result.measured_pulls, &joint.measured_pulls]
    else {
        panic!("measured pulls");
    };
    assert!(
        (map_pulls[0] - joint_pulls[0]).abs() <= 1e-3,
        "{map_pulls:?} vs {joint_pulls:?}"
    );
    let mut gaps = vec![
        (result.normalization - joint.normalization) / joint_sd(normalization),
        (result.flight_path_m - joint.flight_path_m) / joint_sd(flight_path),
    ];
    let mut ratios = vec![
        shared_sd(0) / joint_sd(normalization),
        shared_sd(2) / joint_sd(flight_path),
    ];
    for (j, joint_region) in joint.regions[..4].iter().enumerate() {
        for m in 0..2 {
            let error = joint_sd(3 * j + m);
            if error.is_finite() {
                gaps.push((result.densities[m][[0, j]] - joint_region.densities[m]) / error);
                ratios.push(result.density_sd[m][[0, j]] / error);
            }
        }
        let error = joint_sd(3 * j + 2);
        if error.is_finite() {
            gaps.push(
                (result.temperature_k[[0, j]] - joint_region.temperature_k.expect("T")) / error,
            );
            ratios.push(result.temperature_sd_k[[0, j]] / error);
        }
    }
    assert!(gaps.iter().all(|g| g.abs() <= 0.01), "{gaps:?}");
    assert!(ratios.iter().all(|r| (r - 1.0).abs() <= 1e-3), "{ratios:?}");
    let cross = result
        .covariances
        .cross_covariance((0, 0), (0, 1))
        .expect("cross covariance");
    for (a, b) in [(0, 0), (1, 0), (2, 2), (0, 2)] {
        let joint = joint_covariance.get(a, 3 + b);
        assert!(
            (cross.get(a, b) - joint).abs() <= 1e-4 * joint.abs(),
            "{a} {b}: {} vs {joint}",
            cross.get(a, b)
        );
    }

    let cells: Vec<[usize; 2]> = (0..2)
        .flat_map(|y| (0..4).map(move |x| [y, x]))
        .filter(|&[y, x]| !excluded[[y, x]])
        .collect();
    let area_live =
        [0, 1].map(|run| region_live(counts[run].view(), live.view(), &cells).expect("live"));
    let area = |[open_counts, sample_counts]: [Vec<f64>; 2]| {
        let measurement = Measurement {
            time_edges_us: setup.edges.clone(),
            charge_ratio: CHARGE_RATIO,
            normalization: Value::Known(result.normalization),
            time_background: NO_TIME_BACKGROUND,
            room_background: None,
            spread: None,
            environment_scatter: None,
            filter: None,
            regions: vec![Region {
                open_counts,
                sample_counts,
                first_hit: [None, None],
                open_live: Some(area_live[0].clone()),
                sample_live: Some(area_live[1].clone()),
                background: map.background,
                pixels: 1.0,
                gamma_transmission: Value::Known(1.0),
                capture_gammas: Value::Known(0.0),
                in_scatter: Value::Known(0.0),
                timing_offset_us: Value::Known(0.0),
                material: Some(map.material.clone()),
            }],
        };
        let fixed = Calibration {
            t0_us: Value::Known(result.t0_us),
            flight_path_m: Value::Known(result.flight_path_m),
            ..calibration(&setup)
        };
        let fit = fit_counts(&measurement, &fixed).expect("area fit");
        assert!(fit.converged);
        fit
    };
    let measured = [0, 1].map(|run| {
        (0..bins)
            .map(|k| {
                (0..2)
                    .flat_map(|y| (0..4).map(move |x| (y, x)))
                    .filter(|&pixel| !excluded[pixel])
                    .map(|(y, x)| counts[run][[k, y, x]])
                    .sum()
            })
            .collect::<Vec<f64>>()
    });
    let predicted = [0, 1].map(|run| {
        (0..bins)
            .map(|k| (fits[0].predicted[run][k] + fits[1].predicted[run][k]).round())
            .collect::<Vec<f64>>()
    });
    let (one, two) = (area(measured), area(predicted));
    let weights = [0, 1].map(|j| fits[j].predicted[0].iter().sum::<f64>());
    for m in 0..2 {
        let (density, sd) = (one.regions[0].densities[m], error_bar(&one, m));
        let mean = (weights[0] * result.densities[m][[0, 0]]
            + weights[1] * result.densities[m][[0, 1]])
            / (weights[0] + weights[1]);
        assert!((density - two.regions[0].densities[m]).abs() <= BOUND.sqrt() * sd);
        assert!(
            (density - mean).abs() >= 5.0 * sd,
            "{density} vs {mean} ± {sd}"
        );
    }
    let sd = error_bar(&one, 2);
    let mean = (weights[0] * result.temperature_k[[0, 0]]
        + weights[1] * result.temperature_k[[0, 1]])
        / (weights[0] + weights[1]);
    assert!((one.temperature() - two.temperature()).abs() <= BOUND.sqrt() * sd);
    assert!((one.temperature() - mean).abs() >= 5.0 * sd);
}

#[test]
fn a_map_fits_the_time_background_its_patches_share_as_the_joint_fit_does() {
    let setup = Setup {
        pulse: pulse(0.0, 200.0),
        ..standard()
    };
    let isotope = hafnium_like(20.0);
    let (a, gamma, numbers) = (TERMS[0], 0.7, [1.25e4, 5.0e4, 10.0, -1.5e3]);
    let per_pixel = time_background(&setup.edges, numbers);
    let (open, transmitted) = expected(&setup, &beam(2.5e5), &[(isotope.clone(), THIN)]);
    let bins = setup.edges.len() - 1;
    let cube = |run: usize| {
        Array3::from_shape_fn((bins, 3, 4), |(k, y, _)| {
            let g = per_pixel[k];
            match (run, y) {
                (0, _) => open[k] + g,
                (_, 2) => a * CHARGE_RATIO * (open[k] + g),
                _ => a * (transmitted[k] + CHARGE_RATIO * gamma * g),
            }
            .round()
        })
    };
    let counts = [cube(0), cube(1)];
    let none = Array2::from_elem((3, 4), false);
    let behind = Array2::from_shape_fn((3, 4), |(y, _)| y < 2);
    let empty = Array2::from_shape_fn((3, 4), |(y, _)| y == 2);
    let material = Material {
        covariances: Vec::new(),
        library: EndfLibrary::EndfB8_0,
        excluded_ranges: Vec::new(),
        isotopes: vec![(isotope, Value::Fitted(THIN))],
        temperature_k: Value::Fitted(330.0),
        thickness_variance: Value::Known(0.0),
        lattice: None,
    };
    let span = setup.edges[setup.edges.len() - 1] - setup.edges[0];
    let start = std::array::from_fn(|i| match i {
        2 => Value::Within {
            start: 0.7 * numbers[2],
            lower: 1.0,
            upper: 0.5 * span,
        },
        _ => Value::Fitted([0.5, 2.0, 0.7, 0.5][i] * numbers[i]),
    });
    let map = MapMeasurement {
        time_edges_us: setup.edges.clone(),
        charge_ratio: CHARGE_RATIO,
        normalization: Value::Fitted(0.94),
        time_background: start,
        room_background: None,
        open_counts: counts[0].view(),
        sample_counts: counts[1].view(),
        first_hit: [None, None],
        open_live: None,
        sample_live: None,
        excluded: none.view(),
        sample: behind.view(),
        empty: empty.view(),
        binning: 2,
        material: material.clone(),
        background: [Value::Known(0.0); 5],
        gamma_transmission: Value::Fitted(0.5),
        capture_gammas: Value::Known(0.0),
        in_scatter: Value::Known(0.0),
        empty_background: [Value::Known(0.0); 5],
    };
    let result = fit_map(&map, &calibration(&setup)).expect("map");
    assert!(result.converged, "{:?}", result.unconverged);
    assert_eq!(
        result.shared,
        [
            "normalization",
            "time background C",
            "time background A",
            "time background τ",
            "time background D"
        ]
    );
    let shared = result.shared_covariance.as_ref().expect("covariance");
    let mut pulls: Vec<f64> = result
        .time_background
        .iter()
        .zip(numbers)
        .enumerate()
        .map(|(i, (x, t))| (x - t) / shared.get(i + 1, i + 1).sqrt())
        .collect();
    for j in 0..2 {
        pulls
            .push((result.temperature_k[[0, j]] - TEMPERATURE_K) / result.temperature_sd_k[[0, j]]);
        let fit = result.fits[[0, j]].as_ref().expect("a fit");
        let covariance = result.covariances.covariance[[0, j]]
            .as_ref()
            .expect("covariance");
        pulls.push((fit.gamma_transmission - gamma) / covariance.get(2, 2).sqrt());
    }
    assert!(pulls.iter().all(|p| p.abs() <= BOUND.sqrt()), "{pulls:?}");

    let summed = |run: usize, rows: Range<usize>, xs: Range<usize>| -> Vec<f64> {
        (0..bins)
            .map(|k| counts[run].slice(s![k, rows.clone(), xs.clone()]).sum())
            .collect()
    };
    let region = |rows: Range<usize>, xs: Range<usize>, material: Option<Material>| Region {
        open_counts: summed(0, rows.clone(), xs.clone()),
        sample_counts: summed(1, rows, xs),
        first_hit: [None, None],
        open_live: None,
        sample_live: None,
        background: [Value::Known(0.0); 5],
        pixels: 4.0,
        gamma_transmission: if material.is_some() {
            map.gamma_transmission
        } else {
            Value::Known(1.0)
        },
        capture_gammas: Value::Known(0.0),
        in_scatter: Value::Known(0.0),
        timing_offset_us: Value::Known(0.0),
        material,
    };
    let joint = fit_counts(
        &Measurement {
            time_edges_us: setup.edges.clone(),
            charge_ratio: CHARGE_RATIO,
            normalization: map.normalization,
            time_background: start,
            room_background: None,
            spread: None,
            environment_scatter: None,
            filter: None,
            regions: vec![
                region(0..2, 0..2, Some(material.clone())),
                region(0..2, 2..4, Some(material.clone())),
                region(2..3, 0..4, None),
            ],
        },
        &calibration(&setup),
    )
    .expect("joint fit");
    assert!(joint.converged);
    let joint_sd = |i: usize| error_bar(&joint, i);
    let mut gaps: Vec<f64> = (0..3)
        .map(|i| (result.time_background[i] - joint.time_background[i]) / joint_sd(7 + i))
        .collect();
    for j in 0..2 {
        let temperature = joint.regions[j].temperature_k.expect("T");
        gaps.push((result.temperature_k[[0, j]] - temperature) / joint_sd(2 * j + 1));
    }
    assert!(gaps.iter().all(|g| g.abs() <= 0.01), "{gaps:?}");
    let mut ratios: Vec<f64> = (0..3)
        .map(|i| shared.get(i + 1, i + 1).sqrt() / joint_sd(7 + i))
        .collect();
    for j in 0..2 {
        ratios.push(result.temperature_sd_k[[0, j]] / joint_sd(2 * j + 1));
        let fit = result.fits[[0, j]].as_ref().expect("a fit");
        assert_eq!(fit.overdispersion, joint.regions[j].overdispersion);
    }
    assert!(ratios.iter().all(|r| (r - 1.0).abs() <= 1e-3), "{ratios:?}");

    let held = MapMeasurement {
        gamma_transmission: Value::Known(gamma),
        capture_gammas: Value::Known(0.0),
        in_scatter: Value::Known(0.0),
        ..map.clone()
    };
    let result = fit_map(&held, &calibration(&setup)).expect("map");
    assert!(result.converged, "{:?}", result.unconverged);
    let pulls: Vec<f64> = (0..2)
        .map(|j| (result.temperature_k[[0, j]] - TEMPERATURE_K) / result.temperature_sd_k[[0, j]])
        .collect();
    assert!(pulls.iter().all(|p| p.abs() <= BOUND.sqrt()), "{pulls:?}");

    let without = MapMeasurement {
        time_background: NO_TIME_BACKGROUND,
        room_background: None,
        gamma_transmission: Value::Known(1.0),
        capture_gammas: Value::Known(0.0),
        in_scatter: Value::Known(0.0),
        ..map.clone()
    };
    match fit_map(&without, &calibration(&setup)) {
        Err(PipelineError::InvalidParameter(message)) => {
            assert!(message.contains("temperature ended at"), "{message}");
        }
        Ok(biased) => {
            for j in 0..2 {
                let (t, sd) = (
                    biased.temperature_k[[0, j]],
                    biased.temperature_sd_k[[0, j]],
                );
                let recovered = (t - TEMPERATURE_K).abs() <= 5.0 * sd;
                assert!(!recovered, "{t} ± {sd}");
            }
        }
        Err(other) => panic!("{other:?}"),
    }
}

#[test]
fn the_room_background_follows_each_run_s_frames_apart_from_the_time_background() {
    let setup = Setup {
        pulse: pulse(0.0, 200.0),
        ..standard()
    };
    let isotope = hafnium_like(20.0);
    let (a, gamma, c, rate) = (TERMS[0], 0.6, 1.25e4, 1.0 / 3.0);
    let frames = [3.0e4, 2.5e4];
    let per_pixel = time_background(&setup.edges, [c, 0.0, 1.0, 0.0]);
    let room = |run: usize| -> Vec<f64> {
        setup
            .edges
            .windows(2)
            .map(|w| rate * frames[run] * (w[1] - w[0]))
            .collect()
    };
    let rooms = [room(0), room(1)];
    let (open, transmitted) = expected(&setup, &beam(2.5e5), &[(isotope.clone(), THIN)]);
    let bins = setup.edges.len() - 1;
    let cube = |run: usize| {
        Array3::from_shape_fn((bins, 3, 4), |(k, y, _)| {
            let (g, f) = (per_pixel[k], rooms[run][k]);
            match (run, y) {
                (0, _) => open[k] + g + f,
                (_, 2) => a * CHARGE_RATIO * (open[k] + g) + f,
                _ => a * (transmitted[k] + CHARGE_RATIO * gamma * g) + f,
            }
            .round()
        })
    };
    let counts = [cube(0), cube(1)];
    let none = Array2::from_elem((3, 4), false);
    let behind = Array2::from_shape_fn((3, 4), |(y, _)| y < 2);
    let empty = Array2::from_shape_fn((3, 4), |(y, _)| y == 2);
    let material = Material {
        covariances: Vec::new(),
        library: EndfLibrary::EndfB8_0,
        excluded_ranges: Vec::new(),
        isotopes: vec![(isotope, Value::Fitted(THIN))],
        temperature_k: Value::Fitted(330.0),
        thickness_variance: Value::Known(0.0),
        lattice: None,
    };
    let time = [
        Value::Fitted(0.7 * c),
        Value::Known(0.0),
        Value::Known(1.0),
        Value::Known(0.0),
    ];
    let room_background = Some(RoomBackground {
        rate: Value::Fitted(0.5 * rate),
        frames,
    });
    let map = MapMeasurement {
        time_edges_us: setup.edges.clone(),
        charge_ratio: CHARGE_RATIO,
        normalization: Value::Fitted(0.94),
        time_background: time,
        room_background,
        open_counts: counts[0].view(),
        sample_counts: counts[1].view(),
        first_hit: [None, None],
        open_live: None,
        sample_live: None,
        excluded: none.view(),
        sample: behind.view(),
        empty: empty.view(),
        binning: 2,
        material: material.clone(),
        background: [Value::Known(0.0); 5],
        gamma_transmission: Value::Known(gamma),
        capture_gammas: Value::Known(0.0),
        in_scatter: Value::Known(0.0),
        empty_background: [Value::Known(0.0); 5],
    };
    let result = fit_map(&map, &calibration(&setup)).expect("map");
    assert!(result.converged, "{:?}", result.unconverged);

    let summed = |run: usize, rows: Range<usize>, xs: Range<usize>| -> Vec<f64> {
        (0..bins)
            .map(|k| counts[run].slice(s![k, rows.clone(), xs.clone()]).sum())
            .collect()
    };
    let region = |rows: Range<usize>, xs: Range<usize>, material: Option<Material>| Region {
        open_counts: summed(0, rows.clone(), xs.clone()),
        sample_counts: summed(1, rows, xs),
        first_hit: [None, None],
        open_live: None,
        sample_live: None,
        background: [Value::Known(0.0); 5],
        pixels: 4.0,
        gamma_transmission: Value::Known(if material.is_some() { gamma } else { 1.0 }),
        capture_gammas: Value::Known(0.0),
        in_scatter: Value::Known(0.0),
        timing_offset_us: Value::Known(0.0),
        material,
    };
    let joint = |room_background| {
        fit_counts(
            &Measurement {
                time_edges_us: setup.edges.clone(),
                charge_ratio: CHARGE_RATIO,
                normalization: map.normalization,
                time_background: time,
                room_background,
                spread: None,
                environment_scatter: None,
                filter: None,
                regions: vec![
                    region(0..2, 0..2, Some(material.clone())),
                    region(0..2, 2..4, Some(material.clone())),
                    region(2..3, 0..4, None),
                ],
            },
            &calibration(&setup),
        )
    };
    let fit = joint(room_background).expect("joint fit");
    assert!(fit.converged);
    assert_eq!(fit.covariance.as_ref().expect("covariance").nrows, 7);
    let estimates = [
        fit.regions[0].densities[0],
        fit.temperature(),
        fit.normalization,
        fit.time_background[0],
        fit.room_background,
    ];
    let truths = [THIN, TEMPERATURE_K, a, c, rate];
    let at = [0, 1, 4, 5, 6];
    let pulls: Vec<f64> = (0..5)
        .map(|i| (estimates[i] - truths[i]) / error_bar(&fit, at[i]))
        .collect();
    assert!(pulls.iter().all(|p| p.abs() <= BOUND.sqrt()), "{pulls:?}");

    let shared = result.shared_covariance.as_ref().expect("covariance");
    let mut gaps = vec![
        (result.room_background - fit.room_background) / error_bar(&fit, 6),
        (result.time_background[0] - fit.time_background[0]) / error_bar(&fit, 5),
    ];
    let mut ratios = vec![
        shared.get(2, 2).sqrt() / error_bar(&fit, 6),
        shared.get(1, 1).sqrt() / error_bar(&fit, 5),
    ];
    for j in 0..2 {
        let sd = error_bar(&fit, 2 * j + 1);
        gaps.push((result.temperature_k[[0, j]] - fit.regions[j].temperature_k.expect("T")) / sd);
        ratios.push(result.temperature_sd_k[[0, j]] / sd);
    }
    assert!(gaps.iter().all(|g| g.abs() <= 0.01), "{gaps:?}");
    assert!(ratios.iter().all(|r| (r - 1.0).abs() <= 1e-3), "{ratios:?}");

    match joint(None) {
        Err(PipelineError::UnmodelledCounts { .. }) => {}
        Ok(without) => {
            let (t, sd) = (without.temperature(), error_bar(&without, 1));
            let recovered = without.converged && (t - TEMPERATURE_K).abs() <= 5.0 * sd;
            assert!(!recovered, "{t} ± {sd}");
        }
        Err(other) => panic!("{other:?}"),
    }
}

#[test]
fn sammy_s_exponential_background_is_recovered_through_the_pulse() {
    let setup = standard();
    let isotope = hafnium_like(20.0);
    let sample = [(isotope.clone(), THIN)];
    let (a, d, f) = (TERMS[0], 4.0, 25.0);
    let (open, transmitted) = expected(&setup, &beam(1.0e6), &sample);
    let scattered = |u: f64| a * beam(1.0e6)(u) * d * (-f * u / CLOCK).exp();
    let scattered = run(&setup, CHARGE_RATIO, &scattered, &[], TEMPERATURE_K);
    let counts = (
        rounded(&open),
        transmitted
            .iter()
            .zip(&scattered)
            .map(|(t, s)| (a * t + s).round())
            .collect(),
    );
    let fit_with = |background: [Value; 5]| {
        let mut m = fitted_from(measurement(&setup, counts.clone(), &sample), 330.0);
        m.normalization = Value::Known(a);
        m.regions[0].background = background;
        fit_counts(&m, &calibration(&setup))
    };
    let free = [
        Value::Known(0.0),
        Value::Known(0.0),
        Value::Known(0.0),
        Value::Fitted(0.5 * d),
        Value::Fitted(0.8 * f),
    ];
    let fit = fit_with(free).expect("fit");
    assert!(fit.converged);
    let region = &fit.regions[0];
    let estimates = [
        region.densities[0],
        fit.temperature(),
        region.background[3],
        region.background[4],
    ];
    let truths = [THIN, TEMPERATURE_K, d, f];
    let pulls: Vec<f64> = (0..4)
        .map(|i| (estimates[i] - truths[i]) / error_bar(&fit, i))
        .collect();
    assert!(pulls.iter().all(|p| p.abs() <= BOUND.sqrt()), "{pulls:?}");
}

#[test]
fn an_uneven_thickness_is_recovered_with_the_mean_density() {
    let setup = standard();
    let isotope = hafnium_like(20.0);
    let (density, variance): (f64, f64) = (SATURATED, 0.05);
    let shape = 1.0 / variance;
    let steps = 4000;
    let top = 1.0 + 30.0 * variance.sqrt();
    let h = top / f64::from(steps);
    let weights: Vec<(f64, f64)> = (1..=steps)
        .map(|i| {
            let x = h * f64::from(i);
            let log_density = (shape - 1.0) * x.ln() - x / variance;
            (x, log_density)
        })
        .collect();
    let peak = weights
        .iter()
        .map(|w| w.1)
        .fold(f64::NEG_INFINITY, f64::max);
    let total: f64 = weights.iter().map(|w| (w.1 - peak).exp()).sum();
    let mixture = |energies: &[f64]| -> Vec<f64> {
        let sigma = &cross_sections(energies, std::slice::from_ref(&isotope), TEMPERATURE_K)[0];
        sigma
            .iter()
            .map(|s| {
                weights
                    .iter()
                    .map(|&(x, w)| (w - peak).exp() * (-x * density * s).exp())
                    .sum::<f64>()
                    / total
            })
            .collect()
    };
    let instrument = Instrument {
        time_edges_us: setup.edges.clone(),
        flight_path_m: setup.flight_path_m,
        t0_us: setup.t0_us,
        resolution: ResolutionFunction::IkedaCarpenter(Arc::clone(&setup.pulse)),
    };
    let per_ev = |e: f64| {
        let u = CLOCK / e.sqrt();
        CHARGE_RATIO * beam(1.0e6)(u) * u / (2.0 * e)
    };
    let sample = instrument
        .expected_counts(
            &per_ev,
            &mixture,
            setup.energy_range_ev,
            setup.simulator_step_us,
        )
        .counts;
    let open = run(&setup, 1.0, &beam(1.0e6), &[], TEMPERATURE_K);
    let counts = (rounded(&open), rounded(&sample));
    let fit_with = |thickness_variance| {
        let mut m = fitted_from(
            measurement(&setup, counts.clone(), &[(isotope.clone(), density)]),
            330.0,
        );
        m.material_mut().thickness_variance = thickness_variance;
        fit_counts(&m, &calibration(&setup)).expect("fit")
    };
    let fit = fit_with(Value::Fitted(0.5 * variance));
    assert!(fit.converged);
    let region = &fit.regions[0];
    let estimates = [
        region.densities[0],
        fit.temperature(),
        region.thickness_variance.expect("v"),
    ];
    let truths = [density, TEMPERATURE_K, variance];
    let pulls: Vec<f64> = (0..3)
        .map(|i| (estimates[i] - truths[i]) / error_bar(&fit, i))
        .collect();
    assert!(pulls.iter().all(|p| p.abs() <= BOUND.sqrt()), "{pulls:?}");

    let uniform = fit_with(Value::Known(0.0));
    let misses = [
        (uniform.regions[0].densities[0] - density) / error_bar(&uniform, 0),
        (uniform.temperature() - TEMPERATURE_K) / error_bar(&uniform, 1),
    ];
    assert!(misses.iter().any(|m| m.abs() > 5.0), "{misses:?}");
}

#[test]
fn capture_gammas_are_recovered_with_the_density_and_temperature() {
    let setup = standard();
    let isotope = hafnium_like(20.0);
    let (density, efficiency) = (SATURATED, 0.05);
    let with_gammas = |energies: &[f64]| -> Vec<f64> {
        let total = &cross_sections(energies, std::slice::from_ref(&isotope), TEMPERATURE_K)[0];
        let capture = broaden_channel(energies, &isotope, TEMPERATURE_K, Channel::Capture)
            .expect("capture cross section");
        total
            .iter()
            .zip(&capture)
            .map(|(t, c)| {
                let transmission = (-density * t).exp();
                transmission + efficiency * c / t * (1.0 - transmission)
            })
            .collect()
    };
    let instrument = Instrument {
        time_edges_us: setup.edges.clone(),
        flight_path_m: setup.flight_path_m,
        t0_us: setup.t0_us,
        resolution: ResolutionFunction::IkedaCarpenter(Arc::clone(&setup.pulse)),
    };
    let per_ev = |e: f64| {
        let u = CLOCK / e.sqrt();
        CHARGE_RATIO * beam(1.0e6)(u) * u / (2.0 * e)
    };
    let sample = instrument
        .expected_counts(
            &per_ev,
            &with_gammas,
            setup.energy_range_ev,
            setup.simulator_step_us,
        )
        .counts;
    let open = run(&setup, 1.0, &beam(1.0e6), &[], TEMPERATURE_K);
    let counts = (rounded(&open), rounded(&sample));
    let fit_with = |capture_gammas| {
        let mut m = fitted_from(
            measurement(&setup, counts.clone(), &[(isotope.clone(), density)]),
            330.0,
        );
        m.regions[0].capture_gammas = capture_gammas;
        fit_counts(&m, &calibration(&setup)).expect("fit")
    };
    let fit = fit_with(Value::Fitted(0.0));
    assert!(fit.converged);
    let region = &fit.regions[0];
    let estimates = [
        region.densities[0],
        fit.temperature(),
        region.capture_gammas,
    ];
    let truths = [density, TEMPERATURE_K, efficiency];
    let at = [0, 1, 2];
    let pulls: Vec<f64> = (0..3)
        .map(|i| (estimates[i] - truths[i]) / error_bar(&fit, at[i]))
        .collect();
    assert!(pulls.iter().all(|p| p.abs() <= BOUND.sqrt()), "{pulls:?}");

    let without = fit_with(Value::Known(0.0));
    let (t, sd) = (without.temperature(), error_bar(&without, 1));
    let recovered = without.converged && (t - TEMPERATURE_K).abs() <= 5.0 * sd;
    assert!(!recovered, "{t} ± {sd}");
}

#[test]
fn in_scatter_is_recovered_with_the_density_and_temperature() {
    let setup = standard();
    let isotope = hafnium_like(20.0);
    let (density, acceptance) = (SATURATED, 0.3);
    let awr = isotope.awr;
    let with_scatter = |energies: &[f64]| -> Vec<f64> {
        let total = &cross_sections(energies, std::slice::from_ref(&isotope), TEMPERATURE_K)[0];
        let elastic = broaden_channel(energies, &isotope, TEMPERATURE_K, Channel::Elastic)
            .expect("elastic cross section");
        let highest = energies.iter().fold(0.0_f64, |m, &e| m.max(e));
        let lowest =
            energies.iter().fold(f64::INFINITY, |m, &e| m.min(e)) * (awr - 1.0) / (awr + 1.0);
        let step = 1e-3;
        let fine: Vec<f64> = (0..=((highest - lowest) / step).ceil() as usize)
            .map(|i| lowest + step * i as f64)
            .collect();
        let fine_total =
            broaden_channel(&fine, &isotope, TEMPERATURE_K, Channel::Total).expect("total");
        let depth_at = |e: f64| {
            let x = (e - lowest) / step;
            let i = (x.floor() as usize).min(fine.len() - 2);
            let t = x - i as f64;
            density * ((1.0 - t) * fine_total[i] + t * fine_total[i + 1])
        };
        let intervals = 2000;
        let h = (1.0 + 1.0 / awr) / f64::from(intervals);
        energies
            .iter()
            .zip(total)
            .zip(&elastic)
            .map(|((&e, &sigma), &scattering)| {
                let a = density * sigma;
                let escape = |c: f64| {
                    let root = (awr * awr + 2.0 * awr * c + 1.0).sqrt();
                    let mu = (1.0 + awr * c) / root;
                    if mu <= 0.0 {
                        return 0.0;
                    }
                    let b = depth_at(e * root * root / (awr + 1.0).powi(2)) / mu;
                    if (a - b).abs() < 1e-9 {
                        (-0.5 * (a + b)).exp()
                    } else {
                        ((-b).exp() - (-a).exp()) / (a - b)
                    }
                };
                let share = 0.5 * h / 3.0
                    * (0..=intervals)
                        .map(|i| {
                            let weight = match i {
                                0 => 1.0,
                                i if i == intervals => 1.0,
                                i if i % 2 == 1 => 4.0,
                                _ => 2.0,
                            };
                            weight * escape(-1.0 / awr + h * f64::from(i))
                        })
                        .sum::<f64>();
                (-a).exp() + acceptance * density * scattering * share
            })
            .collect()
    };
    let instrument = Instrument {
        time_edges_us: setup.edges.clone(),
        flight_path_m: setup.flight_path_m,
        t0_us: setup.t0_us,
        resolution: ResolutionFunction::IkedaCarpenter(Arc::clone(&setup.pulse)),
    };
    let per_ev = |e: f64| {
        let u = CLOCK / e.sqrt();
        CHARGE_RATIO * beam(1.0e6)(u) * u / (2.0 * e)
    };
    let sample = instrument
        .expected_counts(
            &per_ev,
            &with_scatter,
            setup.energy_range_ev,
            setup.simulator_step_us,
        )
        .counts;
    let open = run(&setup, 1.0, &beam(1.0e6), &[], TEMPERATURE_K);
    let counts = (rounded(&open), rounded(&sample));
    let fit_with = |in_scatter| {
        let mut m = fitted_from(
            measurement(&setup, counts.clone(), &[(isotope.clone(), density)]),
            330.0,
        );
        m.regions[0].in_scatter = in_scatter;
        fit_counts(&m, &calibration(&setup)).expect("fit")
    };
    let fit = fit_with(Value::Fitted(0.0));
    assert!(fit.converged);
    let region = &fit.regions[0];
    let estimates = [region.densities[0], fit.temperature(), region.in_scatter];
    let truths = [density, TEMPERATURE_K, acceptance];
    let pulls: Vec<f64> = (0..3)
        .map(|i| (estimates[i] - truths[i]) / error_bar(&fit, i))
        .collect();
    assert!(pulls.iter().all(|p| p.abs() <= BOUND.sqrt()), "{pulls:?}");

    let without = fit_with(Value::Known(0.0));
    let (t, sd) = (without.temperature(), error_bar(&without, 1));
    let recovered = without.converged && (t - TEMPERATURE_K).abs() <= 5.0 * sd;
    assert!(!recovered, "{t} ± {sd}");
}

#[test]
fn the_detector_spread_between_regions_is_recovered_with_the_density_and_temperature() {
    let setup = standard();
    let isotope = hafnium_like(20.0);
    let (density, share) = (5.0e-3, 0.12);
    let kernel = [(0.6, 1.0), (0.4, 2.5)];
    let depth = |row: usize, column: usize| row.min(column).min(5 - row).min(5 - column);
    let cells: Vec<Vec<[usize; 2]>> = (0..3)
        .map(|region| {
            (0..36)
                .map(|i| [i / 6, i % 6])
                .filter(|&[row, column]| 2 - depth(row, column).min(2) == region)
                .collect()
        })
        .collect();
    let materials = [Some(density), Some(SATURATED), None];
    let arriving: Vec<[Vec<f64>; 2]> = cells
        .iter()
        .zip(materials)
        .map(|(list, n)| {
            let area = list.len() as f64;
            let sample: Vec<(ResonanceData, f64)> =
                n.map(|n| (isotope.clone(), n)).into_iter().collect();
            [
                run(&setup, area, &beam(1.0e5), &[], TEMPERATURE_K),
                run(
                    &setup,
                    CHARGE_RATIO * area,
                    &beam(1.0e5),
                    &sample,
                    TEMPERATURE_K,
                ),
            ]
        })
        .collect();
    let steps = 16;
    let points: Vec<f64> = (0..steps)
        .map(|i| (f64::from(i) + 0.5) / f64::from(steps))
        .collect();
    let spread_density = |r: f64| -> f64 {
        kernel
            .iter()
            .map(|&(w, s)| w * (-r / s).exp() / (2.0 * std::f64::consts::PI * s * s))
            .sum()
    };
    let transfer = |dx: f64, dy: f64| -> f64 {
        let mut sum = 0.0;
        for x0 in &points {
            for y0 in &points {
                for x1 in &points {
                    for y1 in &points {
                        let (u, v) = (dx + x1 - x0, dy + y1 - y0);
                        sum += spread_density((u * u + v * v).sqrt());
                    }
                }
            }
        }
        sum / f64::from(steps).powi(4)
    };
    let table: Vec<f64> = (-5..=5)
        .flat_map(|dy| (-5..=5).map(move |dx| (dx, dy)))
        .map(|(dx, dy)| transfer(f64::from(dx), f64::from(dy)))
        .collect();
    let at = |dx: i64, dy: i64| table[((dy + 5) * 11 + dx + 5) as usize];
    let shares: Vec<Vec<f64>> = (0..3)
        .map(|r| {
            (0..3)
                .map(|q| {
                    cells[q]
                        .iter()
                        .map(|&[qr, qc]| {
                            cells[r]
                                .iter()
                                .map(|&[rr, rc]| at(rc as i64 - qc as i64, rr as i64 - qr as i64))
                                .sum::<f64>()
                        })
                        .sum::<f64>()
                        / cells[q].len() as f64
                })
                .collect()
        })
        .collect();
    let recorded: Vec<[Vec<f64>; 2]> = (0..3)
        .map(|r| {
            [0, 1].map(|run| {
                (0..arriving[r][run].len())
                    .map(|k| {
                        (1.0 - share) * arriving[r][run][k]
                            + share
                                * (0..3)
                                    .map(|q| shares[r][q] * arriving[q][run][k])
                                    .sum::<f64>()
                    })
                    .collect()
            })
        })
        .collect();
    let fit_with = |spread: Option<Spread>| {
        let regions = (0..3)
            .map(|r| Region {
                open_counts: rounded(&recorded[r][0]),
                sample_counts: rounded(&recorded[r][1]),
                first_hit: [None, None],
                open_live: None,
                sample_live: None,
                background: [Value::Known(0.0); 5],
                pixels: cells[r].len() as f64,
                gamma_transmission: Value::Known(1.0),
                capture_gammas: Value::Known(0.0),
                in_scatter: Value::Known(0.0),
                timing_offset_us: Value::Known(0.0),
                material: materials[r].map(|n| Material {
                    covariances: Vec::new(),
                    library: EndfLibrary::EndfB8_0,
                    excluded_ranges: Vec::new(),
                    isotopes: vec![(
                        isotope.clone(),
                        if r == 0 {
                            Value::Fitted(n)
                        } else {
                            Value::Known(n)
                        },
                    )],
                    temperature_k: if r == 0 {
                        Value::Fitted(330.0)
                    } else {
                        Value::Known(TEMPERATURE_K)
                    },
                    thickness_variance: Value::Known(0.0),
                    lattice: None,
                }),
            })
            .collect();
        let measurement = Measurement {
            time_edges_us: setup.edges.clone(),
            charge_ratio: CHARGE_RATIO,
            normalization: Value::Known(1.0),
            time_background: NO_TIME_BACKGROUND,
            room_background: None,
            spread,
            environment_scatter: None,
            filter: None,
            regions,
        };
        fit_counts(&measurement, &calibration(&setup)).expect("fit")
    };
    let fit = fit_with(Some(Spread {
        share: Value::Fitted(0.05),
        kernel: kernel.to_vec(),
        grid: [6, 6],
        cells: cells.clone(),
    }));
    assert!(fit.converged);
    let estimates = [
        fit.regions[0].densities[0],
        fit.regions[0].temperature_k.expect("temperature"),
        fit.spread_share,
    ];
    let truths = [density, TEMPERATURE_K, share];
    let pulls: Vec<f64> = (0..3)
        .map(|i| (estimates[i] - truths[i]) / error_bar(&fit, i))
        .collect();
    assert!(pulls.iter().all(|p| p.abs() <= BOUND.sqrt()), "{pulls:?}");

    let without = fit_with(None);
    let (t, sd) = (
        without.regions[0].temperature_k.expect("temperature"),
        error_bar(&without, 1),
    );
    let recovered = without.converged && (t - TEMPERATURE_K).abs() <= 5.0 * sd;
    assert!(!recovered, "{t} ± {sd}");
}

/// The open-beam run's bins, then the sample run's.
type Runs = [Vec<f64>; 2];

/// Each part's pixels and both runs' recorded counts, then the detector's
/// means, under an environment scatter of `fraction`.
fn scattered(
    setup: &Setup,
    isotope: &ResonanceData,
    density: f64,
    fraction: f64,
) -> (Vec<(f64, Runs)>, Runs) {
    // A foil, open pixels, and a holder of black bars with gaps that no region models.
    let parts = [
        (400.0, Some(density)),
        (300.0, None),
        (900.0, Some(SATURATED)),
        (400.0, None),
    ];
    let pixels: f64 = parts.iter().map(|(area, _)| area).sum();
    let arriving: Vec<[Vec<f64>; 2]> = parts
        .iter()
        .map(|&(area, n)| {
            let sample: Vec<(ResonanceData, f64)> =
                n.map(|n| (isotope.clone(), n)).into_iter().collect();
            [
                run(setup, area, &beam(1.0e3), &[], TEMPERATURE_K),
                run(
                    setup,
                    CHARGE_RATIO * area,
                    &beam(1.0e3),
                    &sample,
                    TEMPERATURE_K,
                ),
            ]
        })
        .collect();
    let bins = setup.edges.len() - 1;
    let recorded: Vec<(f64, Runs)> = parts
        .iter()
        .zip(&arriving)
        .map(|(&(area, _), own)| {
            let counts = [0, 1].map(|run| {
                (0..bins)
                    .map(|k| {
                        let all: f64 = arriving.iter().map(|part| part[run][k]).sum();
                        ((1.0 - fraction) * own[run][k] + fraction * area * all / pixels).round()
                    })
                    .collect()
            });
            (area, counts)
        })
        .collect();
    let detector_mean = [0, 1].map(|run| -> Vec<f64> {
        (0..bins)
            .map(|k| recorded.iter().map(|(_, part)| part[run][k]).sum::<f64>() / pixels)
            .collect()
    });
    (recorded, detector_mean)
}

#[test]
fn a_filter_in_the_beam_is_recovered_with_the_density_and_temperature() {
    let setup = standard();
    let (isotope, cadmium) = (
        hafnium_like(20.0),
        synthetic_isotope(48, 113, 24.0, 0.01, 0.06),
    );
    let (density, filter_density) = (5.0e-3, 1.0e-4);
    let filtered = |sample: &[(ResonanceData, f64)]| {
        let isotopes = [&[(cadmium.clone(), filter_density)][..], sample].concat();
        move |energies: &[f64]| -> Vec<f64> {
            let data: Vec<ResonanceData> = isotopes.iter().map(|(d, _)| d.clone()).collect();
            let sigma = cross_sections(energies, &data, TEMPERATURE_K);
            (0..energies.len())
                .map(|j| {
                    let depth: f64 = isotopes
                        .iter()
                        .zip(&sigma)
                        .map(|((_, n), s)| n * s[j])
                        .sum();
                    (-depth).exp()
                })
                .collect()
        }
    };
    let open = run_through(&setup, 1.0, &beam(1.0e3), &filtered(&[]));
    let sample = run_through(
        &setup,
        CHARGE_RATIO,
        &beam(1.0e3),
        &filtered(&[(isotope.clone(), density)]),
    );
    let fit_with = |filter: Option<Filter>| {
        let mut m = fitted_from(
            measurement(
                &setup,
                (rounded(&open), rounded(&sample)),
                &[(isotope.clone(), density)],
            ),
            330.0,
        );
        m.filter = filter;
        fit_counts(&m, &calibration(&setup)).expect("fit")
    };
    let filter = |areal_density| Filter {
        isotopes: vec![(cadmium.clone(), 1.0)],
        areal_density,
        temperature_k: TEMPERATURE_K,
    };
    let fit = fit_with(Some(filter(Value::Fitted(5.0e-5))));
    assert!(fit.converged, "{:?}", fit.unconverged);
    let estimates = [
        fit.regions[0].densities[0],
        fit.temperature(),
        fit.filter_density,
    ];
    let truths = [density, TEMPERATURE_K, filter_density];
    let pulls: Vec<f64> = (0..3)
        .map(|i| (estimates[i] - truths[i]) / error_bar(&fit, i))
        .collect();
    assert!(pulls.iter().all(|p| p.abs() <= BOUND.sqrt()), "{pulls:?}");

    let none = fit_with(Some(filter(Value::Known(0.0))));
    let without = fit_with(None);
    assert_eq!(
        (none.temperature(), none.deviance),
        (without.temperature(), without.deviance)
    );
    assert!(
        without.deviance > fit.deviance + 10.0,
        "{} {}",
        without.deviance,
        fit.deviance
    );
}

#[test]
fn environment_scatter_the_fit_cannot_use_is_refused() {
    {
        let setup = standard();
        let bins = setup.edges.len() - 1;
        let mut m = measurement(
            &setup,
            (vec![100.0; bins], vec![100.0; bins]),
            &[(hafnium_like(20.0), 0.0)],
        );
        m.regions.push(m.regions[0].clone());
        for source in [
            ScatterSource::Measured {
                total: [vec![100.0; bins], vec![100.0; bins]],
                photons: None,
            },
            ScatterSource::FullDetector,
        ] {
            m.environment_scatter = Some(EnvironmentScatter {
                fraction: Value::Known(0.1),
                source,
            });
            for offset in [Value::Known(1.0), Value::Fitted(0.0)] {
                m.regions[1].timing_offset_us = offset;
                let error = fit_counts(&m, &calibration(&setup)).expect_err("region clocks");
                assert!(
                    error
                        .to_string()
                        .contains("common known region timing offset"),
                    "{error}"
                );
            }
        }
        m.regions[1].timing_offset_us = Value::Known(0.0);
        for r in &mut m.regions {
            r.pixels = f64::MAX;
        }
        let error = fit_counts(&m, &calibration(&setup)).expect_err("area overflow");
        assert!(error.to_string().contains("area must be finite"), "{error}");
    }
    {
        let setup = standard();
        let bins = setup.edges.len() - 1;
        for photon_rate in [0.0, 100.0] {
            let mut m = measurement(
                &setup,
                (vec![200.0; bins], vec![87.0; bins]),
                &[(hafnium_like(20.0), 0.0)],
            );
            m.charge_ratio = 1.0;
            m.material_mut().isotopes[0].1 = Value::Known(0.0);
            m.time_background[0] = Value::Known(photon_rate);
            m.room_background = Some(RoomBackground {
                rate: Value::Known(100.0 - photon_rate),
                frames: [1.0; 2],
            });
            m.regions.push(Region {
                sample_counts: vec![163.0; bins],
                material: None,
                ..m.regions[0].clone()
            });
            for source in [
                ScatterSource::FullDetector,
                ScatterSource::Measured {
                    total: [vec![200.0; bins], vec![125.0; bins]],
                    photons: Some([vec![photon_rate; bins], vec![photon_rate; bins]]),
                },
            ] {
                m.environment_scatter = Some(EnvironmentScatter {
                    fraction: Value::Known(0.5),
                    source,
                });
                m.regions[0].background[0] = Value::Known(-1.5);
                let err = fit_counts(&m, &calibration(&setup)).unwrap_err();
                assert!(err.to_string().contains("local neutron"), "{err}");
                m.regions[0].background[0] = Value::Known(-1.0);
                fit_counts(&m, &calibration(&setup)).expect("zero local neutron source");
            }
        }
    }
    {
        let setup = standard();
        let bins = setup.edges.len() - 1;
        let mut m = measurement(
            &setup,
            (vec![200.0; bins], vec![225.0; bins]),
            &[(hafnium_like(20.0), 0.0)],
        );
        m.charge_ratio = 1.0;
        m.material_mut().isotopes[0].1 = Value::Known(0.0);
        m.time_background[0] = Value::Known(75.0);
        m.room_background = Some(RoomBackground {
            rate: Value::Known(25.0),
            frames: [1.0, 2.0],
        });
        for (sample_mean, valid) in [(125.0, true), (124.0, false)] {
            m.environment_scatter = Some(EnvironmentScatter {
                fraction: Value::Known(0.25),
                source: ScatterSource::Measured {
                    total: [vec![100.0; bins], vec![sample_mean; bins]],
                    photons: Some([vec![75.0; bins], vec![75.0; bins]]),
                },
            });
            let fit = fit_counts(&m, &calibration(&setup));
            if valid {
                fit.expect("zero measured neutron source");
            } else {
                let err = fit.unwrap_err();
                assert!(err.to_string().contains("detector neutron"), "{err}");
            }
        }
    }
    {
        let setup = standard();
        let bins = setup.edges.len() - 1;
        let mut m = measurement(
            &setup,
            (vec![100.0; bins], vec![100.0; bins]),
            &[(hafnium_like(20.0), 0.0)],
        );
        m.charge_ratio = 1.0;
        m.material_mut().isotopes[0].1 = Value::Known(0.0);
        let mut fit = |fraction| {
            m.environment_scatter = Some(EnvironmentScatter {
                fraction,
                source: ScatterSource::FullDetector,
            });
            fit_counts(&m, &calibration(&setup))
        };
        for fraction in [
            Value::Fitted(0.2),
            Value::Within {
                start: 0.8,
                lower: 0.1,
                upper: 1.0,
            },
        ] {
            let error = fit(fraction).expect_err("unidentifiable fraction");
            assert!(
                error
                    .to_string()
                    .contains("cannot measure the scatter fraction"),
                "{error}"
            );
        }
        for fraction in [
            Value::Known(0.2),
            Value::Measured {
                value: 0.2,
                sd: 0.05,
            },
        ] {
            let result = fit(fraction).expect("independent fraction");
            assert!(result.converged);
            assert!((result.scatter_fraction - 0.2).abs() < 1e-12);
        }
    }
}

#[test]
fn furnace_neutron_scatter_preserves_the_local_photon_background() {
    let setup = standard();
    let bins = setup.edges.len() - 1;
    let mut m = measurement(
        &setup,
        (vec![1000.0; bins], vec![500.0; bins]),
        &[(hafnium_like(20.0), 0.0)],
    );
    m.charge_ratio = 1.0;
    m.material_mut().isotopes[0].1 = Value::Known(0.0);
    m.regions[0].gamma_transmission = Value::Known(0.5);
    m.regions.push(Region {
        sample_counts: vec![1000.0; bins],
        gamma_transmission: Value::Known(1.0),
        material: None,
        ..m.regions[0].clone()
    });
    m.time_background[0] = Value::Known(1000.0);
    let observed = [vec![1000.0; bins], vec![750.0; bins]];
    let scatter = |source| {
        Some(EnvironmentScatter {
            fraction: Value::Known(0.1),
            source,
        })
    };
    m.environment_scatter = scatter(ScatterSource::FullDetector);
    let full = fit_counts(&m, &calibration(&setup)).expect("full detector");
    m.regions.pop();
    m.environment_scatter = scatter(ScatterSource::Measured {
        total: observed.clone(),
        photons: None,
    });
    assert!(
        fit_counts(&m, &calibration(&setup))
            .unwrap_err()
            .to_string()
            .contains("photon counts")
    );
    m.environment_scatter = scatter(ScatterSource::Measured {
        total: observed.clone(),
        photons: Some(observed),
    });
    let partial = fit_counts(&m, &calibration(&setup)).expect("partial detector");
    for fit in [full, partial] {
        assert!(fit.converged, "{:?}", fit.unconverged);
        for (region, expected) in fit.regions.iter().zip([500.0, 1000.0]) {
            for &prediction in &region.predicted[1] {
                assert_eq!(
                    prediction.round(),
                    expected,
                    "predicted {prediction} counts"
                );
            }
        }
    }
}

#[test]
fn the_environment_scatter_is_recovered_with_the_density_and_temperature() {
    {
        let setup = standard();
        let isotope = hafnium_like(20.0);
        let (density, fraction) = (5.0e-3, 0.09);
        let (recorded, detector_mean) = scattered(&setup, &isotope, density, fraction);
        let fit_with = |environment_scatter: Option<EnvironmentScatter>| {
            let mut m = fitted_from(
                measurement(
                    &setup,
                    (Vec::new(), Vec::new()),
                    &[(isotope.clone(), density)],
                ),
                330.0,
            );
            let foil = m.regions.remove(0);
            m.regions = (0..2)
                .map(|r| Region {
                    open_counts: recorded[r].1[0].clone(),
                    sample_counts: recorded[r].1[1].clone(),
                    pixels: recorded[r].0,
                    material: foil.material.clone().filter(|_| r == 0),
                    ..foil.clone()
                })
                .collect();
            m.environment_scatter = environment_scatter;
            fit_counts(&m, &calibration(&setup)).expect("fit")
        };
        let scatter = |fraction| EnvironmentScatter {
            fraction,
            source: ScatterSource::Measured {
                total: detector_mean.clone(),
                photons: None,
            },
        };
        let fit = fit_with(Some(scatter(Value::Fitted(0.02))));
        assert!(fit.converged);
        let estimates = [
            fit.regions[0].densities[0],
            fit.temperature(),
            fit.scatter_fraction,
        ];
        let truths = [density, TEMPERATURE_K, fraction];
        let pulls: Vec<f64> = (0..3)
            .map(|i| (estimates[i] - truths[i]) / error_bar(&fit, i))
            .collect();
        assert!(pulls.iter().all(|p| p.abs() <= BOUND.sqrt()), "{pulls:?}");

        let without = fit_with(None);
        let (t, sd) = (without.temperature(), error_bar(&without, 1));
        let recovered = without.converged && (t - TEMPERATURE_K).abs() <= 5.0 * sd;
        assert!(!recovered, "{t} ± {sd}");
        let none = fit_with(Some(scatter(Value::Known(0.0))));
        assert_eq!((none.temperature(), none.deviance), (t, without.deviance));
    }
    {
        let setup = standard();
        let isotope = hafnium_like(20.0);
        let density = 5.0e-3;
        let fraction = 0.09;
        let (recorded, _) = scattered(&setup, &isotope, density, fraction);
        let mut m = measurement(&setup, (Vec::new(), Vec::new()), &[(isotope, density)]);
        let template = m.regions.pop().unwrap();
        m.regions = recorded
            .into_iter()
            .zip([Some(density), None, Some(SATURATED), None])
            .map(|((pixels, [open_counts, sample_counts]), n)| {
                let material = n.map(|d| {
                    let mut material = template.material.clone().unwrap();
                    material.isotopes[0].1 = Value::Known(d);
                    material
                });
                Region {
                    pixels,
                    open_counts,
                    sample_counts,
                    material,
                    ..template.clone()
                }
            })
            .collect();
        m.environment_scatter = Some(EnvironmentScatter {
            fraction: Value::Fitted(0.02),
            source: ScatterSource::FullDetector,
        });
        let fit = fit_counts(&m, &calibration(&setup)).expect("fit");
        assert!(fit.converged, "{:?}", fit.unconverged);
        assert!((fit.scatter_fraction - fraction).abs() <= BOUND.sqrt() * error_bar(&fit, 0));
    }
    {
        let setup = standard();
        let fraction = 0.09;
        let (recorded, detector_mean) = scattered(&setup, &hafnium_like(20.0), 5.0e-3, fraction);
        let (pixels, [open, sample]) = recorded[1].clone();
        let mut m = measurement(&setup, (open, sample), &[]);
        m.regions[0].pixels = pixels;
        m.regions[0].material = None;
        m.normalization = Value::Fitted(0.9);
        m.environment_scatter = Some(EnvironmentScatter {
            fraction: Value::Fitted(0.02),
            source: ScatterSource::Measured {
                total: detector_mean,
                photons: None,
            },
        });
        let fit = fit_counts(&m, &calibration(&setup)).expect("fit");
        assert!(fit.converged);
        // Fitted quantities: the normalization, then the fraction.
        let pulls = [
            (fit.normalization - 1.0) / error_bar(&fit, 0),
            (fit.scatter_fraction - fraction) / error_bar(&fit, 1),
        ];
        assert!(pulls.iter().all(|p| p.abs() <= BOUND.sqrt()), "{pulls:?}");

        m.environment_scatter = None;
        assert!(matches!(
            fit_counts(&m, &calibration(&setup)),
            Err(PipelineError::InvalidParameter(message)) if message.contains("holds a material")
        ));
    }
}

#[test]
fn a_region_recording_late_or_early_is_recovered_on_its_own_clock() {
    {
        let late_us = 0.3;
        let (setup, late) = (
            standard(),
            Setup {
                t0_us: T0_US + late_us,
                ..standard()
            },
        );
        let sample = [(hafnium_like(20.0), 5.0e-3)];
        let regions: Vec<Region> = [&setup, &late]
            .map(|setup| {
                let (open, transmitted) = expected(setup, &beam(1.0e5), &sample);
                measurement(setup, (rounded(&open), rounded(&transmitted)), &sample)
                    .regions
                    .remove(0)
            })
            .into();
        let fit_with = |offset: Value, spread: Option<Spread>, regions: &[Region]| {
            let mut m = measurement(&setup, (Vec::new(), Vec::new()), &sample);
            m.regions = regions.to_vec();
            m.regions[regions.len() - 1].timing_offset_us = offset;
            m.spread = spread;
            let calibration = Calibration {
                t0_us: Value::Fitted(T0_US + 0.05),
                ..calibration(&setup)
            };
            fit_counts(&m, &calibration)
        };
        let fit = fit_with(Value::Fitted(0.0), None, &regions).expect("fit");
        assert!(fit.converged);
        let pulls = [
            (fit.regions[1].timing_offset_us, late_us, 2),
            (fit.t0_us, T0_US, 3),
        ]
        .map(|(estimate, truth, i)| (estimate - truth) / error_bar(&fit, i));
        assert!(pulls.iter().all(|p| p.abs() <= BOUND.sqrt()), "{pulls:?}");
        let without = fit_with(Value::Known(0.0), None, &regions).expect("fit");
        let noise = (2.0 * (4 * (setup.edges.len() - 1)) as f64).sqrt();
        assert!(
            without.deviance - fit.deviance > 3.0 * noise,
            "{} {}",
            without.deviance,
            fit.deviance
        );
        let spread = Spread {
            share: Value::Fitted(0.05),
            kernel: vec![(1.0, 1.0)],
            grid: [1, 2],
            cells: vec![vec![[0, 0]], vec![[0, 1]]],
        };
        for refused in [
            fit_with(Value::Fitted(0.0), None, &regions[..1]),
            fit_with(Value::Fitted(0.0), Some(spread), &regions),
        ] {
            let message = refused.expect_err("refused").to_string();
            assert!(message.contains("timing offset"), "{message}");
        }
    }
    {
        let early_us = -3.0;
        let [c, a, tau] = [0.0, 1.0e6, 10.0];
        let sample = [(hafnium_like(20.0), 5.0e-3)];
        let region = |setup: &Setup, late_us: f64| {
            let background =
                time_background(&setup.edges, [c, a * (late_us / tau).exp(), tau, 0.0]);
            let plus = |counts: &[f64], scale: f64| -> Vec<f64> {
                let counts = counts.iter().zip(&background);
                counts.map(|(n, g)| (n + scale * g).round()).collect()
            };
            let (open, transmitted) = expected(setup, &beam(1.0e5), &sample);
            let runs = (plus(&open, 1.0), plus(&transmitted, CHARGE_RATIO));
            measurement(setup, runs, &sample).regions.remove(0)
        };
        let (setup, early) = (
            standard(),
            Setup {
                t0_us: T0_US + early_us,
                ..standard()
            },
        );
        let mut m = measurement(&setup, (Vec::new(), Vec::new()), &sample);
        m.time_background = [c, a, tau, 0.0].map(Value::Known);
        m.regions = vec![region(&setup, 0.0), region(&early, early_us)];
        m.regions[1].timing_offset_us = Value::Known(early_us);
        let fit = fit_counts(&m, &calibration(&setup)).expect("fit");
        assert!(fit.converged);
        for region in &fit.regions {
            assert_eq!(region.overdispersion[0], Some(1.0));
        }
        let pulls: Vec<f64> = (0..2)
            .map(|r| (fit.regions[r].densities[0] - sample[0].1) / error_bar(&fit, r))
            .collect();
        assert!(pulls.iter().all(|p| p.abs() <= BOUND.sqrt()), "{pulls:?}");
    }
}

#[test]
fn a_crystal_s_temperature_is_read_through_its_lattice() {
    let setup = standard();
    let (isotope, density) = (hafnium_like(20.0), 5.0e-3);
    let spectrum = PhononSpectrum::debye(240.0, 400).expect("Debye");
    let open = run(&setup, 1.0, &beam(1.0e5), &[], TEMPERATURE_K);
    let transmitted = run_through(&setup, CHARGE_RATIO, &beam(1.0e5), &|energies: &[f64]| {
        let sigma =
            broaden_in_lattice(energies, &isotope, TEMPERATURE_K, &spectrum, Channel::Total)
                .expect("broadened");
        sigma.values.iter().map(|s| (-density * s).exp()).collect()
    });
    let fit_with = |lattice: Option<PhononSpectrum>| {
        let mut m = measurement(
            &setup,
            (rounded(&open), rounded(&transmitted)),
            &[(isotope.clone(), density)],
        );
        m.material_mut().temperature_k = Value::Fitted(330.0);
        m.material_mut().lattice = lattice;
        fit_counts(&m, &calibration(&setup)).expect("fit")
    };
    let fit = fit_with(Some(spectrum.clone()));
    assert!(fit.converged);
    let pulls = [
        (fit.regions[0].densities[0], density),
        (fit.temperature(), TEMPERATURE_K),
    ]
    .iter()
    .enumerate()
    .map(|(i, (estimate, truth))| (estimate - truth) / error_bar(&fit, i))
    .collect::<Vec<f64>>();
    assert!(pulls.iter().all(|p| p.abs() <= BOUND.sqrt()), "{pulls:?}");
    assert!(
        (fit.temperature() - TEMPERATURE_K).abs() <= 0.1,
        "{}",
        fit.temperature()
    );
    let free = fit_with(None);
    assert!(free.converged);
    assert!(
        (free.temperature() - TEMPERATURE_K).abs() > 1.0,
        "{}",
        free.temperature()
    );
}

fn chain(setup: &Setup) -> Vec<FlightTimeGrid> {
    std::iter::successors(
        Some(
            FlightTimeGrid::new(
                &setup.edges,
                T0_US,
                FLIGHT_PATH_M,
                &setup.pulse.detector_pulse(),
            )
            .expect("grid"),
        ),
        |g| g.halved().ok(),
    )
    .collect()
}

fn predicted(
    grid: &FlightTimeGrid,
    beam: &dyn Fn(f64) -> f64,
    sample: &[(ResonanceData, f64)],
) -> Vec<f64> {
    predicted_at(grid, beam, sample, TEMPERATURE_K)
}

fn predicted_at(
    grid: &FlightTimeGrid,
    beam: &dyn Fn(f64) -> f64,
    sample: &[(ResonanceData, f64)],
    temperature_k: f64,
) -> Vec<f64> {
    let mut energies = grid.energies_ev();
    energies.reverse();
    let isotopes: Vec<ResonanceData> = sample.iter().map(|(data, _)| data.clone()).collect();
    let sigma = broadened_cross_sections(&energies, &isotopes, temperature_k, None, None)
        .expect("cross sections");
    let points = energies.len();
    let open: Vec<f64> = grid.flight_times_us().iter().map(|&u| beam(u)).collect();
    let transmitted: Vec<f64> = open
        .iter()
        .enumerate()
        .map(|(j, phi)| {
            let depth: f64 = sample
                .iter()
                .zip(&sigma)
                .map(|((_, n), s)| n * s[points - 1 - j])
                .sum();
            CHARGE_RATIO * phi * (-depth).exp()
        })
        .collect();
    let mut counts = grid.predict(&open).expect("counts");
    counts.extend(grid.predict(&transmitted).expect("counts"));
    counts
}

fn spread(fine: &[f64], coarse: &[f64]) -> f64 {
    fine.iter()
        .zip(coarse)
        .filter(|(f, _)| **f > 0.0)
        .map(|(f, c)| (f - c).powi(2) / f)
        .sum()
}

fn first_accepted(grids: &[FlightTimeGrid], counts: impl Fn(&FlightTimeGrid) -> Vec<f64>) -> usize {
    1 + grids
        .windows(2)
        .position(|pair| spread(&counts(&pair[1]), &counts(&pair[0])) <= BOUND)
        .expect("a pair within the bound")
}

#[test]
fn the_fit_is_on_the_finer_grid_of_the_first_pair_both_runs_leave_unchanged() {
    {
        let setup = standard();
        let isotope = hafnium_like(20.0);
        let counts = expected(&setup, &beam(1.0e8), &[(isotope.clone(), THIN)]);
        let observed: Vec<f64> = rounded(&counts.0)
            .into_iter()
            .chain(rounded(&counts.1))
            .collect();
        let (open, sample) = observed.split_at(counts.0.len());
        let fit = fit_counts(
            &measurement(
                &setup,
                (open.to_vec(), sample.to_vec()),
                &[(isotope.clone(), THIN)],
            ),
            &calibration(&setup),
        )
        .expect("fit");
        let fitted = [(isotope, fit.regions[0].densities[0])];
        let beam = |u: f64| fit.regions[0].beam.per_us(setup.t0_us + u);
        let grids = chain(&setup);
        let accepted = first_accepted(&grids, |grid| predicted(grid, &beam, &fitted));
        assert_eq!(fit.halvings, accepted);
        assert_eq!(fit.points, grids[accepted].flight_times_us().len());
        assert_eq!(fit.step_us, grids[accepted].step_us());
        let rebuilt = predicted(&grids[accepted], &beam, &fitted);
        for (run, rebuilt) in fit.regions[0]
            .predicted
            .iter()
            .zip(rebuilt.chunks(counts.0.len()))
        {
            assert_eq!(run.len(), rebuilt.len());
            assert!(
                run.iter()
                    .zip(rebuilt)
                    .all(|(f, r)| (f - r).abs() <= 1e-12 * r)
            );
        }
    }
    {
        let setup = kev_window();
        let first = FlightTimeGrid::new(
            &setup.edges,
            T0_US,
            FLIGHT_PATH_M,
            &setup.pulse.detector_pulse(),
        )
        .expect("grid");
        let j = first
            .flight_times_us()
            .iter()
            .position(|&u| u > 57.2)
            .expect("a point");
        let level = 1.0e4;
        let beam = move |u: f64| {
            let x = (u / 57.2).ln();
            level * (0.5 * x - 2.0 * x * x).exp()
        };
        let u_r = first.flight_times_us()[j] + 0.198 * first.step_us();
        let isotope = hafnium_like((CLOCK / u_r).powi(2));
        let sample = [(isotope.clone(), 0.17767)];
        let simulated = expected(&setup, &beam, &sample);
        let fit = fit_counts(
            &measurement(
                &setup,
                (rounded(&simulated.0), rounded(&simulated.1)),
                &sample,
            ),
            &calibration(&setup),
        )
        .expect("fit");
        let simulated: Vec<f64> = simulated.0.into_iter().chain(simulated.1).collect();
        let grids = chain(&setup);
        let halving_alone = first_accepted(&grids, |grid| predicted(grid, &beam, &sample));
        let missed = distance(
            &predicted(&grids[halving_alone], &beam, &sample),
            &simulated,
        );
        assert!(missed > BOUND, "the halving check alone misses {missed}");
        let resolved = distance(&predicted(&grids[fit.halvings], &beam, &sample), &simulated);
        assert!(resolved <= BOUND, "{resolved}");
    }
    {
        let setup = kev_window();
        let beam = kev_beam(1.0e4);
        let resonance_ev = kev_resonance_ev(&setup, 0.24);
        let isotope = hafnium_like(resonance_ev);
        let sample = [(isotope.clone(), 0.17767)];
        assert_eq!(rule_halvings(&setup, &isotope, resonance_ev, 5000.0), 0);
        let simulated = expected(&setup, &beam, &sample);
        let fit = fit_counts(
            &fitted_from(
                measurement(
                    &setup,
                    (rounded(&simulated.0), rounded(&simulated.1)),
                    &sample,
                ),
                5000.0,
            ),
            &calibration(&setup),
        )
        .expect("fit");
        let pull = (fit.temperature() - TEMPERATURE_K) / error_bar(&fit, 1);
        assert!(pull.abs() <= BOUND.sqrt(), "{pull}");
        let simulated: Vec<f64> = simulated.0.into_iter().chain(simulated.1).collect();
        let resolved = distance(
            &predicted(&chain(&setup)[fit.halvings], &beam, &sample),
            &simulated,
        );
        assert!(resolved <= BOUND, "{resolved}");
    }
    {
        // The truth's line is narrower than the model's at any temperature, so the fit
        // takes the temperature to its bound, where the next pass's grid passes the cap.
        let setup = Setup {
            edges: (120..=1700).map(f64::from).collect(),
            pulse: pulse(0.15, 50000.0),
            energy_range_ev: (1.0, 1500.0),
            simulator_step_us: 1.0 / 32.0,
            t0_us: T0_US,
            flight_path_m: FLIGHT_PATH_M,
        };
        let truth = synthetic_isotope(72, 180, 100.0, 0.01, 0.006);
        let model = synthetic_isotope(72, 180, 100.0, 0.01, 0.06);
        let simulated = expected(&setup, &beam(1.0e8), &[(truth, SATURATED)]);
        let fit = fit_counts(
            &fitted_from(
                measurement(
                    &setup,
                    (rounded(&simulated.0), rounded(&simulated.1)),
                    &[(model, SATURATED)],
                ),
                TEMPERATURE_K,
            ),
            &calibration(&setup),
        )
        .expect("a fit ended by the point cap");
        assert!(!fit.converged);
        let rule = fit.unconverged.clone().expect("rule");
        assert!(
            rule.starts_with("after pass 1 ")
                && rule.ends_with(&format!("more than {MAX_POINTS} points")),
            "{rule}"
        );
        assert!(fit.points <= MAX_POINTS && fit.temperature().is_finite());
    }
}

fn distance(fitted: &[f64], simulated: &[f64]) -> f64 {
    fitted
        .iter()
        .zip(simulated)
        .map(|(f, s)| (f - s).powi(2) / s)
        .sum()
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

fn draws(
    expected: &(Vec<f64>, Vec<f64>),
    seed: u64,
    counts_per_neutron: [f64; 2],
) -> (Vec<f64>, Vec<f64>) {
    (
        draw(&expected.0, seed, counts_per_neutron[0]),
        draw(&expected.1, seed + 1_000_000, counts_per_neutron[1]),
    )
}

#[test]
fn each_run_s_overdispersion_is_its_variance_over_its_poisson_variance() {
    let setup = standard();
    let isotope = hafnium_like(20.0);
    let sample = [(isotope, THIN)];
    let expected = [1.0e6, 2.0e6].map(|level| expected(&setup, &beam(level), &sample));
    let counts_per_neutron = [[3.0, 7.0], [5.0, 2.0]];
    let live = recorded(&setup, expected[1].clone(), &sample)
        .regions
        .remove(0);
    let (open_live, sample_live) = (
        live.open_live.expect("live"),
        live.sample_live.expect("live"),
    );
    let times = |mu: &[f64], live: &[f64]| mu.iter().zip(live).map(|(c, l)| c * l).collect();
    let thinned = (
        times(&expected[1].0, &open_live),
        times(&expected[1].1, &sample_live),
    );
    let fits: Vec<CountsFit> = (100..110)
        .map(|seed| {
            let mut m = measurement(
                &setup,
                draws(&expected[0], seed, counts_per_neutron[0]),
                &sample,
            );
            let mut second = measurement(
                &setup,
                draws(&thinned, seed + 500, counts_per_neutron[1]),
                &sample,
            );
            second.regions[0].open_live = Some(open_live.clone());
            second.regions[0].sample_live = Some(sample_live.clone());
            m.regions.extend(second.regions);
            let fit = fit_counts(&m, &calibration(&setup)).expect("fit");
            let open = fit_open_beam(
                &setup.edges,
                &m.regions[1].open_counts,
                &calibration(&setup),
                Some(&open_live),
                None,
            )
            .expect("open-beam fit");
            assert_eq!(fit.regions[1].overdispersion[0], open.overdispersion);
            fit
        })
        .collect();
    for (r, per_run) in counts_per_neutron.iter().enumerate() {
        let freedom =
            (expected[r].0.len() - fits[0].regions[r].beam.coefficients().len() - 1) as f64;
        let bound = 3.0 * (2.0 / freedom).sqrt() / (fits.len() as f64).sqrt();
        for (run, per_neutron) in per_run.iter().enumerate() {
            let mut ratios = Vec::new();
            for fit in &fits {
                assert!(fit.converged);
                ratios.push(fit.regions[r].overdispersion[run].expect("measured") / per_neutron);
            }
            let mean = ratios.iter().sum::<f64>() / ratios.len() as f64;
            assert!(
                (mean - 1.0).abs() <= bound,
                "region {r} run {run}: {mean} vs 1 ± {bound}"
            );
        }
    }
    for fit in &fits {
        let pulls = [0, 1].map(|i| (fit.regions[i].densities[0] - THIN) / error_bar(fit, i));
        assert!(pulls.iter().all(|p| p.abs() <= 4.0), "{pulls:?}");
    }
}

#[test]
fn black_bins_refuse_counts_hold_a_bounded_background_at_zero_and_rare_ones_leave_the_noise() {
    let setup = Setup {
        pulse: pulse(0.0, 200.0),
        ..standard()
    };
    let sample = [(hafnium_like(20.0), 4.0e3 / 7805.1)];
    let expected = expected(&setup, &beam(1.0e4), &sample);
    let (dark, rare) = (62, 57);
    assert!(expected.1[dark] < NEGLIGIBLE_PREDICTION);
    assert!((1e-8..1e-4).contains(&expected.1[rare]));

    let (open, mut counts) = (rounded(&expected.0), rounded(&expected.1));
    let mut m = measurement(&setup, (open.clone(), counts.clone()), &sample);
    counts[dark] = 1.0;
    m.regions
        .extend(measurement(&setup, (open, counts), &sample).regions);
    match fit_counts(&m, &calibration(&setup)) {
        Err(PipelineError::UnmodelledCounts {
            region,
            run,
            bin,
            counts,
            predicted,
        }) => {
            assert_eq!((region, run, bin, counts), (1, "sample", dark, 1.0));
            assert!(predicted < NEGLIGIBLE_PREDICTION, "{predicted}");
        }
        other => panic!("{other:?}"),
    }

    let counts = draws(&expected, 401, [1.0; 2]);
    let mut m = fitted_from(measurement(&setup, counts, &sample), TEMPERATURE_K);
    m.regions[0].background[0] = Value::Within {
        start: 1e-3,
        lower: 0.0,
        upper: f64::INFINITY,
    };
    let fit = fit_counts(&m, &calibration(&setup)).expect("fit");
    assert!(fit.converged);
    assert_eq!(fit.regions[0].background[0], 0.0);
    assert_eq!(fit.on_bound, [false, false, true]);
    assert!(error_bar(&fit, 0).is_finite() && error_bar(&fit, 1).is_finite());

    let counts_per_neutron = 7.0;
    let (open, mut counts) = draws(&expected, 400, [counts_per_neutron; 2]);
    counts[rare] = 1.0;
    let fit = fit_counts(
        &measurement(&setup, (open, counts), &sample),
        &calibration(&setup),
    )
    .expect("fit");
    let parameters = fit.regions[0].beam.coefficients().len() + 1;
    for (run, expected) in [&expected.0, &expected.1].into_iter().enumerate() {
        let ratio = fit.regions[0].overdispersion[run].expect("measured") / counts_per_neutron;
        let freedom = (expected.iter().filter(|&&mu| mu >= 1.0).count() - parameters) as f64;
        assert!(
            (ratio - 1.0).abs() <= 3.0 * (2.0 / freedom).sqrt(),
            "{run}: {ratio}"
        );
    }
}

#[test]
fn an_absent_isotope_is_fitted_on_its_bound() {
    let setup = standard();
    let isotope = hafnium_like(20.0);
    let expected = expected(&setup, &beam(1.0e4), &[(isotope.clone(), 0.0)]);
    for temperature_k in [Value::Known(TEMPERATURE_K), Value::Fitted(TEMPERATURE_K)] {
        let fits: Vec<CountsFit> = (500..506)
            .map(|seed| {
                let mut m = measurement(
                    &setup,
                    draws(&expected, seed, [1.0; 2]),
                    &[(isotope.clone(), THIN)],
                );
                m.material_mut().temperature_k = temperature_k;
                fit_counts(&m, &calibration(&setup)).expect("fit")
            })
            .collect();
        assert!(fits.iter().all(|fit| fit.regions[0].densities[0] >= 0.0));
        let absent: Vec<&CountsFit> = fits
            .iter()
            .filter(|fit| fit.regions[0].densities[0] == 0.0)
            .collect();
        assert!(!absent.is_empty(), "{temperature_k:?}");
        for fit in absent {
            let covariance = fit.covariance.as_ref().expect("covariance");
            assert!(
                covariance.data.iter().all(|v| v.is_nan()),
                "{temperature_k:?}"
            );
        }
    }
    let measured: Vec<CountsFit> = (500..503)
        .map(|seed| {
            let mut m = measurement(
                &setup,
                draws(&expected, seed, [1.0; 2]),
                &[(isotope.clone(), THIN)],
            );
            m.material_mut().isotopes[0].1 = Value::Measured {
                value: 0.0,
                sd: THIN,
            };
            fit_counts(&m, &calibration(&setup)).expect("fit")
        })
        .filter(|fit| fit.regions[0].densities[0] == 0.0)
        .collect();
    assert!(!measured.is_empty());
    for fit in measured {
        let pulls = fit.measured_pulls.expect("measured pulls");
        assert!(pulls.iter().all(|pull| pull.is_finite()), "{pulls:?}");
    }
    // A flight path held 0.12 % long wants arrivals earlier by a share of t that only a vanishing
    // prompt delay 3/α can approach, so α₀ goes to the bound where the counts stop following it.
    let truth = [2.1, 0.0, 0.06, 0.0, 0.23, 0.84, 0.55];
    let setup = calibration_foil(&truth, T0_US, FLIGHT_PATH_M);
    let span_ev = (3.0, 200.0);
    let counts = crate::expected(
        &setup,
        &beam(CALIBRATION_LEVEL),
        &calibration_sample(CALIBRATION_DENSITY),
    );
    let mut m = calibration_measurement(&setup, (rounded(&counts.0), rounded(&counts.1)));
    m.material_mut().temperature_k = Value::Known(TEMPERATURE_K);
    let pulse = |alpha_0: Value, fitted: Option<&CountsFit>| Pulse {
        alpha: [alpha_0, Value::Known(0.0)],
        beta: [
            fitted.map_or(Value::Fitted(0.07), |f| Value::Known(f.beta[0])),
            Value::Known(0.0),
        ],
        r: fitted.map_or(Value::Fitted(0.2), |f| Value::Known(f.r)),
        fwhm_squared_us2: fitted.map_or(Value::Fitted(0.6), |f| Value::Known(f.fwhm_squared_us2)),
        energy_span_ev: span_ev,
        ..known(&venus_pulse(&truth))
    };
    let held = |t0_us: Value, pulse: Pulse| Calibration {
        t0_us,
        flight_path_m: Value::Known(FLIGHT_PATH_M * 1.0012),
        pulse,
    };
    let fit = fit_counts(
        &m,
        &held(
            Value::Fitted(T0_US + 0.05),
            pulse(Value::Fitted(2.31), None),
        ),
    )
    .expect("a fit with α₀ on its bound");
    let edges = &setup.edges;
    // The prompt rate 3/(1e-3·finest step), over E^p_α at the span's low end.
    let rate = 3.0 / (1e-3 * (edges[edges.len() - 1] - edges[0]) / MAX_POINTS as f64);
    let bound = rate / span_ev.0.powf(truth[6]);
    assert!(
        (fit.alpha[0] - bound).abs() <= 1e-12 * bound,
        "{} {bound}",
        fit.alpha[0]
    );
    // In the covariance's order α₀ is the third fitted quantity, and alone on its bound.
    assert_eq!(fit.on_bound, [false, false, true, false, false, false]);
    let predicted = |alpha_0: f64| {
        let calibration = held(
            Value::Known(fit.t0_us),
            pulse(Value::Known(alpha_0), Some(&fit)),
        );
        expected_counts(
            &at_fit(&m, &fit),
            &calibration,
            &[fit.regions[0].beam.clone()],
            None,
        )
        .expect("expected counts")
        .regions
    };
    // The Poisson deviance of the first region's counts at ten times the bound from those at it.
    let distance = |at: &[[Vec<f64>; 2]], beyond: &[[Vec<f64>; 2]]| -> f64 {
        (at[0].iter().zip(&beyond[0]))
            .flat_map(|(a, b)| a.iter().zip(b))
            .map(|(&a, &b)| 2.0 * half_deviance(a, b))
            .sum()
    };
    let apart = distance(&predicted(bound), &predicted(10.0 * bound));
    // Far below one unit of deviance: no counts tell the bound from any larger rate.
    assert!(apart < 1e-3, "{apart}");
    // Held all storage with the flight path held long, a pulse with no storage term wants a
    // vanishing storage delay 1/β, so β₀ goes to the bound where the counts stop following it.
    let truth = [2.1, 0.0, 0.06, 0.0, 0.0, 0.84, 0.55];
    let setup = calibration_foil(&truth, T0_US, FLIGHT_PATH_M);
    let counts = crate::expected(
        &setup,
        &beam(CALIBRATION_LEVEL),
        &calibration_sample(CALIBRATION_DENSITY),
    );
    let mut m = calibration_measurement(&setup, (rounded(&counts.0), rounded(&counts.1)));
    m.material_mut().temperature_k = Value::Known(TEMPERATURE_K);
    let storage = Calibration {
        t0_us: Value::Fitted(T0_US + 0.05),
        flight_path_m: Value::Known(FLIGHT_PATH_M * 1.0012),
        pulse: Pulse {
            beta: [Value::Fitted(0.07), Value::Known(0.0)],
            r: Value::Known(1.0),
            energy_span_ev: span_ev,
            ..known(&venus_pulse(&truth))
        },
    };
    let fit = fit_counts(&m, &storage).expect("a fit with β₀ on its bound");
    let edges = &setup.edges;
    let p_beta = match storage.pulse.exponents[1] {
        Value::Known(p) => p,
        ref other => panic!("{other:?}"),
    };
    // The storage rate 1/(1e-3·finest step), over E^p_β at the span's low end.
    let bound = 1.0
        / (1e-3 * (edges[edges.len() - 1] - edges[0]) / MAX_POINTS as f64)
        / span_ev.0.powf(p_beta);
    assert!(
        (fit.beta[0] - bound).abs() <= 1e-12 * bound,
        "{} {bound}",
        fit.beta[0]
    );
    // β₀, the last fitted quantity, alone on its bound.
    assert_eq!(fit.on_bound.last(), Some(&true), "{:?}", fit.on_bound);
    assert_eq!(
        fit.on_bound.iter().filter(|b| **b).count(),
        1,
        "{:?}",
        fit.on_bound
    );
    let predicted = |beta_0: f64| {
        let calibration = Calibration {
            t0_us: Value::Known(fit.t0_us),
            pulse: Pulse {
                beta: [Value::Known(beta_0), Value::Known(0.0)],
                ..storage.pulse.clone()
            },
            ..storage.clone()
        };
        expected_counts(
            &at_fit(&m, &fit),
            &calibration,
            &[fit.regions[0].beam.clone()],
            None,
        )
        .expect("expected counts")
        .regions
    };
    let apart = distance(&predicted(bound), &predicted(10.0 * bound));
    assert!(apart < 1e-3, "{apart}");
}

/// `measurement` with each isotope density held at its value in `fit`.
fn at_fit(measurement: &Measurement, fit: &CountsFit) -> Measurement {
    let mut held = measurement.clone();
    let material = held.material_mut();
    for ((_, density), &fitted) in material.isotopes.iter_mut().zip(&fit.regions[0].densities) {
        *density = Value::Known(fitted);
    }
    held
}

fn inverse(mut a: Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    let n = a.len();
    let mut inv: Vec<Vec<f64>> = (0..n)
        .map(|i| (0..n).map(|j| f64::from(u8::from(i == j))).collect())
        .collect();
    for col in 0..n {
        let pivot = (col..n)
            .max_by(|&x, &y| a[x][col].abs().total_cmp(&a[y][col].abs()))
            .expect("a row");
        a.swap(col, pivot);
        inv.swap(col, pivot);
        let p = a[col][col];
        for j in 0..n {
            a[col][j] /= p;
            inv[col][j] /= p;
        }
        for row in (0..n).filter(|&r| r != col) {
            let f = a[row][col];
            for j in 0..n {
                a[row][j] -= f * a[col][j];
                inv[row][j] -= f * inv[col][j];
            }
        }
    }
    inv
}

#[test]
fn the_covariance_is_the_inverse_of_the_information_in_the_counts_and_measurements() {
    covariance_against_information(Value::Known(TEMPERATURE_K), false);
    covariance_against_information(
        Value::Measured {
            value: TEMPERATURE_K,
            sd: 0.02 * TEMPERATURE_K,
        },
        true,
    );
}

fn covariance_against_information(temperature: Value, noisy: bool) {
    let setup = standard();
    let text = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/data/endf/Ta-181-file32.endf"),
    )
    .expect("fixture");
    let tantalum = parse_endf_file2(&text).expect("File 2");
    let truth = [(hafnium_like(20.0), 3.0 / 7805.1), (tantalum, 1.5 / 7805.1)];
    let counts = with_background(&setup, &beam(1.0e6), &truth, TEMPERATURE_K, TERMS);
    let mut m = recorded(&setup, counts, &truth);
    m.material_mut().temperature_k = temperature;
    m.normalization = Value::Fitted(TERMS[0]);
    m.regions[0].background[0] = Value::Fitted(TERMS[1]);
    m.regions[0].background[1] = Value::Fitted(TERMS[2]);
    m.regions[0].background[2] = Value::Known(TERMS[3]);
    let fitted_temperature = !matches!(temperature, Value::Known(_));
    let first_term = truth.len() + usize::from(fitted_temperature);
    let measured: Vec<(usize, f64, f64)> = if noisy {
        m.regions[0].sample_counts = draw(&m.regions[0].sample_counts, 500, 7.0);
        let (density_sd, a_sd, b0_sd) = (0.05 * truth[0].1, 0.01 * TERMS[0], 0.2 * TERMS[1]);
        m.material_mut().isotopes[0].1 = Value::Measured {
            value: truth[0].1,
            sd: density_sd,
        };
        m.normalization = Value::Measured {
            value: TERMS[0],
            sd: a_sd,
        };
        m.regions[0].background[0] = Value::Measured {
            value: TERMS[1],
            sd: b0_sd,
        };
        let mut tantalum = parse_resonance_covariance(&text, &truth[1].0, 22.0..=24.0)
            .expect("File 32")
            .expect("listed");
        let widths = |p: usize| {
            [1, 4]
                .contains(&p)
                .then(|| 6.0 * tantalum.covariance[7 * p].sqrt())
        };
        let coupled: Vec<f64> = (0..36)
            .map(|k| {
                tantalum.covariance[k]
                    + widths(k / 6).zip(widths(k % 6)).map_or(0.0, |(a, b)| a * b)
            })
            .collect();
        tantalum.covariance = coupled.into();
        m.material_mut().covariances =
            vec![(0, synthetic_covariance(&truth[0].0, 0.0)), (1, tantalum)];
        let temperature = match temperature {
            Value::Measured { value, sd } => Some((truth.len(), value, sd)),
            _ => None,
        };
        [(0, truth[0].1, density_sd)]
            .into_iter()
            .chain(temperature)
            .chain([
                (first_term, TERMS[0], a_sd),
                (first_term + 1, TERMS[1], b0_sd),
            ])
            .collect()
    } else {
        Vec::new()
    };
    let fit = fit_counts(&m, &calibration(&setup)).expect("fit");
    let overdispersion = fit.regions[0]
        .overdispersion
        .map(|phi| phi.expect("measured"));
    let deviance: f64 = [&m.regions[0].open_counts, &m.regions[0].sample_counts]
        .iter()
        .zip(&fit.regions[0].predicted)
        .zip(overdispersion)
        .map(|((y, mu), phi)| {
            let half: f64 = y
                .iter()
                .zip(mu)
                .map(|(&y, &mu)| {
                    let d = (y - mu) / mu;
                    mu * ((1.0 + d) * d.ln_1p() - d)
                })
                .sum();
            half / phi
        })
        .sum();
    assert!(
        (deviance / fit.deviance - 1.0).abs() <= 1e-9,
        "{deviance} vs {}",
        fit.deviance
    );
    let quantities = first_term + 3;
    let (low, high) = FlightTimeGrid::new(
        &setup.edges,
        T0_US,
        FLIGHT_PATH_M,
        &setup.pulse.detector_pulse(),
    )
    .expect("grid")
    .range_us();
    let beam_times = |index: Option<usize>, step: f64| {
        let beam = fit.regions[0].beam.clone();
        move |u: f64| {
            if !(low..=high).contains(&u) {
                return 0.0;
            }
            let slope: f64 = index.map_or(0.0, |i| {
                beam.basis(setup.t0_us + u)
                    .iter()
                    .filter(|p| p.0 == i)
                    .map(|p| p.1)
                    .sum()
            });
            beam.per_us(setup.t0_us + u) * (step * slope).exp()
        }
    };
    let mut terms = [fit.normalization; 4];
    terms[1..].copy_from_slice(&fit.regions[0].background[..3]);
    let estimates: Vec<f64> = fit.regions[0]
        .densities
        .iter()
        .chain(fitted_temperature.then_some(&fit.temperature()))
        .chain(&terms[..3])
        .copied()
        .collect();
    let truths = truth
        .iter()
        .map(|(_, n)| n)
        .chain(fitted_temperature.then_some(&TEMPERATURE_K))
        .chain(&TERMS[..3]);
    for (i, (x, truth)) in estimates.iter().zip(truths).enumerate().filter(|_| !noisy) {
        let pull = (x - truth) / error_bar(&fit, i);
        assert!(pull.abs() <= BOUND.sqrt(), "{i}: {pull}");
    }
    let fitted: Vec<(ResonanceData, f64)> = truth
        .iter()
        .zip(&fit.regions[0].densities)
        .map(|((data, _), &n)| (data.clone(), n))
        .collect();
    let live: Vec<f64> = m.regions[0]
        .open_live
        .iter()
        .chain(&m.regions[0].sample_live)
        .flatten()
        .copied()
        .collect();
    let joined = |(open, sample): (Vec<f64>, Vec<f64>)| -> Vec<f64> {
        let counts = open.into_iter().chain(sample);
        counts.zip(&live).map(|(c, l)| l * c).collect()
    };
    let temperature_k = fit.temperature();
    let beam = beam_times(None, 0.0);
    let mu = joined(with_background(
        &setup,
        &beam,
        &fitted,
        temperature_k,
        terms,
    ));
    let coefficients = fit.regions[0].beam.coefficients().len();
    let columns: Vec<Vec<f64>> = (0..coefficients + quantities)
        .map(|p| {
            let shifted = |sign: f64| {
                if p < coefficients {
                    let h = 1e-4;
                    let beam = beam_times(Some(p), sign * h);
                    let counts = with_background(&setup, &beam, &fitted, temperature_k, terms);
                    return (joined(counts), h);
                }
                let (mut sample, mut kelvin, mut shifted) = (fitted.clone(), temperature_k, terms);
                let q = p - coefficients;
                let value = if q < fitted.len() {
                    &mut sample[q].1
                } else if q < first_term {
                    &mut kelvin
                } else {
                    &mut shifted[q - first_term]
                };
                let h = 1e-4 * *value;
                *value += sign * h;
                let counts = with_background(&setup, &beam, &sample, kelvin, shifted);
                (joined(counts), h)
            };
            let ((up, h), (down, _)) = (shifted(1.0), shifted(-1.0));
            up.iter()
                .zip(&down)
                .map(|(a, b)| (a - b) / (2.0 * h))
                .collect()
        })
        .collect();
    let bins = mu.len() / 2;
    let mut information: Vec<Vec<f64>> = columns
        .iter()
        .map(|a| {
            columns
                .iter()
                .map(|b| {
                    a.iter()
                        .zip(b)
                        .zip(&mu)
                        .enumerate()
                        .filter(|(_, (_, m))| **m > 0.0)
                        .map(|(k, ((x, y), m))| x * y / (m * overdispersion[k / bins]))
                        .sum()
                })
                .collect()
        })
        .collect();
    let counts_only = inverse(information.clone());
    for &(q, _, sd) in &measured {
        let p = coefficients + q;
        let ratio = counts_only[p][p] / (sd * sd);
        assert!(
            (0.1..=10.0).contains(&ratio),
            "{q}: the counts' variance is {ratio} times the measurement's"
        );
        information[p][p] += sd.powi(-2);
    }
    let conditional = inverse(information);
    let mut oracle = conditional.clone();
    let carried = m.material_mut().covariances.clone();
    let listed: Vec<(usize, &ResonanceCovariance, usize)> = carried
        .iter()
        .flat_map(|(i, c)| (0..3 * c.resonances.len()).map(move |q| (*i, c, q)))
        .collect();
    let cross: Vec<Vec<f64>> = listed
        .iter()
        .map(|&(i, block, q)| {
            let shifted = |sign: f64| {
                let mut sample = fitted.clone();
                let [a, b, c] = block.resonances[q / 3];
                let r = &mut sample[i].0.ranges[a].l_groups[b].resonances[c];
                let value = match q % 3 {
                    0 => &mut r.energy,
                    1 => &mut r.gn,
                    _ => &mut r.gg,
                };
                let h = 1e-4 * *value;
                *value += sign * h;
                (
                    joined(with_background(
                        &setup,
                        &beam,
                        &sample,
                        temperature_k,
                        terms,
                    )),
                    h,
                )
            };
            let ((up, h), (down, _)) = (shifted(1.0), shifted(-1.0));
            let slope: Vec<f64> = up
                .iter()
                .zip(&down)
                .map(|(a, b)| (a - b) / (2.0 * h))
                .collect();
            columns
                .iter()
                .map(|column| {
                    (0..mu.len())
                        .filter(|&k| mu[k] > 0.0)
                        .map(|k| column[k] * slope[k] / (mu[k] * overdispersion[k / bins]))
                        .sum()
                })
                .collect()
        })
        .collect();
    let prior = |a: usize, b: usize| {
        let ((i, block, p), (j, _, q)) = (listed[a], listed[b]);
        if i == j {
            block.covariance[3 * block.resonances.len() * p + q]
        } else {
            0.0
        }
    };
    let n = oracle.len();
    let sensitivity: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            cross
                .iter()
                .map(|c| -(0..n).map(|j| oracle[i][j] * c[j]).sum::<f64>())
                .collect()
        })
        .collect();
    for i in 0..n {
        for j in 0..n {
            oracle[i][j] += (0..listed.len())
                .flat_map(|a| (0..listed.len()).map(move |b| (a, b)))
                .map(|(a, b)| sensitivity[i][a] * prior(a, b) * sensitivity[j][b])
                .sum::<f64>();
        }
    }
    const TOLERANCE: f64 = 1e-4;
    let tantalum = coefficients + 1;
    let across: f64 = (0..listed.len())
        .flat_map(|a| (0..listed.len()).map(move |b| (a, b)))
        .filter(|&(a, b)| {
            listed[a].0 == 1 && listed[b].0 == 1 && listed[a].2 / 3 != listed[b].2 / 3
        })
        .map(|(a, b)| sensitivity[tantalum][a] * prior(a, b) * sensitivity[tantalum][b])
        .sum();
    assert!(
        !noisy || across.abs() > 10.0 * TOLERANCE * oracle[tantalum][tantalum],
        "{across} vs {}",
        oracle[tantalum][tantalum]
    );
    let covariance = fit.covariance.expect("covariance");
    for i in 0..quantities {
        for j in 0..quantities {
            let expected = oracle[coefficients + i][coefficients + j];
            let scale = (oracle[coefficients + i][coefficients + i]
                * oracle[coefficients + j][coefficients + j])
                .sqrt();
            assert!(
                (covariance.get(i, j) - expected).abs() <= TOLERANCE * scale,
                "{temperature:?} {i}, {j}: {} vs {expected}",
                covariance.get(i, j)
            );
        }
    }
    assert_eq!(fit.nuclear_covariance.is_some(), !listed.is_empty());
    if let Some(nuclear) = &fit.nuclear_covariance {
        for i in 0..quantities {
            for j in 0..quantities {
                let (p, q) = (coefficients + i, coefficients + j);
                let expected = oracle[p][q] - conditional[p][q];
                let scale = (oracle[p][p] * oracle[q][q]).sqrt();
                assert!(
                    (nuclear.get(i, j) - expected).abs() <= TOLERANCE * scale,
                    "{temperature:?} File 32 term {i}, {j}: {} vs {expected}",
                    nuclear.get(i, j)
                );
            }
        }
    }
    let pulls = fit.measured_pulls.expect("measured pulls");
    assert_eq!(pulls.len(), measured.len());
    for (&(q, value, sd), pull) in measured.iter().zip(pulls) {
        let p = coefficients + q;
        let variance = 2.0 * conditional[p][p] - oracle[p][p];
        let expected = (estimates[q] - value) / (sd * sd - variance).sqrt();
        assert!(
            (pull - expected).abs() <= 1e-2 * (1.0 + expected.abs()),
            "{q}: {pull} vs {expected}"
        );
    }
}

fn synthetic_covariance(data: &ResonanceData, energy_sd: f64) -> ResonanceCovariance {
    let r = &data.ranges[0].l_groups[0].resonances[0];
    let sd = [energy_sd, 0.05 * r.gn, 0.05 * r.gg];
    let correlation = [[1.0, 0.2, 0.0], [0.2, 1.0, -0.7], [0.0, -0.7, 1.0]];
    ResonanceCovariance {
        resonances: vec![[0, 0, 0]],
        covariance: (0..9)
            .map(|k| sd[k / 3] * correlation[k / 3][k % 3] * sd[k % 3])
            .collect(),
    }
}

#[test]
fn measurements_the_fit_does_not_describe_are_refused() {
    {
        let setup = standard();
        let isotope = hafnium_like(20.0);
        let counts = expected(&setup, &beam(1.0e4), &[(isotope.clone(), THIN)]);
        let good = measurement(
            &setup,
            (rounded(&counts.0), rounded(&counts.1)),
            &[(isotope.clone(), THIN)],
        );
        let refused = |change: &dyn Fn(&mut Measurement)| {
            let mut m = good.clone();
            change(&mut m);
            fit_counts(&m, &calibration(&setup)).expect_err("refused")
        };
        let invalid = |change: &dyn Fn(&mut Measurement)| {
            assert!(matches!(
                refused(change),
                PipelineError::InvalidParameter(_)
            ));
        };
        assert!(matches!(
            refused(&|m| {
                m.regions[0].sample_counts.pop();
            }),
            PipelineError::ShapeMismatch(_)
        ));
        assert!(matches!(
            refused(&|m| m.regions[0].sample_live = Some(vec![1.0; 3])),
            PipelineError::ShapeMismatch(_)
        ));
        invalid(&|m| m.regions[0].sample_live = Some(vec![0.0; m.regions[0].sample_counts.len()]));
        invalid(&|m| m.regions[0].open_live = Some(vec![f64::NAN; m.regions[0].open_counts.len()]));
        invalid(&|m| m.regions[0].sample_counts[5] += 0.5);
        invalid(&|m| m.regions[0].sample_counts[5] = -1.0);
        invalid(&|m| m.regions[0].sample_counts.iter_mut().for_each(|c| *c = 0.0));
        invalid(&|m| m.charge_ratio = 0.0);
        invalid(&|m| m.charge_ratio = f64::NAN);
        invalid(&|m| m.normalization = Value::Fitted(0.0));
        invalid(&|m| m.normalization = Value::Known(0.0));
        invalid(&|m| m.normalization = Value::Known(f64::INFINITY));
        invalid(&|m| m.regions[0].background[1] = Value::Fitted(f64::NAN));
        let half_a_bin = 0.5 * (setup.edges[1] - setup.edges[0]);
        invalid(&|m| {
            m.time_background[1] = Value::Fitted(1.0e3);
            m.time_background[2] = Value::Fitted(half_a_bin);
        });
        for sd in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            invalid(&|m| m.material_mut().temperature_k = Value::Measured { value: 300.0, sd });
        }
        let filter = |isotopes: Vec<(ResonanceData, f64)>| Filter {
            isotopes,
            areal_density: Value::Fitted(1.0e-4),
            temperature_k: TEMPERATURE_K,
        };
        let mut short = synthetic_isotope(48, 113, 24.0, 0.01, 0.06);
        short.ranges[0].energy_high = 15.0;
        invalid(&|m| m.filter = Some(filter(vec![(short.clone(), 1.0)])));
        invalid(&|m| {
            m.material_mut().covariances = vec![(0, synthetic_covariance(&isotope, 0.01))];
            m.filter = Some(filter(vec![(isotope.clone(), 1.0)]));
        });
        let covariance = synthetic_covariance(&isotope, 0.01);
        let listing = |resonances: Vec<[usize; 3]>, covariance: &[f64]| {
            let covariance = covariance.into();
            vec![(
                0,
                ResonanceCovariance {
                    resonances,
                    covariance,
                },
            )]
        };
        let one = |covariance: &[f64]| listing(vec![[0, 0, 0]], covariance);
        let mut asymmetric = covariance.covariance.to_vec();
        asymmetric[1] *= 0.5;
        for listed in [
            vec![(1, covariance.clone())],
            vec![(0, covariance.clone()), (0, covariance.clone())],
            listing(vec![[0, 0, 1]], &covariance.covariance),
            one(&covariance.covariance[..8]),
            listing(Vec::new(), &[]),
            listing(vec![[0, 0, 0]; 2], &[0.0; 36]),
            one(&asymmetric),
            one(&[0.0, 1e-8, 0.0, 1e-8, 1e-6, 0.0, 0.0, 0.0, 1e-8]),
            one(&[1e-2, 0.0, 0.0, 0.0, 1e-18, -3e-18, 0.0, -3e-18, 1e-18]),
            one(&[1e308, 1e308, 0.0, 0.0, 1e308, 0.0, 0.0, 0.0, 1e308]),
            one(&[1e308, 1.5e308, 0.0, 1.5e308, 1e308, 0.0, 0.0, 0.0, 1e308]),
        ] {
            invalid(&|m| m.material_mut().covariances = listed.clone());
        }
        invalid(&|m| {
            m.material_mut().covariances = vec![(0, covariance.clone())];
            m.regions.push(m.regions[0].clone());
        });
        invalid(&|m| {
            m.regions.push(m.regions[0].clone());
            m.material_mut().covariances = vec![(0, covariance.clone())];
        });
        for (capture_gammas, in_scatter) in [
            (Value::Fitted(0.01), Value::Known(0.0)),
            (Value::Known(0.01), Value::Known(0.0)),
            (Value::Known(0.0), Value::Fitted(0.01)),
            (Value::Known(0.0), Value::Known(0.01)),
        ] {
            let message = match refused(&|m| {
                m.regions.push(m.regions[0].clone());
                m.regions[1].material = None;
                m.regions[1].capture_gammas = capture_gammas;
                m.regions[1].in_scatter = in_scatter;
            }) {
                PipelineError::InvalidParameter(message) => message,
                other => panic!("{other}"),
            };
            assert!(message.contains("in-scatter must be known 0"), "{message}");
        }
        let lowest_ev = *chain(&setup)[0].energies_ev().last().expect("a grid");
        let below = synthetic_isotope(74, 182, 0.995 * lowest_ev, 0.01, 0.06);
        let message = match refused(&|m| {
            m.regions[0].in_scatter = Value::Fitted(0.1);
            m.material_mut()
                .isotopes
                .push((below.clone(), Value::Known(1e-4)));
        }) {
            PipelineError::InvalidParameter(message) => message,
            other => panic!("{other}"),
        };
        assert!(message.contains("in-scatter of region 0"), "{message}");
        for grid in [[usize::MAX / 2 + 1, 2], [0, 4], [1025, 1024]] {
            invalid(&|m| {
                m.spread = Some(Spread {
                    share: Value::Known(0.1),
                    kernel: vec![(1.0, 1.0)],
                    grid,
                    cells: vec![vec![[0, 0]]],
                });
            });
        }
        let bins = setup.edges.len() - 1;
        let scatter = |fraction: f64, mean: Vec<f64>| EnvironmentScatter {
            fraction: Value::Known(fraction),
            source: ScatterSource::Measured {
                total: [vec![1.0; bins], mean],
                photons: None,
            },
        };
        for (fraction, mean) in [
            (1.5, vec![1.0; bins]),
            (0.1, vec![1.0; bins - 1]),
            (0.1, vec![-1.0; bins]),
            (0.1, vec![f64::NAN; bins]),
        ] {
            invalid(&|m| m.environment_scatter = Some(scatter(fraction, mean.clone())));
        }
        for photons in [
            vec![0.0; bins - 1],
            vec![-1.0; bins],
            vec![f64::NAN; bins],
            vec![2.0; bins],
        ] {
            invalid(&|m| {
                m.environment_scatter = Some(EnvironmentScatter {
                    fraction: Value::Known(0.1),
                    source: ScatterSource::Measured {
                        total: [vec![1.0; bins], vec![1.0; bins]],
                        photons: Some([vec![0.0; bins], photons.clone()]),
                    },
                })
            });
        }
        invalid(&|m| {
            m.environment_scatter = Some(scatter(0.1, vec![1.0; bins]));
            m.spread = Some(Spread {
                share: Value::Known(0.1),
                kernel: vec![(1.0, 1.0)],
                grid: [1, 1],
                cells: vec![vec![[0, 0]]],
            });
        });
        let mut trace = good.clone();
        (trace.regions[0].open_counts, trace.regions[0].sample_counts) =
            draws(&counts, 0, [1.0; 2]);
        let tungsten = synthetic_isotope(74, 182, 24.0, 0.01, 0.06);
        let measured = Value::Measured {
            value: 0.0,
            sd: 0.2 * THIN,
        };
        trace.material_mut().isotopes.push((tungsten, measured));
        trace.material_mut().covariances = vec![(0, covariance.clone())];
        let fit = fit_counts(&trace, &calibration(&setup)).expect("fit");
        assert!(fit.on_bound[1], "{:?}", fit.on_bound);
        assert!(fit.measured_pulls.expect("pulls")[0].is_finite());
        let mut overlapping = covariance.covariance.to_vec();
        overlapping[5] *= 1.6;
        overlapping[7] *= 1.6;
        invalid(&|m| m.material_mut().covariances = one(&overlapping));
        let pulse = |change: &dyn Fn(&mut Pulse)| {
            let mut pulse = calibration(&setup).pulse;
            change(&mut pulse);
            pulse
        };
        for (t0_us, flight_path_m, pulse) in [
            (
                Value::Known(f64::NAN),
                Value::Known(FLIGHT_PATH_M),
                pulse(&|_| {}),
            ),
            (Value::Known(T0_US), Value::Known(0.0), pulse(&|_| {})),
            (
                Value::Known(T0_US),
                Value::Fitted(-FLIGHT_PATH_M),
                pulse(&|_| {}),
            ),
            (
                Value::Measured {
                    value: T0_US,
                    sd: 0.0,
                },
                Value::Known(FLIGHT_PATH_M),
                pulse(&|_| {}),
            ),
            (
                Value::Known(T0_US),
                Value::Known(FLIGHT_PATH_M),
                pulse(&|p| p.alpha[0] = Value::Known(-0.05)),
            ),
            (
                Value::Known(T0_US),
                Value::Known(FLIGHT_PATH_M),
                pulse(&|p| p.r = Value::Fitted(1.5)),
            ),
            (
                Value::Known(T0_US),
                Value::Known(FLIGHT_PATH_M),
                pulse(&|p| p.fwhm_squared_us2 = Value::Known(f64::NAN)),
            ),
            (
                Value::Known(T0_US),
                Value::Known(FLIGHT_PATH_M),
                pulse(&|p| {
                    p.beta = [Value::Known(0.0); 2];
                    p.r = Value::Known(0.0);
                }),
            ),
            (
                Value::Known(T0_US),
                Value::Known(FLIGHT_PATH_M),
                pulse(&|p| p.energy_span_ev = (0.0, 200.0)),
            ),
        ] {
            let calibration = Calibration {
                t0_us,
                flight_path_m,
                pulse,
            };
            assert!(matches!(
                fit_counts(&good, &calibration),
                Err(PipelineError::InvalidParameter(_))
            ));
            assert!(matches!(
                fit_open_beam(
                    &good.time_edges_us,
                    &good.regions[0].open_counts,
                    &calibration,
                    None,
                    None
                ),
                Err(PipelineError::InvalidParameter(_))
            ));
        }
        let black = [(isotope.clone(), 4.0e3 / 7805.1)];
        let counts = expected(&setup, &beam(1.0e4), &black);
        let mut empty = measurement(&setup, (rounded(&counts.0), rounded(&counts.1)), &black);
        empty.regions[0].background[0] = Value::Fitted(-1e-5);
        match fit_counts(&empty, &calibration(&setup)) {
            Err(PipelineError::UnmodelledCounts {
                run: "sample",
                counts: 0.0,
                predicted,
                ..
            }) => assert!(predicted < 0.0, "{predicted}"),
            other => panic!("{other:?}"),
        }
        let mut huge = good.clone();
        huge.normalization = Value::Known(1e308);
        match fit_counts(&huge, &calibration(&setup)) {
            Err(PipelineError::UnmodelledCounts {
                run: "sample",
                predicted,
                ..
            }) => assert!(!predicted.is_finite(), "{predicted}"),
            other => panic!("{other:?}"),
        }
        invalid(&|m| m.material_mut().isotopes.clear());
        invalid(&|m| m.regions.clear());
        invalid(&|m| m.regions[0].material = None);
        invalid(&|m| {
            m.material_mut()
                .isotopes
                .push((isotope.clone(), Value::Fitted(THIN)))
        });
        invalid(&|m| m.material_mut().isotopes[0].1 = Value::Known(-1.0));
        invalid(&|m| m.material_mut().isotopes[0].1 = Value::Fitted(f64::NAN));
        for (lower, upper) in [(2.0 * THIN, 3.0 * THIN), (THIN, THIN), (-THIN, 2.0 * THIN)] {
            invalid(&|m| {
                m.material_mut().isotopes[0].1 = Value::Within {
                    start: THIN,
                    lower,
                    upper,
                }
            });
        }
        for temperature_k in [0.5, 6000.0, f64::NAN] {
            invalid(&|m| m.material_mut().temperature_k = Value::Known(temperature_k));
            invalid(&|m| m.material_mut().temperature_k = Value::Fitted(temperature_k));
        }
        invalid(&|m| {
            m.material_mut().isotopes[0].0.ranges[0].l_groups[0].resonances[0].energy = f64::NAN
        });
        invalid(&|m| {
            m.material_mut().isotopes[0].0.ranges[0].l_groups[0].resonances[0].gg = f64::NAN
        });
        invalid(&|m| m.material_mut().isotopes[0].0.ranges[0].target_spin = f64::NAN);
        invalid(&|m| m.material_mut().isotopes[0].0.ranges[0].energy_high = 20.0);

        let top_ev = FlightTimeGrid::new(
            &setup.edges,
            T0_US,
            FLIGHT_PATH_M,
            &setup.pulse.detector_pulse(),
        )
        .expect("grid")
        .energies_ev()[0];
        let reach = |temperature_k: f64| {
            let u = DopplerParams::new(temperature_k, isotope.awr)
                .expect("doppler")
                .u();
            (top_ev.sqrt() + SUPPORT_X * u).powi(2)
        };
        let mut between = good.clone();
        between.material_mut().isotopes[0].0.ranges[0].energy_high =
            0.5 * (reach(TEMPERATURE_K) + reach(5000.0));
        assert!(fit_counts(&between, &calibration(&setup)).is_ok());
        assert!(matches!(
            fit_counts(&fitted_from(between, TEMPERATURE_K), &calibration(&setup)),
            Err(PipelineError::InvalidParameter(_))
        ));

        let slow = Setup {
            edges: (1350..=1420).map(f64::from).collect(),
            ..standard()
        };
        let light = synthetic_isotope(1, 1, 1.5, 0.01, 0.06);
        let bins = slow.edges.len() - 1;
        assert!(matches!(
            fit_counts(
                &measurement(
                    &slow,
                    (vec![100.0; bins], vec![100.0; bins]),
                    &[(light, 1e-3)]
                ),
                &calibration(&slow),
            ),
            Err(PipelineError::InvalidParameter(_))
        ));
    }
    {
        let setup = reaching_the_window(standard());
        let line = [(synthetic_isotope(73, 181, 13.9, 0.01, 0.06), THIN)];
        let counts = expected(&setup, &beam(1.0e4), &line);
        for (energy_ev, reason) in [
            ((14.2, 13.6), "misplaced"),
            ((0.0, 14.2), "misplaced"),
            ((13.6, 14.2), " "),
        ] {
            let mut m = measurement(&setup, (rounded(&counts.0), rounded(&counts.1)), &line);
            m.material_mut().excluded_ranges = vec![ExcludedRange {
                energy_ev,
                reason: reason.into(),
            }];
            assert!(matches!(
                fit_counts(&m, &calibration(&setup)),
                Err(PipelineError::InvalidParameter(_))
            ));
        }
    }
}

fn two_resonances() -> ResonanceData {
    synthetic_isotope_multi(72, 180, &[(20.0, 0.01, 0.06), (25.0, 0.0002, 0.06)])
}

fn rule_halvings(
    setup: &Setup,
    isotope: &ResonanceData,
    resonance_ev: f64,
    temperature_k: f64,
) -> usize {
    let width_ev = 2.0
        * std::f64::consts::LN_2.sqrt()
        * DopplerParams::new(temperature_k, isotope.awr)
            .expect("doppler")
            .doppler_width(resonance_ev);
    let rule_us = 0.5 * CLOCK / resonance_ev.sqrt() * width_ev / (2.0 * resonance_ev);
    chain(setup)
        .iter()
        .position(|grid| grid.step_us() <= rule_us)
        .expect("a grid within the rule")
}

fn kev_window() -> Setup {
    Setup {
        edges: (52..=69).map(f64::from).collect(),
        pulse: pulse(0.0, 3000.0),
        energy_range_ev: (300.0, 3000.0),
        simulator_step_us: 1.0 / 128.0,
        t0_us: T0_US,
        flight_path_m: FLIGHT_PATH_M,
    }
}

#[test]
fn density_and_temperature_are_recovered_from_starts_on_either_side() {
    {
        let setup = standard();
        let cases = [
            (hafnium_like(20.0), THIN, 300.0, vec![200.0, 1000.0]),
            (two_resonances(), SATURATED, 300.0, vec![200.0, 1000.0]),
            (hafnium_like(20.0), THIN, 1500.0, vec![300.0, 3000.0]),
            (two_resonances(), SATURATED, 1500.0, vec![300.0, 3000.0]),
        ];
        for (isotope, density, truth_k, starts_k) in cases {
            let counts = expected_at(&setup, &beam(1.0e6), &[(isotope.clone(), density)], truth_k);
            let counts = (rounded(&counts.0), rounded(&counts.1));
            for start in [0.5 * density, 2.0 * density] {
                for &start_k in &starts_k {
                    let fit = fit_counts(
                        &fitted_from(
                            measurement(&setup, counts.clone(), &[(isotope.clone(), start)]),
                            start_k,
                        ),
                        &calibration(&setup),
                    )
                    .expect("fit");
                    let case = format!("{density} at {truth_k} K from {start}, {start_k} K");
                    assert!(fit.converged, "{case}");
                    assert_eq!(fit.regions[0].overdispersion, [Some(1.0); 2], "{case}");
                    let pulls = [
                        (fit.regions[0].densities[0] - density) / error_bar(&fit, 0),
                        (fit.temperature() - truth_k) / error_bar(&fit, 1),
                    ];
                    assert!(
                        pulls.iter().all(|p| p.abs() <= BOUND.sqrt()),
                        "{case}: {pulls:?}"
                    );
                }
            }
        }
    }
    {
        let setup = standard();
        let isotope = hafnium_like(20.0);
        let counts = expected_at(&setup, &beam(1.0e6), &[(isotope.clone(), THIN)], 2000.0);
        let fit = fit_counts(
            &fitted_from(
                measurement(
                    &setup,
                    (rounded(&counts.0), rounded(&counts.1)),
                    &[(isotope, 2.0 * THIN)],
                ),
                TEMPERATURE_K,
            ),
            &calibration(&setup),
        )
        .expect("fit");
        assert!(fit.converged);
        assert!(
            (fit.temperature() - 2000.0).abs() < 1.0,
            "{}",
            fit.temperature()
        );
        let overdispersion = fit.regions[0].overdispersion[1].expect("measured");
        assert!(overdispersion < 1.1, "{overdispersion}");
    }
}

fn kev_beam(level: f64) -> impl Fn(f64) -> f64 {
    move |u: f64| {
        let x = (u / 57.2).ln();
        level * (0.5 * x - 2.0 * x * x).exp()
    }
}

fn kev_resonance_ev(setup: &Setup, offset: f64) -> f64 {
    let first = FlightTimeGrid::new(
        &setup.edges,
        T0_US,
        FLIGHT_PATH_M,
        &setup.pulse.detector_pulse(),
    )
    .expect("grid");
    let j = first
        .flight_times_us()
        .iter()
        .position(|&u| u > 57.2)
        .expect("a point");
    (CLOCK / (first.flight_times_us()[j] + offset * first.step_us())).powi(2)
}

fn edge_fit(
    setup: &Setup,
    beam: &dyn Fn(f64) -> f64,
    sample: &[(ResonanceData, f64)],
    truth_k: f64,
    start_k: f64,
) -> CountsFit {
    let counts = expected_at(setup, beam, sample, truth_k);
    let fit = fit_counts(
        &fitted_from(
            measurement(setup, (rounded(&counts.0), rounded(&counts.1)), sample),
            start_k,
        ),
        &calibration(setup),
    )
    .expect("fit");
    assert!(fit.converged, "{truth_k} K");
    let covariance = fit.covariance.as_ref().expect("covariance");
    let unbounded = fit.unbounded.as_ref().expect("unbounded");
    assert!(
        covariance
            .data
            .iter()
            .chain(&unbounded.covariance.data)
            .chain(&unbounded.mean)
            .all(|v| v.is_nan()),
        "{truth_k} K"
    );
    fit
}

#[test]
fn only_a_temperature_on_the_box_edge_withholds_the_whole_covariance() {
    {
        let setup = standard();
        let (cool, hot) = (
            [(hafnium_like(20.0), THIN)],
            [(two_resonances(), SATURATED)],
        );
        let counts = expected(&setup, &beam(1.0e6), &cool);
        let mut m = measurement(&setup, (rounded(&counts.0), rounded(&counts.1)), &cool);
        let counts = expected_at(&setup, &beam(1.0e6), &hot, 6000.0);
        let second = measurement(&setup, (rounded(&counts.0), rounded(&counts.1)), &hot);
        m.regions.extend(fitted_from(second, TEMPERATURE_K).regions);
        let both = fit_counts(&m, &calibration(&setup)).expect("fit");
        assert!(both.converged);
        assert_eq!(both.regions[1].temperature_k, Some(5000.0));
        let covariance = both.covariance.as_ref().expect("covariance");
        assert!(covariance.data.iter().all(|v| v.is_nan()));

        let sample = [(hafnium_like(20.0), THIN)];
        let counts = expected(&setup, &beam(1.0e6), &sample);
        let mut m = measurement(&setup, (rounded(&counts.0), rounded(&counts.1)), &sample);
        m.material_mut().temperature_k = Value::Within {
            start: 150.0,
            lower: 100.0,
            upper: 200.0,
        };
        let bounded = fit_counts(&m, &calibration(&setup)).expect("fit");
        assert!(bounded.converged);
        assert_eq!(bounded.temperature(), 200.0);
        assert_eq!(bounded.on_bound, [false, true]);
        assert!(error_bar(&bounded, 0).is_finite());

        let setup = Setup {
            simulator_step_us: 1.0 / 1024.0,
            ..kev_window()
        };
        let beam = kev_beam(1.0e7);
        let isotope = hafnium_like(kev_resonance_ev(&setup, 0.04));
        let cold = edge_fit(&setup, &beam, &[(isotope.clone(), 0.17767)], 0.0, 5000.0);
        assert_eq!(cold.temperature(), 1.0);
        let fitted = [(isotope, cold.regions[0].densities[0])];
        let (low, high) = chain(&setup)[0].range_us();
        let fitted_beam = |u: f64| {
            if (low..=high).contains(&u) {
                cold.regions[0].beam.per_us(setup.t0_us + u)
            } else {
                0.0
            }
        };
        let reference = expected_at(&setup, &fitted_beam, &fitted, cold.temperature());
        let reference: Vec<f64> = reference.0.into_iter().chain(reference.1).collect();
        let on_grid = predicted_at(
            &chain(&setup)[cold.halvings],
            &|u| cold.regions[0].beam.per_us(setup.t0_us + u),
            &fitted,
            cold.temperature(),
        );
        let missed = distance(&on_grid, &reference);
        assert!(missed <= BOUND, "{missed}");
    }
    {
        let setup = standard();
        let first = hafnium_like(20.0);
        let mut twin = first.clone();
        twin.za += 1;
        let counts = with_background(
            &setup,
            &beam(1.0e6),
            &[(first.clone(), 2.0 * THIN)],
            TEMPERATURE_K,
            [1.0, 0.02, 0.0, 0.0],
        );
        let starts = [1.5 * THIN, 0.2 * THIN];
        let mut m = measurement(
            &setup,
            (rounded(&counts.0), rounded(&counts.1)),
            &[(first, starts[0]), (twin, starts[1])],
        );
        m.regions[0].background[0] = Value::Within {
            start: 0.5,
            lower: 0.1,
            upper: 1.0,
        };
        let fit = fit_counts(&m, &calibration(&setup)).expect("fit");
        assert!(fit.converged, "{:?}", fit.unconverged);
        assert_eq!(fit.on_bound, [false, false, true]);
        let covariance = fit.covariance.as_ref().expect("covariance");
        assert!(covariance.get(0, 0).is_nan() && covariance.get(1, 1).is_nan());
        let sum: f64 = fit.regions[0].densities.iter().sum();
        assert!((sum - starts[0] - starts[1]).abs() > 0.1 * THIN, "{sum}");
    }
}

fn misplaced_line() -> Vec<ExcludedRange> {
    vec![ExcludedRange {
        energy_ev: (13.6, 14.2),
        reason: "the evaluation misplaces the line".into(),
    }]
}

fn reaching_the_window(setup: Setup) -> Setup {
    Setup {
        edges: (380..=530).map(f64::from).collect(),
        ..setup
    }
}

fn bins_reached(setup: &Setup, t0_us: f64, flight_path_m: f64) -> Vec<usize> {
    let laws = setup.pulse.params();
    let arrival_us = |e: f64| {
        let (alpha, beta, r) = (laws.alpha.eval(e), laws.beta.eval(e), laws.r.eval(e));
        let (step, n) = (1e-3, (60e3 / alpha.min(beta)) as usize);
        let mean_delay: f64 = (0..=n)
            .map(|i| i as f64 * step * ic_pulse(alpha, beta, r, i as f64 * step))
            .sum::<f64>()
            * step;
        t0_us + TOF_FACTOR * flight_path_m / e.sqrt() + mean_delay
    };
    let (first, last) = (arrival_us(14.2), arrival_us(13.6));
    let edges = &setup.edges;
    (0..edges.len() - 1)
        .filter(|&k| edges[k] < last && first < edges[k + 1])
        .collect()
}

#[test]
fn a_stated_range_leaves_a_misplaced_line_out_of_the_fit_from_any_start() {
    {
        let setup = reaching_the_window(Setup {
            pulse: venus_pulse(&CALIBRATION_PULSE),
            ..standard()
        });
        let tantalum =
            |at| synthetic_isotope_multi(73, 181, &[(at, 0.003, 0.06), (20.0, 0.01, 0.06)]);
        let counts = expected(&setup, &beam(1.0e4), &[(tantalum(13.95), THIN)]);
        let fit = |excluded: Vec<ExcludedRange>, t0_us, sample: &[f64]| {
            let model = [(tantalum(13.915), THIN)];
            let mut m = fitted_from(
                measurement(&setup, (rounded(&counts.0), sample.to_vec()), &model),
                280.0,
            );
            m.material_mut().excluded_ranges = excluded;
            let calibration = Calibration {
                t0_us: Value::Fitted(t0_us),
                ..calibration(&setup)
            };
            let fit = fit_counts(&m, &calibration).expect("fit");
            assert!(fit.converged);
            fit
        };
        let sample = rounded(&counts.1);
        let left_out = fit(misplaced_line(), T0_US, &sample);
        let region = &left_out.regions[0];
        let bins = bins_reached(&setup, left_out.t0_us, left_out.flight_path_m);
        assert!(!bins.is_empty());
        assert_eq!(region.excluded_bins, bins);
        assert_eq!(region.overdispersion[1], Some(1.0));
        let n = (region.densities[0] - THIN) / error_bar(&left_out, 0);
        let t = (left_out.temperature() - TEMPERATURE_K) / error_bar(&left_out, 1);
        assert!(n.abs() <= 1.0 && t.abs() <= 1.0, "{n} sd, {t} sd");
        let kept = fit(Vec::new(), T0_US, &sample);
        assert!(kept.regions[0].excluded_bins.is_empty());
        assert!(kept.regions[0].overdispersion[1].expect("measured") >= 10.0);

        let mut altered = sample.clone();
        for &k in &bins {
            altered[k] = 3.0 * altered[k] + 7.0;
        }
        let refitted = fit(misplaced_line(), T0_US, &altered);
        let again = &refitted.regions[0];
        assert_eq!(
            (&again.densities, again.temperature_k, again.overdispersion),
            (
                &region.densities,
                region.temperature_k,
                region.overdispersion
            )
        );
        assert_eq!(
            (refitted.deviance, format!("{:?}", refitted.covariance)),
            (left_out.deviance, format!("{:?}", left_out.covariance))
        );
        for offset in [-2.0, 2.0] {
            let off = fit(misplaced_line(), T0_US + offset, &sample);
            assert_eq!(off.regions[0].excluded_bins, bins);
            let moved = (off.temperature() - left_out.temperature()) / error_bar(&left_out, 1);
            assert!(moved.abs() <= 0.05, "{offset} µs: {moved} sd");
        }
    }
    {
        let setup = reaching_the_window(Setup {
            pulse: venus_pulse(&CALIBRATION_PULSE),
            ..standard()
        });
        let tantalum =
            synthetic_isotope_multi(73, 181, &[(13.95, 0.003, 0.06), (20.0, 0.01, 0.06)]);
        let counts = expected(&setup, &beam(1.0e4), &[(tantalum.clone(), THIN)]);
        let open = expected(&setup, &beam(1.0e4), &[]);
        let fit = |share| {
            let mut m = measurement(
                &setup,
                (rounded(&counts.0), rounded(&counts.1)),
                &[(tantalum.clone(), THIN)],
            );
            m.material_mut().excluded_ranges = misplaced_line();
            let mut empty = m.regions[0].clone();
            empty.material = None;
            (empty.open_counts, empty.sample_counts) = (rounded(&open.0), rounded(&open.1));
            m.regions.push(empty);
            m.spread = Some(Spread {
                share,
                kernel: vec![(1.0, 1.0)],
                grid: [1, 2],
                cells: vec![vec![[0, 0]], vec![[0, 1]]],
            });
            fit_counts(&m, &calibration(&setup)).expect("fit")
        };
        let spread = fit(Value::Known(0.02));
        assert!(!spread.regions[0].excluded_bins.is_empty());
        assert_eq!(
            spread.regions[1].excluded_bins,
            spread.regions[0].excluded_bins
        );
        assert!(fit(Value::Known(0.0)).regions[1].excluded_bins.is_empty());
    }
    {
        let setup = reaching_the_window(Setup {
            pulse: pulse(0.0, 200.0),
            ..standard()
        });
        let line = synthetic_isotope(73, 181, 13.9, 0.01, 0.06);
        let black = [(line.clone(), 0.5)];
        let expected_black = expected(&setup, &beam(1.0e4), &black);
        let dark = bins_reached(&setup, T0_US, FLIGHT_PATH_M)
            .into_iter()
            .find(|&k| expected_black.1[k] < NEGLIGIBLE_PREDICTION)
            .expect("a dark bin in the window");
        let mut counts = rounded(&expected_black.1);
        counts[dark] = 1.0;
        let mut m = measurement(&setup, (rounded(&expected_black.0), counts), &black);
        assert!(matches!(
            fit_counts(&m, &calibration(&setup)),
            Err(PipelineError::UnmodelledCounts { .. })
        ));
        m.material_mut().excluded_ranges = misplaced_line();
        let fit = fit_counts(&m, &calibration(&setup)).expect("the window holds the dark bin");
        assert!(fit.regions[0].excluded_bins.contains(&dark));

        let thin = [(line, 0.01)];
        let counts = draws(&expected(&setup, &beam(1.0e4), &thin), 0, [1.0, 1.0]);
        let mut drawn = measurement(&setup, counts, &thin);
        drawn.regions[0].background[0] = Value::Fitted(0.0);
        drawn.material_mut().excluded_ranges = misplaced_line();
        let fit = fit_counts(&drawn, &calibration(&setup)).expect("no negative prediction");
        assert!(!fit.regions[0].excluded_bins.is_empty());
    }
}

mod error_bar_pulls {
    use rayon::prelude::*;

    use super::*;

    pub(super) const Z: f64 = 3.5;
    const MOST_FAILED: usize = 2;

    struct Ensemble {
        setup: Setup,
        sample: (ResonanceData, f64),
        temperature_k: Value,
        terms: Option<[f64; 4]>,
        level: f64,
        counts_per_neutron: [f64; 2],
        open_run_fraction: f64,
        measured_density_sd: Option<f64>,
        seeds: std::ops::Range<u64>,
    }

    struct Draw {
        pulls: Vec<f64>,
        estimates: Vec<f64>,
        reported_correlation: Option<f64>,
        overdispersion: [f64; 2],
        deviance: f64,
    }

    impl Ensemble {
        fn expected(&self) -> (Vec<f64>, Vec<f64>) {
            let (open, sample) = with_background(
                &self.setup,
                &beam(self.level),
                std::slice::from_ref(&self.sample),
                TEMPERATURE_K,
                self.terms.unwrap_or([1.0, 0.0, 0.0, 0.0]),
            );
            let open = open.iter().map(|mu| mu * self.open_run_fraction).collect();
            (open, sample)
        }

        fn measurement(
            &self,
            expected: &(Vec<f64>, Vec<f64>),
            seed: u64,
            start: (f64, Value),
        ) -> Measurement {
            let counts = draws(expected, seed, self.counts_per_neutron);
            let mut m = measurement(&self.setup, counts, &[(self.sample.0.clone(), start.0)]);
            m.charge_ratio = CHARGE_RATIO / self.open_run_fraction;
            m.material_mut().temperature_k = start.1;
            if let Some([a, b0, b1, b2]) = self.terms {
                m.normalization = Value::Fitted(a);
                m.regions[0].background =
                    padded([Value::Fitted(b0), Value::Fitted(b1), Value::Known(b2)]);
            }
            if let Some(sd) = self.measured_density_sd {
                let mut rng = ChaCha12Rng::seed_from_u64(seed + 2_000_000);
                let value = Normal::new(self.sample.1, sd)
                    .expect("positive sd")
                    .sample(&mut rng);
                m.material_mut().isotopes[0].1 = Value::Measured { value, sd };
            }
            m
        }

        fn draw(
            &self,
            expected: &(Vec<f64>, Vec<f64>),
            seed: u64,
            start: (f64, Value),
        ) -> Option<Draw> {
            let measurement = self.measurement(expected, seed, start);
            let fit = fit_counts(&measurement, &calibration(&self.setup)).ok()?;
            let covariance = fit.covariance.as_ref().filter(|_| fit.converged)?;
            let mut estimates = vec![fit.regions[0].densities[0]];
            let mut truths = vec![self.sample.1];
            if matches!(self.temperature_k, Value::Fitted(_)) {
                estimates.push(fit.temperature());
                truths.push(TEMPERATURE_K);
            }
            if let Some(terms) = self.terms {
                estimates.extend([
                    fit.normalization,
                    fit.regions[0].background[0],
                    fit.regions[0].background[1],
                ]);
                truths.extend(&terms[..3]);
            }
            let mut pulls: Vec<f64> = estimates
                .iter()
                .zip(&truths)
                .enumerate()
                .map(|(i, (x, truth))| (x - truth) / covariance.get(i, i).sqrt())
                .collect();
            pulls.extend(fit.measured_pulls.as_ref()?);
            let reported_correlation = (estimates.len() >= 2).then(|| {
                covariance.get(0, 1) / (covariance.get(0, 0) * covariance.get(1, 1)).sqrt()
            });
            pulls.iter().all(|p| p.is_finite()).then_some(Draw {
                pulls,
                estimates,
                reported_correlation,
                overdispersion: [
                    fit.regions[0].overdispersion[0]?,
                    fit.regions[0].overdispersion[1]?,
                ],
                deviance: fit.deviance,
            })
        }

        fn draws(&self, expected: &(Vec<f64>, Vec<f64>), start: (f64, Value)) -> Vec<Option<Draw>> {
            self.seeds
                .clone()
                .into_par_iter()
                .map(|seed| self.draw(expected, seed, start))
                .collect()
        }

        fn draws_from_truth(&self) -> Vec<Option<Draw>> {
            self.draws(&self.expected(), (self.sample.1, self.temperature_k))
        }
    }

    pub(super) fn moments(values: &[f64]) -> (f64, f64) {
        let m = values.len() as f64;
        let mean = values.iter().sum::<f64>() / m;
        let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (m - 1.0);
        (mean, variance.sqrt())
    }

    fn check(draws: &[Option<Draw>]) -> Vec<&Draw> {
        let kept: Vec<&Draw> = draws.iter().flatten().collect();
        let failed = draws.len() - kept.len();
        assert!(failed <= MOST_FAILED, "{failed} draws failed");
        let m = kept.len() as f64;
        for quantity in 0..kept[0].pulls.len() {
            let pulls: Vec<f64> = kept.iter().map(|d| d.pulls[quantity]).collect();
            let (mean, sd) = moments(&pulls);
            assert!(mean.abs() <= Z / m.sqrt(), "{quantity}: mean {mean}");
            let band = Z / (2.0 * (m - 1.0)).sqrt();
            assert!(
                (sd - 1.0).abs() <= band,
                "{quantity}: sd {sd} vs 1 ± {band}"
            );
        }
        if let Some(reported) = kept
            .iter()
            .map(|d| d.reported_correlation)
            .collect::<Option<Vec<f64>>>()
        {
            let columns = |i: usize| kept.iter().map(|d| d.estimates[i]).collect::<Vec<f64>>();
            let (n, t) = (columns(0), columns(1));
            let (mn, sn) = moments(&n);
            let (mt, st) = moments(&t);
            let measured = n
                .iter()
                .zip(&t)
                .map(|(a, b)| (a - mn) * (b - mt))
                .sum::<f64>()
                / ((m - 1.0) * sn * st);
            let reported = reported.iter().sum::<f64>() / m;
            let gap = (measured.atanh() - reported.atanh()).abs();
            assert!(
                gap <= Z / (m - 3.0).sqrt(),
                "correlation {measured} vs {reported}"
            );
        }
        kept
    }

    fn overdispersion_matches(kept: &[&Draw], counts_per_neutron: [f64; 2]) {
        for (run, per_neutron) in counts_per_neutron.iter().enumerate() {
            let ratios: Vec<f64> = kept
                .iter()
                .map(|d| d.overdispersion[run] / per_neutron)
                .collect();
            let (mean, sd) = moments(&ratios);
            let band = Z * sd / (ratios.len() as f64).sqrt();
            assert!(
                (mean - 1.0).abs() <= band,
                "run {run}: overdispersion {mean} ± {band}"
            );
        }
    }

    fn saturated(
        temperature_k: Value,
        level: f64,
        counts_per_neutron: [f64; 2],
        open_run_fraction: f64,
        seeds: std::ops::Range<u64>,
    ) -> Ensemble {
        Ensemble {
            setup: standard(),
            sample: (two_resonances(), SATURATED),
            temperature_k,
            terms: None,
            level,
            counts_per_neutron,
            open_run_fraction,
            measured_density_sd: None,
            seeds,
        }
    }

    #[test]
    #[ignore = "slow; run scientific validation"]
    fn a_thin_sample_s_error_bars_are_its_scatter() {
        let ensemble = Ensemble {
            setup: standard(),
            sample: (hafnium_like(20.0), THIN),
            temperature_k: Value::Fitted(TEMPERATURE_K),
            terms: None,
            level: 1.0e5,
            counts_per_neutron: [1.0; 2],
            open_run_fraction: 1.0,
            measured_density_sd: None,
            seeds: 10_000..10_400,
        };
        let expected = ensemble.expected();
        let draws = ensemble.draws(&expected, (THIN, Value::Fitted(TEMPERATURE_K)));
        check(&draws);
        let restarted: Vec<Option<Draw>> = (10_000..10_200)
            .into_par_iter()
            .map(|seed| ensemble.draw(&expected, seed, (2.0 * THIN, Value::Fitted(1000.0))))
            .collect();
        let apart = draws[..restarted.len()]
            .iter()
            .zip(&restarted)
            .filter(|(a, b)| match (a, b) {
                (Some(a), Some(b)) => (a.deviance - b.deviance).abs() > 1e-3,
                _ => true,
            })
            .count();
        assert!(apart <= MOST_FAILED, "{apart} draws depend on the start");
    }

    #[test]
    #[ignore = "slow; run scientific validation"]
    fn a_measured_density_and_each_run_s_overdispersion_set_the_error_bars() {
        let counts_per_neutron = [3.0, 7.0];
        let mut ensemble = saturated(
            Value::Fitted(TEMPERATURE_K),
            1.0e4,
            counts_per_neutron,
            1.0,
            20_000..20_400,
        );
        let expected = ensemble.expected();
        let noiseless = fit_counts(
            &fitted_from(
                measurement(
                    &ensemble.setup,
                    (rounded(&expected.0), rounded(&expected.1)),
                    std::slice::from_ref(&ensemble.sample),
                ),
                TEMPERATURE_K,
            ),
            &calibration(&ensemble.setup),
        )
        .expect("fit");
        ensemble.measured_density_sd =
            Some(error_bar(&noiseless, 0) * counts_per_neutron[1].sqrt());
        let draws = ensemble.draws(&expected, (ensemble.sample.1, ensemble.temperature_k));
        let kept = check(&draws);
        overdispersion_matches(&kept, counts_per_neutron);
    }

    #[test]
    #[ignore = "slow; run scientific validation"]
    fn a_short_open_run_widens_the_error_bars_by_its_noise() {
        let ensemble = saturated(
            Value::Fitted(TEMPERATURE_K),
            1.0e4,
            [1.0; 2],
            0.1,
            30_000..30_400,
        );
        check(&ensemble.draws_from_truth());
    }

    #[test]
    #[ignore = "slow; run scientific validation"]
    fn a_few_counts_per_bin_with_empty_bins_give_their_error_bars() {
        let ensemble = saturated(
            Value::Known(TEMPERATURE_K),
            3.0,
            [1.0; 2],
            1.0,
            40_000..40_400,
        );
        check(&ensemble.draws_from_truth());
    }

    #[test]
    #[ignore = "slow; run scientific validation"]
    fn the_overdispersion_measures_compound_counts_at_a_few_counts_per_bin() {
        let ensemble = saturated(
            Value::Known(TEMPERATURE_K),
            3.0,
            [7.0; 2],
            1.0,
            50_000..50_400,
        );
        let draws = ensemble.draws_from_truth();
        let kept = check(&draws);
        overdispersion_matches(&kept, [7.0; 2]);
    }

    #[test]
    #[ignore = "slow; run scientific validation"]
    fn error_bars_with_the_normalization_and_background_fitted_are_the_scatter() {
        let ensemble = Ensemble {
            terms: Some(TERMS),
            ..saturated(
                Value::Fitted(TEMPERATURE_K),
                1.0e4,
                [1.0; 2],
                1.0,
                60_000..60_400,
            )
        };
        check(&ensemble.draws_from_truth());
    }
}

#[test]
fn density_temperature_timing_offset_and_flight_path_are_recovered_from_starts_on_either_side() {
    let setup = Setup {
        edges: (170..=280).map(|t| 2.0 * f64::from(t)).collect(),
        energy_range_ev: (5.0, 60.0),
        t0_us: T0_US + 0.02,
        flight_path_m: FLIGHT_PATH_M + 0.002,
        ..standard()
    };
    let sample = [(
        synthetic_isotope_multi(72, 180, &[(12.0, 0.01, 0.06), (24.0, 0.01, 0.06)]),
        THIN,
    )];
    let (open, transmitted) = expected(&setup, &beam(1.0e6), &sample);
    let counts = (rounded(&open), rounded(&transmitted));
    let empty = expected(&setup, &beam(2.0e6), &[]);
    let precision = 1.0 / open.iter().copied().fold(f64::INFINITY, f64::min).sqrt();
    let (t0_offset, path_offset) = (1.5, 0.08);
    let mut knot_spans = Vec::new();
    for (sign, density, start_k) in [(1.0, 2.0 * THIN, 1000.0), (-1.0, 0.5 * THIN, 200.0)] {
        let calibration = Calibration {
            t0_us: Value::Fitted(setup.t0_us + sign * t0_offset),
            flight_path_m: Value::Fitted(setup.flight_path_m + sign * path_offset),
            ..calibration(&setup)
        };
        let start = [(sample[0].0.clone(), density)];
        let mut m = fitted_from(measurement(&setup, counts.clone(), &start), start_k);
        m.regions.push(Region {
            open_counts: rounded(&empty.0),
            sample_counts: rounded(&empty.1),
            first_hit: [None, None],
            open_live: None,
            sample_live: None,
            background: [Value::Known(0.0); 5],
            pixels: 1.0,
            gamma_transmission: Value::Known(1.0),
            capture_gammas: Value::Known(0.0),
            in_scatter: Value::Known(0.0),
            timing_offset_us: Value::Known(0.0),
            material: None,
        });
        let fit = fit_counts(&m, &calibration).expect("fit");
        assert!(fit.converged, "{sign}");
        let simulated = [(&open, &transmitted), (&empty.0, &empty.1)]
            .iter()
            .zip(&fit.regions)
            .map(|((o, s), region)| {
                distance(&region.predicted[0], o) + distance(&region.predicted[1], s)
            })
            .sum::<f64>();
        assert!(simulated <= BOUND, "{sign}: {simulated}");
        for (i, (estimate, truth)) in [
            (fit.regions[0].densities[0], THIN),
            (fit.temperature(), TEMPERATURE_K),
            (fit.t0_us, setup.t0_us),
            (fit.flight_path_m, setup.flight_path_m),
        ]
        .into_iter()
        .enumerate()
        {
            let pull = (estimate - truth) / error_bar(&fit, i);
            assert!(pull.abs() <= BOUND.sqrt(), "{sign} {i}: {pull}");
        }
        let beam_error = [1.0e6, 2.0e6]
            .iter()
            .zip(&fit.regions)
            .flat_map(|(&level, region)| {
                setup.edges.iter().map(move |&t| {
                    (region.beam.per_us(t) / beam(level)(t - setup.t0_us) - 1.0).abs()
                })
            })
            .fold(0.0, f64::max);
        assert!(
            beam_error <= precision,
            "{sign}: {beam_error} vs {precision}"
        );
        let spans: Vec<(f64, f64)> = (fit.regions.iter())
            .map(|region| region.beam.knot_span_us())
            .collect();
        knot_spans.push(spans);
    }
    assert_eq!(knot_spans[0], knot_spans[1]);
}

const CALIBRATION_PULSE: [f64; 6] = [0.5, 1.0, 0.08, 0.0, 0.2, 0.0];
const CALIBRATION_LINES: [(f64, f64, f64); 3] =
    [(10.0, 0.05, 0.06), (25.0, 0.005, 0.06), (50.0, 0.01, 0.06)];
const CALIBRATION_DENSITY: f64 = 2.0e-3;
const CALIBRATION_LEVEL: f64 = 2.0e6;
const DENSITY_RELATIVE_SD: f64 = 0.01;
const TEMPERATURE_SD_K: f64 = 10.0;

fn venus_pulse(numbers: &[f64]) -> Arc<IkedaCarpenter> {
    Arc::new(
        IkedaCarpenter::new(
            IkedaCarpenterParams {
                alpha: EnergyLaw::PowerE {
                    a0: numbers[0],
                    a1: numbers[1],
                    exponent: numbers.get(6).copied().unwrap_or(0.5),
                },
                beta: EnergyLaw::PowerE {
                    a0: numbers[2],
                    a1: numbers[3],
                    exponent: numbers.get(7).copied().unwrap_or(0.5),
                },
                r: EnergyLaw::Const(numbers[4]),
                burst_sigma_us: None,
                channel_fwhm_us: Some(numbers[5]),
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
        .expect("valid IC model"),
    )
}

fn calibration_foil(pulse: &[f64], t0_us: f64, flight_path_m: f64) -> Setup {
    foil_window(&CALIBRATION_LINES, pulse, t0_us, flight_path_m)
}

fn foil_window(lines: &[(f64, f64, f64)], pulse: &[f64], t0_us: f64, flight_path_m: f64) -> Setup {
    Setup {
        edges: line_edges(lines, (240.0, 600.0)),
        pulse: venus_pulse(pulse),
        energy_range_ev: (4.0, 120.0),
        simulator_step_us: 1.0 / 32.0,
        t0_us,
        flight_path_m,
    }
}

/// Edges 1 µs apart within 10 µs of a line and 8 µs apart elsewhere.
fn line_edges(lines: &[(f64, f64, f64)], (first_us, last_us): (f64, f64)) -> Vec<f64> {
    let lines_us: Vec<f64> = lines
        .iter()
        .map(|&(energy, _, _)| T0_US + CLOCK / energy.sqrt())
        .collect();
    std::iter::successors(Some(first_us), |&t: &f64| {
        let near_a_line = lines_us.iter().any(|line| (t - line).abs() < 10.0);
        (t < last_us).then_some(t + if near_a_line { 1.0 } else { 8.0 })
    })
    .collect()
}

fn calibration_sample(density: f64) -> [(ResonanceData, f64); 1] {
    [(
        synthetic_isotope_multi(73, 181, &CALIBRATION_LINES),
        density,
    )]
}

fn calibration_measurement(setup: &Setup, counts: (Vec<f64>, Vec<f64>)) -> Measurement {
    foil_measurement(setup, counts, &calibration_sample(CALIBRATION_DENSITY))
}

fn foil_measurement(
    setup: &Setup,
    counts: (Vec<f64>, Vec<f64>),
    sample: &[(ResonanceData, f64)],
) -> Measurement {
    let mut m = measurement(setup, counts, sample);
    m.material_mut().isotopes[0].1 = Value::Measured {
        value: sample[0].1,
        sd: DENSITY_RELATIVE_SD * sample[0].1,
    };
    m.material_mut().temperature_k = Value::Measured {
        value: TEMPERATURE_K,
        sd: TEMPERATURE_SD_K,
    };
    m
}

fn calibration_start(truth: &[f64], sign: f64, fwhm_start_us: Option<f64>) -> Calibration {
    let start = |value: f64, offset: f64| Value::Fitted(value + sign * offset);
    Calibration {
        t0_us: start(T0_US, 0.05),
        flight_path_m: start(FLIGHT_PATH_M, 0.003),
        pulse: Pulse {
            alpha: [
                start(truth[0], 0.2 * truth[0]),
                start(truth[1], 0.2 * truth[1]),
            ],
            beta: [start(truth[2], 0.2 * truth[2]), Value::Known(truth[3])],
            r: start(truth[4], 0.05),
            fwhm_squared_us2: fwhm_start_us
                .map_or(Value::Known(truth[5].powi(2)), |h| Value::Fitted(h * h)),
            ..known(&venus_pulse(truth))
        },
    }
}

fn calibrated(m: &Measurement, truth: &[f64], sign: f64, fwhm_start_us: Option<f64>) -> CountsFit {
    fit_counts(m, &calibration_start(truth, sign, fwhm_start_us)).expect("fit")
}

fn calibration_estimates(fit: &CountsFit) -> [f64; 9] {
    [
        fit.regions[0].densities[0],
        fit.temperature(),
        fit.t0_us,
        fit.flight_path_m,
        fit.alpha[0],
        fit.alpha[1],
        fit.beta[0],
        fit.r,
        fit.fwhm_squared_us2,
    ]
}

fn calibration_truth(pulse: &[f64]) -> [f64; 9] {
    [
        CALIBRATION_DENSITY,
        TEMPERATURE_K,
        T0_US,
        FLIGHT_PATH_M,
        pulse[0],
        pulse[1],
        pulse[2],
        pulse[4],
        pulse[5].powi(2),
    ]
}

fn assert_recovered(fit: &CountsFit, pulse: &[f64], fitted: usize, case: &str) {
    assert!(fit.converged, "{case}");
    let estimates = calibration_estimates(fit);
    for (i, (estimate, truth)) in estimates
        .iter()
        .zip(calibration_truth(pulse))
        .enumerate()
        .take(fitted)
    {
        let pull = (estimate - truth) / error_bar(fit, i);
        assert!(pull.abs() <= BOUND.sqrt(), "{case} {i}: {pull}");
    }
}

fn foil_provenance() -> Provenance {
    Provenance {
        foil: "foil-a".into(),
        open: "open-a".into(),
        sample: "sample-a".into(),
    }
}

static ONE_FOIL: LazyLock<(PulseCalibration, CountsFit)> = LazyLock::new(|| {
    let setup = calibration_foil(&CALIBRATION_PULSE, T0_US, FLIGHT_PATH_M);
    let counts = expected(
        &setup,
        &beam(CALIBRATION_LEVEL),
        &calibration_sample(CALIBRATION_DENSITY),
    );
    let m = calibration_measurement(&setup, (rounded(&counts.0), rounded(&counts.1)));
    PulseCalibration::new(
        &m,
        &calibration_start(&CALIBRATION_PULSE, 1.0, None),
        foil_provenance(),
    )
    .expect("calibration")
});

#[test]
fn the_pulse_is_calibrated_on_one_foil_and_reads_back_from_its_file_bit_for_bit() {
    {
        let text = ONE_FOIL.0.to_json();
        let read = PulseCalibration::from_json(&text).expect("file");
        assert_eq!(read.to_json(), text);
        assert_eq!(
            format!("{:?}", read.calibration()),
            format!("{:?}", ONE_FOIL.0.calibration())
        );
    }
    {
        assert_recovered(&ONE_FOIL.1, &CALIBRATION_PULSE, 8, "start above the truth");
    }
}

#[test]
fn a_crystal_foil_calibrates_the_pulse_and_its_file_keeps_the_lattice() {
    let setup = calibration_foil(&CALIBRATION_PULSE, T0_US, FLIGHT_PATH_M);
    let [(isotope, density)] = calibration_sample(CALIBRATION_DENSITY);
    let spectrum = PhononSpectrum::debye(240.0, 400).expect("Debye");
    let open = run(&setup, 1.0, &beam(CALIBRATION_LEVEL), &[], TEMPERATURE_K);
    let transmitted = run_through(
        &setup,
        CHARGE_RATIO,
        &beam(CALIBRATION_LEVEL),
        &|energies: &[f64]| {
            let sigma =
                broaden_in_lattice(energies, &isotope, TEMPERATURE_K, &spectrum, Channel::Total)
                    .expect("broadened");
            sigma.values.iter().map(|s| (-density * s).exp()).collect()
        },
    );
    let mut m = calibration_measurement(&setup, (rounded(&open), rounded(&transmitted)));
    m.material_mut().lattice = Some(spectrum.clone());
    let (calibrated, fit) = PulseCalibration::new(
        &m,
        &calibration_start(&CALIBRATION_PULSE, 1.0, None),
        foil_provenance(),
    )
    .expect("a crystal foil calibrates");
    assert_recovered(&fit, &CALIBRATION_PULSE, 8, "crystal");
    let text = calibrated.to_json();
    let file: serde_json::Value = serde_json::from_str(&text).expect("json");
    assert_eq!(
        file["foil"]["lattice"]["density"].as_array().map(Vec::len),
        Some(spectrum.density().len())
    );
    assert_eq!(
        PulseCalibration::from_json(&text).expect("file").to_json(),
        text
    );
}

const EXPERIMENT_K: f64 = 1500.0;

fn experiment_foil(pulse: &[f64], t0_us: f64, flight_path_m: f64) -> Setup {
    let mut setup = calibration_foil(pulse, t0_us, flight_path_m);
    setup.edges.retain(|&t| t <= 400.0);
    setup
}

fn experiment_setup(pulse: &[f64]) -> Setup {
    experiment_foil(pulse, T0_US + 0.03, FLIGHT_PATH_M + 0.002)
}

fn experiment_counts(pulse: &[f64]) -> (Vec<f64>, Vec<f64>) {
    expected_at(
        &experiment_setup(pulse),
        &beam(CALIBRATION_LEVEL),
        &calibration_sample(CALIBRATION_DENSITY),
        EXPERIMENT_K,
    )
}

fn experiment_with(
    pulse: &[f64],
    counts: (Vec<f64>, Vec<f64>),
    calibration: &Calibration,
) -> CountsFit {
    let sample = calibration_sample(CALIBRATION_DENSITY);
    let m = fitted_from(
        measurement(&experiment_setup(pulse), counts, &sample),
        EXPERIMENT_K,
    );
    fit_counts(&m, calibration).expect("fit")
}

fn experiment(pulse: &[f64]) -> CountsFit {
    let counts = experiment_counts(pulse);
    experiment_with(
        pulse,
        (rounded(&counts.0), rounded(&counts.1)),
        &ONE_FOIL.0.calibration(),
    )
}

#[test]
fn an_experiment_the_calibration_does_not_cover_is_refused_or_rejected() {
    {
        let mut shifted = CALIBRATION_PULSE;
        shifted[4] += 0.01;
        let fit = experiment(&shifted);
        assert!(fit.converged);
        let consistency = fit.pulse_consistency.expect("consistency");
        assert!(consistency.p < 0.01, "{consistency:?}");
        let block = |unbounded: &Unbounded| {
            let mut covariance = FlatMatrix::zeros(4, 4);
            for i in 0..4 {
                for j in 0..4 {
                    *covariance.get_mut(i, j) = unbounded.covariance.get(4 + i, 4 + j);
                }
            }
            (unbounded.mean[4..8].to_vec(), covariance)
        };
        let (mean, covariance) = block(ONE_FOIL.1.unbounded.as_ref().expect("unbounded"));
        let prior = Prior::correlated(&[0, 1, 2, 3], &mean, &covariance).expect("prior");
        let (estimate, posterior) = block(fit.unbounded.as_ref().expect("unbounded"));
        let expected = statistics::consistency(&prior, &estimate, &posterior)
            .expect("consistency")
            .expect("statistic");
        assert!(
            (consistency.q / expected.q - 1.0).abs() <= 1e-9,
            "{consistency:?} vs {expected:?}"
        );
    }
    {
        let setup = calibration_foil(&CALIBRATION_PULSE, T0_US, FLIGHT_PATH_M);
        let bins = setup.edges.len() - 1;
        let flat = (vec![100.0; bins], vec![100.0; bins]);
        let refusal = |sample: &[(ResonanceData, f64)], calibration: &Calibration| match fit_counts(
            &measurement(&setup, flat.clone(), sample),
            calibration,
        ) {
            Err(PipelineError::InvalidParameter(message)) => message,
            other => panic!("{other:?}"),
        };
        let calibrated = ONE_FOIL.0.calibration();
        let wider = [(hafnium_like(55.0), CALIBRATION_DENSITY)];
        assert!(refusal(&wider, &calibrated).contains("55 eV, outside the 10–50 eV"));
        let mut known = calibrated;
        known.pulse.r = Value::Known(0.2);
        assert!(refusal(&calibration_sample(CALIBRATION_DENSITY), &known).contains("covers R"));
    }
}

#[test]
fn a_storage_fraction_rising_with_energy_or_on_its_bound_is_recovered() {
    {
        let (r, slope) = (0.1, 0.02);
        let mut setup = calibration_foil(&CALIBRATION_PULSE, T0_US, FLIGHT_PATH_M);
        let laws = setup.pulse.params().clone();
        setup.pulse = Arc::new(
            IkedaCarpenter::new(
                IkedaCarpenterParams {
                    r: EnergyLaw::SqrtE { a0: slope, a1: r },
                    ..laws
                },
                FLIGHT_PATH_M,
                &SynthesisGrid {
                    e_min_ev: 1.0,
                    e_max_ev: 200.0,
                    n_energies: 32,
                    n_tau: 256,
                },
            )
            .expect("valid IC model"),
        );
        let counts = expected(
            &setup,
            &beam(CALIBRATION_LEVEL),
            &calibration_sample(CALIBRATION_DENSITY),
        );
        let m = calibration_measurement(&setup, (rounded(&counts.0), rounded(&counts.1)));
        let span = calibration(&setup).pulse.energy_span_ev;
        let truth = [span.0, span.1].map(|energy| r + slope * energy.sqrt());
        let fit_with = |high| {
            let mut calibration = calibration(&setup);
            calibration.pulse.r = Value::Fitted(0.15);
            calibration.pulse.r_high = high;
            fit_counts(&m, &calibration).expect("fit")
        };
        let fit = fit_with(Some(Value::Fitted(0.15)));
        assert!(fit.converged);
        let pulls: Vec<f64> = [fit.r, fit.r_high.expect("R_high")]
            .iter()
            .zip(truth)
            .enumerate()
            .map(|(i, (estimate, truth))| (estimate - truth) / error_bar(&fit, 2 + i))
            .collect();
        assert!(pulls.iter().all(|p| p.abs() <= BOUND.sqrt()), "{pulls:?}");
        let constant = fit_with(None);
        assert!(
            constant.deviance - fit.deviance >= 10.0,
            "{} vs {}",
            constant.deviance,
            fit.deviance
        );
    }
    {
        let mut pulse = CALIBRATION_PULSE;
        pulse[4] = 0.0;
        let setup = calibration_foil(&pulse, T0_US, FLIGHT_PATH_M);
        let counts = expected(
            &setup,
            &beam(CALIBRATION_LEVEL),
            &calibration_sample(CALIBRATION_DENSITY),
        );
        let m = calibration_measurement(&setup, (rounded(&counts.0), rounded(&counts.1)));
        let mut calibration = calibration(&setup);
        calibration.pulse.r = Value::Fitted(0.15);
        calibration.pulse.r_high = Some(Value::Fitted(0.15));
        let fit = fit_counts(&m, &calibration).expect("fit");
        assert!(fit.converged);
        let ends = [fit.r, fit.r_high.expect("R_high")];
        assert!(ends.iter().all(|r| (0.0..1e-3).contains(r)), "{ends:?}");
    }
    {
        let mut pulse = CALIBRATION_PULSE;
        pulse[4] = 0.0;
        let setup = calibration_foil(&pulse, T0_US, FLIGHT_PATH_M);
        let counts = expected(
            &setup,
            &beam(CALIBRATION_LEVEL),
            &calibration_sample(CALIBRATION_DENSITY),
        );
        let m = calibration_measurement(&setup, (rounded(&counts.0), rounded(&counts.1)));
        let mut calibration = calibration(&setup);
        calibration.pulse.r = Value::Fitted(0.15);
        calibration.pulse.beta[0] = Value::Fitted(0.08);
        let fit = fit_counts(&m, &calibration).expect("fit");
        assert!(fit.converged, "{:?}", fit.unconverged);
        assert_eq!(fit.on_bound, [false, false, false, true]);
        let covariance = fit.covariance.as_ref().expect("covariance");
        assert!(covariance.get(2, 2).is_nan() && covariance.get(3, 3).is_nan());
        assert_eq!((fit.r, fit.beta[0]), (0.0, 0.08));
    }
}

#[test]
fn a_detector_tail_is_recovered() {
    let (f, decay_us) = (0.1, 1.5);
    let mut on_time = CALIBRATION_PULSE;
    on_time[4] = 0.0;
    let [a0, a1, .., h] = on_time;
    let late = [a0, a1, 0.0, 1.0 / decay_us, 1.0, h];
    let at = |pulse: &[f64]| {
        let setup = calibration_foil(pulse, T0_US, FLIGHT_PATH_M);
        let counts = expected(
            &setup,
            &beam(CALIBRATION_LEVEL),
            &calibration_sample(CALIBRATION_DENSITY),
        );
        (setup, counts)
    };
    let ((setup, prompt), (_, delayed)) = (at(&on_time), at(&late));
    let mixed = |prompt: &[f64], delayed: &[f64]| -> Vec<f64> {
        let counts: Vec<f64> = prompt
            .iter()
            .zip(delayed)
            .map(|(p, d)| (1.0 - f) * p + f * d)
            .collect();
        rounded(&counts)
    };
    let m = calibration_measurement(
        &setup,
        (mixed(&prompt.0, &delayed.0), mixed(&prompt.1, &delayed.1)),
    );
    let fit_with = |tail| {
        let mut calibration = calibration(&setup);
        calibration.pulse.detector_tail = tail;
        fit_counts(&m, &calibration).expect("fit")
    };
    let fit = fit_with(Some([Value::Fitted(0.05), Value::Fitted(3.0)]));
    assert!(fit.converged);
    let [f_fit, decay_fit] = fit.detector_tail.expect("a tail");
    let pulls: Vec<f64> = [(f_fit, f), (decay_fit, decay_us)]
        .iter()
        .enumerate()
        .map(|(i, &(estimate, truth))| (estimate - truth) / error_bar(&fit, 2 + i))
        .collect();
    assert!(pulls.iter().all(|p| p.abs() <= BOUND.sqrt()), "{pulls:?}");
    let untailed = fit_with(None);
    assert!(
        untailed.deviance - fit.deviance >= 10.0,
        "{} vs {}",
        untailed.deviance,
        fit.deviance
    );
}

mod pulse_calibration {
    use rayon::prelude::*;

    use super::*;

    #[test]
    #[ignore = "slow; run scientific validation"]
    fn a_calibration_from_below_converges_with_the_information_as_its_covariance() {
        let mut p = CALIBRATION_PULSE;
        p[5] = 0.35;
        let b0 = 0.05;
        let setup = calibration_foil(&p, T0_US, FLIGHT_PATH_M);
        let counts = with_background(
            &setup,
            &beam(CALIBRATION_LEVEL),
            &calibration_sample(CALIBRATION_DENSITY),
            TEMPERATURE_K,
            [1.0, b0, 0.0, 0.0],
        );
        let mut m = calibration_measurement(&setup, (rounded(&counts.0), rounded(&counts.1)));
        m.regions[0].background[0] = Value::Fitted(b0);
        let fit = calibrated(&m, &p, -1.0, Some(p[5] - 0.1));
        assert!(fit.converged);
        let fitted = [
            fit.regions[0].densities[0],
            fit.temperature(),
            fit.regions[0].background[0],
            fit.t0_us,
            fit.flight_path_m,
            fit.alpha[0],
            fit.alpha[1],
            fit.beta[0],
            fit.r,
            fit.fwhm_squared_us2,
        ];
        let truth = [
            CALIBRATION_DENSITY,
            TEMPERATURE_K,
            b0,
            T0_US,
            FLIGHT_PATH_M,
            p[0],
            p[1],
            p[2],
            p[4],
            p[5] * p[5],
        ];
        for (i, (estimate, truth)) in fitted.iter().zip(truth).enumerate() {
            let pull = (estimate - truth) / error_bar(&fit, i);
            assert!(pull.abs() <= BOUND.sqrt(), "{i}: {pull}");
        }

        let beam_origin_us = 0.0;
        let counts_at = |quantities: &[f64], coefficient: Option<(usize, f64)>| -> Vec<f64> {
            let [
                density,
                temperature_k,
                b0,
                t0_us,
                flight_path_m,
                a0,
                a1,
                beta0,
                r,
                fwhm_squared,
            ] = quantities.try_into().expect("ten quantities");
            let at = calibration_foil(
                &[a0, a1, beta0, p[3], r, fwhm_squared.sqrt()],
                t0_us,
                flight_path_m,
            );
            let (open, sample) = with_background(
                &at,
                &fitted_beam(&fit, beam_origin_us, t0_us, coefficient),
                &calibration_sample(density),
                temperature_k,
                [1.0, b0, 0.0, 0.0],
            );
            open.into_iter().chain(sample).collect()
        };
        let coefficients = fit.regions[0].beam.coefficients().len();
        let mut information = information(&fit, &fitted, 3, counts_at);
        information[coefficients][coefficients] +=
            (DENSITY_RELATIVE_SD * CALIBRATION_DENSITY).powi(-2);
        information[coefficients + 1][coefficients + 1] += TEMPERATURE_SD_K.powi(-2);
        assert_covariance(&fit, &inverse(information));
    }

    fn fitted_beam(
        fit: &CountsFit,
        beam_origin_us: f64,
        t0_us: f64,
        coefficient: Option<(usize, f64)>,
    ) -> impl Fn(f64) -> f64 + '_ {
        move |u: f64| {
            let x = t0_us + u - beam_origin_us;
            let slope: f64 = coefficient.map_or(0.0, |(i, step)| {
                step * fit.regions[0]
                    .beam
                    .basis(x)
                    .iter()
                    .filter(|w| w.0 == i)
                    .map(|w| w.1)
                    .sum::<f64>()
            });
            fit.regions[0].beam.per_us(x) * slope.exp()
        }
    }

    fn information(
        fit: &CountsFit,
        fitted: &[f64],
        t0_at: usize,
        counts_at: impl Fn(&[f64], Option<(usize, f64)>) -> Vec<f64> + Sync,
    ) -> Vec<Vec<f64>> {
        let mu = counts_at(fitted, None);
        let coefficients = fit.regions[0].beam.coefficients().len();
        let columns: Vec<Vec<f64>> = (0..coefficients + fitted.len())
            .into_par_iter()
            .map(|c| {
                let shifted = |sign: f64| -> (Vec<f64>, f64) {
                    if c < coefficients {
                        let step = 1e-4;
                        return (counts_at(fitted, Some((c, sign * step))), step);
                    }
                    let q = c - coefficients;
                    let step = match q {
                        _ if q == t0_at => T0_STEP_US,
                        _ if q == t0_at + 1 => PATH_STEP_M,
                        _ => 1e-4 * fitted[q],
                    };
                    let mut quantities = fitted.to_vec();
                    quantities[q] += sign * step;
                    (counts_at(&quantities, None), step)
                };
                let ((up, step), (down, _)) = (shifted(1.0), shifted(-1.0));
                up.iter()
                    .zip(&down)
                    .map(|(a, b)| (a - b) / (2.0 * step))
                    .collect()
            })
            .collect();
        let bins = mu.len() / 2;
        let overdispersion = fit.regions[0].overdispersion.map(|phi| phi.unwrap_or(1.0));
        columns
            .iter()
            .map(|a| {
                columns
                    .iter()
                    .map(|b| {
                        a.iter()
                            .zip(b)
                            .zip(&mu)
                            .enumerate()
                            .filter(|(_, (_, m))| **m > 0.0)
                            .map(|(k, ((x, y), m))| x * y / (m * overdispersion[k / bins]))
                            .sum()
                    })
                    .collect()
            })
            .collect()
    }

    fn assert_covariance(fit: &CountsFit, oracle: &[Vec<f64>]) {
        let coefficients = fit.regions[0].beam.coefficients().len();
        let covariance = fit.covariance.as_ref().expect("covariance");
        let fitted = oracle.len() - coefficients;
        for i in 0..fitted {
            for j in 0..fitted {
                let expected = oracle[coefficients + i][coefficients + j];
                let scale = (oracle[coefficients + i][coefficients + i]
                    * oracle[coefficients + j][coefficients + j])
                    .sqrt();
                assert!(
                    (covariance.get(i, j) - expected).abs() <= 1e-2 * scale,
                    "{i}, {j}: {} vs {expected}",
                    covariance.get(i, j)
                );
            }
        }
    }

    #[test]
    #[ignore = "slow; run scientific validation"]
    fn the_triangle_is_calibrated_with_the_pulse() {
        let mut p = CALIBRATION_PULSE;
        p[5] = 0.35;
        let setup = calibration_foil(&p, T0_US, FLIGHT_PATH_M);
        let counts = expected(
            &setup,
            &beam(CALIBRATION_LEVEL),
            &calibration_sample(CALIBRATION_DENSITY),
        );
        let m = calibration_measurement(&setup, (rounded(&counts.0), rounded(&counts.1)));
        for (sign, fwhm_start_us) in [(1.0, p[5] + 0.1), (-1.0, p[5] - 0.1), (1.0, 0.0)] {
            let fit = calibrated(&m, &p, sign, Some(fwhm_start_us));
            assert_recovered(&fit, &p, 9, &format!("start {sign}, h {fwhm_start_us}"));
        }
    }

    #[test]
    #[ignore = "slow; run scientific validation"]
    fn a_moderation_rate_without_energy_dependence_ends_on_its_bound_half_the_time() {
        let mut p = CALIBRATION_PULSE;
        p[0] = 0.0;
        let setup = calibration_foil(&p, T0_US, FLIGHT_PATH_M);
        let expected = expected(
            &setup,
            &beam(CALIBRATION_LEVEL),
            &calibration_sample(CALIBRATION_DENSITY),
        );
        let truth = calibration_truth(&p);
        let fits: Vec<CountsFit> = (0..400_u64)
            .into_par_iter()
            .map(|seed| {
                let m = calibration_measurement(&setup, draws(&expected, 70_000 + seed, [1.0; 2]));
                calibrated(&m, &p, if seed % 2 == 0 { 1.0 } else { -1.0 }, None)
            })
            .filter(|fit| fit.converged)
            .collect();
        assert!(fits.len() >= 398, "{} converged", fits.len());
        let bounded = fits.iter().filter(|fit| fit.on_bound[4]).count() as f64 / fits.len() as f64;
        let spread = 0.5 / (fits.len() as f64).sqrt();
        assert!((bounded - 0.5).abs() <= 3.5 * spread, "{bounded}");
        let unbounded = |fit: &CountsFit, i: usize| {
            let unbounded = fit.unbounded.as_ref().expect("unbounded");
            (unbounded.mean[i] - truth[i]) / unbounded.covariance.get(i, i).sqrt()
        };
        let held = |fit: &CountsFit, i: usize| {
            (calibration_estimates(fit)[i] - truth[i]) / error_bar(fit, i)
        };
        let centred = super::error_bar_pulls::Z / (fits.len() as f64).sqrt();
        let cases = [2, 3, 5, 6, 7]
            .map(|i| (i, &held as &dyn Fn(&CountsFit, usize) -> f64, f64::INFINITY))
            .into_iter()
            .chain((2..8).map(|i| (i, &unbounded as &dyn Fn(&CountsFit, usize) -> f64, centred)));
        for (i, pull, bias) in cases {
            let pulls: Vec<f64> = fits.iter().map(|fit| pull(fit, i)).collect();
            let (mean, sd) = super::error_bar_pulls::moments(&pulls);
            let covered =
                pulls.iter().filter(|pull| pull.abs() <= 1.0).count() as f64 / pulls.len() as f64;
            assert!(
                mean.abs() <= bias && (0.9..=1.1).contains(&sd) && (0.61..=0.75).contains(&covered),
                "{i}: mean {mean} within {bias}, sd {sd}, within one sd {covered}"
            );
        }
    }

    const CHI_SQUARED_5_AT_0_05: f64 = 11.070_497_693_516_351;

    fn calibrated_numbers(fit: &CountsFit) -> [f64; 4] {
        [fit.alpha[0], fit.alpha[1], fit.beta[0], fit.r]
    }

    fn block(covariance: &FlatMatrix, indices: std::ops::Range<usize>) -> Vec<Vec<f64>> {
        indices
            .clone()
            .map(|i| indices.clone().map(|j| covariance.get(i, j)).collect())
            .collect()
    }

    fn calibration_block() -> Vec<Vec<f64>> {
        block(
            &ONE_FOIL.1.unbounded.as_ref().expect("unbounded").covariance,
            4..8,
        )
    }

    fn experiment_information(fit: &CountsFit) -> Vec<Vec<f64>> {
        let numbers = calibrated_numbers(fit);
        let fitted = [
            fit.regions[0].densities[0],
            fit.temperature(),
            fit.t0_us,
            fit.flight_path_m,
            numbers[0],
            numbers[1],
            numbers[2],
            numbers[3],
        ];
        let beam_origin_us = 0.0;
        let counts_at = |quantities: &[f64], coefficient: Option<(usize, f64)>| -> Vec<f64> {
            let [
                density,
                temperature_k,
                t0_us,
                flight_path_m,
                a0,
                a1,
                beta0,
                r,
            ] = quantities.try_into().expect("eight quantities");
            let at = experiment_foil(&[a0, a1, beta0, 0.0, r, 0.0], t0_us, flight_path_m);
            let (open, sample) = expected_at(
                &at,
                &fitted_beam(fit, beam_origin_us, t0_us, coefficient),
                &calibration_sample(density),
                temperature_k,
            );
            open.into_iter().chain(sample).collect()
        };
        information(fit, &fitted, 2, counts_at)
    }

    #[test]
    #[ignore = "slow; run scientific validation"]
    fn the_statistic_compares_the_calibrated_pulse_with_the_experiment_s_own() {
        let mut shifted = CALIBRATION_PULSE;
        shifted[4] += 0.02;
        let counts = experiment_counts(&shifted);
        let counts = (rounded(&counts.0), rounded(&counts.1));
        let mut unmeasured = ONE_FOIL.0.calibration();
        unmeasured.pulse.prior = None;
        let (measured, alone) = rayon::join(
            || experiment_with(&shifted, counts.clone(), &ONE_FOIL.0.calibration()),
            || experiment_with(&shifted, counts.clone(), &unmeasured),
        );
        assert!(measured.converged && alone.converged);
        let mut weighted = alone.clone();
        weighted.regions[0].overdispersion = measured.regions[0].overdispersion;
        let coefficients = alone.regions[0].beam.coefficients().len();
        let own = inverse(experiment_information(&weighted));
        let start = coefficients + 4;
        let sum: Vec<Vec<f64>> = calibration_block()
            .iter()
            .enumerate()
            .map(|(i, row)| {
                row.iter()
                    .enumerate()
                    .map(|(j, c)| c + own[start + i][start + j])
                    .collect()
            })
            .collect();
        let weight = inverse(sum);
        let difference: Vec<f64> = calibrated_numbers(&alone)
            .iter()
            .zip(&ONE_FOIL.1.unbounded.as_ref().expect("unbounded").mean[4..8])
            .map(|(x, c)| x - c)
            .collect();
        let expected: f64 = (0..4)
            .flat_map(|i| (0..4).map(move |j| (i, j)))
            .map(|(i, j)| difference[i] * weight[i][j] * difference[j])
            .sum();
        let q = measured.pulse_consistency.expect("consistency").q;
        assert!((q / expected - 1.0).abs() <= 0.05, "{q} vs {expected}");
    }

    #[test]
    #[ignore = "slow; run scientific validation"]
    fn an_experiment_s_covariance_adds_the_calibration_s_inverse_to_its_information() {
        let fit = experiment(&CALIBRATION_PULSE);
        assert!(fit.converged);
        let coefficients = fit.regions[0].beam.coefficients().len();
        let mut information = experiment_information(&fit);
        let precision = inverse(calibration_block());
        for (a, row) in precision.iter().enumerate() {
            for (b, p) in row.iter().enumerate() {
                information[coefficients + 4 + a][coefficients + 4 + b] += p;
            }
        }
        assert_covariance(&fit, &inverse(information));
    }

    #[test]
    #[ignore = "slow; run scientific validation"]
    fn calibrated_experiments_have_error_bars_that_are_their_scatter() {
        let mut p = CALIBRATION_PULSE;
        p[5] = 0.35;
        let foil = calibration_foil(&p, T0_US, FLIGHT_PATH_M);
        let foil_counts = expected(
            &foil,
            &beam(CALIBRATION_LEVEL),
            &calibration_sample(CALIBRATION_DENSITY),
        );
        let counts = experiment_counts(&p);
        let fits: Vec<(CountsFit, [Option<f64>; 2])> = (0..400_u64)
            .into_par_iter()
            .filter_map(|seed| {
                let m =
                    calibration_measurement(&foil, draws(&foil_counts, 80_000 + seed, [1.0; 2]));
                let sign = if seed % 2 == 0 { 1.0 } else { -1.0 };
                let calibration = calibration_start(&p, sign, Some(p[5] + 0.05 * sign));
                let (calibrated, fit) =
                    PulseCalibration::new(&m, &calibration, foil_provenance()).ok()?;
                let experiment = calibrated.calibration();
                let drawn = draws(&counts, 90_000 + seed, [1.0; 2]);
                Some((
                    experiment_with(&p, drawn, &experiment),
                    fit.regions[0].overdispersion,
                ))
                .filter(|(fit, _)| fit.converged)
            })
            .collect();
        assert!(fits.len() >= 398, "{} converged", fits.len());
        let truth = [
            (0, CALIBRATION_DENSITY),
            (1, EXPERIMENT_K),
            (2, T0_US + 0.03),
            (3, FLIGHT_PATH_M + 0.002),
            (4, p[0]),
            (5, p[1]),
            (6, p[2]),
            (7, p[4]),
            (8, p[5] * p[5]),
        ];
        for (i, truth) in truth {
            let pulls: Vec<f64> = fits
                .iter()
                .map(|(fit, _)| {
                    let estimate = [
                        fit.regions[0].densities[0],
                        fit.temperature(),
                        fit.t0_us,
                        fit.flight_path_m,
                        fit.alpha[0],
                        fit.alpha[1],
                        fit.beta[0],
                        fit.r,
                        fit.fwhm_squared_us2,
                    ][i];
                    (estimate - truth) / error_bar(fit, i)
                })
                .collect();
            let (mean, sd) = super::error_bar_pulls::moments(&pulls);
            let m = pulls.len() as f64;
            let covered = pulls.iter().filter(|pull| pull.abs() <= 1.0).count() as f64 / m;
            assert!(
                mean.abs() <= super::error_bar_pulls::Z / m.sqrt()
                    && (0.9..=1.1).contains(&sd)
                    && (0.61..=0.75).contains(&covered),
                "{i}: mean {mean}, sd {sd}, within one sd {covered}"
            );
        }
        let pairs: Vec<_> = fits.iter().map(|(fit, phi)| (fit, *phi)).collect();
        pulse_consistencies_follow_chi_squared(&pairs);
    }

    fn pulse_consistencies_follow_chi_squared(fits: &[(&CountsFit, [Option<f64>; 2])]) {
        let weighted: Vec<f64> = fits
            .iter()
            .map(|(fit, calibration)| {
                let consistency = fit.pulse_consistency.expect("consistency");
                assert_eq!(consistency.dof, 5);
                let weights: Vec<f64> = fit.regions[0]
                    .overdispersion
                    .iter()
                    .chain(calibration)
                    .map(|phi| phi.unwrap_or(1.0))
                    .collect();
                consistency.q * weights.iter().sum::<f64>() / weights.len() as f64
            })
            .collect();
        let n = weighted.len() as f64;
        let reported = fits
            .iter()
            .filter(|(fit, _)| fit.pulse_consistency.expect("consistency").p < 0.05)
            .count() as f64
            / n;
        assert!(
            reported <= 0.05 + 3.0 * (0.05 * 0.95 / n).sqrt(),
            "{reported} rejected at a reported 0.05"
        );
        let q = weighted.iter().sum::<f64>() / n;
        let rejected = weighted
            .iter()
            .filter(|&&q| q > CHI_SQUARED_5_AT_0_05)
            .count() as f64
            / n;
        assert!(
            (q - 5.0).abs() <= 3.0 * (10.0 / n).sqrt()
                && (rejected - 0.05).abs() <= 3.0 * (0.05 * 0.95 / n).sqrt(),
            "mean q {q} on 5 degrees of freedom, {rejected} rejected at 0.05"
        );
    }

    #[test]
    #[ignore = "slow; run scientific validation"]
    fn experiments_calibrated_with_a_moderation_rate_at_its_bound_keep_density_and_temperature() {
        let mut bounded = 0;
        for (case, alpha0) in [0.0, 5e-4].into_iter().enumerate() {
            let mut p = CALIBRATION_PULSE;
            p[0] = alpha0;
            p[5] = 0.35;
            let foil = calibration_foil(&p, T0_US, FLIGHT_PATH_M);
            let foil_counts = expected(
                &foil,
                &beam(CALIBRATION_LEVEL),
                &calibration_sample(CALIBRATION_DENSITY),
            );
            let counts = experiment_counts(&p);
            let seeds = 1_000 * case as u64;
            let fits: Vec<(CountsFit, [Option<f64>; 2], bool)> = (0..400_u64)
                .into_par_iter()
                .filter_map(|seed| {
                    let drawn = draws(&foil_counts, 81_000 + seeds + seed, [1.0; 2]);
                    let m = calibration_measurement(&foil, drawn);
                    let sign = if seed % 2 == 0 { 1.0 } else { -1.0 };
                    let mut calibration = calibration_start(&p, sign, Some(p[5] + 0.05 * sign));
                    calibration.pulse.alpha[0] = Value::Fitted(0.05);
                    let (calibrated, calibration_fit) =
                        PulseCalibration::new(&m, &calibration, foil_provenance()).ok()?;
                    let drawn = draws(&counts, 91_000 + seeds + seed, [1.0; 2]);
                    Some((
                        experiment_with(&p, drawn, &calibrated.calibration()),
                        calibration_fit.regions[0].overdispersion,
                        calibration_fit.on_bound[4],
                    ))
                    .filter(|(fit, _, _)| fit.converged)
                })
                .collect();
            assert!(fits.len() >= 398, "{alpha0}: {} converged", fits.len());
            let n = fits.len() as f64;
            let held = fits.iter().filter(|(_, _, held)| *held).count();
            assert!(held > 0, "{alpha0}: no calibration ended on the bound");
            bounded += fits.iter().filter(|(fit, _, _)| fit.on_bound[4]).count();
            for (i, truth) in [(0, CALIBRATION_DENSITY), (1, EXPERIMENT_K)] {
                let pulls: Vec<f64> = fits
                    .iter()
                    .map(|(fit, _, _)| {
                        let estimate = [fit.regions[0].densities[0], fit.temperature()][i];
                        (estimate - truth) / error_bar(fit, i)
                    })
                    .collect();
                let (mean, sd) = super::error_bar_pulls::moments(&pulls);
                let covered = pulls.iter().filter(|pull| pull.abs() <= 1.0).count() as f64 / n;
                assert!(
                    mean.abs() <= super::error_bar_pulls::Z / n.sqrt()
                        && (0.9..=1.1).contains(&sd)
                        && (0.61..=0.75).contains(&covered),
                    "{alpha0} {i}: mean {mean}, sd {sd}, within one sd {covered}"
                );
            }
            let pairs: Vec<_> = fits.iter().map(|(fit, phi, _)| (fit, *phi)).collect();
            pulse_consistencies_follow_chi_squared(&pairs);
        }
        assert!(bounded > 0, "no experiment ended on the bound");
    }

    #[test]
    #[ignore = "slow; run scientific validation"]
    fn a_line_the_fitted_flight_path_brings_into_the_window_is_refused() {
        let flight_path_m = FLIGHT_PATH_M + 0.2;
        let setup = experiment_foil(&CALIBRATION_PULSE, T0_US + 0.03, flight_path_m);
        let high_ev =
            (CLOCK * flight_path_m / FLIGHT_PATH_M / (setup.edges[0] - T0_US - 0.03)).powi(2);
        let line_ev = 0.5 * (high_ev + (CLOCK / (setup.edges[0] - T0_US)).powi(2));
        let mut sample = calibration_sample(CALIBRATION_DENSITY).to_vec();
        sample.push((synthetic_isotope(74, 184, line_ev, 0.01, 0.06), 1e-3));
        let counts = expected_at(&setup, &beam(CALIBRATION_LEVEL), &sample, EXPERIMENT_K);
        let m = fitted_from(
            measurement(&setup, (rounded(&counts.0), rounded(&counts.1)), &sample),
            EXPERIMENT_K,
        );
        match fit_counts(&m, &ONE_FOIL.0.calibration()) {
            Err(PipelineError::InvalidParameter(message)) => {
                assert!(message.contains("outside the"), "{message}")
            }
            other => panic!("{line_ev} eV: {other:?}"),
        }
    }

    const SECOND_LINES: [(f64, f64, f64); 3] =
        [(15.0, 0.03, 0.06), (30.0, 0.006, 0.06), (45.0, 0.01, 0.06)];
    const SECOND_DENSITY: f64 = 3.0e-3;

    fn second_sample() -> [(ResonanceData, f64); 1] {
        [(
            synthetic_isotope_multi(74, 184, &SECOND_LINES),
            SECOND_DENSITY,
        )]
    }

    fn second_provenance() -> Provenance {
        Provenance {
            foil: "foil-b".into(),
            open: "open-b".into(),
            sample: "sample-b".into(),
        }
    }

    fn second_calibration(
        pulse: &[f64],
        counts: (Vec<f64>, Vec<f64>),
        start: &Calibration,
    ) -> Option<(PulseCalibration, CountsFit)> {
        let setup = foil_window(&SECOND_LINES, pulse, T0_US, FLIGHT_PATH_M);
        PulseCalibration::new(
            &foil_measurement(&setup, counts, &second_sample()),
            start,
            second_provenance(),
        )
        .ok()
    }

    fn second_counts(pulse: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let setup = foil_window(&SECOND_LINES, pulse, T0_US, FLIGHT_PATH_M);
        expected(&setup, &beam(CALIBRATION_LEVEL), &second_sample())
    }

    #[test]
    #[ignore = "slow; run scientific validation"]
    fn a_pulse_calibrated_on_one_foil_transfers_to_another_only_if_the_pulse_is_the_same() {
        let start = calibration_start(&CALIBRATION_PULSE, 1.0, None);
        let calibrate = |pulse: &[f64]| {
            let counts = second_counts(pulse);
            second_calibration(pulse, (rounded(&counts.0), rounded(&counts.1)), &start)
                .expect("calibration")
                .0
        };
        let mut shifted = CALIBRATION_PULSE;
        shifted[4] += 0.02;
        let (same, other) = rayon::join(|| calibrate(&CALIBRATION_PULSE), || calibrate(&shifted));
        let a = &ONE_FOIL.0;
        let failing = a.transfer(&other).expect("transfer");
        assert!(failing.agreement().p < 0.01, "{:?}", failing.agreement());
        assert!(a.clone().record_transfer(&other).is_err());
        let transfer = a.transfer(&same).expect("transfer");
        assert!(transfer.agreement().p > 0.01, "{:?}", transfer.agreement());
        let text = a
            .clone()
            .record_transfer(&same)
            .expect("recorded")
            .to_json();
        assert_eq!(
            PulseCalibration::from_json(&text).expect("file").to_json(),
            text
        );
    }

    fn transfer_replicas(pulse: &[f64; 6], seeds: u64) -> Vec<(Consistency, f64, bool)> {
        let first = calibration_foil(pulse, T0_US, FLIGHT_PATH_M);
        let first_counts = expected(
            &first,
            &beam(CALIBRATION_LEVEL),
            &calibration_sample(CALIBRATION_DENSITY),
        );
        let second_counts = second_counts(pulse);
        (0..400_u64)
            .into_par_iter()
            .filter_map(|seed| {
                let sign = if seed % 2 == 0 { 1.0 } else { -1.0 };
                let mut start = calibration_start(pulse, sign, Some(pulse[5] + 0.05 * sign));
                start.pulse.alpha[0] = Value::Fitted(pulse[0] + 0.05);
                let m =
                    calibration_measurement(&first, draws(&first_counts, seeds + seed, [1.0; 2]));
                let (a, a_fit) = PulseCalibration::new(&m, &start, foil_provenance()).ok()?;
                let drawn = draws(&second_counts, seeds + 500 + seed, [1.0; 2]);
                let (b, b_fit) = second_calibration(pulse, drawn, &start)?;
                let transfer = a.transfer(&b).ok()?;
                let weights: Vec<f64> = a_fit.regions[0]
                    .overdispersion
                    .iter()
                    .chain(&b_fit.regions[0].overdispersion)
                    .map(|phi| phi.unwrap_or(1.0))
                    .collect();
                Some((
                    transfer.agreement(),
                    weights.iter().sum::<f64>() / weights.len() as f64,
                    a_fit.on_bound[4] || b_fit.on_bound[4],
                ))
            })
            .collect()
    }

    fn agree_as_chi_squared(tests: &[(Consistency, f64, bool)]) {
        assert!(tests.len() >= 398, "{} transferred", tests.len());
        let n = tests.len() as f64;
        let weighted: Vec<f64> = tests
            .iter()
            .map(|(t, phi, _)| {
                assert_eq!(t.dof, 5);
                t.q * phi
            })
            .collect();
        let q = weighted.iter().sum::<f64>();
        let rejected = weighted
            .iter()
            .filter(|&&q| q > CHI_SQUARED_5_AT_0_05)
            .count() as f64
            / n;
        assert!(
            (q - 5.0 * n).abs() <= 3.0 * (10.0 * n).sqrt()
                && (rejected - 0.05).abs() <= 3.0 * (0.05 * 0.95 / n).sqrt(),
            "d2 {q} summed over {} degrees of freedom, {rejected} rejected at 0.05",
            5.0 * n
        );
    }

    #[test]
    #[ignore = "slow; run scientific validation"]
    fn two_foils_on_the_same_pulse_agree_as_chi_squared_says() {
        let mut p = CALIBRATION_PULSE;
        p[5] = 0.35;
        agree_as_chi_squared(&transfer_replicas(&p, 100_000));
    }

    #[test]
    #[ignore = "slow; run scientific validation"]
    fn two_foils_with_a_moderation_rate_near_its_bound_agree_as_chi_squared_says() {
        let mut p = CALIBRATION_PULSE;
        p[0] = 5e-4;
        p[5] = 0.35;
        let tests = transfer_replicas(&p, 200_000);
        assert!(
            tests.iter().any(|(_, _, bounded)| *bounded),
            "no calibration ended alpha0 on its bound"
        );
        agree_as_chi_squared(&tests);
    }

    const POWER_PULSE: [f64; 8] = [0.6, 0.8, 0.1, 0.0, 0.2, 0.0, 0.37, 0.4];
    const POWER_LINES: [(f64, f64, f64); 6] = [
        (3.0, 0.001, 0.06),
        (6.0, 0.01, 0.06),
        (12.0, 0.003, 0.06),
        (25.0, 0.02, 0.06),
        (50.0, 0.01, 0.06),
        (100.0, 0.05, 0.06),
    ];

    fn power_foil() -> Setup {
        Setup {
            edges: line_edges(&POWER_LINES, (170.0, 1100.0)),
            pulse: venus_pulse(&POWER_PULSE),
            energy_range_ev: (1.5, 190.0),
            simulator_step_us: 1.0 / 32.0,
            t0_us: T0_US,
            flight_path_m: FLIGHT_PATH_M,
        }
    }

    /// A beam as smooth in the arrival time on the edges' clock as [`beam`] is in the flight time.
    fn power_beam() -> impl Fn(f64) -> f64 {
        let beam = beam(CALIBRATION_LEVEL);
        move |u: f64| beam(T0_US + u)
    }

    fn power_sample() -> [(ResonanceData, f64); 1] {
        [(
            synthetic_isotope_multi(73, 181, &POWER_LINES),
            CALIBRATION_DENSITY,
        )]
    }

    fn power_start(exponents: [Value; 2], sign: f64) -> Calibration {
        let mut calibration = calibration_start(&POWER_PULSE, sign, None);
        calibration.pulse.exponents = exponents;
        calibration
    }

    /// Covariance rows: density, temperature, t0, flight path, α₀, α₁, β₀, R, p_α, p_β.
    fn power_truth() -> [f64; 10] {
        let p = POWER_PULSE;
        [
            CALIBRATION_DENSITY,
            TEMPERATURE_K,
            T0_US,
            FLIGHT_PATH_M,
            p[0],
            p[1],
            p[2],
            p[4],
            p[6],
            p[7],
        ]
    }

    fn power_estimates(fit: &CountsFit) -> [f64; 10] {
        let [density, temperature, t0, path, a0, a1, b0, r, _] = calibration_estimates(fit);
        let [p_alpha, p_beta] = fit.exponents;
        [
            density,
            temperature,
            t0,
            path,
            a0,
            a1,
            b0,
            r,
            p_alpha,
            p_beta,
        ]
    }

    #[test]
    fn a_pulse_with_other_exponents_is_calibrated_with_them_and_not_held_at_one_half() {
        {
            let setup = power_foil();
            let counts = expected(&setup, &power_beam(), &power_sample());
            let m = foil_measurement(
                &setup,
                (rounded(&counts.0), rounded(&counts.1)),
                &power_sample(),
            );
            for sign in [1.0, -1.0] {
                let start = power_start([Value::Fitted(0.5); 2], sign);
                let (calibrated, fit) =
                    PulseCalibration::new(&m, &start, foil_provenance()).expect("calibration");
                let text = calibrated.to_json();
                let read = PulseCalibration::from_json(&text).expect("file");
                assert_eq!(read.to_json(), text);
                let carried = read.calibration().pulse;
                assert!(carried.prior.is_some());
                for (carried, fitted) in carried.exponents.iter().zip(fit.exponents) {
                    assert!(
                        matches!(*carried, Value::Fitted(p) if p == fitted),
                        "{carried:?}"
                    );
                }
                let estimates = power_estimates(&fit);
                for (i, truth) in power_truth().into_iter().enumerate() {
                    let pull = (estimates[i] - truth) / error_bar(&fit, i);
                    assert!(pull.abs() <= BOUND.sqrt(), "{sign} {i}: {pull}");
                }
                for (exponent, truth) in fit.exponents.iter().zip(&POWER_PULSE[6..]) {
                    assert!((exponent - truth).abs() <= 1e-3, "{sign}: {exponent}");
                }
            }
        }
        {
            let setup = power_foil();
            let counts = expected(&setup, &power_beam(), &power_sample());
            let m = fitted_from(
                foil_measurement(
                    &setup,
                    (rounded(&counts.0), rounded(&counts.1)),
                    &power_sample(),
                ),
                250.0,
            );
            let fit =
                |exponents: [Value; 2]| fit_counts(&m, &power_start(exponents, 1.0)).expect("fit");
            let (fitted, held) = (fit([Value::Fitted(0.5); 2]), fit([Value::Known(0.5); 2]));
            assert!(fitted.converged && held.converged);
            let error = |fit: &CountsFit| fit.temperature() - TEMPERATURE_K;
            assert!(
                error(&fitted).abs() <= 0.1 && fitted.deviance <= 1.0,
                "fitted: {} K, deviance {}",
                error(&fitted),
                fitted.deviance
            );
            assert!(
                error(&held) <= -2.0 && held.deviance >= 50.0,
                "held: {} K, deviance {}",
                error(&held),
                held.deviance
            );
        }
    }

    #[test]
    #[ignore = "slow; run scientific validation"]
    fn calibrated_exponents_have_error_bars_that_are_their_scatter() {
        let setup = power_foil();
        let expected = expected(&setup, &beam(CALIBRATION_LEVEL), &power_sample());
        let fits: Vec<CountsFit> = (0..200_u64)
            .into_par_iter()
            .map(|seed| {
                let counts = draws(&expected, 90_000 + seed, [1.0; 2]);
                let mut m = foil_measurement(&setup, counts, &power_sample());
                let mut rng = ChaCha12Rng::seed_from_u64(2_090_000 + seed);
                let mut drawn = |measured: &mut Value| {
                    let Value::Measured { value, sd } = measured else {
                        panic!("{measured:?} is not measured");
                    };
                    *value = Normal::new(*value, *sd).expect("sd").sample(&mut rng);
                };
                drawn(&mut m.material_mut().isotopes[0].1);
                drawn(&mut m.material_mut().temperature_k);
                let sign = if seed % 2 == 0 { 1.0 } else { -1.0 };
                fit_counts(&m, &power_start([Value::Fitted(0.5); 2], sign)).expect("fit")
            })
            .filter(|fit| fit.converged && !fit.on_bound.contains(&true))
            .collect();
        assert!(
            fits.len() >= 198,
            "{} converged off their bounds",
            fits.len()
        );
        let centred = super::error_bar_pulls::Z / (fits.len() as f64).sqrt();
        for (i, truth) in power_truth().into_iter().enumerate() {
            let pulls: Vec<f64> = fits
                .iter()
                .map(|fit| (power_estimates(fit)[i] - truth) / error_bar(fit, i))
                .collect();
            let (mean, sd) = super::error_bar_pulls::moments(&pulls);
            let covered =
                pulls.iter().filter(|pull| pull.abs() <= 1.0).count() as f64 / pulls.len() as f64;
            assert!(
                mean.abs() <= centred
                    && (0.85..=1.15).contains(&sd)
                    && (0.58..=0.78).contains(&covered),
                "{i}: mean {mean} within {centred}, sd {sd}, within one sd {covered}"
            );
        }
    }

    /// Lines between those of the calibration foil; a fit refuses lines outside their span.
    const OTHER_LINES: [(f64, f64, f64); 6] = [
        (4.5, 0.002, 0.06),
        (9.0, 0.005, 0.06),
        (18.0, 0.004, 0.06),
        (36.0, 0.02, 0.06),
        (75.0, 0.02, 0.06),
        (90.0, 0.05, 0.06),
    ];

    /// Temperature errors of another foil at 373 and 1073 K under a calibration at 300 K with
    /// every pulse number fitted, all counts spread uniformly over `path_m` and `time_us`.
    fn read_with_spread(fwhm_us: f64, path_m: f64, time_us: f64) -> (CountsFit, [f64; 2]) {
        let mut p = POWER_PULSE;
        p[5] = fwhm_us;
        let counts = |setup: &Setup, sample: &[(ResonanceData, f64)], kelvin: f64| {
            let beam = beam(CALIBRATION_LEVEL);
            let (open, through): (Vec<_>, Vec<_>) = (0..16)
                .map(|k| {
                    let u = (f64::from(k) + 0.5) / 16.0 - 0.5;
                    let spread = Setup {
                        edges: setup.edges.clone(),
                        pulse: Arc::clone(&setup.pulse),
                        t0_us: setup.t0_us + u * time_us,
                        flight_path_m: setup.flight_path_m + u * path_m,
                        ..*setup
                    };
                    expected_at(&spread, &beam, sample, kelvin)
                })
                .unzip();
            let mean = |runs: Vec<Vec<f64>>| {
                let bin = |i: usize| runs.iter().map(|run| run[i]).sum::<f64>() / 16.0;
                rounded(&(0..runs[0].len()).map(bin).collect::<Vec<f64>>())
            };
            (mean(open), mean(through))
        };
        let foil = Setup {
            pulse: venus_pulse(&p),
            ..power_foil()
        };
        let m = foil_measurement(
            &foil,
            counts(&foil, &power_sample(), TEMPERATURE_K),
            &power_sample(),
        );
        let mut start = calibration_start(&p, 1.0, Some(0.4));
        start.pulse.exponents = [Value::Fitted(0.5); 2];
        let (calibrated, calibration) =
            PulseCalibration::new(&m, &start, foil_provenance()).expect("calibration");
        let other = Setup {
            edges: line_edges(&OTHER_LINES, (170.0, 1100.0)),
            pulse: venus_pulse(&p),
            t0_us: T0_US + 0.03,
            flight_path_m: FLIGHT_PATH_M + 0.002,
            ..power_foil()
        };
        let sample = [(
            synthetic_isotope_multi(73, 181, &OTHER_LINES),
            CALIBRATION_DENSITY,
        )];
        let errors = [373.0, 1073.0].map(|kelvin| {
            let m = measurement(&other, counts(&other, &sample, kelvin), &sample);
            let fit =
                fit_counts(&fitted_from(m, 0.8 * kelvin), &calibrated.calibration()).expect("fit");
            assert!(fit.converged, "{kelvin} K");
            fit.temperature() - kelvin
        });
        (calibration, errors)
    }

    #[test]
    fn a_temperature_fitted_with_every_pulse_number_keeps_its_error_bar() {
        let mut p = POWER_PULSE;
        p[5] = 0.35;
        let setup = Setup {
            pulse: venus_pulse(&p),
            ..power_foil()
        };
        let counts = with_background(
            &setup,
            &beam(CALIBRATION_LEVEL),
            &power_sample(),
            TEMPERATURE_K,
            [0.95, 0.03, 0.01, 0.01],
        );
        let mut m = fitted_from(
            measurement(
                &setup,
                (rounded(&counts.0), rounded(&counts.1)),
                &power_sample(),
            ),
            250.0,
        );
        m.normalization = Value::Fitted(1.0);
        m.regions[0].background = padded([Value::Fitted(0.0); 3]);
        let mut free = calibration_start(&p, 1.0, Some(0.4));
        free.pulse.exponents = [Value::Fitted(0.5); 2];
        let held = Calibration {
            pulse: known(&venus_pulse(&p)),
            ..free.clone()
        };
        let [held, free] = [held, free].map(|calibration| {
            let fit = fit_counts(&m, &calibration).expect("fit");
            assert!(fit.converged && !fit.on_bound.contains(&true));
            assert!((fit.temperature() - TEMPERATURE_K).abs() <= 0.1);
            error_bar(&fit, 1)
        });
        assert!(
            (1.0..=1.3).contains(&(free / held)),
            "±{free} K against ±{held} K"
        );
    }

    // Moderator face 10 cm wide, viewed 13.75° off its centre (Bilheux et al. 2023, Sec. 3).
    const FACE_PATH_SPREAD_M: f64 = 0.024;
    // Ring revolution less the extraction gap (Kustom 2000, Table 1).
    const DESIGN_PROTON_PULSE_US: f64 = 0.695;

    #[test]
    #[ignore = "slow; run scientific validation"]
    fn a_flight_path_spread_across_the_moderator_face_does_not_move_a_calibrated_temperature() {
        let (_, errors) = read_with_spread(0.35, FACE_PATH_SPREAD_M, 0.0);
        assert!(
            errors.iter().all(|error| error.abs() <= 0.2),
            "{errors:?} K"
        );
    }

    #[test]
    #[ignore = "slow; run scientific validation"]
    fn a_flat_proton_pulse_is_calibrated_as_the_triangle_of_its_variance() {
        let (calibration, errors) = read_with_spread(0.0, 0.0, DESIGN_PROTON_PULSE_US);
        // Variances: box w²/12, triangle of FWHM h h²/6.
        let ratio = calibration.fwhm_squared_us2 / (DESIGN_PROTON_PULSE_US.powi(2) / 2.0);
        assert!((ratio - 1.0).abs() <= 0.02, "h² is {ratio} of the box's");
        assert!(
            errors.iter().all(|error| error.abs() <= 0.1),
            "{errors:?} K"
        );
    }
}

mod maps {
    use super::*;

    struct Tiled {
        setup: Setup,
        isotopes: [ResonanceData; 2],
        counts: [Array3<f64>; 2],
        behind: Array2<bool>,
        empty: Array2<bool>,
        excluded: Array2<bool>,
    }

    fn tiled(
        truths: &[([f64; 2], f64)],
        pick: impl Fn(usize, usize) -> usize,
        shape: (usize, usize),
    ) -> Tiled {
        let isotopes = [
            hafnium_like(20.0),
            synthetic_isotope(74, 182, 24.0, 0.01, 0.06),
        ];
        tiled_from(map_setup(), isotopes, 0.05, truths, pick, shape)
    }

    fn map_setup() -> Setup {
        Setup {
            pulse: pulse(0.0, 200.0),
            ..standard()
        }
    }

    fn tiled_from(
        setup: Setup,
        isotopes: [ResonanceData; 2],
        b0: f64,
        truths: &[([f64; 2], f64)],
        pick: impl Fn(usize, usize) -> usize,
        (rows, cols): (usize, usize),
    ) -> Tiled {
        let unit: Vec<(Vec<f64>, Vec<f64>)> = truths
            .iter()
            .map(|&(densities, t)| {
                let sample: Vec<(ResonanceData, f64)> =
                    isotopes.iter().cloned().zip(densities).collect();
                with_background(&setup, &beam(1.0e6), &sample, t, [TERMS[0], b0, 0.0, 0.0])
            })
            .chain([with_background(
                &setup,
                &beam(1.0e6),
                &[],
                TEMPERATURE_K,
                [TERMS[0], 0.0, 0.0, 0.0],
            )])
            .collect();
        let bins = setup.edges.len() - 1;
        let shape = (bins, 2 * rows + 1, 2 * cols);
        let counts = [0, 1].map(|run| {
            Array3::from_shape_fn(shape, |(k, y, x)| {
                let source = if y == 2 * rows {
                    truths.len()
                } else {
                    pick(y / 2, x / 2)
                };
                let level = [1.0, 1.3, 0.8, 1.1][2 * (y % 2) + x % 2];
                let (open, sample) = &unit[source];
                (level * [open, sample][run][k]).round()
            })
        });
        let pixels = (2 * rows + 1, 2 * cols);
        Tiled {
            behind: Array2::from_shape_fn(pixels, |(y, _)| y < 2 * rows),
            empty: Array2::from_shape_fn(pixels, |(y, _)| y == 2 * rows),
            excluded: Array2::from_elem(pixels, false),
            setup,
            isotopes,
            counts,
        }
    }

    impl Tiled {
        fn map(&self, temperature_k: Value, empty_background: [Value; 5]) -> MapMeasurement<'_> {
            MapMeasurement {
                time_edges_us: self.setup.edges.clone(),
                charge_ratio: CHARGE_RATIO,
                normalization: Value::Fitted(1.0),
                time_background: NO_TIME_BACKGROUND,
                room_background: None,
                open_counts: self.counts[0].view(),
                sample_counts: self.counts[1].view(),
                first_hit: [None, None],
                open_live: None,
                sample_live: None,
                excluded: self.excluded.view(),
                sample: self.behind.view(),
                empty: self.empty.view(),
                binning: 2,
                material: Material {
                    covariances: Vec::new(),
                    library: EndfLibrary::EndfB8_0,
                    excluded_ranges: Vec::new(),
                    isotopes: self
                        .isotopes
                        .iter()
                        .map(|data| (data.clone(), Value::Fitted(THIN)))
                        .collect(),
                    temperature_k,
                    thickness_variance: Value::Known(0.0),
                    lattice: None,
                },
                background: [
                    Value::Fitted(0.02),
                    Value::Known(0.0),
                    Value::Known(0.0),
                    Value::Known(0.0),
                    Value::Known(0.0),
                ],
                gamma_transmission: Value::Known(1.0),
                capture_gammas: Value::Known(0.0),
                in_scatter: Value::Known(0.0),
                empty_background,
            }
        }

        fn calibration(&self) -> Calibration {
            Calibration {
                t0_us: Value::Fitted(T0_US),
                flight_path_m: Value::Fitted(FLIGHT_PATH_M),
                ..calibration(&self.setup)
            }
        }

        fn summed(&self, run: usize, ys: Range<usize>, xs: Range<usize>) -> Vec<f64> {
            (0..self.counts[run].dim().0)
                .map(|k| {
                    ys.clone()
                        .flat_map(|y| xs.clone().map(move |x| (y, x)))
                        .map(|(y, x)| self.counts[run][[k, y, x]])
                        .sum()
                })
                .collect()
        }

        fn region(&self, map: &MapMeasurement<'_>, (i, j): (usize, usize)) -> Region {
            let (ys, xs) = (2 * i..2 * i + 2, 2 * j..2 * j + 2);
            Region {
                open_counts: self.summed(0, ys.clone(), xs.clone()),
                sample_counts: self.summed(1, ys, xs),
                first_hit: [None, None],
                open_live: None,
                sample_live: None,
                background: map.background,
                pixels: 1.0,
                gamma_transmission: Value::Known(1.0),
                capture_gammas: Value::Known(0.0),
                in_scatter: Value::Known(0.0),
                timing_offset_us: Value::Known(0.0),
                material: Some(map.material.clone()),
            }
        }

        fn joint(&self, map: &MapMeasurement<'_>, calibration: &Calibration) -> CountsFit {
            let (_, height, width) = self.counts[0].dim();
            let regions = (0..height / 2)
                .flat_map(|i| (0..width / 2).map(move |j| (i, j)))
                .map(|patch| self.region(map, patch))
                .chain(map.empty.iter().any(|&e| e).then(|| Region {
                    open_counts: self.summed(0, height - 1..height, 0..width),
                    sample_counts: self.summed(1, height - 1..height, 0..width),
                    first_hit: [None, None],
                    open_live: None,
                    sample_live: None,
                    background: map.empty_background,
                    pixels: 1.0,
                    gamma_transmission: Value::Known(1.0),
                    capture_gammas: Value::Known(0.0),
                    in_scatter: Value::Known(0.0),
                    timing_offset_us: Value::Known(0.0),
                    material: None,
                }))
                .collect();
            fit_counts(
                &Measurement {
                    time_edges_us: map.time_edges_us.clone(),
                    charge_ratio: map.charge_ratio,
                    normalization: map.normalization,
                    time_background: NO_TIME_BACKGROUND,
                    room_background: None,
                    spread: None,
                    environment_scatter: None,
                    filter: None,
                    regions,
                },
                calibration,
            )
            .expect("joint fit")
        }
    }

    fn pulls(
        result: &CountsMap,
        truths: &[([f64; 2], f64)],
        at: &[((usize, usize), usize)],
    ) -> Vec<f64> {
        let shared = result.shared_covariance.as_ref().expect("covariance");
        let mut pulls = vec![
            (result.normalization - TERMS[0]) / shared.get(0, 0).sqrt(),
            (result.flight_path_m - FLIGHT_PATH_M) / shared.get(2, 2).sqrt(),
        ];
        for &(patch, truth) in at {
            let (densities, t) = truths[truth];
            for (m, n) in densities.into_iter().enumerate() {
                pulls.push((result.densities[m][patch] - n) / result.density_sd[m][patch]);
            }
            pulls.push((result.temperature_k[patch] - t) / result.temperature_sd_k[patch]);
        }
        pulls
    }

    /// Two columns of patches at 290 K and 310 K, each pixel count a Poisson
    /// draw with a mean of `scale` times about 1e6.
    fn drawn(seed: u64, scale: f64) -> (Tiled, [([f64; 2], f64); 2]) {
        let truths = [([THIN, THIN], 290.0), ([THIN, THIN], 310.0)];
        let mut tiled = tiled(&truths, |_, j| j, (2, 2));
        let mut rng = ChaCha12Rng::seed_from_u64(seed);
        for counts in &mut tiled.counts {
            counts.mapv_inplace(|mean| {
                Poisson::new(scale * mean)
                    .expect("a positive mean")
                    .sample(&mut rng)
            });
        }
        (tiled, truths)
    }

    fn temperature_pulls(result: &CountsMap, truths: &[([f64; 2], f64)]) -> Vec<f64> {
        (0..2)
            .flat_map(|i| (0..2).map(move |j| [i, j]))
            .map(|patch| {
                let sd = result.temperature_sd_k[patch];
                assert!(sd.is_finite() && sd > 0.0, "patch {patch:?}: sd {sd}");
                (result.temperature_k[patch] - truths[patch[1]].1) / sd
            })
            .collect()
    }

    #[test]
    fn a_map_of_poisson_counts_converges_and_reports_each_sweep_and_step_against_its_prediction() {
        {
            let seed = 22;
            let (tiled, _) = drawn(seed, 1.0e-4);
            let map = tiled.map(Value::Fitted(400.0), [Value::Known(0.0); 5]);
            let result = fit_map_as_started(&map, &tiled.calibration(), &|_| {}).expect("map");
            assert!(result.converged, "seed {seed}: {:?}", result.unconverged);
            assert!(result.identified.slice(s![..2, ..]).iter().all(|&t| t));
        }
        {
            let (tiled, _) = drawn(4, 1.0e-4);
            let map = tiled.map(Value::Fitted(400.0), [Value::Known(0.0); 5]);
            let events = Mutex::new(Vec::new());
            let report = |event: MapProgress| events.lock().expect("the events").push(event);
            let result = fit_map_as_started(&map, &tiled.calibration(), &report).expect("map");
            assert!(result.converged, "{:?}", result.unconverged);
            assert!(result.identified.slice(s![..2, ..]).iter().all(|&t| t));
            let events = events.into_inner().expect("the events");
            assert_eq!(events[0], MapProgress::Pass { pass: 1 });

            // Four patches and the empty pixels: a sweep counts its five fits once each
            // before the event it leads to; no patch fails, so no step is followed by fits.
            let mut sweeps = Vec::new();
            let mut fits: Vec<(Sweep, usize)> = Vec::new();
            let mut last = events[0];
            for event in &events[1..] {
                if let MapProgress::Region { sweep, done, of } = *event {
                    assert_eq!(of, 5, "{event:?}");
                    fits.push((sweep, done));
                    continue;
                }
                let kind = fits.first().map(|&(kind, _)| kind);
                if let Some(kind) = kind {
                    assert!(fits.iter().all(|&(sweep, _)| sweep == kind), "{fits:?}");
                    let mut done: Vec<usize> = fits.iter().map(|&(_, done)| done).collect();
                    done.sort_unstable();
                    assert_eq!(done, [1, 2, 3, 4, 5], "{kind:?}");
                    sweeps.push(kind);
                    fits.clear();
                }
                let expected = match (last, *event) {
                    (MapProgress::Pass { .. }, MapProgress::Decrement { .. }) => Some(Sweep::Start),
                    (MapProgress::Trial { change, .. }, MapProgress::Decrement { .. }) => {
                        assert!(change <= 0.0, "{last:?} was taken");
                        None
                    }
                    (MapProgress::Decrement { decrement, .. }, MapProgress::Decrement { .. }) => {
                        assert!(decrement < 1e-6, "{last:?} called for a step");
                        Some(Sweep::Weights)
                    }
                    (MapProgress::Decrement { decrement, .. }, MapProgress::Trial { .. }) => {
                        assert!(decrement >= 1e-6, "{last:?} called for no step");
                        Some(Sweep::Trial)
                    }
                    (MapProgress::Trial { change, .. }, MapProgress::Trial { .. }) => {
                        assert!(change.is_nan() || change > 0.0, "{last:?} was not taken");
                        Some(Sweep::Trial)
                    }
                    _ => panic!("{event:?} after {last:?}"),
                };
                assert_eq!(kind, expected, "{event:?} after {last:?}");
                last = *event;
            }
            assert!(fits.is_empty(), "{fits:?}");
            assert!(matches!(last, MapProgress::Decrement { .. }), "{last:?}");
            assert_eq!(sweeps.first(), Some(&Sweep::Start));
            assert_eq!(sweeps.last(), Some(&Sweep::Weights));
            assert!(sweeps.contains(&Sweep::Trial), "{sweeps:?}");

            let mut decrement = f64::NAN;
            let mut steps = 0;
            let mut full_steps = 0;
            let mut within_reach = 0;
            for event in &events {
                match *event {
                    MapProgress::Decrement { decrement: d, .. } => decrement = d,
                    MapProgress::Trial {
                        steps: step,
                        halving,
                        predicted,
                        change,
                    } => {
                        steps = step;
                        // An unclamped Newton step's quadratic model falls by its decrement.
                        if halving == 0 {
                            full_steps += 1;
                            assert!(
                                (predicted / -decrement - 1.0).abs() <= 1e-9,
                                "step {step}: {predicted} predicted at a decrement of {decrement}"
                            );
                        }
                        // Within the quadratic model's reach the change is the predicted one.
                        if (-1.0..=-1e-4).contains(&predicted) {
                            within_reach += 1;
                            assert!(
                                (change / predicted - 1.0).abs() <= 0.1,
                                "step {step}: {change} for {predicted} predicted"
                            );
                        }
                    }
                    _ => {}
                }
            }
            assert_eq!(steps, result.steps);
            assert!(full_steps >= 1, "no full step was reported");
            assert!(within_reach >= 2, "{within_reach} trials within reach");
            assert!(decrement < 1e-6, "{decrement}");
            assert_eq!(
                MapProgress::Region {
                    sweep: Sweep::Trial,
                    done: 2,
                    of: 5
                }
                .to_string(),
                "trial step: region 2 of 5"
            );
        }
    }

    #[test]
    fn a_map_ends_at_one_fit_from_normalization_starts_on_either_side_of_it() {
        let (tiled, _) = drawn(4, 3.0e-4);
        let at = tiled.map(Value::Fitted(400.0), [Value::Known(0.0); 5]);
        let [above, below] = [1.0, 0.9].map(|start| {
            let map = MapMeasurement {
                normalization: Value::Fitted(start),
                ..at.clone()
            };
            let result = fit_map_as_started(&map, &tiled.calibration(), &|_| {}).expect("map");
            assert!(result.converged, "start {start}: {:?}", result.unconverged);
            let sd = result.temperature_sd_k.slice(s![..2, ..]).to_owned();
            assert!(sd.iter().all(|sd| sd.is_finite() && *sd > 0.0), "{sd}");
            (
                result.normalization,
                result.temperature_k.slice(s![..2, ..]).to_owned(),
                sd,
            )
        });
        assert!(
            0.9 < above.0 && above.0 < 1.0,
            "{} is not between the starts",
            above.0
        );
        assert!((above.0 - below.0).abs() <= 1e-5, "{} {}", above.0, below.0);
        for ((a, b), sd) in above.1.iter().zip(&below.1).zip(&above.2) {
            assert!((a - b).abs() <= 0.01 * sd, "{a} K and {b} K at sd {sd} K");
        }
    }

    #[test]
    fn a_map_started_at_its_summed_area_s_fit_ends_where_the_map_as_started_does() {
        for seed in 0..5 {
            let (tiled, _) = drawn(seed, 3.0e-4);
            let map = tiled.map(Value::Fitted(400.0), [Value::Known(0.0); 5]);
            let reported = |summed: bool| {
                let events = Mutex::new(Vec::new());
                let report = |event: MapProgress| events.lock().expect("the events").push(event);
                let result = if summed {
                    fit_map_reporting(&map, &tiled.calibration(), &report)
                } else {
                    fit_map_as_started(&map, &tiled.calibration(), &report)
                }
                .expect("map");
                assert!(result.converged, "seed {seed}: {:?}", result.unconverged);
                (result, events.into_inner().expect("the events"))
            };
            let (summed, events) = reported(true);
            let (own, own_events) = reported(false);
            assert_eq!(
                events[..3],
                [
                    MapProgress::Summed { used: None },
                    MapProgress::Summed { used: Some(true) },
                    MapProgress::Pass { pass: 1 },
                ]
            );
            assert_eq!(own_events[0], MapProgress::Pass { pass: 1 });

            // The first decrement measures the start's distance from the fit; the two
            // are equal unless the map starts at the summed fit.
            let first = |events: &[MapProgress]| {
                events
                    .iter()
                    .find_map(|event| match *event {
                        MapProgress::Decrement {
                            steps: 0,
                            decrement,
                        } => Some(decrement),
                        _ => None,
                    })
                    .expect("a decrement before the first step")
            };
            let [near, far] = [first(&events), first(&own_events)];
            assert!(near < far, "seed {seed}: decrements {near} and {far}");

            // Each fit stops within about a thousandth of an sd of the minimum.
            assert_eq!(summed.shared, ["normalization", "t0", "flight path"]);
            let covariance = summed.shared_covariance.as_ref().expect("a covariance");
            let shared = [
                (summed.normalization, own.normalization),
                (summed.t0_us, own.t0_us),
                (summed.flight_path_m, own.flight_path_m),
            ];
            for (a, (one, other)) in shared.into_iter().enumerate() {
                let sd = covariance.get(a, a).sqrt();
                assert!(sd.is_finite() && sd > 0.0, "seed {seed}: sd {sd}");
                assert!(
                    (one - other).abs() <= 0.01 * sd,
                    "seed {seed}, {}: {one} and {other} at sd {sd}",
                    summed.shared[a]
                );
            }
            for patch in [[0, 0], [0, 1], [1, 0], [1, 1]] {
                let (one, other) = (summed.temperature_k[patch], own.temperature_k[patch]);
                let sd = summed.temperature_sd_k[patch];
                assert!(sd.is_finite() && sd > 0.0, "seed {seed}: sd {sd}");
                assert!(
                    (one - other).abs() <= 0.01 * sd,
                    "seed {seed}, patch {patch:?}: {one} K and {other} K at sd {sd} K"
                );
            }
        }
    }

    #[test]
    #[ignore = "slow; run scientific validation"]
    fn a_poisson_map_s_temperature_error_bars_cover_the_truth() {
        // Per map: the mean pull, the mean squared pull and the share within one sd.
        let mut maps = Vec::new();
        for seed in 0..40 {
            let (tiled, truths) = drawn(seed, 1.0e-2);
            let map = tiled.map(Value::Fitted(400.0), [Value::Known(0.0); 5]);
            let result = fit_map(&map, &tiled.calibration()).expect("map");
            assert!(result.converged, "seed {seed}: {:?}", result.unconverged);
            let pulls = temperature_pulls(&result, &truths);
            let n = pulls.len() as f64;
            maps.push([
                pulls.iter().sum::<f64>() / n,
                pulls.iter().map(|p| p * p).sum::<f64>() / n,
                pulls.iter().filter(|p| p.abs() <= 1.0).count() as f64 / n,
            ]);
        }
        let n = maps.len() as f64;
        let [mean, square, within] = [0, 1, 2].map(|i| maps.iter().map(|m| m[i]).sum::<f64>() / n);
        // Limits at three sds of 40 maps whose four pulls move as one: 1/√40,
        // √(2/40) and √(0.683·0.317/40).
        assert!(mean.abs() <= 0.47, "mean pull {mean}");
        assert!((square - 1.0).abs() <= 0.67, "mean squared pull {square}");
        assert!(
            (within - 0.683).abs() <= 0.22,
            "share within one sd {within}"
        );
    }

    #[test]
    fn maps_the_fit_does_not_describe_are_refused() {
        {
            let setup = standard();
            let edges: Vec<f64> = (0..=577).map(|k| 350.0 + 0.2 * f64::from(k)).collect();
            let counts = Array3::zeros((577, 1, 7));
            let mut broken = counts.clone();
            broken[[3, 0, 1]] = f64::NAN;
            let none = Array2::from_elem((1, 7), false);
            let all = Array2::from_elem((1, 7), true);
            let six = Array2::from_shape_fn((1, 7), |(_, x)| x < 6);
            let base = MapMeasurement {
                time_edges_us: edges,
                charge_ratio: CHARGE_RATIO,
                normalization: Value::Fitted(1.0),
                time_background: NO_TIME_BACKGROUND,
                room_background: None,
                open_counts: counts.view(),
                sample_counts: counts.view(),
                first_hit: [None, None],
                open_live: None,
                sample_live: None,
                excluded: none.view(),
                sample: all.view(),
                empty: none.view(),
                binning: 1,
                material: Material {
                    covariances: Vec::new(),
                    library: EndfLibrary::EndfB8_0,
                    excluded_ranges: Vec::new(),
                    isotopes: vec![(hafnium_like(20.0), Value::Fitted(THIN))],
                    temperature_k: Value::Known(TEMPERATURE_K),
                    thickness_variance: Value::Known(0.0),
                    lattice: None,
                },
                background: [Value::Known(0.0); 5],
                gamma_transmission: Value::Known(1.0),
                capture_gammas: Value::Known(0.0),
                in_scatter: Value::Known(0.0),
                empty_background: [Value::Known(0.0); 5],
            };
            let refused =
                |map: &MapMeasurement<'_>, expected: &str| match fit_map(map, &calibration(&setup))
                {
                    Err(
                        PipelineError::InvalidParameter(message)
                        | PipelineError::ShapeMismatch(message),
                    ) => {
                        assert!(message.contains(expected), "{message}")
                    }
                    other => panic!("{other:?}"),
                };
            refused(&base, "patch (0, 0): the open-beam run has no counts");
            let mut map = base.clone();
            map.sample = six.view();
            refused(&map, "patch (0, 0): the open-beam run has no counts");
            map.sample_counts = broken.view();
            refused(&map, "got NaN in bin 3 of pixel (0, 1)");
            map.sample = none.view();
            refused(&map, "no patch");
            map.sample = six.view();
            map.empty = all.view();
            refused(&map, "both behind the sample and empty");
            map.binning = 0;
            refused(&map, "at least one pixel");
            map.empty = all.slice(s![.., 1..]);
            refused(&map, "the empty mask has shape");
            let mut narrow = base.clone();
            narrow.excluded = none.slice(s![.., 1..]);
            narrow.empty = all.view();
            refused(&narrow, "the excluded mask has shape");
            map.sample_counts = counts.slice(s![1.., .., ..]);
            refused(&map, "sample counts of shape");
            let no_bins = Array3::zeros((0, 1, 7));
            let mut map = base.clone();
            map.time_edges_us.clear();
            map.open_counts = no_bins.view();
            map.sample_counts = no_bins.view();
            assert!(matches!(
                fit_map(&map, &calibration(&setup)),
                Err(PipelineError::FlightTimeGrid(_))
            ));
            let mut measured_empty = base.clone();
            measured_empty.empty_background[0] = Value::Measured {
                value: 0.0,
                sd: 0.1,
            };
            refused(&measured_empty, "empty pixels is not supported");
            let mut carrying = base.clone();
            carrying.material.covariances =
                vec![(0, synthetic_covariance(&hafnium_like(20.0), 0.01))];
            refused(&carrying, "does not yet carry");
            let short = Array3::from_elem((2, 1, 7), 1.0);
            let mut short_live = base.clone();
            short_live.sample_live = Some(short.view());
            assert!(matches!(
                fit_map(&short_live, &calibration(&setup)),
                Err(PipelineError::ShapeMismatch(message)) if message.starts_with("sample live fractions of shape")
            ));
            let dead = Array3::zeros((577, 1, 7));
            let mut dead_live = base.clone();
            dead_live.open_live = Some(dead.view());
            refused(&dead_live, "count 0 and live fraction 0");
            let mut measured = base.clone();
            measured.background[0] = Value::Measured {
                value: 0.0,
                sd: 0.1,
            };
            refused(&measured, "once per patch");
        }
        {
            let truths = [([THIN, THIN], 300.0)];
            let tiled = tiled(&truths, |_, _| 0, (1, 1));
            let map = tiled.map(Value::Fitted(0.5), [Value::Known(0.0); 5]);
            match fit_map(&map, &tiled.calibration()) {
                Err(PipelineError::InvalidParameter(message)) => {
                    assert!(message.starts_with("temperature"), "{message}")
                }
                other => panic!("{other:?}"),
            }
        }
        {
            let (mut tiled, _) = drawn(4, 3.0e-4);
            // A first-hit map takes single pixels and at most one empty pixel.
            for x in 1..4 {
                tiled.excluded[[4, x]] = true;
            }
            let first_hit = MapFirstHit {
                shutters: Vec::new(),
                preceding_counts: None,
            };
            for run in 0..2 {
                let mut map = MapMeasurement {
                    binning: 1,
                    ..tiled.map(Value::Fitted(400.0), [Value::Known(0.0); 5])
                };
                map.first_hit[run] = Some(&first_hit);
                let patches = map.patches().expect("patches");
                let fitted = patches.iter().filter(|&&kind| kind == Patch::Sample);
                assert_eq!(fitted.count(), 16);
                let events = Mutex::new(Vec::new());
                let report = |event: MapProgress| events.lock().expect("the events").push(event);
                // Without shutters the regions' fits are refused, after the start is chosen.
                let Err(error) = fit_map_reporting(&map, &tiled.calibration(), &report) else {
                    panic!("run {run}: a map without shutters was fitted");
                };
                assert!(error.to_string().contains("first-hit shutters"), "{error}");
                let events = events.into_inner().expect("the events");
                assert_eq!(events.first(), Some(&MapProgress::Pass { pass: 1 }));
                assert!(
                    !events
                        .iter()
                        .any(|event| matches!(event, MapProgress::Summed { .. })),
                    "run {run}: {events:?}"
                );
            }
        }
    }

    #[test]
    fn patches_the_counts_say_little_of_are_fitted_with_what_they_leave_undetermined() {
        {
            let truths = [([THIN, THIN], 5000.0)];
            let tiled = tiled(&truths, |_, _| 0, (1, 1));
            let map = tiled.map(Value::Known(5000.0), [Value::Known(0.0); 5]);
            let result = fit_map(&map, &tiled.calibration()).expect("map");
            assert!(result.converged);
            assert!(result.failed[[0, 0]].is_none(), "{:?}", result.failed);
        }
        {
            let truths = [([THIN, THIN], 300.0), ([0.0, 0.0], 300.0)];
            let mut tiled = tiled(&truths, |_, j| j, (1, 2));
            tiled.counts[1]
                .slice_mut(s![.., 0..2, 2..4])
                .mapv_inplace(|count| (1.1 * count).round());
            let mut map = tiled.map(Value::Fitted(400.0), [Value::Known(0.0); 5]);
            map.normalization = Value::Fitted(TERMS[0]);
            map.background = padded([Value::Known(0.05), Value::Known(0.0), Value::Known(0.0)]);
            for (_, density) in &mut map.material.isotopes {
                *density = Value::Fitted(0.0);
            }
            let result = fit_map(&map, &tiled.calibration()).expect("map");
            assert!(result.converged);
            assert!(result.failed[[0, 1]].is_none(), "{:?}", result.failed);
            assert!((0..2).all(|m| result.densities[m][[0, 1]] == 0.0));
            assert!(result.temperature_sd_k[[0, 1]].is_nan());
        }
        {
            let first = hafnium_like(20.0);
            let mut twin = first.clone();
            twin.za += 1;
            let truths = [([THIN, THIN], 300.0)];
            let tiled = tiled_from(map_setup(), [first, twin], 0.05, &truths, |_, _| 0, (1, 1));
            let mut map = tiled.map(Value::Fitted(400.0), [Value::Known(0.0); 5]);
            map.normalization = Value::Fitted(TERMS[0]);
            let result = fit_map(&map, &tiled.calibration()).expect("map");
            assert!(result.converged);
            assert!(result.failed[[0, 0]].is_none(), "{:?}", result.failed);
            assert!((0..2).all(|m| result.density_sd[m][[0, 0]].is_nan()));
            assert!(result.temperature_sd_k[[0, 0]].is_finite());
        }
        {
            let truths = [([0.0, 0.0], 300.0)];
            let tiled = tiled(&truths, |_, _| 0, (1, 2));
            let none = Array2::from_elem(tiled.empty.dim(), false);
            let mut map = tiled.map(Value::Known(300.0), [Value::Known(0.0); 5]);
            for (_, density) in &mut map.material.isotopes {
                *density = Value::Known(0.0);
            }
            map.empty = none.view();
            let joint = tiled.joint(&map, &tiled.calibration());
            let result = fit_map(&map, &tiled.calibration()).expect("map");
            let joint_covariance = joint.covariance.as_ref().expect("covariance");
            assert!((0..3).all(|i| joint_covariance.get(i, i).is_nan()));
            assert!(result.converged);
            let shared = result.shared_covariance.as_ref().expect("covariance");
            assert!(shared.get(0, 0).is_nan());
            for patch in [[0, 0], [0, 1]] {
                let covariance = result.covariances.covariance[patch]
                    .as_ref()
                    .expect("covariance");
                assert!(covariance.get(0, 0).is_nan(), "{covariance:?}");
            }
        }
    }

    #[test]
    fn a_map_leaves_out_its_window_bins_at_its_shared_values_and_reaches_the_joint_fit() {
        let tantalum =
            |at| synthetic_isotope_multi(73, 181, &[(17.0, 0.01, 0.06), (at, 0.001, 0.06)]);
        let tiled = tiled_from(
            reaching_the_window(map_setup()),
            [
                tantalum(13.95),
                synthetic_isotope(74, 182, 24.0, 0.01, 0.06),
            ],
            0.05,
            &[([THIN, THIN], 300.0)],
            |_, _| 0,
            (1, 2),
        );
        let mut map = tiled.map(Value::Fitted(400.0), [Value::Known(0.0); 5]);
        map.material.isotopes[0].0 = tantalum(13.915);
        map.material.excluded_ranges = misplaced_line();
        let joint = tiled.joint(&map, &tiled.calibration());
        assert!(joint.converged);
        map.normalization = Value::Fitted(0.97 * joint.normalization);
        let result = fit_map(&map, &tiled.calibration()).expect("map");
        assert!(result.converged, "{:?}", result.unconverged);
        let bins = bins_reached(&tiled.setup, result.t0_us, result.flight_path_m);
        assert!(!bins.is_empty());
        for j in 0..2 {
            assert_eq!(joint.regions[j].excluded_bins, bins);
            let patch = result.fits[[0, j]].as_ref().expect("a fit");
            assert_eq!(patch.excluded_bins, bins);
        }
        let sd = joint
            .covariance
            .as_ref()
            .expect("covariance")
            .get(6, 6)
            .sqrt();
        let gap = (result.normalization - joint.normalization) / sd;
        assert!(gap.abs() <= 0.05, "{gap}");
        let deviance = result.deviance / joint.deviance - 1.0;
        assert!(deviance.abs() <= 1e-3, "{deviance}");
    }

    #[test]
    fn a_map_of_scattered_counts_has_the_joint_fits_overdispersion() {
        let truths = [([THIN, THIN], 300.0), ([1.5 * THIN, 0.5 * THIN], 450.0)];
        let mut tiled = tiled(&truths, |_, j| j, (1, 2));
        for (run, counts) in tiled.counts.iter_mut().enumerate() {
            for (k, count) in counts.iter_mut().enumerate() {
                *count = (*count + 3.0 * count.sqrt() * (1.7 * (k + run) as f64).sin())
                    .round()
                    .max(0.0);
            }
        }
        let mut map = tiled.map(Value::Fitted(400.0), [Value::Known(0.0); 5]);
        let joint = tiled.joint(&map, &tiled.calibration());
        map.normalization = Value::Fitted(joint.normalization);
        let calibration = Calibration {
            t0_us: Value::Fitted(joint.t0_us),
            flight_path_m: Value::Fitted(joint.flight_path_m),
            ..tiled.calibration()
        };
        let result = fit_map_as_started(&map, &calibration, &|_| {}).expect("map");
        assert_eq!(result.steps, 0);
        for (j, region) in joint.regions[..2].iter().enumerate() {
            let [phi, expected] = [
                result.overdispersion[1][[0, j]],
                region.overdispersion[1].unwrap(),
            ];
            assert!((phi / expected - 1.0).abs() <= 2e-4, "{phi} vs {expected}");
        }
    }

    #[test]
    #[ignore = "slow; run scientific validation"]
    fn a_map_of_sixteen_alike_patches_is_the_joint_fit_on_the_shared_quantities() {
        let side = 4;
        let truths = [([THIN, THIN], 300.0)];
        let tiled = tiled(&truths, |_, _| 0, (side, side));
        let map = tiled.map(Value::Fitted(400.0), [Value::Known(0.0); 5]);
        let calibration = tiled.calibration();
        let result = fit_map(&map, &calibration).expect("map");
        let joint = tiled.joint(&map, &calibration);
        assert!(result.converged && joint.converged);
        let shared = result.shared_covariance.as_ref().expect("covariance");
        let joint_covariance = joint.covariance.as_ref().expect("covariance");
        let n = side * side;
        assert_eq!(joint_covariance.nrows, 4 * n + 3);
        let joint_sd = |s: usize| {
            let at = [3 * n, 4 * n + 1, 4 * n + 2][s];
            joint_covariance.get(at, at).sqrt()
        };
        let gaps = [
            (result.normalization - joint.normalization) / joint_sd(0),
            (result.t0_us - joint.t0_us) / joint_sd(1),
            (result.flight_path_m - joint.flight_path_m) / joint_sd(2),
        ];
        let ratios: Vec<f64> = (0..3)
            .map(|s| shared.get(s, s).sqrt() / joint_sd(s))
            .collect();
        assert!(gaps[0].abs() <= 0.01, "{gaps:?}");
        // Each fit stops within 0.0014 sd of its minimum.
        assert!(gaps[1..].iter().all(|g| g.abs() <= 3e-3), "{gaps:?}");
        assert!(ratios.iter().all(|r| (r - 1.0).abs() <= 1e-3), "{ratios:?}");
    }

    #[test]
    fn a_map_with_every_shared_quantity_known_fits_its_patches() {
        let truths = [([THIN, THIN], 300.0), ([1.5 * THIN, 0.5 * THIN], 450.0)];
        let tiled = tiled(&truths, |i, _| i, (2, 1));
        let mut map = tiled.map(Value::Fitted(400.0), [Value::Known(0.0); 5]);
        map.normalization = Value::Known(TERMS[0]);
        let result = fit_map(&map, &calibration(&tiled.setup)).expect("map");
        assert!(result.converged && result.shared.is_empty());
        let pull = (result.temperature_k[[0, 0]] - 300.0) / result.temperature_sd_k[[0, 0]];
        assert!(pull.abs() <= 0.01, "{pull}");

        let term = |y: f64, mu: f64| {
            if y == 0.0 {
                mu
            } else {
                y * (y / mu).ln() + mu - y
            }
        };
        for (i, row) in result.residual_rows().enumerate().take(2) {
            let fit = result.fits[[i, 0]].as_ref().expect("a fit");
            for (run, residuals) in row.iter().enumerate() {
                let counts = tiled.summed(run, 2 * i..2 * i + 2, 0..2);
                for (k, (&y, &mu)) in counts.iter().zip(&fit.predicted[run]).enumerate() {
                    let d = residuals[[k, 0]];
                    assert!(
                        (d * d - 2.0 * term(y, mu)).abs() <= 1e-12 * (y + mu)
                            && d * (y - mu) >= 0.0,
                        "{i} {run} {k}: {d} for {y} counts, {mu} predicted"
                    );
                }
            }
        }
    }

    #[test]
    #[ignore = "slow; run scientific validation"]
    fn a_patch_failing_at_the_start_rejoins_and_one_failing_on_the_way_is_left_out() {
        let truths = [([THIN, THIN], 300.0), ([THIN, THIN], 5100.0)];
        let tiled = tiled(&truths, |_, j| j, (1, 2));
        let mut map = tiled.map(Value::Fitted(400.0), [Value::Known(0.0); 5]);
        map.normalization = Value::Fitted(0.8 * TERMS[0]);
        let alone = fit_counts(
            &Measurement {
                time_edges_us: map.time_edges_us.clone(),
                charge_ratio: map.charge_ratio,
                normalization: Value::Known(0.8 * TERMS[0]),
                time_background: NO_TIME_BACKGROUND,
                room_background: None,
                spread: None,
                environment_scatter: None,
                filter: None,
                regions: vec![tiled.region(&map, (0, 0))],
            },
            &Calibration {
                t0_us: Value::Known(T0_US),
                flight_path_m: Value::Known(FLIGHT_PATH_M),
                ..tiled.calibration()
            },
        );
        assert!(alone.map_or(true, |fit| !fit.converged));
        let result = fit_map_as_started(&map, &tiled.calibration(), &|_| {}).expect("map");
        assert!(result.converged);
        assert!(result.failed[[0, 0]].is_none(), "{:?}", result.failed);
        let reason = result.failed[[0, 1]].as_deref().expect("failed");
        assert!(reason.contains("ended at 1 K or 5000 K"), "{reason}");
        let pull = (result.temperature_k[[0, 0]] - 300.0) / result.temperature_sd_k[[0, 0]];
        assert!(pull.abs() <= 0.01, "{pull}");
    }

    #[test]
    #[ignore = "slow; run scientific validation"]
    fn a_map_of_sixty_four_patches_recovers_each_one() {
        let truths = [
            ([THIN, THIN], 300.0),
            ([1.5 * THIN, 0.5 * THIN], 450.0),
            ([0.7 * THIN, 2.0 * THIN], 350.0),
            ([THIN, THIN], 600.0),
        ];
        let pick = |i: usize, j: usize| (i + j) % 4;
        let tiled = tiled(&truths, pick, (8, 8));
        let map = tiled.map(Value::Fitted(400.0), [Value::Known(0.0); 5]);
        let result = fit_map(&map, &tiled.calibration()).expect("map");
        assert!(result.converged);
        assert!(
            result.identified.slice(s![..8, ..]).iter().all(|&t| t),
            "{:?}",
            result.identified
        );
        let at: Vec<((usize, usize), usize)> = (0..8)
            .flat_map(|i| (0..8).map(move |j| ((i, j), pick(i, j))))
            .collect();
        let pulls = pulls(&result, &truths, &at);
        assert!(pulls.iter().all(|p| p.abs() <= BOUND.sqrt()), "{pulls:?}");
    }

    #[test]
    #[ignore = "slow; run scientific validation"]
    fn a_patch_outside_its_temperature_bounds_leaves_the_rest_of_the_map_converged() {
        let truths = [([THIN, THIN], 300.0), ([THIN, 2.0 * THIN], 2500.0)];
        let tiled = tiled(&truths, |_, j| j, (1, 2));
        let bounded = Value::Within {
            start: 400.0,
            lower: 100.0,
            upper: 2000.0,
        };
        let map = tiled.map(
            bounded,
            padded([Value::Known(0.0), Value::Fitted(0.0), Value::Known(0.0)]),
        );
        let result = fit_map(&map, &tiled.calibration()).expect("map");
        assert!(result.converged);
        assert_eq!(result.identified.row(0).to_vec(), [true, false]);
        assert_eq!(result.temperature_k[[0, 1]], 2000.0);
        let pulls = pulls(&result, &truths, &[((0, 0), 0)]);
        assert!(pulls.iter().all(|p| p.abs() <= 1.0), "{pulls:?}");
    }
}

/// Tungsten from the ENDF/B-VIII.1 File 2 extracts, R-Matrix Limited (LRF=7)
/// for every isotope: the fit recovers the W-182, W-183 and W-186 densities of
/// a natural mixture; W-184, with no level between 10 and 50 eV, stays known.
#[test]
fn tungsten_lrf7_densities_are_recovered() {
    let setup = standard();
    let load = |name: &str| {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/data/endf/mf2")
            .join(format!("{name}.endf"));
        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path:?}: {e}"));
        parse_endf_file2(&text).unwrap_or_else(|e| panic!("{name}: {e}"))
    };
    // Natural abundances without W-180 (0.12 %), at 2e-4 atoms/barn in all.
    let sample = [
        ("W-182", 0.2650),
        ("W-183", 0.1431),
        ("W-184", 0.3064),
        ("W-186", 0.2843),
    ]
    .map(|(name, share)| (load(name), 2.0e-4 * share / 0.9988));
    let counts = expected(&setup, &beam(1.0e6), &sample);
    let mut m = measurement(&setup, (rounded(&counts.0), rounded(&counts.1)), &sample);
    let fitted = [0, 1, 3];
    for (i, (_, density)) in m.material_mut().isotopes.iter_mut().enumerate() {
        let truth = sample[i].1;
        *density = if fitted.contains(&i) {
            Value::Fitted(0.7 * truth)
        } else {
            Value::Known(truth)
        };
    }
    let fit = fit_counts(&m, &calibration(&setup)).expect("fit");
    assert!(fit.converged);
    for (k, &i) in fitted.iter().enumerate() {
        let pull = (fit.regions[0].densities[i] - sample[i].1) / error_bar(&fit, k);
        assert!(pull.abs() <= BOUND.sqrt(), "isotope {i}: pull {pull}");
    }

    let rml = m.material_mut().isotopes[0].0.ranges[0]
        .r_matrix_limited
        .as_mut()
        .expect("LRF=7");
    rml.spin_groups[0].resonances[0].widths[0] = f64::NAN;
    let refused = fit_counts(&m, &calibration(&setup)).expect_err("a width is NaN");
    assert!(
        matches!(&refused, PipelineError::InvalidParameter(message) if message.contains("not finite")),
        "{refused}"
    );
}

/// The largest `|a − b| / b` between two sets of counts.
fn largest_relative_difference(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(a, b)| ((a - b) / b).abs())
        .fold(0.0, f64::max)
}

/// A fit of `measurement` with every quantity but the beam known, and the
/// expected counts at its beam on its grid.
fn fitted_and_expected(measurement: &Measurement, calibration: &Calibration) -> (CountsFit, f64) {
    let fit = fit_counts(measurement, calibration).expect("fit");
    assert!(fit.converged, "{:?}", fit.unconverged);
    let beams = [fit.regions[0].beam.clone()];
    let expected =
        expected_counts(measurement, calibration, &beams, Some(fit.halvings)).expect("expected");
    assert_eq!(
        (expected.step_us, expected.points, expected.halvings),
        (fit.step_us, fit.points, fit.halvings)
    );
    let difference = (0..2)
        .map(|run| {
            largest_relative_difference(&expected.regions[0][run], &fit.regions[0].predicted[run])
        })
        .fold(0.0, f64::max);
    (fit, difference)
}

#[test]
fn expected_counts_are_the_all_known_fit_s_predicted_counts_on_a_grid_halving_changes_within_the_bound()
 {
    let setup = standard();
    let sample = [(hafnium_like(20.0), THIN)];
    let counts = expected(&setup, &beam(1.0e5), &sample);
    let mut m = measurement(&setup, (rounded(&counts.0), rounded(&counts.1)), &sample);
    m.material_mut().isotopes[0].1 = Value::Known(THIN);
    let calibration = calibration(&setup);
    let (fit, difference) = fitted_and_expected(&m, &calibration);
    assert!(difference <= 1e-13, "{difference}");

    let beams = [fit.regions[0].beam.clone()];
    let chosen = expected_counts(&m, &calibration, &beams, None).expect("chosen");
    assert!(chosen.halvings >= 1);
    let coarser =
        expected_counts(&m, &calibration, &beams, Some(chosen.halvings - 1)).expect("coarser");
    assert_eq!(coarser.points, chosen.points / 2 + 1);
    let change: f64 = (0..2)
        .flat_map(|run| chosen.regions[0][run].iter().zip(&coarser.regions[0][run]))
        .map(|(fine, coarse)| (fine - coarse).powi(2) / fine)
        .sum();
    assert!(change <= BOUND, "{change}");

    let refused = expected_counts(&m, &calibration, &[], None).expect_err("no beam");
    assert!(
        matches!(refused, PipelineError::ShapeMismatch(_)),
        "{refused}"
    );

    let overflowing = BeamSpline::new((300.0, 500.0), vec![800.0; 4], None).expect("a beam");
    for halvings in [None, Some(0)] {
        let beams = std::slice::from_ref(&overflowing);
        let refused = expected_counts(&m, &calibration, beams, halvings)
            .expect_err("exp(800) is not a count");
        assert!(
            matches!(&refused, PipelineError::InvalidParameter(message) if message.contains("open-beam count of region 0")),
            "{refused}"
        );
    }
    let close = (1000.0_f64, 1000.0_f64.next_up());
    assert!(BeamSpline::new(close, vec![0.0; 4], None).is_err());
    for curvature in [f64::NAN, f64::INFINITY] {
        assert!(BeamSpline::new((300.0, 500.0), vec![0.0; 4], Some(curvature)).is_err());
    }
}

#[test]
fn expected_counts_follow_a_lattice_a_background_and_live_fractions() {
    let setup = standard();
    let (isotope, density) = (hafnium_like(20.0), 5.0e-3);
    let spectrum = PhononSpectrum::debye(240.0, 400).expect("Debye");
    let [a, b0, b1, _] = TERMS;
    let open = run(&setup, 1.0, &beam(1.0e5), &[], TEMPERATURE_K);
    let sample = run_through(
        &setup,
        a * CHARGE_RATIO,
        &beam(1.0e5),
        &|energies: &[f64]| {
            let sigma =
                broaden_in_lattice(energies, &isotope, TEMPERATURE_K, &spectrum, Channel::Total)
                    .expect("broadened");
            (sigma.values.iter().zip(energies))
                .map(|(s, e)| ((-density * s).exp() + b0 + b1 / e.sqrt()).min(1.0))
                .collect()
        },
    );
    let mut m = recorded(&setup, (open, sample), &[(isotope.clone(), density)]);
    m.normalization = Value::Known(a);
    m.regions[0].background = padded([Value::Known(b0), Value::Known(b1), Value::Known(0.0)]);
    m.material_mut().isotopes[0].1 = Value::Known(density);
    m.material_mut().lattice = Some(spectrum);
    let calibration = calibration(&setup);
    let (fit, difference) = fitted_and_expected(&m, &calibration);
    assert!(difference <= 1e-13, "{difference}");

    let beams = [fit.regions[0].beam.clone()];
    let mut unread = m.clone();
    unread.regions[0].open_counts.clear();
    unread.regions[0].sample_counts.clear();
    let without = expected_counts(&unread, &calibration, &beams, Some(fit.halvings))
        .expect("the counts are not read");
    assert_eq!(without.regions[0], fit.regions[0].predicted);

    let rebuilt = BeamSpline::new(
        beams[0].knot_span_us(),
        beams[0].coefficients().to_vec(),
        beams[0].held_curvature(),
    )
    .expect("a beam");
    let again = expected_counts(&m, &calibration, &[rebuilt], Some(fit.halvings)).expect("again");
    let moved = (0..2)
        .map(|run| largest_relative_difference(&again.regions[0][run], &without.regions[0][run]))
        .fold(0.0, f64::max);
    assert!(moved <= 1e-12, "{moved}");
}

#[test]
fn expected_counts_keep_each_region_s_beam_and_counts() {
    let setup = standard();
    let (thin, thick) = (hafnium_like(20.0), hafnium_like(30.0));
    let first = expected(&setup, &beam(1.0e5), &[(thin.clone(), THIN)]);
    let second = expected(&setup, &beam(3.0e4), &[(thick.clone(), 5.0e-3)]);
    let mut m = measurement(
        &setup,
        (rounded(&first.0), rounded(&first.1)),
        &[(thin, THIN)],
    );
    m.material_mut().isotopes[0].1 = Value::Known(THIN);
    let mut other = m.regions[0].clone();
    other.open_counts = rounded(&second.0);
    other.sample_counts = rounded(&second.1);
    other.pixels = 2.0;
    other.material.as_mut().expect("a material").isotopes = vec![(thick, Value::Known(5.0e-3))];
    m.regions.push(other);
    let calibration = calibration(&setup);
    let fit = fit_counts(&m, &calibration).expect("fit");
    let beams: Vec<BeamSpline> = fit.regions.iter().map(|r| r.beam.clone()).collect();
    let expected = expected_counts(&m, &calibration, &beams, Some(fit.halvings)).expect("expected");
    for (region, at) in expected.regions.iter().zip(&fit.regions) {
        assert_eq!(region, &at.predicted);
    }
    let swapped: Vec<BeamSpline> = beams.iter().rev().cloned().collect();
    let moved = expected_counts(&m, &calibration, &swapped, Some(fit.halvings)).expect("moved");
    assert!(largest_relative_difference(&moved.regions[0][0], &expected.regions[0][0]) > 0.5);
}

#[test]
fn expected_counts_of_a_first_hit_run_are_its_arrivals_before_the_response() {
    let setup = standard();
    let sample = [(hafnium_like(20.0), THIN)];
    let arrivals = expected(&setup, &beam(1.0e5), &sample);
    let triggers = (4.0 * arrivals.0.iter().sum::<f64>()).ceil();
    let recorded = |arrivals: &[f64]| -> Vec<f64> {
        let mut risk = triggers;
        (arrivals.iter())
            .map(|mean| {
                let count = (risk * -(-mean / triggers).exp_m1()).round();
                risk -= count;
                count
            })
            .collect()
    };
    let mut m = measurement(
        &setup,
        (recorded(&arrivals.0), recorded(&arrivals.1)),
        &sample,
    );
    m.material_mut().isotopes[0].1 = Value::Known(THIN);
    let acquisition = FirstHit {
        shutters: vec![Shutter {
            start_us: setup.edges[0],
            end_us: setup.edges[setup.edges.len() - 1],
            triggers: triggers as u64,
        }],
        preceding_counts: None,
    };
    m.regions[0].first_hit = [Some(acquisition.clone()), Some(acquisition)];
    let calibration = calibration(&setup);
    let fit = fit_counts(&m, &calibration).expect("fit");
    assert!(fit.converged, "{:?}", fit.unconverged);
    let beams = [fit.regions[0].beam.clone()];
    let expected = expected_counts(&m, &calibration, &beams, Some(fit.halvings)).expect("expected");
    assert_eq!(expected.regions[0], fit.regions[0].arrivals);
    let lost = largest_relative_difference(&expected.regions[0][1], &fit.regions[0].predicted[1]);
    assert!(lost > 0.01, "{lost}");

    let mut refused = Vec::new();
    let mut live = m.clone();
    live.regions[0].sample_live = Some(vec![1.0; setup.edges.len() - 1]);
    refused.push(expected_counts(&live, &calibration, &beams, None).expect_err("live"));
    m.regions[0].pixels = 2.0;
    refused.push(expected_counts(&m, &calibration, &beams, None).expect_err("two pixels"));
    for refused in refused {
        assert!(
            matches!(refused, PipelineError::InvalidParameter(_)),
            "{refused}"
        );
    }
}

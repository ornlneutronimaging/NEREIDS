//! Finite-difference checks of one region's shared-quantity slopes and information.

use std::cmp::Ordering;
use std::sync::Arc;

use nereids_endf::resonance::test_support::synthetic_isotope_multi;
use nereids_endf::retrieval::EndfLibrary;
use nereids_fitting::poisson::half_deviance;
use nereids_physics::flight_time_grid::FlightTimeGrid;

use crate::beam::BEAM_ORIGIN_US;
use crate::counts_fit::{
    Answer, BeamStart, BeamStarts, CountsFit, Held, Material, Measurement, NO_TIME_BACKGROUND,
    Region, Role, Starts, TEMPERATURE_BOUNDS_K, Value, excluded_bins, fit_counts_answer,
    open_frames, starting_bypass, starts_and_widths_us,
};
use crate::open_beam::{
    Acquisition, AtCap, BOUND, Calibration, LadderEnd, Pulse, open_beam_with_intervals,
};

/// A held fit's grid with its halvings, and each run's overdispersion.
type HeldGrid<'a> = (&'a (Arc<FlightTimeGrid>, usize), [Option<f64>; 2]);

const ROLES: [Role; 7] = [
    Role::Normalization,
    Role::T0,
    Role::FlightPath,
    Role::Pulse(0),
    Role::Pulse(4),
    Role::Pulse(2),
    Role::Pulse(5),
];
const NAMES: [&str; 7] = [
    "normalization",
    "t0",
    "flight path",
    "alpha0",
    "R",
    "beta0",
    "h2",
];
/// Normalization, t0 (µs), flight path (m), α₀, R.
const TRUTH: [f64; 7] = [0.93, 3.0, 25.0, 0.35, 0.15, 0.05, 0.02];
/// Largest finite-difference step of each quantity; the next two halve it.
const STEPS: [f64; 7] = [1e-3, 0.02, 1.25e-3, 0.005, 0.005, 0.005, 0.002];
/// The second point's distance from the truth, where the slopes are not zero.
const OFFSETS: [f64; 7] = [3e-3, 0.03, 2e-3, 0.01, 0.01, 0.01, 0.004];
/// Each quantity's scale for the step-size scan.
const SCALE: [f64; 7] = [1.0, 1.0, 25.0, 0.35, 0.15, 0.05, 0.02];
/// Relative steps of the scan.
const RATIOS: [f64; 5] = [1e-7, 1e-6, 1e-5, 1e-4, 1e-3];
const TOLERANCE: f64 = 1e-3;

fn calibration(s: &[f64; 7]) -> Calibration {
    Calibration {
        t0_us: Value::Known(s[1]),
        flight_path_m: Value::Known(s[2]),
        pulse: Pulse {
            alpha: [Value::Known(s[3]), Value::Known(0.05)],
            beta: [Value::Known(s[5]), Value::Known(0.25)],
            exponents: [Value::Known(0.5); 2],
            r: Value::Known(s[4]),
            fwhm_squared_us2: Value::Known(s[6]),
            r_high: None,
            detector_tail: None,
            energy_span_ev: (1.0, 200.0),
            n_tau: 256,
            line_span_ev: None,
            prior: None,
        },
    }
}

fn measurement(
    edges: &[f64],
    live: &[f64],
    normalization: f64,
    counts: [&[f64]; 2],
    material: Material,
) -> Measurement {
    Measurement {
        time_edges_us: edges.to_vec(),
        charge_ratio: 1.2,
        normalization: Value::Known(normalization),
        time_background: NO_TIME_BACKGROUND,
        room_background: None,
        spread: None,
        environment_scatter: None,
        filter: None,
        regions: vec![Region {
            first_hit: [None, None],
            open_counts: counts[0].to_vec(),
            sample_counts: counts[1].to_vec(),
            open_live: Some(live.to_vec()),
            sample_live: Some(live.to_vec()),
            background: [Value::Known(0.0); 5],
            pixels: 1.0,
            gamma_transmission: Value::Known(1.0),
            capture_gammas: Value::Known(0.0),
            in_scatter: Value::Known(0.0),
            timing_offset_us: Value::Known(0.0),
            material: Some(material),
        }],
    }
}

/// The map's first beam start for a region.
fn beam_start(measurement: &Measurement, calibration: &Calibration) -> BeamStart {
    let region = &measurement.regions[0];
    let known: Vec<f64> = starting_bypass(measurement)
        .expect("numbers")
        .open_counts_per_pixel(
            &starts_and_widths_us(&measurement.time_edges_us),
            0.0,
            open_frames(None),
        )
        .iter()
        .map(|g| region.pixels * g)
        .collect();
    open_beam_with_intervals(
        &measurement.time_edges_us,
        &region.open_counts,
        calibration,
        Acquisition::Poisson(region.open_live.as_deref()),
        Some(&known),
        None,
        None,
    )
    .expect("an open-beam start")
    .into()
}

/// One region's fit as a map sweep makes it, with the map's beam origin.
fn fit(
    measurement: &Measurement,
    calibration: &Calibration,
    beam: &BeamStart,
    held: Option<HeldGrid<'_>>,
) -> (CountsFit, Answer) {
    let numbers: Vec<f64> = calibration
        .instrument()
        .expect("instrument")
        .iter()
        .map(|p| p.value)
        .collect();
    let starts = Starts {
        beams: vec![beam.clone()],
        origin_us: BEAM_ORIGIN_US,
        shared_leverage: None,
        bound: BOUND,
        at_cap: AtCap::Kept,
        excluded: vec![excluded_bins(
            &measurement.time_edges_us,
            measurement.regions[0].material.as_ref(),
            &numbers,
            calibration.pulse.storage_span(),
        )],
        held: held.map(|(grid, overdispersions)| Held {
            overdispersions: vec![overdispersions],
            grid: (Arc::clone(&grid.0), grid.1),
        }),
    };
    fit_counts_answer(measurement, calibration, BeamStarts::Given(&starts), None).expect("fit")
}

/// The map's objective for one region: each run's half-deviance over its dispersion.
fn objective(fit: &CountsFit) -> f64 {
    weighted(fit, fit.regions[0].likelihood_weights)
}

/// Each run's half-deviance times the given run weight.
fn weighted(fit: &CountsFit, weights: [f64; 2]) -> f64 {
    let region = &fit.regions[0];
    (0..2)
        .map(|run| {
            region.observations[run]
                .iter()
                .zip(&region.arrivals[run])
                .enumerate()
                .filter(|(k, _)| run == 0 || !region.excluded_bins.contains(k))
                .map(|(_, (o, &mu))| o.half_deviance(mu))
                .sum::<f64>()
                * weights[run]
        })
        .sum()
}

fn richardson(coarse: f64, fine: f64) -> f64 {
    (4.0 * fine - coarse) / 3.0
}

/// The own parameters a region's fit starts from.
struct Seed {
    beam: BeamStart,
    density: f64,
    temperature_k: f64,
}

impl Seed {
    fn of(fit: &CountsFit, log_level: f64) -> Self {
        let own = &fit.regions[0];
        Self {
            beam: BeamStart {
                beam: own.beam.clone(),
                log_level,
                overdispersion: Some(1.0),
                at_limit: own.beam_at_limit,
                ladder_end: own.beam_ladder_end.clone(),
            },
            density: own.densities[0],
            temperature_k: own.temperature_k.expect("a temperature"),
        }
    }
}

/// Checks `region_terms` against central differences of the refitted objective.
///
/// The counts are the model's own at the truth on the grid every fit holds, rounded to whole
/// counts near 1e6 per bin, so the objective's curvature there is the Gauss–Newton information
/// up to the rounding residual; slopes are checked off the truth.
///
/// `scan` also prints each slope's central difference over `RATIOS` of its scale, unasserted.
fn check(
    slope: f64,
    resonances: &[(f64, f64, f64)],
    ripple: f64,
    at_limit: Option<bool>,
    scan: bool,
) {
    let edges: Vec<f64> = (0..=240).map(|i| 350.0 + 0.5 * f64::from(i)).collect();
    let bins = edges.len() - 1;
    let live: Vec<f64> = (0..bins)
        .map(|k| 0.9 + 0.1 * (0.3 * k as f64).sin())
        .collect();
    let isotope = synthetic_isotope_multi(73, 181, resonances);
    let material = |density: Value, temperature_k: Value| Material {
        covariances: Vec::new(),
        library: EndfLibrary::EndfB8_0,
        excluded_ranges: Vec::new(),
        isotopes: vec![(isotope.clone(), density)],
        temperature_k,
        thickness_variance: Value::Known(0.0),
        lattice: None,
    };
    let rough_open: Vec<f64> = edges
        .windows(2)
        .zip(&live)
        .enumerate()
        .map(|(k, (e, l))| {
            let wave = 1.0 + ripple * (2.0 * std::f64::consts::PI * k as f64 / 10.0).sin();
            (1.0e6 * (0.5 * (e[0] + e[1]) / 410.0).powf(-slope) * wave * l).round()
        })
        .collect();
    let rough_sample: Vec<f64> = rough_open.iter().map(|c| (0.8 * c).round()).collect();
    let rough = measurement(
        &edges,
        &live,
        TRUTH[0],
        [&rough_open, &rough_sample],
        material(Value::Known(3.0e-4), Value::Known(300.0)),
    );
    let start = beam_start(&rough, &calibration(&TRUTH));
    let (made, made_answer) = fit(&rough, &calibration(&TRUTH), &start, None);
    let grid = made_answer.halved();
    let made_beam = &made.regions[0].beam;
    let made_region = &made.regions[0];
    eprintln!(
        "slope {slope} ripple {ripple}: generating beam {} intervals, at_limit {}, ladder end {:?}, held curvature {:?}, start {} intervals at_limit {}",
        made_beam.intervals(),
        made_region.beam_at_limit,
        made_region.beam_ladder_end,
        made_beam.held_curvature(),
        start.beam.intervals(),
        start.at_limit
    );
    if let Some(expected) = at_limit {
        assert_eq!(
            made_region.beam_at_limit, expected,
            "the generating beam's at_limit"
        );
    }
    if at_limit == Some(true) {
        assert!(
            start.at_limit
                && matches!(start.ladder_end, LadderEnd::Admission)
                && start.beam.intervals() == 64,
            "the ripple's open-beam start is not the richest admitted beam: {} intervals, at_limit {}, {:?}",
            start.beam.intervals(),
            start.at_limit,
            start.ladder_end
        );
    }
    let span = (edges[0] - BEAM_ORIGIN_US, edges[bins] - BEAM_ORIGIN_US);
    let beam_log_slope = (made_beam.per_us(span.1) / made_beam.per_us(span.0)).ln();
    let expected_log_slope = -slope * (edges[bins] / edges[0]).ln();
    eprintln!(
        "slope {slope}: generating beam ln(b(end)/b(start)) {beam_log_slope:+.4} \
         against the open counts' {expected_log_slope:+.4}"
    );
    let local: Vec<f64> = (0..=600)
        .map(|j| {
            let u = span.0 + (span.1 - span.0) * f64::from(j) / 600.0;
            (made_beam
                .basis_slope(u)
                .iter()
                .map(|&(i, w)| w * made_beam.coefficients()[i])
                .sum::<f64>()
                + made_beam.log_offset_slope(u))
                * (span.1 - span.0)
        })
        .collect();
    let (low, high) = local
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &x| {
            (a.min(x), b.max(x))
        });
    eprintln!("slope {slope}: local d ln b/du times the window, {low:+.4} to {high:+.4}");
    let mut setup = Vec::new();
    if !beam_log_slope.is_finite() || local.iter().any(|x| !x.is_finite()) {
        setup.push("the generating beam's slope is not finite".to_string());
    }
    if ripple == 0.0 && (beam_log_slope - expected_log_slope).abs() > 0.1 {
        setup.push(format!(
            "the generating beam's slope {beam_log_slope} is not the intended {expected_log_slope}"
        ));
    }
    if slope == 0.0 && low.abs().max(high.abs()) > 0.2 {
        setup.push(format!("the flat case's beam bends: {low} to {high}"));
    }
    let [exact_open, exact_sample] = made.regions[0].predicted.clone();
    let open: Vec<f64> = exact_open.iter().map(|c| c.round()).collect();
    let sample: Vec<f64> = exact_sample.iter().map(|c| c.round()).collect();
    // The truth fit can do no worse than the generating parameters, whose only misfit is rounding.
    let rounding: f64 = [(&open, &exact_open), (&sample, &exact_sample)]
        .iter()
        .flat_map(|(y, mu)| y.iter().zip(mu.iter()))
        .map(|(&y, &mu)| half_deviance(y, mu))
        .sum();
    let at = |s: &[f64; 7], seed: &Seed| {
        measurement(
            &edges,
            &live,
            s[0],
            [&open, &sample],
            material(
                Value::Fitted(seed.density),
                Value::Fitted(seed.temperature_k),
            ),
        )
    };
    let mut failures: Vec<String> = setup;
    let refit = |s: [f64; 7], seed: &Seed| -> (CountsFit, Answer, Option<String>) {
        let (fit, answer) = fit(
            &at(&s, seed),
            &calibration(&s),
            &seed.beam,
            Some((&grid, [Some(1.0); 2])),
        );
        assert!(fit.converged, "{s:?}: {:?}", fit.unconverged);
        assert_eq!(fit.regions[0].likelihood_weights, [1.0, 1.0]);
        let own = &fit.regions[0];
        let t = own.temperature_k.expect("a temperature");
        let mut wrong = Vec::new();
        if !Arc::ptr_eq(&answer.halved().0, &grid.0) {
            wrong.push("the fit replaced the held grid".to_string());
        }
        if t == TEMPERATURE_BOUNDS_K.0 || t == TEMPERATURE_BOUNDS_K.1 || own.densities[0] <= 0.0 {
            wrong.push("the temperature or density reached its bound".to_string());
        }
        let floor = own.beam.floor();
        for (i, &c) in own.beam.coefficients().iter().enumerate() {
            if c <= floor {
                wrong.push(format!("beam coefficient {i} reached its floor"));
            }
        }
        let wrong = (!wrong.is_empty()).then(|| format!("{s:?}: {}", wrong.join(", ")));
        (fit, answer, wrong)
    };
    let moved = |s: [f64; 7], steps: &[(usize, f64)]| {
        let mut s = s;
        for &(i, d) in steps {
            s[i] += d;
        }
        s
    };
    let generated = Seed {
        beam: BeamStart {
            beam: made_beam.clone(),
            log_level: start.log_level,
            overdispersion: Some(1.0),
            at_limit: made.regions[0].beam_at_limit,
            ladder_end: made.regions[0].beam_ladder_end.clone(),
        },
        density: 3.0e-4,
        temperature_k: 300.0,
    };
    let (truth_fit, truth_answer, wrong) = refit(TRUTH, &generated);
    failures.extend(wrong);
    let at_truth = objective(&truth_fit);
    let (run, bin, residual) = (0..2)
        .flat_map(|run| {
            let own = &truth_fit.regions[0];
            own.observations[run]
                .iter()
                .zip(&own.arrivals[run])
                .enumerate()
                .map(move |(k, (o, &mu))| (run, k, o.count() - mu))
        })
        .fold((0, 0, 0.0_f64), |best, x| {
            if x.2.abs() > best.2.abs() { x } else { best }
        });
    eprintln!(
        "slope {slope}: objective at the truth {at_truth:.3e} against rounding {rounding:.3e}, largest residual {residual:+.3e} \
         (run {run}, bin {bin}), {failures:?}"
    );
    assert!(
        at_truth <= rounding * (1.0 + 1e-6) + 1e-9,
        "the counts are not the model's own on the held grid: {at_truth} against {rounding}"
    );
    let truth_terms = truth_answer.region_terms(0, &ROLES).expect("terms");
    let truth_seed = Seed::of(&truth_fit, start.log_level);

    let off = moved(
        TRUTH,
        &OFFSETS.iter().copied().enumerate().collect::<Vec<_>>(),
    );
    let (off_fit, off_answer, wrong) = refit(off, &truth_seed);
    failures.extend(wrong);
    let off_terms = off_answer.region_terms(0, &ROLES).expect("terms");
    let off_seed = Seed::of(&off_fit, start.log_level);

    let mut value = |s: [f64; 7], seed: &Seed| {
        let (fit, _, wrong) = refit(s, seed);
        failures.extend(wrong);
        objective(&fit)
    };
    let mut lines = Vec::new();
    let mut mismatches = Vec::new();
    let mut report = |what: String, analytic: f64, scale: f64, estimates: &[f64]| {
        let best = richardson(estimates[1], estimates[2]);
        let previous = richardson(estimates[0], estimates[1]);
        let exact = what.starts_with("slope ")
            && scale == 0.0
            && best == 0.0
            && previous == 0.0
            && analytic == 0.0;
        let scale = if exact { 1.0 } else { scale };
        let error = (best - analytic) / scale;
        let spread = (best - previous) / scale;
        let shown: Vec<String> = estimates.iter().map(|e| format!("{e:.9e}")).collect();
        lines.push(format!(
            "slope {slope} ripple {ripple} lines {} {what}: analytic {analytic:.9e} differences {} \
             extrapolated {previous:.9e} {best:.9e} relative {error:+.3e} spread {spread:+.1e}",
            resonances.len(),
            shown.join(" ")
        ));
        if !(scale.is_finite() && scale > 0.0 && spread.is_finite() && error.is_finite()) {
            mismatches.push(format!("{what}: not finite"));
        } else if spread.abs() > TOLERANCE / 3.0 {
            mismatches.push(format!("{what}: unstable reference, spread {spread:+.1e}"));
        } else if error.abs() > TOLERANCE {
            mismatches.push(format!("{what}: analytic off by {error:+.3e}"));
        }
    };
    let halved = |i: usize| [STEPS[i], STEPS[i] / 2.0, STEPS[i] / 4.0];

    for (i, name) in NAMES.iter().enumerate() {
        let curvature: Vec<f64> = halved(i)
            .iter()
            .map(|&h| {
                (value(moved(TRUTH, &[(i, h)]), &truth_seed) - 2.0 * at_truth
                    + value(moved(TRUTH, &[(i, -h)]), &truth_seed))
                    / (h * h)
            })
            .collect();
        let analytic = truth_terms.information.get(i, i);
        report(
            format!("information {name}–{name}"),
            analytic,
            analytic,
            &curvature,
        );
    }
    let (t, l) = (1, 2);
    let cross: Vec<f64> = [1.0, 0.5, 0.25]
        .iter()
        .map(|&f| {
            let (ht, hl) = (STEPS[t] * f, STEPS[l] * f);
            let mut corner =
                |a: f64, b: f64| value(moved(TRUTH, &[(t, a * ht), (l, b * hl)]), &truth_seed);
            (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0) + corner(-1.0, -1.0))
                / (4.0 * ht * hl)
        })
        .collect();
    let analytic = truth_terms.information.get(t, l);
    let scale = (truth_terms.information.get(t, t) * truth_terms.information.get(l, l)).sqrt();
    report("information t0–flight path".into(), analytic, scale, &cross);

    for (i, name) in NAMES.iter().enumerate() {
        let slope_estimates: Vec<f64> = halved(i)
            .iter()
            .map(|&h| {
                (value(moved(off, &[(i, h)]), &off_seed) - value(moved(off, &[(i, -h)]), &off_seed))
                    / (2.0 * h)
            })
            .collect();
        let analytic = off_terms.gradient[i];
        let scale = analytic.abs().max(slope_estimates[2].abs());
        report(
            format!("slope {name}"),
            analytic,
            scale,
            &slope_estimates,
        );
    }
    for i in (0..ROLES.len()).filter(|_| scan) {
        for r in RATIOS {
            let h = r * SCALE[i];
            let fd = (value(moved(off, &[(i, h)]), &off_seed)
                - value(moved(off, &[(i, -h)]), &off_seed))
                / (2.0 * h);
            let analytic = off_terms.gradient[i];
            lines.push(format!(
                "slope {slope} ripple {ripple} lines {} scan {} step {h:.1e}: difference {fd:.9e} analytic {analytic:.9e} relative {:+.3e}",
                resonances.len(),
                NAMES[i],
                (fd - analytic) / analytic.abs().max(f64::MIN_POSITIVE)
            ));
        }
    }
    for line in &lines {
        eprintln!("{line}");
    }
    failures.extend(mismatches);
    assert!(failures.is_empty(), "slope {slope}: {failures:#?}");
}

#[test]
fn shared_slopes_and_information_match_differences_under_a_flat_beam() {
    check(
        0.0,
        &[(17.0, 0.01, 0.06), (22.0, 0.005, 0.06)],
        0.0,
        None,
        false,
    );
}

#[test]
fn shared_slopes_and_information_match_differences_under_a_sloped_beam() {
    check(
        4.0,
        &[(17.0, 0.01, 0.06), (22.0, 0.005, 0.06)],
        0.0,
        None,
        false,
    );
}

#[test]
fn shared_slopes_and_information_match_differences_with_a_line_before_the_window() {
    check(
        4.0,
        &[(17.0, 0.01, 0.06), (22.0, 0.005, 0.06), (28.5, 0.01, 0.06)],
        0.0,
        None,
        false,
    );
}

#[test]
fn shared_slopes_and_information_match_differences_with_the_richest_beam() {
    check(
        4.0,
        &[(17.0, 0.01, 0.06), (22.0, 0.005, 0.06)],
        0.01,
        Some(true),
        false,
    );
}

#[test]
#[ignore = "diagnostic; prints the step-size scan of every slope"]
fn shared_slopes_step_size_scan() {
    check(
        4.0,
        &[(17.0, 0.01, 0.06), (22.0, 0.005, 0.06)],
        0.0,
        None,
        true,
    );
}

/// Checks a map trial's slopes against `region_terms` with measured dispersions.
///
/// The centre fit is unheld, as in a map's non-trial sweep, on scattered counts whose sample
/// dispersion is not one; trial fits hold its grid and reported dispersions, as the map does.
#[test]
fn trial_slopes_match_region_terms_under_measured_dispersions() {
    let resonances = [(17.0, 0.01, 0.06), (22.0, 0.005, 0.06)];
    let edges: Vec<f64> = (0..=240).map(|i| 350.0 + 0.5 * f64::from(i)).collect();
    let bins = edges.len() - 1;
    let live: Vec<f64> = (0..bins)
        .map(|k| 0.9 + 0.1 * (0.3 * k as f64).sin())
        .collect();
    let isotope = synthetic_isotope_multi(73, 181, &resonances);
    let material = |density: Value, temperature_k: Value| Material {
        covariances: Vec::new(),
        library: EndfLibrary::EndfB8_0,
        excluded_ranges: Vec::new(),
        isotopes: vec![(isotope.clone(), density)],
        temperature_k,
        thickness_variance: Value::Known(0.0),
        lattice: None,
    };
    let rough_open: Vec<f64> = edges
        .windows(2)
        .zip(&live)
        .map(|(e, l)| (1.0e6 * (0.5 * (e[0] + e[1]) / 410.0).powf(-4.0) * l).round())
        .collect();
    let rough_sample: Vec<f64> = rough_open.iter().map(|c| (0.8 * c).round()).collect();
    let rough = measurement(
        &edges,
        &live,
        TRUTH[0],
        [&rough_open, &rough_sample],
        material(Value::Known(3.0e-4), Value::Known(300.0)),
    );
    let (made, _) = fit(
        &rough,
        &calibration(&TRUTH),
        &beam_start(&rough, &calibration(&TRUTH)),
        None,
    );
    eprintln!(
        "dispersion case: generating beam {} intervals, at_limit {}, ladder end {:?}, held curvature {:?}",
        made.regions[0].beam.intervals(),
        made.regions[0].beam_at_limit,
        made.regions[0].beam_ladder_end,
        made.regions[0].beam.held_curvature()
    );
    // Deterministic scatter of about 1.5 standard deviations makes the sample dispersion differ from one.
    let noisy = |mu: &[f64], phase: f64| -> Vec<f64> {
        mu.iter()
            .enumerate()
            .map(|(k, &m)| (m + 1.5 * m.sqrt() * (1.7 * k as f64 + phase).sin()).round())
            .collect()
    };
    let open = noisy(&made.regions[0].predicted[0], 0.0);
    let sample = noisy(&made.regions[0].predicted[1], 0.5);
    let at = |s: &[f64; 7], density: f64, temperature_k: f64| {
        measurement(
            &edges,
            &live,
            s[0],
            [&open, &sample],
            material(Value::Fitted(density), Value::Fitted(temperature_k)),
        )
    };
    let off: [f64; 7] = std::array::from_fn(|i| TRUTH[i] + OFFSETS[i]);
    let start = beam_start(&at(&off, 3.0e-4, 300.0), &calibration(&TRUTH));
    let (centre, centre_answer) = fit(&at(&off, 3.0e-4, 300.0), &calibration(&off), &start, None);
    assert!(centre.converged, "{:?}", centre.unconverged);
    let own = &centre.regions[0];
    let weights = own.likelihood_weights;
    let held = own.overdispersion;
    eprintln!(
        "centre weights {weights:?}, reported dispersions {held:?}, beam {} intervals, at_limit {}, ladder end {:?}, held curvature {:?}",
        own.beam.intervals(),
        own.beam_at_limit,
        own.beam_ladder_end,
        own.beam.held_curvature()
    );
    let [Some(open_dispersion), Some(sample_dispersion)] = held else {
        panic!("a dispersion was not measured: {held:?}");
    };
    assert_eq!(weights, [1.0 / open_dispersion, 1.0 / sample_dispersion]);
    assert!(
        (weights[1] - 1.0).abs() > 0.05,
        "the sample dispersion is one: {weights:?}"
    );
    let centre_temperature = own.temperature_k.expect("a temperature");
    assert!(
        centre_temperature > TEMPERATURE_BOUNDS_K.0
            && centre_temperature < TEMPERATURE_BOUNDS_K.1
            && own.densities[0] > 0.0
            && own
                .beam
                .coefficients()
                .iter()
                .all(|&c| c > own.beam.floor()),
        "an own parameter of the centre fit reached its bound"
    );
    let grid = centre_answer.halved();
    let terms = centre_answer.region_terms(0, &ROLES).expect("terms");
    let seed = BeamStart {
        beam: own.beam.clone(),
        log_level: start.log_level,
        overdispersion: own.overdispersion[0],
        at_limit: own.beam_at_limit,
        ladder_end: own.beam_ladder_end.clone(),
    };
    let (density, temperature_k) = (own.densities[0], own.temperature_k.expect("a temperature"));
    let mut failures = Vec::new();
    let mut value = |s: [f64; 7]| {
        let (trial, answer) = fit(
            &at(&s, density, temperature_k),
            &calibration(&s),
            &seed,
            Some((&grid, held)),
        );
        assert!(trial.converged, "{s:?}: {:?}", trial.unconverged);
        let t = &trial.regions[0];
        if !Arc::ptr_eq(&answer.halved().0, &grid.0) {
            failures.push(format!("{s:?}: the held grid was replaced"));
        }
        if t.likelihood_weights != weights {
            failures.push(format!("{s:?}: trial weights {:?}", t.likelihood_weights));
        }
        let temperature = t.temperature_k.expect("a temperature");
        if temperature == TEMPERATURE_BOUNDS_K.0
            || temperature == TEMPERATURE_BOUNDS_K.1
            || t.densities[0] <= 0.0
            || t.beam.coefficients().iter().any(|&c| c <= t.beam.floor())
        {
            failures.push(format!("{s:?}: an own parameter reached its bound"));
        }
        weighted(&trial, weights)
    };
    let restarted = value(off);
    eprintln!(
        "centre objective {:.9e}, restarted on the held grid {restarted:.9e}",
        weighted(&centre, weights)
    );
    let mut lines = Vec::new();
    for (i, name) in NAMES.iter().enumerate() {
        let estimates: Vec<f64> = [STEPS[i], STEPS[i] / 2.0, STEPS[i] / 4.0]
            .iter()
            .map(|&h| {
                let (mut up, mut down) = (off, off);
                up[i] += h;
                down[i] -= h;
                (value(up) - value(down)) / (2.0 * h)
            })
            .collect();
        let best = richardson(estimates[1], estimates[2]);
        let previous = richardson(estimates[0], estimates[1]);
        let analytic = terms.gradient[i];
        let exact = analytic == 0.0 && best == 0.0 && previous == 0.0;
        let scale = if exact {
            1.0
        } else {
            analytic.abs().max(best.abs())
        };
        let (error, spread) = ((best - analytic) / scale, (best - previous) / scale);
        lines.push(format!(
            "measured dispersions slope {}: analytic {analytic:.9e} extrapolated {previous:.9e} \
             {best:.9e} relative {error:+.3e} spread {spread:+.1e}",
            name
        ));
        if !(scale > 0.0 && error.is_finite() && spread.is_finite())
            || spread.abs() > TOLERANCE / 3.0
        {
            lines.push(format!("{name}: unstable reference"));
        } else if error.abs() > TOLERANCE {
            lines.push(format!("{name}: analytic off by {error:+.3e}"));
        }
    }
    for line in &lines {
        eprintln!("{line}");
    }
    let mismatches: Vec<&String> = lines
        .iter()
        .filter(|l| !l.starts_with("measured"))
        .collect();
    assert!(
        failures.is_empty() && mismatches.is_empty(),
        "{failures:#?} {mismatches:#?}"
    );
}

/// Newton decrement left for a region's own parameters at the base of the step check.
const LEFT: f64 = 3e-7;

/// Checks that a map trial's refits follow a shared step whose decrement is below the fit's.
///
/// The base fit starts from the truth fit's own parameters at a shared point moved by Δ, which
/// leaves them a Newton decrement of [`LEFT`]; trials at 1/32 and 1/128 of Δ start from the base,
/// as a map's trial sweep does, and their central differences must match `region_terms`.
#[test]
fn trial_refits_follow_a_shared_step_below_the_decrement_test() {
    let resonances = [(17.0, 0.01, 0.06), (22.0, 0.005, 0.06)];
    let edges: Vec<f64> = (0..=240).map(|i| 350.0 + 0.5 * f64::from(i)).collect();
    let bins = edges.len() - 1;
    let live: Vec<f64> = (0..bins)
        .map(|k| 0.9 + 0.1 * (0.3 * k as f64).sin())
        .collect();
    let isotope = synthetic_isotope_multi(73, 181, &resonances);
    let material = |density: Value, temperature_k: Value| Material {
        covariances: Vec::new(),
        library: EndfLibrary::EndfB8_0,
        excluded_ranges: Vec::new(),
        isotopes: vec![(isotope.clone(), density)],
        temperature_k,
        thickness_variance: Value::Known(0.0),
        lattice: None,
    };
    let rough_open: Vec<f64> = edges
        .windows(2)
        .zip(&live)
        .map(|(e, l)| (1.0e6 * (0.5 * (e[0] + e[1]) / 410.0).powf(-4.0) * l).round())
        .collect();
    let rough_sample: Vec<f64> = rough_open.iter().map(|c| (0.8 * c).round()).collect();
    let rough = measurement(
        &edges,
        &live,
        TRUTH[0],
        [&rough_open, &rough_sample],
        material(Value::Known(3.0e-4), Value::Known(300.0)),
    );
    let start = beam_start(&rough, &calibration(&TRUTH));
    let (made, made_answer) = fit(&rough, &calibration(&TRUTH), &start, None);
    let grid = made_answer.halved();
    let [exact_open, exact_sample] = made.regions[0].predicted.clone();
    let open: Vec<f64> = exact_open.iter().map(|c| c.round()).collect();
    let sample: Vec<f64> = exact_sample.iter().map(|c| c.round()).collect();
    let refit = |s: [f64; 7], seed: &Seed| -> (CountsFit, Answer) {
        let at = measurement(
            &edges,
            &live,
            s[0],
            [&open, &sample],
            material(
                Value::Fitted(seed.density),
                Value::Fitted(seed.temperature_k),
            ),
        );
        let (fit, answer) = fit(
            &at,
            &calibration(&s),
            &seed.beam,
            Some((&grid, [Some(1.0); 2])),
        );
        assert!(fit.converged, "{s:?}: {:?}", fit.unconverged);
        assert!(
            Arc::ptr_eq(&answer.halved().0, &grid.0),
            "{s:?}: the held grid was replaced"
        );
        (fit, answer)
    };
    // Whether a fit's own parameters are the seed's, bit for bit.
    let unmoved = |fit: &CountsFit, seed: &Seed| {
        let own = &fit.regions[0];
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<u64>>();
        bits(own.beam.coefficients()) == bits(seed.beam.beam.coefficients())
            && own.densities[0].to_bits() == seed.density.to_bits()
            && own.temperature_k.map(f64::to_bits) == Some(seed.temperature_k.to_bits())
    };
    let moved = |s: [f64; 7], i: usize, d: f64| {
        let mut s = s;
        s[i] += d;
        s
    };
    let generated = Seed {
        beam: BeamStart {
            beam: made.regions[0].beam.clone(),
            log_level: start.log_level,
            overdispersion: Some(1.0),
            at_limit: made.regions[0].beam_at_limit,
            ladder_end: made.regions[0].beam_ladder_end.clone(),
        },
        density: 3.0e-4,
        temperature_k: 300.0,
    };
    let (truth_fit, truth_answer) = refit(TRUTH, &generated);
    let truth_terms = truth_answer.region_terms(0, &ROLES).expect("terms");
    let truth_seed = Seed::of(&truth_fit, start.log_level);
    let mut lines = Vec::new();
    let mut failures = Vec::new();
    let mut checked = 0;
    for (i, name) in NAMES.iter().enumerate() {
        let (diagonal, profiled) = (truth_terms.diagonal[i], truth_terms.information.get(i, i));
        // The own parameters' share of this quantity's information: a shared move Δ leaves them
        // the decrement ½Δ²(diagonal − profiled).
        let induced = diagonal - profiled;
        if induced.partial_cmp(&(TOLERANCE * profiled.abs())) != Some(Ordering::Greater) {
            lines.push(format!(
                "{}: own share {induced:.3e} of {diagonal:.3e}, not checked",
                name
            ));
            continue;
        }
        checked += 1;
        let delta = (2.0 * LEFT / induced).sqrt();
        let base_point = moved(TRUTH, i, delta);
        let (base, base_answer) = refit(base_point, &truth_seed);
        let analytic = base_answer.region_terms(0, &ROLES).expect("terms").gradient[i];
        let base_seed = Seed::of(&base, start.log_level);
        for t in [1.0 / 32.0, 1.0 / 128.0] {
            let h = t * delta;
            let (up, _) = refit(moved(base_point, i, h), &base_seed);
            let (down, _) = refit(moved(base_point, i, -h), &base_seed);
            let difference = (objective(&up) - objective(&down)) / (2.0 * h);
            let scale = analytic.abs().max(difference.abs());
            let error = (difference - analytic) / scale;
            let frozen = [unmoved(&up, &base_seed), unmoved(&down, &base_seed)];
            lines.push(format!(
                "{} Δ {delta:.3e} t {t}: difference {difference:.9e} analytic {analytic:.9e} \
                 relative {error:+.3e}, own share {:.3e}, refits unmoved {frozen:?}",
                name,
                induced / diagonal
            ));
            if frozen.contains(&true) {
                failures.push(format!(
                    "{} t {t}: a refit kept its seed's own parameters",
                    name
                ));
            }
            if !matches!(error.abs().partial_cmp(&TOLERANCE), Some(Ordering::Less | Ordering::Equal)) {
                failures.push(format!("{name} t {t}: analytic off by {error:+.3e}"));
            }
        }
    }
    for line in &lines {
        eprintln!("{line}");
    }
    assert!(
        checked > 0,
        "no quantity shares information with the own parameters"
    );
    assert!(failures.is_empty(), "{failures:#?}");
}

#[path = "support/beam_reference.rs"]
mod beam_reference;
#[path = "support/seeded_material.rs"]
mod material;

use nereids_core::units::EnergyScale;
use nereids_counts as counts;
use nereids_endf::resonance::ResonanceData;
use nereids_physics::{doppler::SourceSpectrum, xs::CrossSectionPlan};
use nereids_transmission::{Instrument, Layout, Normalization, Parameter, fit::*};
use rand::{SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, Poisson};
use std::{sync::Arc, time::Instant};

const DENSITY: f64 = 0.000704;
const DT: f64 = 0.16;

fn observations(material: &ResonanceData, bins: usize, matched: bool) -> counts::CountsData {
    let first = if bins == 2773 { 127.8 } else { 315. };
    let edges: Vec<_> = (0..=bins).map(|i| first + DT * i as f64).collect();
    let mut means = vec![[0., 0.]; bins];
    let scale = EnergyScale::nominal(25.);
    let plan = Arc::new(CrossSectionPlan::new(material).unwrap());
    let source = SourceSpectrum::new(plan, 296., 0, [296.; 2]).unwrap();
    let du = DT / 8.;
    let start = (first - 160.).max(40.);
    let last = edges[bins];
    let end = if matched { last + 6. } else { last };
    let gaussian =
        counts::Resolution::Gaussian(counts::GaussianParams::new(25., 0.7, 0., 1.8).unwrap());
    for i in 0..((end - start) / du).ceil() as usize {
        let u = start + (i as f64 + 0.5) * du;
        let x = (u - first) / (last - first);
        let phase = std::f64::consts::TAU * x;
        let rate = (5e5 / DT) * (0.06 * (phase * 2.).sin() + 0.027 * (phase * 3.).cos()).exp();
        let e = scale.energy_ev(u);
        let transmission = (-DENSITY * source.at(e).unwrap()[0]).exp();
        if matched {
            let begin = edges.partition_point(|&v| v < u - 6.).saturating_sub(1);
            let end = edges.partition_point(|&v| v < u + 80.).min(bins);
            if begin < end {
                let probabilities = gaussian
                    .detector_bin_probabilities(&[u], &edges[begin..=end])
                    .unwrap();
                for (pair, &mass) in means[begin..end].iter_mut().zip(&probabilities[0]) {
                    pair[0] += du * rate * mass;
                    pair[1] += du * rate * mass * transmission;
                }
            }
            continue;
        }
        let a = 0.48 * e.sqrt() + 0.27;
        let b = 0.1;
        let weight = du * rate * DT;
        let begin = edges.partition_point(|&v| v <= u).saturating_sub(1);
        let end = edges.partition_point(|&v| v <= u + 160.).min(bins);
        for k in begin..end {
            let t = edges[k] + 0.5 * DT - u;
            if t <= 0. {
                continue;
            }
            let at = (-a * t).exp();
            let z = (a - b) * t;
            let prompt = 0.5 * a.powi(3) * t * t * at;
            let storage =
                b * (a / (a - b)).powi(3) * ((-b * t).exp() - at * (1. + z + 0.5 * z * z));
            let contribution = weight * (0.87 * prompt + 0.13 * storage);
            means[k][0] += contribution;
            means[k][1] += contribution * transmission;
        }
    }
    let mut rng = StdRng::seed_from_u64(0x56dd_ac00);
    let (open, sample) = means
        .into_iter()
        .map(|pair| {
            let [o, s] = pair.map(|mu| Poisson::new(mu).unwrap().sample(&mut rng) as u64);
            (o, s)
        })
        .unzip();
    counts::CountsData {
        open,
        sample,
        bin_edges_us: edges.into(),
        exposure_ratio: 1.,
        ..Default::default()
    }
}

fn calibration_checks(
    role: &str,
    values: &[f64],
    bounds: &[Option<counts::CalibrationBound>],
    statistic: f64,
    iterations: usize,
    initial: f64,
    limits: &[[f64; 4]; 2],
) {
    assert!(
        statistic.is_finite() && statistic <= initial && iterations <= 100,
        "{role}: statistic {statistic}, start {initial}, iterations {iterations}"
    );
    assert_eq!(values.len(), 4);
    assert_eq!(bounds.len(), 4);
    for (i, (&p, &bound)) in values.iter().zip(bounds).enumerate() {
        let expected = if p == limits[0][i] {
            Some(counts::CalibrationBound::Lower)
        } else if p == limits[1][i] {
            Some(counts::CalibrationBound::Upper)
        } else {
            None
        };
        assert_eq!(expected, bound, "{role}: value {p} at index {i}");
    }
}

fn counts_point(p: &[f64]) -> Vec<f64> {
    let mut point = vec![p[0], p[1], p[2], p[4]];
    point.extend_from_slice(&p[7..p.len() - 2]);
    point
}

fn fit_start() -> [f64; 4] {
    match std::env::var("NEREIDS_FOIL_START").as_deref() {
        Err(_) | Ok("standard") => [0., 25., 0.7, 1.8],
        Ok("early") => [-0.5, 25.04, 0.9, 1.4],
        Ok("late") => [0.5, 24.96, 0.4, 2.2],
        Ok(s) => panic!("unknown calibration start {s}"),
    }
}

fn scipy(
    data: &counts::CountsData,
    material: &ResonanceData,
    knots: usize,
    bounds: &[[f64; 4]; 2],
    options: serde_json::Value,
) {
    use std::process::{Command, Stdio};
    let levels: Vec<_> = material.ranges[0].l_groups[0]
        .resonances
        .iter()
        .map(|r| [r.energy, r.j, r.gn, r.gg])
        .collect();
    let mut child = Command::new(std::env::var_os("PYTHON").unwrap_or_else(|| "python3".into()))
        .arg(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/support/foil_calibration.py"
        ))
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("VECLIB_MAXIMUM_THREADS", "1")
        .stdin(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = serde_json::json!({
        "levels": levels, "edges": &*data.bin_edges_us, "open": data.open, "sample": data.sample,
        "start": fit_start(), "bounds": bounds, "knots": knots
    });
    input
        .as_object_mut()
        .unwrap()
        .extend(options.as_object().unwrap().clone());
    serde_json::to_writer(child.stdin.take().unwrap(), &input).unwrap();
    assert!(
        child.wait().unwrap().success(),
        "SciPy comparison for {knots} knots"
    );
}

#[test]
#[ignore = "slow"]
fn imperfect_foil_solver_recovery() {
    let reduced = std::env::var("NEREIDS_REDUCED_FOIL").is_ok_and(|v| v == "1");
    let bins = if reduced { 240 } else { 2773 };
    let material = Arc::new(material::seeded_material());
    let selected = std::env::var("NEREIDS_FOIL_CASE").unwrap_or_else(|_| "all".into());
    let data = observations(&material, bins, false);
    let fixed = counts::Parameter::fixed;
    let free = |initial, lower, upper| counts::Parameter {
        initial,
        lower,
        upper,
    };
    let mut group = counts::CountsGroup::new(vec![(material.clone(), 1.)], DENSITY);
    group.density = fixed(DENSITY);
    let bounds = [[-4., 24., 0., 0.], [4., 26., 4., 10.]];
    let start = fit_start();
    if ["profile-counts", "profile-transmission"].contains(&selected.as_str()) {
        let knots = if selected == "profile-counts" { 6 } else { 0 };
        let paths: Vec<_> = (0..=20).map(|i| 24.8 + 0.02 * f64::from(i)).collect();
        scipy(
            &data,
            &material,
            knots,
            &bounds,
            serde_json::json!({"paths":paths,"start":[2.95,24.8,0.20,1.06]}),
        );
        return;
    }
    let reference = counts::Reference {
        composition: vec![group.clone()],
        temperature_k: 296.,
        t0_us: free(start[0], -4., 4.),
        flight_path_m: free(start[1], bounds[0][1], bounds[1][1]),
        kernel: counts::CalibrationKernel::Gaussian([
            free(start[2], 0., 4.),
            fixed(0.),
            free(start[3], 0., 10.),
        ]),
    };
    let instrument = counts::Calibration::new(
        EnergyScale::nominal(25.),
        counts::Resolution::Gaussian(counts::GaussianParams::new(25., 0.7, 0., 1.8).unwrap()),
    );
    let mut cfg = counts::CountsConfig {
        groups: vec![group],
        temperature: fixed(296.),
        normalization: [free(1., 0.8, 1.2), fixed(0.), fixed(0.)],
        max_iterations: 30,
        ..Default::default()
    };
    assert!(["all", "beam", "calibration", "transmission", "matched"].contains(&selected.as_str()));
    let selected_knots = std::env::var("NEREIDS_FOIL_KNOTS")
        .ok()
        .map(|s| s.parse::<usize>().unwrap());
    assert!(selected_knots.is_none_or(|k| [2, 6, 12, 24, 48].contains(&k)));
    let run = |name| selected == "all" || selected == name;
    let initial = std::cell::Cell::new(f64::NAN);
    let calls = std::cell::Cell::new(0);
    let progress = |iteration, statistic, change| {
        calls.set(calls.get() + 1);
        if iteration == 0 && initial.get().is_nan() {
            initial.set(statistic);
        }
        eprintln!("iteration={iteration} statistic={statistic} relative_change={change}");
        false
    };
    let control = FitControl {
        max_iterations: 30,
        progress: &progress,
    };
    let calibration_control = FitControl {
        max_iterations: 100,
        progress: &progress,
    };
    let mut failures = Vec::new();
    for knots in [2, 6, 12, 24, 48] {
        if selected_knots.is_some_and(|k| k != knots) {
            continue;
        }
        cfg.interior_knots = knots;
        if run("beam") {
            eprintln!("Starting beam fit with {knots} interior knots");
            let start = Instant::now();
            for joint in [true, false] {
                initial.set(f64::NAN);
                let result = if joint {
                    counts::fit_counts_with_control(&data, &instrument, &cfg, &control)
                } else {
                    counts::fit_open_beam_shape_with_control(
                        data.clone(),
                        &instrument,
                        &cfg,
                        &control,
                    )
                };
                let level = result.as_ref().map_or(0, |fit| fit.refinement_level);
                let (reference, coefficients) = beam_reference::regression(
                    &data,
                    &instrument.resolution,
                    joint.then_some((&material, DENSITY)),
                    knots,
                    level,
                );
                match result {
                    Ok(fit) => {
                        let mut params = fit.beam_shape.coefficients;
                        if joint {
                            params.push(fit.normalization[0].ln());
                        }
                        let difference = params
                            .iter()
                            .zip(&coefficients)
                            .map(|(a, b)| (a - b).abs())
                            .fold(0., f64::max);
                        let deviance = 2. * fit.half_deviance;
                        eprintln!(
                            "joint={joint} knots={knots} iterations={} deviance={deviance} scipy={reference} max_coefficient_difference={difference} time={:?}",
                            fit.iterations,
                            start.elapsed()
                        );
                        let reduced = deviance / fit.degrees_of_freedom as f64;
                        let initial_reduced = initial.get() / fit.degrees_of_freedom as f64;
                        eprintln!("joint={joint} knots={knots} deviance/dof={reduced}");
                        let poisson_ceiling = 1. + 5. * (2. / fit.degrees_of_freedom as f64).sqrt();
                        if (!joint && knots >= 12 && reduced > poisson_ceiling)
                            || !(0. < reduced && reduced < initial_reduced)
                            || (deviance - reference).abs() > 1e-5
                            || difference > 1e-5
                            || fit.iterations > 28
                        {
                            failures.push(format!("joint={joint} knots={knots}: deviance difference {}, coefficient difference {difference}", deviance-reference));
                        }
                    }
                    Err(e) => {
                        eprintln!(
                            "joint={joint} knots={knots} {e} SciPy deviance={reference}, coefficients={coefficients:?}"
                        );
                        failures.push(format!("joint={joint} knots={knots}: {e}"));
                    }
                }
            }
        }
        if run("calibration") && [6, 12, 24].contains(&knots) {
            eprintln!("Starting counts calibration with {knots} interior knots");
            let start = Instant::now();
            initial.set(f64::NAN);
            calls.set(0);
            match counts::calibrate_counts_with_control(
                &data,
                &reference,
                &cfg,
                &calibration_control,
            ) {
                Ok((cal, stats)) => {
                    let nereids_physics::calibration::FitStatistic::Deviance(value) =
                        stats.statistic
                    else {
                        unreachable!()
                    };
                    calibration_checks(
                        "counts",
                        &cal.values,
                        &cal.active_bounds,
                        value,
                        stats.iterations,
                        initial.get(),
                        &bounds,
                    );
                    // Calibration stores geometry alone; the last callback exposes the joint beam iterate.
                    let reports = std::cell::Cell::new(0);
                    let cancel = |_, _, _| {
                        reports.set(reports.get() + 1);
                        reports.get() == calls.get()
                    };
                    let replay = FitControl {
                        max_iterations: calibration_control.max_iterations,
                        progress: &cancel,
                    };
                    let Err(counts::CountsError::IterationLimit {
                        parameters,
                        deviance,
                        refinement_level,
                        reason: "cancelled",
                        ..
                    }) = counts::calibrate_counts_with_control(&data, &reference, &cfg, &replay)
                    else {
                        panic!("failed to recover the accepted joint iterate")
                    };
                    assert_eq!(
                        (deviance, refinement_level),
                        (value, stats.refinement_level)
                    );
                    scipy(
                        &data,
                        &material,
                        knots,
                        &bounds,
                        serde_json::json!({"point":counts_point(&parameters),"statistic":value,"level":stats.refinement_level}),
                    );
                    eprintln!(
                        "calibration {knots} {stats:?} values={:?} bounds={:?} time={:?}",
                        cal.values,
                        cal.active_bounds,
                        start.elapsed()
                    )
                }
                Err(counts::CountsError::IterationLimit {
                    refinement_level,
                    parameters,
                    active_bounds,
                    deviance,
                    iterations,
                    reason,
                    ..
                }) => {
                    let indices = [0, 1, 2, 4];
                    let values = indices.map(|i| parameters[i]);
                    let active = indices.map(|i| match active_bounds[i] {
                        Some(counts::ActiveBound::Lower) => Some(counts::CalibrationBound::Lower),
                        Some(counts::ActiveBound::Upper) => Some(counts::CalibrationBound::Upper),
                        _ => None,
                    });
                    eprintln!(
                        "counts {knots} {reason}, iterations={iterations} deviance={deviance} point={values:?} bounds={active:?}"
                    );
                    calibration_checks(
                        "counts",
                        &values,
                        &active,
                        deviance,
                        iterations,
                        initial.get(),
                        &bounds,
                    );
                    scipy(
                        &data,
                        &material,
                        knots,
                        &bounds,
                        serde_json::json!({"point":counts_point(&parameters),"statistic":deviance,"level":refinement_level}),
                    );
                }
                Err(e) => failures.push(format!("calibration {knots}: {e}")),
            }
        }
    }
    if run("transmission") {
        let groups = [vec![(material.as_ref(), 1.)]];
        let fixed = Parameter::Fixed;
        let free = |start, lower, upper| Parameter::Free {
            start,
            lower,
            upper,
        };
        let config = TransmissionConfig {
            groups: &groups,
            layout: Layout {
                densities: vec![fixed(DENSITY)],
                temperature_k: fixed(296.),
                normalization: Normalization {
                    reference_ev: 50.,
                    coefficients: [fixed(1.), fixed(0.), fixed(0.)],
                },
                background: [fixed(0.); 5],
                time_zero_us: free(start[0], -4., 4.),
                path_m: free(start[1], bounds[0][1], bounds[1][1]),
                instrument: Instrument::Gaussian([
                    free(start[2], 0., 4.),
                    fixed(0.),
                    free(start[3], 0., 10.),
                ]),
            },
        };
        let times: Vec<_> = data
            .bin_edges_us
            .windows(2)
            .map(|w| w[0].midpoint(w[1]))
            .collect();
        let (y, sigma): (Vec<_>, Vec<_>) = data
            .open
            .iter()
            .zip(&data.sample)
            .map(|(&o, &s)| {
                let y = s as f64 / o as f64;
                (y, (y * (1. + y) / o as f64).sqrt())
            })
            .unzip();
        let obs = TransmissionData {
            times_us: &times,
            bin_edges_us: Some(&data.bin_edges_us),
            incident_flux: None,
            transmission: &y,
            sigma: &sigma,
            excluded: None,
        };
        initial.set(f64::NAN);
        match calibrate_transmission_with_control(
            &obs,
            &Reference {
                densities: &[DENSITY],
                temperature_k: 296.,
            },
            &config,
            &calibration_control,
        ) {
            Ok((c, s)) => {
                eprintln!("transmission {s:?} values={:?}", c.values);
                let nereids_physics::calibration::FitStatistic::ChiSquare(value) = s.statistic
                else {
                    unreachable!()
                };
                calibration_checks(
                    "transmission",
                    &c.values,
                    &c.active_bounds,
                    value,
                    s.iterations,
                    initial.get(),
                    &bounds,
                );
                scipy(
                    &data,
                    &material,
                    0,
                    &bounds,
                    serde_json::json!({"point":c.values,"statistic":value,"level":s.refinement_level}),
                );
            }
            Err(TransmissionError::IterationLimit(last) | TransmissionError::NoProgress(last)) => {
                let free: Vec<_> = last
                    .parameters
                    .iter()
                    .filter(|p| p.bound != ActiveBound::Fixed)
                    .collect();
                let values = free.iter().map(|p| p.value).collect::<Vec<_>>();
                let active = free
                    .iter()
                    .map(|p| match p.bound {
                        ActiveBound::Lower => Some(counts::CalibrationBound::Lower),
                        ActiveBound::Upper => Some(counts::CalibrationBound::Upper),
                        _ => None,
                    })
                    .collect::<Vec<_>>();
                eprintln!(
                    "transmission stop chi-square={} iterations={} parameters={values:?}",
                    last.chi_square, last.iterations
                );
                calibration_checks(
                    "transmission",
                    &values,
                    &active,
                    last.chi_square,
                    last.iterations,
                    initial.get(),
                    &bounds,
                );
                scipy(
                    &data,
                    &material,
                    0,
                    &bounds,
                    serde_json::json!({"point":values,"statistic":last.chi_square,"level":last.refinement_level}),
                );
            }
            Err(e) => failures.push(format!("transmission: {e}")),
        }
    }
    if run("matched") {
        let data = observations(&material, bins, true);
        cfg.interior_knots = 24;
        let mut reference = reference.clone();
        reference.t0_us.initial = 0.1;
        reference.flight_path_m.initial = 25.005;
        let (cal, stats) =
            counts::calibrate_counts_with_control(&data, &reference, &cfg, &calibration_control)
                .unwrap();
        let nereids_physics::calibration::FitStatistic::Deviance(deviance) = stats.statistic else {
            unreachable!()
        };
        let dof = stats.degrees_of_freedom as f64;
        assert!((deviance - dof).abs() <= 5. * (2. * dof).sqrt());
        for (i, truth) in [0., 25.].into_iter().enumerate() {
            let se = cal.covariance[i][i].unwrap().sqrt();
            eprintln!(
                "matched {}={} truth={truth} se={se} iterations={}",
                cal.covariance_roles[i], cal.values[i], stats.iterations
            );
            assert!(se.is_finite() && se > 0. && (cal.values[i] - truth).abs() <= 3. * se);
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

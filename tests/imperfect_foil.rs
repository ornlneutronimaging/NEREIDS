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

fn observations(material: &ResonanceData, bins: usize) -> counts::CountsData {
    let first = if bins == 2773 { 127.8 } else { 315. };
    let edges: Vec<_> = (0..=bins).map(|i| first + DT * i as f64).collect();
    let mut means = vec![[0., 0.]; bins];
    let scale = EnergyScale::nominal(25.);
    let plan = Arc::new(CrossSectionPlan::new(material).unwrap());
    let source = SourceSpectrum::new(plan, 296., 0, [296.; 2]).unwrap();
    let du = DT / 8.;
    let start = (first - 160.).max(40.);
    let last = edges[bins];
    for i in 0..((last - start) / du).ceil() as usize {
        let u = start + (i as f64 + 0.5) * du;
        let x = ((u - first) / (last - first)).clamp(0., 1.);
        let phase = std::f64::consts::TAU * x;
        let rate = (5e5 / DT) * (0.06 * (phase * 2.).sin() + 0.027 * (phase * 3.).cos()).exp();
        let e = scale.energy_ev(u);
        let transmission = (-DENSITY * source.at(e).unwrap()[0]).exp();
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

#[test]
#[ignore = "slow"]
fn imperfect_foil_solver_recovery() {
    let reduced = std::env::var("NEREIDS_REDUCED_FOIL").is_ok_and(|v| v == "1");
    let bins = if reduced { 240 } else { 2773 };
    let material = Arc::new(material::seeded_material());
    let data = observations(&material, bins);
    let fixed = counts::Parameter::fixed;
    let free = |initial, lower, upper| counts::Parameter {
        initial,
        lower,
        upper,
    };
    let mut group = counts::CountsGroup::new(vec![(material.clone(), 1.)], DENSITY);
    group.density = fixed(DENSITY);
    let reference = counts::Reference {
        composition: vec![group.clone()],
        temperature_k: 296.,
        t0_us: free(0., -4., 4.),
        flight_path_m: free(25., 24.8, 25.2),
        kernel: counts::CalibrationKernel::Gaussian([
            free(0.7, 0., 4.),
            fixed(0.),
            free(1.8, 0., 10.),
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
    let selected = std::env::var("NEREIDS_FOIL_CASE").unwrap_or_else(|_| "all".into());
    assert!(["all", "beam", "calibration", "transmission"].contains(&selected.as_str()));
    let selected_knots = std::env::var("NEREIDS_FOIL_KNOTS")
        .ok()
        .map(|s| s.parse::<usize>().unwrap());
    assert!(selected_knots.is_none_or(|k| [2, 6, 12, 24, 48].contains(&k)));
    let run = |name| selected == "all" || selected == name;
    let progress = |iteration, statistic, change| {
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
                        let mut params = fit.beam_coefficients;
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
                        if (deviance - reference).abs() > 1e-5
                            || difference > 1e-5
                            || fit.iterations > 30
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
            match counts::calibrate_counts_with_control(
                &data,
                &reference,
                &cfg,
                &calibration_control,
            ) {
                Ok((cal, stats)) => {
                    eprintln!(
                        "calibration {knots} {stats:?} values={:?} bounds={:?} time={:?}",
                        cal.values,
                        cal.active_bounds,
                        start.elapsed()
                    )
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
                time_zero_us: free(0., -4., 4.),
                path_m: free(25., 24.8, 25.2),
                instrument: Instrument::Gaussian([
                    free(0.7, 0., 4.),
                    fixed(0.),
                    free(1.8, 0., 10.),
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
        match calibrate_transmission_with_control(
            &obs,
            &Reference {
                densities: &[DENSITY],
                temperature_k: 296.,
            },
            &config,
            &calibration_control,
        ) {
            Ok((c, s)) => eprintln!("transmission {s:?} values={:?}", c.values),
            Err(e) => failures.push(format!("transmission: {e:?}")),
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

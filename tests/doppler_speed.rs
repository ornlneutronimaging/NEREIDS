#[path = "support/seeded_material.rs"]
mod material;
use nereids_core::units::EnergyScale;
use nereids_counts as counts;
use nereids_physics::{
    doppler,
    resolution::{GaussianParams, Resolution},
    xs::CrossSectionPlan,
};
use nereids_transmission::{
    Instrument, Layout, Normalization,
    Parameter::{Fixed, Free},
    fit::*,
};
use std::{sync::Arc, time::Instant};

fn timed<T>(overruns: &mut Vec<String>, name: &str, seconds: f64, f: impl FnOnce() -> T) -> T {
    let start = Instant::now();
    let value = f();
    let elapsed = start.elapsed().as_secs_f64();
    eprintln!("{name}: {elapsed:.6} s");
    if !cfg!(debug_assertions) && elapsed > seconds {
        overruns.push(format!("{name} {elapsed:.3}/{seconds:.3} s"));
    }
    value
}

#[test]
#[ignore = "slow"]
fn seeded_multilevel_detector_timing() {
    let data = material::seeded_material();
    let edges: Vec<_> = (0..=2773).map(|i| 127.8 + f64::from(i) * 0.16).collect();
    let times: Vec<_> = edges.windows(2).map(|w| w[0].midpoint(w[1])).collect();
    let scale = EnergyScale::nominal(25.);
    let resolution = Resolution::Gaussian(GaussianParams::new(25., 0.12, 0., 0.).unwrap());
    let plan = CrossSectionPlan::new(&data).unwrap();
    let features: Vec<_> = plan
        .features()
        .unwrap()
        .into_iter()
        .map(|(e, w)| (e, w.max(doppler::doppler_width(e, data.awr, 296.).unwrap())))
        .collect();
    let knots: Vec<_> = plan
        .integration_breaks()
        .into_iter()
        .map(|e| scale.tof_us(e))
        .collect();
    let grids = [0, 1].map(|level| {
        let q = resolution
            .detector_quadrature(&edges, &knots, &features, level, 4)
            .unwrap();
        q.source_nodes()
            .iter()
            .map(|t| scale.energy_ev(*t))
            .collect::<Vec<_>>()
    });
    let mut overruns = Vec::new();
    timed(
        &mut overruns,
        "cold table and first convolution",
        5.,
        || doppler::broaden(&plan, &grids[0], 296.).unwrap(),
    );
    for (level, grid) in grids.iter().enumerate() {
        timed(
            &mut overruns,
            &format!("new temperature level {level} ({} nodes)", grid.len()),
            1.,
            || doppler::broaden(&plan, grid, 297.).unwrap(),
        );
    }

    let groups = [vec![(&data, 1.)]];
    let density = 0.00018;
    let layout = Layout {
        density_scales: vec![],
        densities: vec![Fixed(density)],
        temperature_k: Fixed(296.),
        normalization: Normalization {
            reference_ev: 50.,
            coefficients: [Fixed(1.), Fixed(0.), Fixed(0.)],
        },
        background: [Fixed(0.); 5],
        time_zero_us: Fixed(0.),
        path_m: Fixed(25.),
        instrument: Instrument::Gaussian([Fixed(0.12), Fixed(0.), Fixed(0.)]),
    };
    let mut config = TransmissionConfig {
        pre_origin_limit: nereids_physics::resolution::DEFAULT_PRE_ORIGIN_LIMIT,
        groups: &groups,
        layout,
    };
    let y = predict_transmission_at_level(&times, Some(&edges), None, &config, 0).unwrap();
    let errors = vec![0.003; times.len()];
    let observed = TransmissionData {
        times_us: &times,
        bin_edges_us: Some(&edges),
        incident_flux: None,
        transmission: &y,
        sigma: &errors,
        excluded: None,
    };
    let free = |start, lower, upper| Free {
        start,
        lower,
        upper,
    };
    config.layout.densities[0] = free(0.9 * density, 0., 2. * density);
    config.layout.normalization.coefficients[0] = free(1.01, 0.8, 1.2);
    timed(
        &mut overruns,
        "transmission density and normalization",
        2.,
        || fit_transmission(&observed, &config).unwrap(),
    );
    config.layout.temperature_k = free(305., 250., 350.);
    let fit = timed(&mut overruns, "transmission with temperature", 15., || {
        fit_transmission(&observed, &config).unwrap()
    });
    let recovery = |name: &str, value: f64, expected: f64, error: Option<f64>, fraction: f64| {
        let se = error.unwrap();
        eprintln!("{name}: estimate {value}, expected {expected}, standard error {se}");
        assert!(
            se.is_finite() && se > 0. && (value - expected).abs() <= fraction * se,
            "{name}: {value} vs {expected} (SE {se})"
        );
    };
    for p in &fit.parameters {
        let expected = match p.role {
            nereids_transmission::Role::Density(0) => density,
            nereids_transmission::Role::Temperature => 296.,
            nereids_transmission::Role::Normalization(0) => 1.,
            _ => continue,
        };
        recovery(
            &format!("transmission {:?}", p.role),
            p.value,
            expected,
            p.standard_error,
            1e-3,
        );
    }
    config.layout.temperature_k = Fixed(296.);
    config.layout.normalization.coefficients[0] = Fixed(1.);
    config.layout.time_zero_us = free(0.015, -0.3, 0.3);
    config.layout.path_m = free(25.0005, 24.97, 25.03);
    config.layout.instrument =
        Instrument::Gaussian([free(0.125, 0.08, 0.18), Fixed(0.), Fixed(0.)]);
    timed(&mut overruns, "transmission calibration", 60., || {
        calibrate_transmission(
            &observed,
            &Reference {
                densities: &[density],
                temperature_k: 296.,
            },
            &config,
        )
        .unwrap()
    });

    let open = vec![1_000_000; times.len()];
    let sample = y.iter().map(|v| (1e6 * v).round() as u64).collect();
    let observed = counts::CountsData {
        bin_edges_us: edges.into(),
        open,
        sample,
        exposure_ratio: 1.,
        ..Default::default()
    };
    let mut group = counts::CountsGroup::new(vec![(Arc::new(data), 1.)], 0.9 * density);
    let bound = |initial, lower, upper| counts::Parameter {
        initial,
        lower,
        upper,
    };
    let fixed = counts::Parameter::fixed;
    let calibration = counts::Calibration::new(scale, resolution);
    let mut cfg = counts::CountsConfig {
        groups: vec![group.clone()],
        normalization: [bound(1.01, 0.8, 1.2), fixed(0.), fixed(0.)],
        ..counts::CountsConfig::new(fixed(296.))
    };
    timed(
        &mut overruns,
        "counts density and normalization",
        2.,
        || counts::fit_counts(&observed, &calibration, &cfg).unwrap(),
    );
    cfg.temperature = bound(305., 250., 350.);
    let fit = timed(&mut overruns, "counts with temperature", 15., || {
        counts::fit_counts(&observed, &calibration, &cfg).unwrap()
    });
    recovery(
        "counts temperature",
        fit.temperature_k,
        296.,
        fit.temperature_error,
        0.01,
    );
    recovery(
        "counts density",
        fit.densities[0],
        density,
        fit.density_errors[0],
        0.01,
    );
    let amplitude = fit
        .parameter_names
        .iter()
        .position(|name| name == "normalization coefficient 1")
        .unwrap();
    recovery(
        "counts normalization",
        fit.normalization[0],
        1.,
        fit.covariance[amplitude][amplitude].map(f64::sqrt),
        0.01,
    );
    cfg.normalization[0] = fixed(1.);
    group.density = fixed(density);
    let reference = counts::Reference {
        composition: vec![group],
        temperature_k: 296.,
        t0_us: bound(0.015, -0.3, 0.3),
        flight_path_m: bound(25.0005, 24.97, 25.03),
        kernel: counts::CalibrationKernel::Gaussian([
            bound(0.125, 0.08, 0.18),
            fixed(0.),
            fixed(0.),
        ]),
    };
    timed(&mut overruns, "counts calibration", 60., || {
        counts::calibrate_counts(&observed, &reference, &cfg).unwrap()
    });
    assert!(overruns.is_empty(), "timing targets exceeded: {overruns:?}");
}

fn storage_tail(delay: f64, channel: f64) -> f64 {
    let alpha = 0.48 * 300_f64.sqrt() + 0.27;
    let z = 0.1 * channel / 2.;
    let triangular = if z == 0. { 1. } else { (z.sinh() / z).powi(2) };
    0.13 * (alpha / (alpha - 0.1)).powi(3)
        * (-0.1 * delay).exp()
        * (-(-0.016_f64).exp_m1() / 0.016)
        * triangular
}

#[test]
#[ignore = "slow"]
fn moderator_window_calibration() {
    use nereids_physics::resolution::{Moderator, ikeda_carpenter::SynthesisGrid};
    use nereids_transmission::Parameter;
    let material = Arc::new(material::seeded_material());
    let density = 0.00018;
    let groups = [vec![(material.as_ref(), 1.)]];
    let scale = EnergyScale::nominal(25.);
    let plan = CrossSectionPlan::new(&material).unwrap();
    let knots: Vec<_> = plan
        .integration_breaks()
        .into_iter()
        .map(|e| scale.tof_us(e))
        .collect();
    let features: Vec<_> = plan
        .features()
        .unwrap()
        .into_iter()
        .map(|(e, w)| {
            (
                e,
                w.max(doppler::doppler_width(e, material.awr, 296.).unwrap()),
            )
        })
        .collect();
    let grid = SynthesisGrid {
        e_min_ev: 5.,
        e_max_ev: 300.,
        n_energies: 32,
        n_tau: 129,
    };
    let mut failures = vec![];
    let mut overruns = vec![];
    let all: Vec<_> = (0..=2773).map(|i| 127.8 + 0.16 * f64::from(i)).collect();
    for (size, channel) in [(1974, 0.), (2773, 0.), (2773, 0.1)] {
        let truth = [0.48, 0.27, 0.1, 0.13, 0., channel];
        let resolver = Moderator::new(grid.clone(), truth);
        let resolution = resolver.resolution(&truth, 25.).unwrap();

        let edges = &all[2773 - size..];
        if size == 2773 {
            let delay = edges[0] - scale.tof_us(2500.);
            let start = scale.light_time_us() + delay;
            let early = resolution
                .detector_window(&[start, start + 0.16], 1e-6)
                .unwrap_err();
            let expected = storage_tail(delay, channel);
            assert!(
                matches!(early, nereids_physics::resolution::ResolutionError::PreOrigin { fraction, .. }
                if (fraction / expected - 1.).abs() < 1e-10),
                "{early}"
            );
        }
        let times: Vec<_> = edges.windows(2).map(|w| w[0].midpoint(w[1])).collect();
        let q = timed(
            &mut overruns,
            &format!("{size} detector build, channel {channel} us"),
            1.,
            || {
                resolution
                    .detector_quadrature_with_limit(edges, &knots, &features, 0, 4, 1e-6)
                    .unwrap()
            },
        );
        let open = q
            .integrate(&vec![1e6 / 0.16; q.grid.nodes().len()])
            .unwrap();
        let layout = Layout {
            density_scales: vec![],
            densities: vec![Fixed(density)],
            temperature_k: Fixed(296.),
            normalization: Normalization {
                reference_ev: 50.,
                coefficients: [Fixed(1.), Fixed(0.), Fixed(0.)],
            },
            background: [Fixed(0.); 5],
            time_zero_us: Fixed(0.),
            path_m: Fixed(25.),
            instrument: Instrument::Fixed(resolution.clone()),
        };
        let mut config = TransmissionConfig {
            groups: &groups,
            layout,
            pre_origin_limit: 1e-6,
        };
        let y = predict_transmission_at_level(&times, Some(edges), None, &config, 0).unwrap();
        let err = vec![0.003; size];
        if size == 2773 && channel == 0. {
            for fraction in [0., 7e-11, truth[3]] {
                let mut costs = [0.; 2];
                for (i, cost) in costs.iter_mut().enumerate() {
                    let mut shape = truth;
                    shape[3] = fraction + i as f64 * 1e-12;
                    config.layout.instrument =
                        Instrument::Fixed(resolver.resolution(&shape, 25.).unwrap());
                    let predicted =
                        predict_transmission_at_level(&times, Some(edges), None, &config, 0)
                            .unwrap();
                    *cost = predicted
                        .iter()
                        .zip(&y)
                        .zip(&err)
                        .map(|((a, b), sigma)| ((a - b) / sigma).powi(2))
                        .sum::<f64>();
                }
                let relative = (costs[1] - costs[0]).abs() / (1. + costs[0]);
                eprintln!(
                    "full window R={fraction:.3e}, chi-square {costs:?}, relative change {relative:.4e}"
                );
                if relative >= 1e-8 {
                    failures.push(format!(
                        "R={fraction}: relative objective change {relative}"
                    ));
                }
            }
        }
        let observed = TransmissionData {
            times_us: &times,
            bin_edges_us: Some(edges),
            incident_flux: None,
            transmission: &y,
            sigma: &err,
            excluded: None,
        };
        let data = counts::CountsData {
            sample: open
                .iter()
                .zip(&y)
                .map(|(o, t)| (o * t).round() as u64)
                .collect(),
            open: open.iter().map(|o| o.round() as u64).collect(),
            bin_edges_us: edges.into(),
            exposure_ratio: 1.,
            ..Default::default()
        };
        let cfg = counts::CountsConfig {
            groups: vec![counts::CountsGroup {
                density_scale: 1.,
                members: vec![(material.clone(), 1.)],
                density: counts::Parameter::fixed(density),
            }],
            ..counts::CountsConfig::new(counts::Parameter::fixed(293.6))
        };
        let free = |start, lower, upper| Free {
            start,
            lower,
            upper,
        };
        let count_parameter = |p| match p {
            Fixed(x) => counts::Parameter::fixed(x),
            Free {
                start,
                lower,
                upper,
            } => counts::Parameter {
                initial: start,
                lower,
                upper,
            },
        };
        if size == 2773 && channel == 0. {
            let mut slow = truth;
            slow[2] = 0.098;
            let generator = counts::CountsConfig {
                temperature: counts::Parameter::fixed(296.),
                ..cfg.clone()
            };
            let means = counts::predict_counts_at_level(
                &data,
                &counts::Calibration::new(scale, resolver.resolution(&slow, 25.).unwrap()),
                &generator,
                &vec![1e6; size],
                0,
            )
            .unwrap();
            let counts_at = |arm: &[f64]| arm.iter().map(|x| x.round() as u64).collect();
            let observed = counts::CountsData {
                open: counts_at(&means[..size]),
                sample: counts_at(&means[size..]),
                ..data.clone()
            };
            let mut shape = truth.map(Fixed);
            shape[2] = free(0.15, 0.08, 0.2);
            let reference = counts::Reference {
                composition: cfg.groups.clone(),
                temperature_k: 296.,
                t0_us: counts::Parameter::fixed(0.),
                flight_path_m: counts::Parameter::fixed(25.),
                kernel: counts::CalibrationKernel::Moderator(Moderator::new(
                    grid.clone(),
                    shape.map(count_parameter),
                )),
            };
            let boundary = counts::CountsConfig {
                pre_origin_limit: resolution
                    .detector_window(edges, 1e-6)
                    .unwrap()
                    .max_pre_origin_fraction
                    * (1. + 1e-6),
                ..cfg.clone()
            };
            let iterations = std::cell::Cell::new(0);
            let control = counts::FitControl {
                progress: &|i, _, _| {
                    iterations.set(i);
                    false
                },
                ..counts::FitControl::new(12)
            };
            let fit =
                counts::calibrate_counts_with_control(&observed, &reference, &boundary, &control);
            eprintln!(
                "Storage rate from 0.15 µs⁻¹, pre-origin stop after {} iterations",
                iterations.get()
            );
            if !matches!(fit, Err(counts::CountsError::PreOriginLimit(_))) {
                failures.push(format!(
                    "Expected a binding pre-origin limit within 12 iterations, got {:?}",
                    fit.err()
                ));
            }
            let prompt = [0.48, 0.27, 0.1, 0., 0., 0.];
            let pulse = resolver.resolution(&prompt, 25.).unwrap();
            let means = counts::predict_counts_at_level(
                &data,
                &counts::Calibration::new(scale, pulse),
                &generator,
                &vec![1e6; size],
                0,
            )
            .unwrap();
            let observed = counts::CountsData {
                open: counts_at(&means[..size]),
                sample: counts_at(&means[size..]),
                ..data.clone()
            };
            for free_path in [false, true] {
                let mut shape = prompt.map(Fixed);
                let path = if free_path {
                    free(25.003, 24.97, 25.03)
                } else {
                    shape[0] = free(1.05 * prompt[0], 0.2, 0.8);
                    Fixed(25.)
                };
                let reference = counts::Reference {
                    composition: cfg.groups.clone(),
                    temperature_k: 296.,
                    t0_us: counts::Parameter::fixed(0.),
                    flight_path_m: count_parameter(path),
                    kernel: counts::CalibrationKernel::Moderator(Moderator::new(
                        grid.clone(),
                        shape.map(count_parameter),
                    )),
                };
                let name = if free_path {
                    "flight path"
                } else {
                    "alpha slope"
                };
                match counts::calibrate_counts(&observed, &reference, &cfg) {
                    Ok((cal, stats)) => {
                        let expected = if free_path { 25. } else { prompt[0] };
                        if stats.max_pre_origin_fraction > cfg.pre_origin_limit
                            || (cal.values[0] - expected).abs() > 0.001
                        {
                            failures.push(format!(
                                "prompt {name} recovered {} with omission {}",
                                cal.values[0], stats.max_pre_origin_fraction
                            ));
                        }
                    }
                    Err(e) => failures.push(format!("prompt {name} recovery failed. {e}")),
                }
            }
        }
        config.layout.time_zero_us = free(0.015, -0.3, 0.3);
        config.layout.path_m = free(25.0005, 24.97, 25.03);
        let stages = if channel > 0. {
            &[(3, 30.), (4, 90.)][..]
        } else if size == 2773 {
            &[(0, 10.), (1, 30.), (2, 90.), (5, 180.)][..]
        } else {
            &[(0, 10.), (1, 30.), (2, 90.)][..]
        };
        for &(stage, limit) in stages {
            let mut shape: [Parameter; 6] = truth.map(Fixed);
            if (1..=2).contains(&stage) {
                shape[0] = free(0.47, 0.2, 0.8);
                shape[1] = free(0.28, 0.01, 0.6);
            }
            if stage == 2 {
                shape[3] = free(0., 0., 0.3);
            }
            if stage == 4 {
                shape[5] = free(0.12, 0., 0.25);
            }
            if stage == 5 {
                shape[3] = free(0., 0., 1.);
                shape[4] = free(0.2, 0., 2.);
            }
            let trans = Moderator::new(grid.clone(), shape);
            let counts = Moderator::new(grid.clone(), shape.map(count_parameter));
            config.layout.instrument = Instrument::Moderator(trans.clone());
            let reference = counts::Reference {
                composition: cfg.groups.clone(),
                temperature_k: 296.,
                t0_us: count_parameter(config.layout.time_zero_us),
                flight_path_m: count_parameter(config.layout.path_m),
                kernel: counts::CalibrationKernel::Moderator(counts.clone()),
            };
            for path in ["transmission", "counts"] {
                let name = format!("{path} {size} bins, stage {stage}");
                let fit = timed(&mut overruns, &name, limit, || {
                    if path == "counts" {
                        counts::calibrate_counts(&data, &reference, &cfg).map_err(|e| e.to_string())
                    } else {
                        calibrate_transmission(
                            &observed,
                            &Reference {
                                densities: &[density],
                                temperature_k: 296.,
                            },
                            &config,
                        )
                        .map_err(|e| format!("{e:?}"))
                    }
                });
                let builds = if path == "counts" {
                    counts.synthesis_count()
                } else {
                    trans.synthesis_count()
                };
                match fit {
                    Ok((cal, stats)) => {
                        eprintln!(
                            "{name}: {} iterations, {builds} pulse builds, pre-origin {:.8e}",
                            stats.iterations, stats.max_pre_origin_fraction
                        );
                        if (stage == 0 || stage == 3) && builds != 1 {
                            failures
                                .push(format!("{name}: expected one pulse build, got {builds}"));
                        }
                        let Resolution::IkedaCarpenter(ic) = &cal.resolution else {
                            failures.push(format!("{name}: calibration lost its moderator shape"));
                            continue;
                        };
                        let fraction = ic.params().r.eval(50.);
                        let geometry = cal.energy_scale;
                        eprintln!("{name}: geometry {geometry:?}, shape {:?}", ic.params());
                        if ic.params().burst_sigma_us.unwrap_or(0.) >= 0.005
                            || (ic.params().channel_fwhm_us.unwrap_or(0.) - channel).abs() >= 0.005
                            || (fraction - truth[3]).abs() >= 0.005
                            || (geometry.flight_path_m - 25.).abs() >= 0.01
                        {
                            failures
                                .push(format!("{name}: recovery at {geometry:?}, R={fraction}"));
                        }
                    }
                    Err(e) => failures.push(format!("{name}: {e}")),
                }
            }
            if stage == 2 {
                let mut cfg = cfg.clone();
                let mut reference = reference.clone();
                let mut data = data.clone();
                if size == 1974 {
                    let bound = |initial, lower, upper| counts::Parameter {
                        initial,
                        lower,
                        upper,
                    };
                    let mut generator = cfg.clone();
                    generator.temperature = counts::Parameter::fixed(296.);
                    let calibration = counts::Calibration::new(scale, resolution.clone());
                    let open: Vec<_> = (0..size)
                        .map(|i| 1e6 * (1. + 0.4 * (i as f64 * 0.01).sin()))
                        .collect();
                    let means =
                        counts::predict_counts_at_level(&data, &calibration, &generator, &open, 0)
                            .unwrap();
                    data.open = means[..size].iter().map(|x| x.round() as u64).collect();
                    data.sample = means[size..].iter().map(|x| x.round() as u64).collect();
                    cfg.normalization[0] = bound(1., 0.5, 1.5);
                    reference.t0_us = bound(0.872, -5., 5.);
                    reference.flight_path_m = bound(25.052, 24., 26.);
                    let fixed = counts::Parameter::fixed;
                    reference.kernel = counts::CalibrationKernel::Moderator(Moderator::new(
                        grid.clone(),
                        [
                            bound(0.3, 0.01, 3.),
                            bound(0.1, 0., 3.),
                            fixed(0.1),
                            bound(0., 0., 1.),
                            fixed(0.),
                            fixed(0.),
                        ],
                    ));
                }
                let limits = if size == 1974 {
                    [(true, 10.5), (false, 11.)]
                } else {
                    [(true, 28.), (false, 28.25)]
                };
                for (uniform, seconds) in limits {
                    cfg.uniform_flux = uniform;
                    let name = format!("counts {size} bins, uniform flux {uniform}");
                    let started = Instant::now();
                    let first = std::cell::OnceCell::new();
                    let last = std::cell::Cell::new(0.);
                    let control = counts::FitControl {
                        relative_weights: false,
                        threads: None,
                        max_iterations: cfg.max_iterations,
                        progress: &|_, _, _| {
                            let elapsed = started.elapsed().as_secs_f64();
                            first.get_or_init(|| elapsed);
                            last.set(elapsed);
                            false
                        },
                    };
                    #[allow(
                        clippy::result_large_err,
                        reason = "Time the counts solver without converting its public error"
                    )]
                    let fit = timed(&mut overruns, &name, seconds, || {
                        counts::calibrate_counts_with_control(&data, &reference, &cfg, &control)
                    });
                    let setup = first.get().copied().unwrap_or_default();
                    eprintln!(
                        "{name}, setup {setup:.6} s, iterations {:.6} s, finish {:.6} s",
                        last.get() - setup,
                        started.elapsed().as_secs_f64() - last.get()
                    );
                    match fit {
                        Ok((cal, stats)) => {
                            let Resolution::IkedaCarpenter(ic) = &cal.resolution else {
                                panic!("counts calibration lost its moderator shape")
                            };
                            let fraction = ic.params().r.eval(50.);
                            eprintln!(
                                "{name}: {:.6} s, {} iterations, R={fraction:.8}, max omission {:.8e}",
                                started.elapsed().as_secs_f64(),
                                stats.iterations,
                                stats.max_pre_origin_fraction
                            );
                            if (fraction - truth[3]).abs() >= 0.005
                                || (cal.energy_scale.flight_path_m - 25.).abs() >= 0.01
                            {
                                failures.push(format!(
                                    "{name}, recovery: R={fraction}, path {} m",
                                    cal.energy_scale.flight_path_m
                                ));
                            }
                        }
                        Err(e) => failures.push(format!("{name}: {e}")),
                    }
                }
            }
        }
    }
    assert!(
        failures.is_empty() && overruns.is_empty(),
        "calibration failures {failures:?}, timing overruns {overruns:?}"
    );
}

use nereids_core::{types::Isotope, units::EnergyScale};
use nereids_counts as counts;
use nereids_endf::resonance::{
    LGroup, Resonance, ResonanceData, ResonanceFormalism, ResonanceRange,
};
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
    let awr = 179.4;
    let mut resonances = Vec::new();
    let mut seed = 0x6d38_e7b5_14ac_e910_u64;
    let mut random = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 11) as f64 / (1_u64 << 53) as f64
    };
    let mut centre = 4.;
    for _ in 0..400 {
        let gg = 0.045 + 0.01 * random();
        let gn = 0.004 + 0.014 * random();
        resonances.push(Resonance {
            energy: centre,
            j: 0.5,
            gn,
            gg,
            gfa: 0.,
            gfb: 0.,
        });
        centre += 2. + 4. * random();
    }
    let data = ResonanceData {
        isotope: Isotope::new(73, 181).unwrap(),
        za: 73181,
        awr,
        smooth: Default::default(),
        ranges: vec![ResonanceRange {
            energy_low: 1e-5,
            energy_high: 2500.,
            resolved: true,
            formalism: ResonanceFormalism::ReichMoore,
            target_spin: 0.,
            scattering_radius: 7.64,
            naps: 1,
            ap_table: None,
            rml: None,
            urr: None,
            r_external: vec![],
            l_groups: vec![LGroup {
                l: 0,
                awr,
                apl: 7.64,
                qx: 0.,
                lrx: 0,
                resonances,
            }],
        }],
    };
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
        groups: &groups,
        layout,
    };
    let y = predict_sampled_transmission(&times, Some(&edges), None, &config).unwrap();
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
        beam: counts::Beam::FixedShape(vec![(1e6_f64 / 0.16).ln(); 4]),
        temperature: fixed(296.),
        normalization: [bound(1.01, 0.8, 1.2), fixed(0.), fixed(0.)],
        ..Default::default()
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
    recovery(
        "counts normalization",
        fit.normalization[0],
        1.,
        fit.covariance[3][3].map(f64::sqrt),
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

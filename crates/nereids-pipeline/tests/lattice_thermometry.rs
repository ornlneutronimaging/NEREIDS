//! Independent count fixture through cold pulse calibration, JSON and a heated fit.
use nereids_endf::{parser::parse_endf_file2, retrieval::EndfLibrary};
use nereids_physics::{ikeda_carpenter::DEFAULT_N_TAU, lattice_doppler::PhononSpectrum};
use nereids_pipeline::{
    counts_fit::{CountsFit, Material, Measurement, NO_TIME_BACKGROUND, Region, Value, fit_counts},
    open_beam::{Calibration, Pulse},
    pulse_calibration::{Provenance, PulseCalibration},
};
use serde::Deserialize;
use sha2::{Digest, Sha256};

#[derive(Deserialize)]
struct Fixture {
    endf_sha256: String,
    generators_sha256: std::collections::BTreeMap<String, String>,
    edges_us: Vec<f64>,
    open: Vec<f64>,
    density_per_barn: f64,
    alpha_per_us: f64,
    beta_per_us: f64,
    storage: f64,
    flight_path_m: f64,
    debye_k: f64,
    runs: Vec<Run>,
}
#[derive(Deserialize)]
struct Run {
    temperature_k: f64,
    levels: Vec<Level>,
}
#[derive(Deserialize)]
struct Level {
    refinement: usize,
    sample: Vec<f64>,
}

impl Fixture {
    fn measurement(&self, run: usize, level: usize, temperature: Value) -> Measurement {
        // Separate synthetic specimens have equal nominal density. Acquisitions
        // and density measurements are independent. No random draws are used.
        let data = parse_endf_file2(include_str!(
            "../../../tests/data/sammy-ta181/Ta-181-mf2.endf"
        ))
        .expect("Ta-181");
        Measurement {
            time_edges_us: self.edges_us.clone(),
            charge_ratio: 1.0,
            normalization: Value::Known(1.0),
            time_background: NO_TIME_BACKGROUND,
            room_background: None,
            spread: None,
            environment_scatter: None,
            filter: None,
            regions: vec![Region {
                open_counts: self.open.iter().map(|x| x.round()).collect(),
                sample_counts: self.runs[run].levels[level]
                    .sample
                    .iter()
                    .map(|x| x.round())
                    .collect(),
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
                    isotopes: vec![(
                        data,
                        Value::Measured {
                            value: self.density_per_barn,
                            sd: 0.001 * self.density_per_barn,
                        },
                    )],
                    temperature_k: temperature,
                    thickness_variance: Value::Known(0.0),
                    library: EndfLibrary::EndfB8_1,
                    excluded_ranges: vec![],
                    covariances: vec![],
                    lattice: Some(PhononSpectrum::debye(self.debye_k, 400).expect("spectrum")),
                }),
            }],
        }
    }
    fn calibration_start(&self) -> Calibration {
        Calibration {
            t0_us: Value::Known(0.0),
            flight_path_m: Value::Known(self.flight_path_m),
            pulse: Pulse {
                alpha: [Value::Known(0.0), Value::Fitted(0.8 * self.alpha_per_us)],
                beta: [Value::Known(0.0), Value::Known(self.beta_per_us)],
                exponents: [Value::Known(0.5); 2],
                r: Value::Fitted(1.2 * self.storage),
                fwhm_squared_us2: Value::Known(0.0),
                r_high: None,
                detector_tail: None,
                energy_span_ev: (0.3, 1000.0),
                n_tau: DEFAULT_N_TAU,
                line_span_ev: None,
                prior: None,
            },
        }
    }
}

fn temperature(fit: &CountsFit) -> f64 {
    assert!(fit.converged, "{:?}", fit.unconverged);
    fit.regions[0].temperature_k.expect("temperature")
}

#[test]
fn an_independent_lattice_calibration_reads_a_heated_sample() {
    let fixture: Fixture = serde_json::from_str(include_str!(
        "../../../tests/data/sammy-ta181/lattice_chain_reference.json"
    ))
    .expect("fixture");
    let digest = |text: &str| -> String {
        Sha256::digest(text.as_bytes())
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    };
    assert_eq!(
        fixture.endf_sha256,
        digest(include_str!(
            "../../../tests/data/sammy-ta181/Ta-181-mf2.endf"
        ))
    );
    let generators = [
        (
            "lattice_chain_reference.py",
            include_str!("../../../tests/data/sammy-ta181/lattice_chain_reference.py"),
        ),
        (
            "lattice_reference.py",
            include_str!("../../../tests/data/sammy-ta181/lattice_reference.py"),
        ),
        (
            "counts_reference.py",
            include_str!("../../../tests/data/sammy-ta181/counts_reference.py"),
        ),
        (
            "generate.py",
            include_str!("../../../tests/data/sammy-ta181/generate.py"),
        ),
    ];
    assert_eq!(fixture.generators_sha256.len(), generators.len());
    for (name, source) in generators {
        assert_eq!(
            fixture.generators_sha256[name],
            digest(source),
            "regenerate the fixture when {name} changes"
        );
    }
    assert_eq!(fixture.runs.len(), 2);
    for run in &fixture.runs {
        assert_eq!(
            run.levels
                .iter()
                .map(|level| level.refinement)
                .collect::<Vec<_>>(),
            [1, 2]
        );
    }
    let cold = fixture.runs[0].temperature_k;
    let hot = fixture.runs[1].temperature_k;
    let mut estimates = Vec::new();
    for level in 0..2 {
        let m = fixture.measurement(
            0,
            level,
            Value::Measured {
                value: cold,
                sd: 0.1,
            },
        );
        let (calibrated, cold_fit) = PulseCalibration::new(
            &m,
            &fixture.calibration_start(),
            Provenance {
                foil: "independent-lattice-cold".into(),
                open: "cold-open".into(),
                sample: "cold-sample".into(),
            },
        )
        .expect("calibration");
        assert!((temperature(&cold_fit) - cold).abs() < 0.5);
        let json = calibrated.to_json();
        let restored = PulseCalibration::from_json(&json).expect("calibration JSON");
        assert_eq!(
            restored.to_json(),
            json,
            "preserve the full calibration covariance and material"
        );
        let file: serde_json::Value = serde_json::from_str(&json).expect("JSON");
        assert_eq!(file["rank"], 2, "alpha and storage have a joint prior");
        let cross = file["covariance"][0][1]
            .as_f64()
            .expect("off-diagonal covariance");
        assert!(cross.is_finite() && cross != 0.0);
        // The joint squared distance d^T C^-1 d tests recovery of the generating
        // pulse. It is a numerical consistency check on noise-free expectations.
        let number = |v: &serde_json::Value| v.as_f64().expect("number");
        let da = number(&file["mean"][0]) - fixture.alpha_per_us;
        let dr = number(&file["mean"][1]) - fixture.storage;
        let va = number(&file["covariance"][0][0]);
        let vr = number(&file["covariance"][1][1]);
        let determinant = va * vr - cross * cross;
        assert!(determinant > 0.0);
        let distance = (vr * da * da - 2.0 * cross * da * dr + va * dr * dr) / determinant;
        eprintln!("lattice calibration level {level}: pulse squared distance {distance}");
        assert!(distance.is_finite() && (0.0..=1.0).contains(&distance));
        let mut calibration = restored.calibration();
        assert!(calibration.pulse.prior.is_some());
        // This controlled fixture supplies exact clock geometry independently.
        calibration.t0_us = Value::Known(0.0);
        calibration.flight_path_m = Value::Known(fixture.flight_path_m);
        let mut starts = Vec::new();
        for factor in [0.8, 1.2] {
            let m = fixture.measurement(1, level, Value::Fitted(factor * hot));
            let fit = fit_counts(&m, &calibration).expect("heated fit");
            let fitted = temperature(&fit);
            // Measured density is first; temperature is second in the covariance.
            let sigma = fit
                .covariance
                .as_ref()
                .expect("covariance")
                .get(1, 1)
                .sqrt();
            eprintln!(
                "lattice chain level {level}, start {} K: cold {} K, hot {fitted} K, sigma {sigma} K, alpha {}, R {}",
                factor * hot,
                temperature(&cold_fit),
                fit.alpha[1],
                fit.r
            );
            assert!(sigma.is_finite() && sigma > 0.0);
            if level == 1 && factor == 0.8 {
                // Fixing the calibrated pulse discards its uncertainty. Removing
                // its prior discards its information. Both are diagnostic controls.
                let mut pinned = calibration.clone();
                pinned.pulse.prior = None;
                pinned.pulse.alpha[1] = Value::Known(cold_fit.alpha[1]);
                pinned.pulse.r = Value::Known(cold_fit.r);
                let fixed_fit = fit_counts(&m, &pinned).expect("fixed-pulse control");
                temperature(&fixed_fit);
                let fixed_sigma = fixed_fit
                    .covariance
                    .as_ref()
                    .expect("covariance")
                    .get(1, 1)
                    .sqrt();
                let mut uncalibrated = calibration.clone();
                uncalibrated.pulse.prior = None;
                let free_fit = fit_counts(&m, &uncalibrated).expect("free-pulse control");
                temperature(&free_fit);
                let free_sigma = free_fit
                    .covariance
                    .as_ref()
                    .expect("covariance")
                    .get(1, 1)
                    .sqrt();
                eprintln!(
                    "temperature sigma: pinned {fixed_sigma}, calibrated {sigma}, free {free_sigma} K"
                );
                assert!(
                    fixed_sigma < sigma && sigma < free_sigma,
                    "calibration must retain both pulse uncertainty and information"
                );
            }
            assert!(
                (fitted - hot).abs() < 0.5,
                "hot temperature bias {} K",
                fitted - hot
            );
            starts.push(fitted);
        }
        assert!((starts[0] - starts[1]).abs() < 0.05, "start dependence");
        estimates.push(starts[0]);
    }
    assert!(
        (estimates[0] - estimates[1]).abs() < 0.05,
        "reference refinement moves the calibrated temperature by {} K",
        estimates[0] - estimates[1]
    );
}

#[derive(Deserialize)]
struct FirstHitFixture {
    source_sha256: String,
    generator_sha256: String,
    triggers: u64,
    shutter_bins: usize,
    density_measurement: f64,
    open: Vec<f64>,
    sample: Vec<f64>,
}

#[test]
fn exact_first_hit_likelihood_recovers_temperature_across_bin_widths() {
    use nereids_pipeline::first_hit::{FirstHit, Shutter};
    let source = include_str!("../../../tests/data/sammy-ta181/lattice_chain_reference.json");
    let fixture: Fixture = serde_json::from_str(source).unwrap();
    let raw: FirstHitFixture = serde_json::from_str(include_str!(
        "../../../tests/data/sammy-ta181/first_hit_reference.json"
    ))
    .unwrap();
    let digest = |text: &str| -> String {
        Sha256::digest(text.as_bytes())
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    };
    assert_eq!(raw.source_sha256, digest(source));
    assert_eq!(
        raw.generator_sha256,
        digest(include_str!(
            "../../../tests/data/sammy-ta181/first_hit_reference.py"
        ))
    );
    let truth = fixture.runs[1].temperature_k;
    let mut calibration = fixture.calibration_start();
    calibration.pulse.alpha[1] = Value::Known(fixture.alpha_per_us);
    calibration.pulse.r = Value::Known(fixture.storage);
    let shutters: Vec<_> = (0..raw.open.len())
        .step_by(raw.shutter_bins)
        .map(|lo| Shutter {
            start_us: fixture.edges_us[lo],
            end_us: fixture.edges_us[lo + raw.shutter_bins],
            triggers: raw.triggers,
        })
        .collect();
    for merge in [1, 2, 4] {
        let mut estimates = Vec::new();
        for exact in [false, true] {
            for start in [0.8, 1.2] {
                let mut m = fixture.measurement(1, 1, Value::Fitted(start * truth));
                m.time_edges_us = fixture.edges_us.iter().step_by(merge).copied().collect();
                let region = &mut m.regions[0];
                region.material.as_mut().unwrap().isotopes[0].1 = Value::Measured {
                    value: raw.density_measurement,
                    sd: 0.001 * fixture.density_per_barn,
                };
                region.open_counts = raw
                    .open
                    .chunks_exact(merge)
                    .map(|c| c.iter().sum())
                    .collect();
                region.sample_counts = raw
                    .sample
                    .chunks_exact(merge)
                    .map(|c| c.iter().sum())
                    .collect();
                if exact {
                    region.first_hit = std::array::from_fn(|_| {
                        Some(FirstHit {
                            shutters: shutters.clone(),
                            preceding_counts: None,
                        })
                    });
                } else {
                    // The pre-fix observation law: Poisson with measured survival
                    // only. It loses the within-bin first-arrival probability.
                    let live = |counts: &[f64]| {
                        counts
                            .chunks_exact(raw.shutter_bins / merge)
                            .flat_map(|shutter| {
                                let mut risk = raw.triggers as f64;
                                shutter.iter().map(move |c| {
                                    let live = risk / raw.triggers as f64;
                                    risk -= c;
                                    live
                                })
                            })
                            .collect()
                    };
                    region.open_live = Some(live(&region.open_counts));
                    region.sample_live = Some(live(&region.sample_counts));
                }
                let fit = fit_counts(&m, &calibration).unwrap();
                let estimate = temperature(&fit);
                eprintln!(
                    "merge={merge}, exact={exact}, start={start}, error={} K",
                    estimate - truth
                );
                if exact {
                    // Fixed ceilings detect changes in this frozen synthetic case; they
                    // are not experimental accuracy claims or covariance-based limits.
                    assert!((estimate - truth).abs() < 0.5, "{} K", estimate - truth);
                    assert_eq!(fit.regions[0].overdispersion, [None, None]);
                    let r = &fit.regions[0];
                    let deviance: f64 = (0..2)
                        .map(|run| {
                            r.observations[run]
                                .iter()
                                .zip(&r.arrivals[run])
                                .map(|(o, &mu)| o.half_deviance(mu))
                                .sum::<f64>()
                        })
                        .sum();
                    assert!((deviance - fit.deviance).abs() < 1e-8);
                    assert!(
                        fit.covariance
                            .as_ref()
                            .unwrap()
                            .data
                            .iter()
                            .all(|x| x.is_finite())
                    );
                    estimates.push(estimate);
                } else {
                    assert!(
                        estimate - truth < -1.0,
                        "the old law must reproduce the temperature failure"
                    );
                }
            }
        }
        assert!((estimates[0] - estimates[1]).abs() < 0.05);
    }
}

use super::*;
use crate::{CountsGroup, FitControl};
use nereids_core::records::JointReport;
use std::io::BufRead;
use std::sync::Arc;

type Draw = (bool, String, bool, Vec<Vec<u64>>, Vec<Vec<u64>>);

fn evaluate(
    line: &str,
    mut group: CountsGroup,
    cal: &Calibration,
) -> Result<JointReport, solve::Stop> {
    use Role::*;
    let (saturated, mode, slopes, sample, open): Draw = serde_json::from_str(line).unwrap();
    assert_eq!(sample.len(), open.len());
    let pixels: Vec<_> = sample
        .into_iter()
        .zip(open)
        .map(|(sample, open)| {
            Some(CountsData {
                bin_edges_us: (0..=64).map(|i| 99.05 + 0.1 * i as f64).collect(),
                exposure_ratio: 6.,
                sample,
                open,
                ..Default::default()
            })
        })
        .collect();
    let free = |initial, lower, upper| Parameter {
        initial,
        lower,
        upper,
    };
    let control = mode == "control";
    assert!(matches!(mode.as_str(), "D" | "E" | "T" | "control"));
    group.density = free(if saturated { 0.001 } else { 0.00035 }, 0., f64::INFINITY);
    if saturated {
        Arc::make_mut(&mut group.members[0].0).ranges[0].l_groups[0].resonances[0].gg = 0.45;
    }
    let mut cfg = CountsConfig::new(if control {
        Parameter::fixed(293.6)
    } else {
        free(if mode == "T" { 300. } else { 293.6 }, 1., f64::INFINITY)
    });
    cfg.groups = vec![group];
    cfg.reference_energy_ev = Some(50.);
    cfg.uniform_flux = true;
    let mut roles = [Fixed; 10];
    roles[0] = Pixel;
    cfg.normalization[0] = free(1.02, 0.5, 1.5);
    roles[2] = if mode == "E" { Pixel } else { Shared };
    if !control {
        roles[1] = if mode == "T" { Pixel } else { Shared };
    }
    for (i, x) in [(1, 0.02), (2, -0.02)] {
        cfg.normalization[i] = if !slopes {
            Parameter::fixed(x)
        } else {
            roles[2 + i] = Shared;
            free(x, -0.05, 0.05)
        };
    }
    if saturated {
        roles[5] = Shared;
        cfg.background[0] = free(0.01, 0., f64::INFINITY);
    }
    let fit = if mode == "T" {
        grid::report::assemble
    } else {
        grid::report::fit
    };
    fit(
        &pixels,
        &cfg,
        cal,
        &roles,
        &FitControl::new(cfg.max_iterations),
    )
}

pub(crate) fn check_coverage(group: CountsGroup, cal: Calibration) {
    if let Some(path) = std::env::var_os("NEREIDS_JOINT_DRAWS") {
        let input = std::fs::File::open(path).unwrap();
        for row in std::io::BufReader::new(input).lines() {
            let start = std::time::Instant::now();
            let mut value = match evaluate(&row.unwrap(), group.clone(), &cal) {
                Ok(report) => serde_json::to_value(&report).unwrap(),
                Err(stop) => serde_json::json!({"failure":format!("{:?}", stop.reason),
                    "iterations":stop.iterations,"pixel":stop.pixel,"excluded":stop.excluded}),
            };
            value["elapsed"] = start.elapsed().as_secs_f64().into();
            println!("joint-draw {value}");
        }
    }
    let mut one = 0;
    let mut two = 0;
    let mut bias = 0.;
    let mut n = 0;
    let mut weak = 0;
    for input in include_str!("coverage.jsonl").lines() {
        let (truth, sample, open): (Vec<f64>, serde_json::Value, serde_json::Value) =
            serde_json::from_str(input).unwrap();
        for slopes in [true, false] {
            let draw = serde_json::json!([false, "control", slopes, sample, open]);
            let r = evaluate(&draw.to_string(), group.clone(), &cal).unwrap();
            assert_eq!(r.termination, nereids_core::records::JointStop::Stationary);
            assert_eq!(r.bounds_changed, Some(false));
            r.validate().unwrap();
            assert_eq!(r.shared_pixel_count, 8);
            if slopes {
                weak += usize::from(r.conditional());
                assert!(!r.data_do_not_determine.is_empty());
                assert_eq!(r.local_error(0, 0).unwrap().1, r.conditional());
                continue;
            }
            assert!(!r.conditional());
            assert!(r.data_do_not_determine.is_empty());
            for (i, target) in truth.iter().enumerate() {
                let (error, conditional) = r.local_error(i, 0).unwrap();
                assert!(!conditional);
                let z = (r.parameters(i).unwrap()[0] - target) / error;
                bias += z;
                one += usize::from(z.abs() <= 1.);
                two += usize::from(z.abs() <= 2.);
                n += 1;
            }
        }
    }
    assert!(weak >= 12);
    assert_eq!(n, 128);
    assert!((64..=110).contains(&one) && two >= 109, "{one} {two}");
    assert!((bias / 128.).abs() < 0.4, "{bias}");
}

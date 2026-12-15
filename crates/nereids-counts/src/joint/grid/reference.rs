use super::*;
use crate::CountsGroup;
use serde_json::{Value, from_value};

pub(crate) fn check_reference(
    group: CountsGroup,
    cal: Calibration,
    cases: &str,
    nodes: usize,
    tolerance: f64,
    min_level: usize,
) {
    for (index, row) in cases.lines().enumerate() {
        let record: Value = serde_json::from_str(row).unwrap();
        let mut group = group.clone();
        if record["saturated"] == true {
            Arc::make_mut(&mut group.members[0].0).ranges[0].l_groups[0].resonances[0].gg = 0.45;
        }
        let input: Vec<Vec<u64>> = from_value(record["sample"].clone()).unwrap();
        let beam: Vec<Vec<u64>> = from_value(record["beam"].clone()).unwrap();
        let pixels: Vec<_> = input
            .into_iter()
            .zip(beam)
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
        let start: [f64; 6] = from_value(record["start"].clone()).unwrap();
        let expected: [[f64; 6]; 2] = from_value(record["optimum"].clone()).unwrap();
        let errors: [[f64; 6]; 2] = from_value(record["error"].clone()).unwrap();
        let mut roles = [Role::Fixed; 10];
        let mut parameters = [Parameter::fixed(0.); 6];
        let order = [0, 2, 3, 4, 5, 1];
        let name = record["roles"].as_str().unwrap();
        for (k, r) in name.bytes().enumerate() {
            let j = order[k];
            roles[j] = match r {
                b'P' => Role::Pixel,
                b'S' => Role::Shared,
                b'F' => Role::Fixed,
                _ => panic!(),
            };
            parameters[j] = if roles[j] == Role::Fixed {
                Parameter::fixed(start[k])
            } else {
                Parameter {
                    initial: start[k],
                    lower: [0., 0.5, -0.05, -0.05, 0., 1.][k],
                    upper: [1., 1.5, 0.05, 0.05, 1., 1000.][k],
                }
            };
        }
        let mut cfg = CountsConfig::new(parameters[1]);
        group.density = parameters[0];
        cfg.groups = vec![group];
        cfg.normalization.copy_from_slice(&parameters[2..5]);
        cfg.background[0] = parameters[5];
        cfg.reference_energy_ev = Some(50.);
        cfg.uniform_flux = true;
        cfg.nodes_per_bin = nodes;
        let mut roles = roles.to_vec();
        let mut pixels = pixels;
        if index == 0 {
            roles.extend([Role::Fixed; 2]);
            for d in pixels.iter_mut().flatten() {
                d.background = [Some([0.; 64].into()), Some([0.; 64].into())];
            }
            let mut extra = pixels[0].clone().unwrap();
            extra.background = [Some([1000.; 64].into()), Some([1000.; 64].into())];
            extra.open.fill(100);
            extra.sample.fill(80);
            pixels.push(Some(extra));
        }
        let f = refine_to(
            tolerance,
            &pixels,
            &cfg,
            &cal,
            &roles,
            &FitControl::new(100),
        )
        .unwrap();
        assert_eq!(f.roster.included, [0, 1]);
        assert!(f.level >= min_level);
        assert!(
            matches!(f.status, GridStatus::Compared { .. }),
            "{name} {:?}",
            f.status
        );
        let s = &f.solution;
        assert!(!s.step.conditional());
        for (field, weights) in [("mean", [0.5, 0.5]), ("contrast", [1., -1.])] {
            let mut local = vec![vec![0.; s.step.local[0].cov.len()]; 2];
            local[0][0] = weights[0];
            local[1][0] = weights[1];
            let variance = s
                .step
                .variance(&local, &vec![0.; s.step.common.len()])
                .unwrap()
                .unwrap();
            assert!(!variance.conditional);
            assert!((variance.value / record[field].as_f64().unwrap() - 1.).abs() < 0.002);
        }
        for i in 0..2 {
            for (k, j) in order.into_iter().enumerate() {
                let role = roles[j];
                let column = roles[..j].iter().filter(|&&r| r == role).count();
                let variance = match role {
                    Role::Pixel => s.step.local_variance(i, column),
                    Role::Shared => s.step.shared_variance(column),
                    Role::Fixed => {
                        assert_eq!(s.x[i][j], expected[i][k]);
                        continue;
                    }
                }
                .unwrap();
                let z = (s.x[i][j] - expected[i][k]) / errors[i][k];
                let ratio = variance.value.sqrt() / errors[i][k];
                assert!(
                    z.abs() < 0.01 && (ratio - 1.).abs() < 0.001,
                    "{name} pixel {i}, column {j}, shift {z}, ratio {ratio}"
                );
            }
        }
    }
}

use super::*;

// Enumerate each coordinate as free, at its lower bound or at its upper bound.
fn enumerate(g: &[f64], h: &[Vec<f64>], bounds: &[(f64, f64)]) -> (Vec<f64>, f64) {
    let n = g.len();
    let mut best = (vec![0.; n], 0.);
    for mut mask in 0..3_usize.pow(n as u32) {
        let mut x = vec![0.; n];
        let mut free = Vec::new();
        for i in 0..n {
            match mask % 3 {
                0 => free.push(i),
                1 => x[i] = bounds[i].0,
                _ => x[i] = bounds[i].1,
            }
            mask /= 3;
        }
        let mut a = h.to_vec();
        let mut b: Vec<_> = (0..n).map(|i| g[i] - dot(&h[i], &x)).collect();
        for &i in &free {
            let pivot = a[i][i];
            for &k in &free {
                a[i][k] /= pivot;
            }
            b[i] /= pivot;
            for &j in &free {
                if j != i {
                    let factor = a[j][i];
                    for &k in &free {
                        a[j][k] -= factor * a[i][k];
                    }
                    b[j] -= factor * b[i];
                }
            }
        }
        for &i in &free {
            x[i] = b[i];
        }
        if free
            .iter()
            .any(|&i| x[i] < bounds[i].0 || x[i] > bounds[i].1)
        {
            continue;
        }
        let gain = dot(g, &x) - 0.5 * (0..n).map(|i| x[i] * dot(&h[i], &x)).sum::<f64>();
        if gain > best.1 {
            best = (x, gain);
        }
    }
    best
}

pub(super) fn random_boxes() {
    let mut state = 0x4a673a67_u64;
    let mut sample = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (state >> 32) as f64 / 4294967296.
    };
    for n in 1..=5 {
        let indices: Vec<_> = (0..n).collect();
        for case in 0..40 {
            let columns: Vec<Vec<_>> = (0..n)
                .map(|i| {
                    let mut c: Vec<_> = (0..n).map(|_| 2. * sample() - 1.).collect();
                    c.extend((0..n).map(|j| if j == i { 0.125 } else { 0. }));
                    let norm = dot(&c, &c).sqrt();
                    c.iter().map(|v| v / norm).collect()
                })
                .collect();
            let residuals: Vec<_> = (0..2 * n).map(|_| 4. * sample() - 2.).collect();
            let gradient = columns.iter().map(|c| dot(c, &residuals)).collect();
            let linear = Linearization {
                columns,
                scales: vec![1.; n],
                gradient,
            };
            let bounds: Vec<_> = (0..n)
                .map(|j| match (j + case) % 4 {
                    0 => (0., sample()),
                    1 => (-sample(), 1e-12),
                    2 => (-sample(), 0.),
                    _ => (-sample(), sample()),
                })
                .collect();
            let damping = [0., 0., 0.001, 1., 100.][case % 5];
            let (g, mut h) = linear.quadratic(&indices);
            for (i, row) in h.iter_mut().enumerate() {
                row[i] += damping;
            }
            let (expected, gain) = enumerate(&g, &h, &bounds);
            let (step, predicted) =
                nereids_core::solver::bounded_quadratic_step(&g, &h, &bounds).unwrap();
            let (trial, _) = linear
                .trial(&vec![0.; n], &bounds, &indices, damping, &residuals)
                .unwrap();
            assert!((gain - predicted).abs() < 1e-12);
            for i in 0..n {
                assert!((step[i] - expected[i]).abs() < 1e-10);
                assert!((trial[i] - expected[i]).abs() < 1e-10);
            }
        }
    }
}

#[test]
#[ignore = "slow: thousands of quadratic steps and complete fits at weakly active bounds"]
fn weak_multipliers() {
    let mut state = 0x8c429f2b_u64;
    let mut sample = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (state >> 32) as f64 / 2147483648. - 1.
    };
    for case in 0..4096 {
        let n = [3, 4, 5, 8, 10, 12, 16, 24][(case / 4) % 8];
        let mut columns: Vec<Vec<_>> = (0..n)
            .map(|j| {
                let mut c: Vec<_> = (0..n).map(|_| sample()).collect();
                c.extend((0..n).map(|i| if i == j { 0.5 } else { 0. }));
                c
            })
            .collect();
        if case % 4 == 2 {
            columns[1] = columns[0].clone();
            columns[1][n + 1] = 1e-4;
        }
        for c in &mut columns {
            let norm = dot(c, c).sqrt();
            for x in c {
                *x /= norm;
            }
        }
        let mut bounds = vec![(-1., 1.); n];
        let mut x: Vec<_> = (0..n).map(|_| sample()).collect();
        if case % 4 == 1 {
            for v in &mut x {
                *v = v.signum();
            }
        } else {
            bounds[0] = (0., 1.);
            x[0] = 0.;
            if case % 4 == 3 {
                x[1] = 1.;
                x[2] = -1.;
            }
        }
        // y = A x makes every active multiplier zero at this feasible solution.
        let y: Vec<f64> = (0..2 * n)
            .map(|i| (0..n).map(|j| columns[j][i] * x[j]).sum())
            .collect();
        let gradient = columns.iter().map(|c| dot(c, &y)).collect();
        let linear = Linearization {
            columns,
            scales: vec![1.; n],
            gradient,
        };
        let indices: Vec<_> = (0..n).collect();
        let (g, h) = linear.quadratic(&indices);
        let (step, _) = nereids_core::solver::bounded_quadratic_step(&g, &h, &bounds)
            .unwrap_or_else(|| panic!("case {case}"));
        let model = Curve {
            x: (0..=2 * n).map(|i| i as f64).collect(),
            equation: |i, p: &[f64]| {
                let row: Vec<_> = linear
                    .columns
                    .iter()
                    .map(|c| c.get(i as usize).copied().unwrap_or(0.))
                    .collect();
                (dot(&row, p), row)
            },
        };
        let prediction: Vec<_> = model
            .x
            .iter()
            .map(|&i| (model.equation)(i, &step).0)
            .collect();
        assert!(
            prediction.iter().zip(&y).all(|(a, b)| (a - b).abs() < 1e-8),
            "case {case}"
        );
        // One constant residual keeps the variance positive even at the solution.
        let obs: Vec<_> = y.into_iter().chain([1.]).map(Some).collect();
        let fit = least_squares(&model, &obs, &vec![1.; 2 * n + 1], &vec![0.; n], &bounds)
            .unwrap_or_else(|e| panic!("case {case}: {e:?}"));
        assert!(
            fit.state.chi_square <= 1. + 1e-8,
            "case {case}: {:?}",
            fit.state
        );
    }
}

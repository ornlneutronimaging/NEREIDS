use super::*;

impl Layout {
    pub(super) fn direction(
        &self,
        x: &Matrix,
        t: &mut [Terms],
        step: &Step,
        damping: &[f64],
    ) -> Result<Step, (Option<usize>, CountsError)> {
        let sizes: Vec<_> = t.iter().map(|p| p.rows.len()).collect();
        for (i, p) in t.iter_mut().enumerate() {
            if damping[i] == 0. {
                continue;
            }
            for (k, &j) in self.local.iter().enumerate() {
                if step.local[i].missing[k] {
                    continue;
                }
                let mut row = vec![0.; p.score.len() + 1];
                row[j] = damping[i].sqrt() * p.rows.iter().fold(0_f64, |a, r| a.hypot(r[j]));
                p.rows.push(row);
            }
        }
        let result = self.step(x, t);
        for (p, n) in t.iter_mut().zip(sizes) {
            p.rows.truncate(n);
        }
        result
    }
}

pub(super) fn update(mu: f64, a: &Terms, b: &Terms, d: &[f64]) -> f64 {
    update_at(mu, a, a, b, d)
}
pub(super) fn update_at(mu: f64, a: &Terms, old: &Terms, b: &Terms, d: &[f64]) -> f64 {
    let curvature = a
        .rows
        .iter()
        .map(|row| dot(&row[..d.len()], d).powi(2))
        .sum::<f64>();
    let predicted = dot(&a.score, d) - 0.5 * curvature;
    let release = || if mu <= 4. * f64::EPSILON { 0. } else { mu / 4. };
    if predicted <= super::resolution(std::slice::from_ref(old)) {
        if mu > 0. && predicted > 0. {
            let gain = 0.5 * (dot(&a.score, d) + dot(&b.score, d));
            if gain.is_finite() && gain > 0.75 * predicted {
                return release();
            }
        }
        return mu;
    }
    let actual = old.improvement(b);
    if actual < 0.25 * predicted {
        if mu > 0. {
            return 2. * mu;
        }

        // Match the missing curvature along the trial displacement.
        let scale = a
            .rows
            .iter()
            .map(|row| row.iter().zip(d).map(|(a, b)| (a * b).powi(2)).sum::<f64>())
            .sum::<f64>();
        (2. * (predicted - actual) / scale).clamp(f64::EPSILON.sqrt(), 1.)
    } else if actual > 0.75 * predicted {
        release()
    } else {
        mu
    }
}

pub(super) fn check(l: &Layout) {
    let bounded = Layout::new(
        &[Parameter {
            initial: 0.,
            lower: -1.,
            upper: 1.,
        }],
        1,
        &[Role::Pixel],
    )
    .unwrap();
    let x = vec![vec![0.]];
    let mut t = [Terms {
        score: vec![2.],
        rows: vec![vec![1., 2.]],
        ..Terms::zero(1)
    }];
    let step = bounded.step(&x, &t).unwrap();
    assert_eq!(step.delta[0], [1.]);
    let trial = bounded.direction(&x, &mut t, &step, &[3.]).unwrap();
    assert!((trial.delta[0][0] - 0.5).abs() < 1e-14, "{:?}", trial.delta);
    let fit = |start, initial| {
        l.solve_with(
            vec![vec![start]],
            &FitControl::new(100),
            |_, x| {
                let r = 1. - x[0];
                Ok(Terms {
                    rows: vec![vec![1., r]],
                    score: vec![r],
                    loss: 0.5 * r * r,
                    linear: vec![],
                    reduction: None,
                    sensitivity: vec![],
                    observations: vec![],
                })
            },
            vec![initial],
            None,
        )
        .unwrap()
    };
    let a = fit(0., 0.);
    let b = fit(-2., 64.);
    assert!(b.iterations > a.iterations);
    assert_eq!((a.damped_pixels, a.max_damping), (0, 0.));
    assert_eq!(b.damped_pixels, 1);
    assert_eq!(b.max_damping, b.damping[0] * 4.);
    assert!(b.max_damping > 0.);
    assert!((a.x[0][0] - b.x[0][0]).abs() <= TOL);
    assert_eq!(a.step.local[0].cov, b.step.local[0].cov);
    assert_eq!(b.step.local[0].cov, [vec![1.]]);
    assert_eq!(b.step.lambda, (1. - b.x[0][0]).abs());
    let terms = |loss| Terms {
        rows: vec![vec![1., 1., 1.]],
        score: vec![1., 1.],
        loss,
        linear: vec![],
        reduction: None,
        sensitivity: vec![],
        observations: vec![],
    };
    let a = terms(1.);
    assert_eq!(update(1., &a, &terms(0.90), &[0.05, 0.95]), 2.);
    assert_eq!(update(1., &a, &terms(0.75), &[0.05, 0.95]), 1.);
    assert_eq!(update(1., &a, &terms(0.60), &[0.05, 0.95]), 0.25);
    assert_eq!(update(1., &a, &terms(1.1), &[-0.1, 0.]), 1.);
    let near = |score| Terms {
        score: vec![score],
        rows: vec![vec![1., score]],
        reduction: None,
        sensitivity: vec![],
        observations: vec![(2., 1.)],
        ..Terms::zero(1)
    };
    let small = near(1e-8);
    assert_eq!(update(4., &small, &near(0.), &[1e-8]), 1.);
    assert_eq!(update(4., &small, &near(-1e-8), &[1e-8]), 4.);
    assert_eq!(update(4., &small, &near(1e-8), &[0.]), 4.);
    assert_eq!(update(0., &small, &near(-1e-8), &[1e-8]), 0.);
    let joint = Layout::new(&[l.parameters[0]; 2], 1, &[Role::Pixel, Role::Shared]).unwrap();
    let fit = joint
        .solve(vec![vec![0., 0.]; 2], &FitControl::new(4), |i, x| {
            let a = 1. - x[0];
            let b = 4. * i as f64 - x[1];
            Ok(Terms {
                rows: vec![vec![1., 0., a], vec![0., 1., b]],
                score: vec![a, b],
                loss: 0.5 * (a * a + b * b),
                linear: vec![],
                reduction: None,
                sensitivity: vec![],
                observations: vec![],
            })
        })
        .unwrap();
    assert!(fit.losses[0] > 0.5);
    assert_eq!(fit.damping, [0., 0.]);
}

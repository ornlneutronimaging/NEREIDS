use super::*;
use crate::joint::step::Faces;

impl Layout {
    pub(super) fn direction(
        &self,
        t: &mut [Terms],
        step: &Step,
        damping: &[f64],
    ) -> Result<Matrix, (Option<usize>, CountsError)> {
        let sizes: Vec<_> = t.iter().map(|p| p.rows.len()).collect();
        let faces = Faces {
            shared: step.active.clone(),
            local: step.local.iter().map(|l| l.active.clone()).collect(),
        };
        for (i, p) in t.iter_mut().enumerate() {
            if damping[i] == 0. {
                continue;
            }
            for (k, &j) in self.local.iter().enumerate() {
                if step.local[i].missing[k] || faces.local[i][k].is_some() {
                    continue;
                }
                let mut row = vec![0.; p.score.len() + 1];
                row[j] = damping[i].sqrt() * p.rows.iter().fold(0_f64, |a, r| a.hypot(r[j]));
                p.rows.push(row);
            }
        }
        let result = self.restricted(t, &faces);
        for (p, n) in t.iter_mut().zip(sizes) {
            p.rows.truncate(n);
        }
        result.map(|s| s.delta)
    }
}

pub(super) fn update(mu: f64, a: &Terms, b: &Terms, d: &[f64]) -> f64 {
    let curvature = a
        .rows
        .iter()
        .map(|row| dot(&row[..d.len()], d).powi(2))
        .sum::<f64>();
    let predicted = dot(&a.score, d) - 0.5 * curvature;
    let actual = a.improvement(b);
    if predicted <= super::resolution(std::slice::from_ref(a)) {
        return mu;
    }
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
        if mu <= 4. * f64::EPSILON { 0. } else { mu / 4. }
    } else {
        mu
    }
}

pub(super) fn check(l: &Layout) {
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
                    observations: vec![],
                })
            },
            vec![initial],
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
        observations: vec![],
    };
    let a = terms(1.);
    assert_eq!(update(1., &a, &terms(0.90), &[0.05, 0.95]), 2.);
    assert_eq!(update(1., &a, &terms(0.75), &[0.05, 0.95]), 1.);
    assert_eq!(update(1., &a, &terms(0.60), &[0.05, 0.95]), 0.25);
    assert_eq!(update(1., &a, &terms(1.1), &[-0.1, 0.]), 1.);
    let joint = Layout::new(&[l.parameters[0]; 2], 1, &[Role::Pixel, Role::Shared]).unwrap();
    let fit = joint
        .solve(vec![vec![0., 0.]; 2], &FitControl::new(4), |i, x| {
            let a = 1. - x[0];
            let b = 4. * i as f64 - x[1];
            Ok(Terms {
                rows: vec![vec![1., 0., a], vec![0., 1., b]],
                score: vec![a, b],
                loss: 0.5 * (a * a + b * b),
                observations: vec![],
            })
        })
        .unwrap();
    assert!(fit.losses[0] > 0.5);
    assert_eq!(fit.damping, [0., 0.]);
}

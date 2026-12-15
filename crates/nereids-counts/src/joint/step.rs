use super::local::{Local, block, dot};
use super::score::Terms;
use super::*;
use crate::ActiveBound;

pub(super) struct Step {
    pub(super) local: Vec<Local>,
    pub(super) common: Matrix,
    pub(super) active: Vec<Option<ActiveBound>>,
    pub(super) delta: Matrix,
    pub(super) gain: f64,
    pub(super) shared_score: f64,
    pub(super) local_score: f64,
}

impl Layout {
    pub(super) fn step(&self, x: &Matrix, t: &[Terms]) -> Result<Step, CountsError> {
        let m = self.shared.len();
        let mut local = Vec::new();
        let mut score = vec![0.; self.parameters.len()];
        let mut info = vec![vec![0.; m]; m];
        let mut rhs = vec![0.; m];
        let mut scale = vec![0.; m];
        let mut gain = 0.;
        let mut local_score = 0_f64;
        for (index, (row, pixel)) in x.iter().zip(t).enumerate() {
            let l = self.local_step(row, pixel).map_err(|e| match e {
                CountsError::UnidentifiableParameters(s) => {
                    CountsError::UnidentifiableParameters(format!("pixel {index}, {s}"))
                }
                other => other,
            })?;
            let mut sensitivity = 1.;
            for (k, &i) in self.local.iter().enumerate() {
                if l.active[k].is_none() {
                    sensitivity += l.cov[k][k] * pixel.info[i][i];
                    local_score = local_score.max(pixel.score[i].abs() / pixel.info[i][i].sqrt());
                    gain += l.shift[k] * pixel.score[i];
                }
            }
            for (a, &i) in self.shared.iter().enumerate() {
                score[i] += pixel.score[i];
                scale[a] += pixel.info[i][i] * sensitivity;
                rhs[a] += pixel.score[i];
                for (b, &j) in self.shared.iter().enumerate() {
                    info[a][b] += pixel.info[i][j];
                }
                for (k, &j) in self.local.iter().enumerate() {
                    rhs[a] += l.loading[k][a] * pixel.score[j];
                    for (cell, v) in info[a].iter_mut().zip(&l.loading[k]) {
                        *cell += pixel.info[i][j] * v;
                    }
                }
            }
            local.push(l);
        }
        let operations = (x.len() * (self.local.len() + 1) + 8 * (self.local.len() + 1)) as f64;
        let eps = operations * f64::EPSILON;
        for i in 0..m {
            scale[i] *= m as f64 * eps / (1. - eps);
            for j in 0..i {
                info[i][j] = info[i][j].midpoint(info[j][i]);
                info[j][i] = info[i][j];
            }
        }
        let (common, active) = block(
            &info,
            &self.shared,
            &self.parameters,
            &x[0],
            &score,
            Some(&scale),
        )?;
        let shared: Vec<_> = common.iter().map(|c| dot(c, &rhs)).collect();
        gain += dot(&rhs, &shared);
        let mut shared_score = 0_f64;
        for i in 0..m {
            if active[i].is_none() {
                shared_score = shared_score.max(rhs[i].abs() / info[i][i].sqrt());
            }
        }
        if !gain.is_finite() || gain < 0. {
            return Err(CountsError::NumericalRange);
        }
        let mut delta = vec![vec![0.; self.parameters.len()]; x.len()];
        for (d, l) in delta.iter_mut().zip(&local) {
            for (k, &i) in self.local.iter().enumerate() {
                d[i] = l.shift[k] + dot(&l.loading[k], &shared);
            }
            for (&i, &s) in self.shared.iter().zip(&shared) {
                d[i] = s;
            }
        }
        Ok(Step {
            local,
            common,
            active,
            delta,
            gain,
            local_score,
            shared_score,
        })
    }
}
pub(crate) fn check_step() {
    use super::local::line_layout;
    use Role::*;
    let l = line_layout(Shared);
    let p = l.parameters[0];
    let ll = Layout::new(&[p, p, p], 1, &[Pixel, Pixel, Shared]).unwrap();
    for n in [1, 64] {
        let x = vec![vec![1.; 3]; n];
        let mut t: Vec<_> = (0..n)
            .map(|_| {
                let mut u = Terms::zero(3);
                u.info = vec![
                    vec![1., 0.99, 1.99],
                    vec![0.99, 1., 1.99],
                    vec![1.99, 1.99, 3.98],
                ];
                u
            })
            .collect();
        assert!(
            matches!(ll.step(&x,&t),Err(CountsError::UnidentifiableParameters(s)) if s.contains("[2]"))
        );
        for a in &mut t {
            a.info[2][2] += 1e-6;
        }
        let fit = ll.step(&x, &t).unwrap();
        assert!((fit.common[0][0] * 1e-6 * n as f64 - 1.).abs() < 1e-6);
    }
    let sc = [
        -0.19637624756306293,
        0.8516359330421156,
        0.8006310339776054,
        0.5772139714317663,
        -0.29706402002339927,
        -0.887152248030746,
        -0.8488884228342791,
    ];
    let mut t: Vec<_> = sc
        .iter()
        .map(|&s| {
            let mut u = Terms::zero(2);
            u.score[1] = s;
            u.info = vec![vec![1., 0.], vec![0., 5.]];
            u
        })
        .collect();
    let f = l.step(&vec![vec![1., 1.]; 7], &t).unwrap();
    assert!(f.gain >= 0. && f.gain < 1e-30);
    assert_eq!(f.local_score, 0.);
    assert!(f.shared_score < 1e-15);
    assert_eq!(f.active, [None]);
    assert_eq!(f.local.len(), 7);
    assert!(f.delta[0][1].abs() < 1e-15);
    t[0].info = vec![vec![1., 2.], vec![2., 5.]];
    t[0].score = vec![1., 3.];
    let f = l.step(&vec![vec![1., 1.]], &t[..1]).unwrap();
    assert_eq!(f.shared_score, 1.);
    assert_eq!(f.delta[0], [-1., 1.]);
    t[0].info[0][0] = 0.;
    assert!(
        matches!(l.step(&vec![vec![1.,1.]],&t[..1]),Err(CountsError::UnidentifiableParameters(s)) if s.contains("pixel 0")&&s.contains("[0]"))
    );
}

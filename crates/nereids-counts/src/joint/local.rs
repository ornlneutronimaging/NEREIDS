use super::score::Terms;
use super::*;
use crate::ActiveBound;

pub(super) fn dot(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len());
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

pub(super) fn subset(x: &[f64], indices: &[usize]) -> Vec<f64> {
    indices.iter().map(|&i| x[i]).collect()
}

fn snap(v: f64, base: f64, p: &Parameter) -> f64 {
    let w = v.clamp(p.lower, p.upper);
    let tol = 8. * f64::EPSILON * base.abs().max(w.abs());
    let lo = w - p.lower;
    let hi = p.upper - w;
    if lo.min(hi) > tol {
        w
    } else if lo <= hi {
        p.lower
    } else {
        p.upper
    }
}

pub(super) fn block(
    info: &Matrix,
    indices: &[usize],
    params: &[Parameter],
    x: &[f64],
    score: &[f64],
    margin: Option<&[f64]>,
) -> Result<(Matrix, Vec<Option<ActiveBound>>), CountsError> {
    let mut active = Vec::new();
    let mut live = Vec::new();
    for (k, &i) in indices.iter().enumerate() {
        let v = snap(x[i], x[i], &params[i]);
        let tolerance = 2e-9 * info[k][k].max(0.).sqrt();
        let state = if v == params[i].lower && score[i] <= tolerance {
            Some(ActiveBound::Lower)
        } else if v == params[i].upper && score[i] >= -tolerance {
            Some(ActiveBound::Upper)
        } else {
            live.push(k);
            None
        };
        active.push(state);
    }
    let mut cov = vec![vec![0.; indices.len()]; indices.len()];
    let ids: Vec<_> = live.iter().map(|&i| indices[i]).collect();
    let free: Matrix = live.iter().map(|&i| subset(&info[i], &live)).collect();
    if let Some(margin) = margin {
        let mut strict = free.clone();
        for (i, &j) in live.iter().enumerate() {
            strict[i][i] -= margin[j];
        }
        invert_information(&strict, &ids).inspect_err(|_| {
            super::coverage::RANK.set(Some(invert_information(&free, &ids).is_ok()));
        })?;
    }
    let inv = invert_information(&free, &ids)?;
    for (row, &i) in live.iter().enumerate() {
        for (col, &j) in live.iter().enumerate() {
            cov[i][j] = inv[row][col];
        }
    }
    Ok((cov, active))
}

pub(super) struct Local {
    pub(super) cov: Matrix,
    pub(super) loading: Matrix,
    pub(super) active: Vec<Option<ActiveBound>>,
    pub(super) shift: Vec<f64>,
}

impl Layout {
    pub(super) fn local_step(&self, x: &[f64], terms: &Terms) -> Result<Local, CountsError> {
        let info = self
            .local
            .iter()
            .map(|&i| subset(&terms.info[i], &self.local))
            .collect();
        let (cov, active) = block(&info, &self.local, &self.parameters, x, &terms.score, None)?;
        let score = subset(&terms.score, &self.local);
        let shift = cov.iter().map(|row| dot(row, &score)).collect();
        let loading = cov
            .iter()
            .map(|row| {
                self.shared
                    .iter()
                    .map(|&j| {
                        -row.iter()
                            .zip(&self.local)
                            .map(|(v, &k)| v * terms.info[k][j])
                            .sum::<f64>()
                    })
                    .collect()
            })
            .collect();
        Ok(Local {
            cov,
            loading,
            active,
            shift,
        })
    }

    pub(super) fn trial(&self, x: &[f64], step: &[f64], scale: f64) -> Vec<f64> {
        x.iter()
            .zip(step)
            .zip(&self.parameters)
            .map(|((&v, &d), p)| snap(v + scale * d, v, p))
            .collect()
    }
}

pub(super) fn line_terms(y: [f64; 2], x: &[f64]) -> Terms {
    let mut t = Terms::zero(2);
    for (k, s) in y.into_iter().enumerate() {
        let r = 2. * x[1] * (-x[0] * k as f64).exp();
        let p = r / (1. + r);
        let beam = (s + 100.) / (1. + r);
        t.observations.extend([(100., beam), (s, r * beam)]);
        let jac = [-(k as f64), 1. / x[1]];
        t.loss += (100. + s) * r.ln_1p() - s * r.ln();
        for i in 0..2 {
            t.score[i] += (s - (100. + s) * p) * jac[i];
            for j in 0..2 {
                t.info[i][j] += (100. + s) * p * (1. - p) * jac[i] * jac[j];
            }
        }
    }
    t
}

pub(super) fn line_layout(role: Role) -> Layout {
    Layout::new(
        &[
            Parameter {
                initial: 0.,
                lower: f64::NEG_INFINITY,
                upper: f64::INFINITY,
            },
            Parameter {
                initial: 0.6,
                lower: 0.05,
                upper: 2.,
            },
        ],
        1,
        &[Role::Pixel, role],
    )
    .unwrap()
}

pub(crate) fn check_local() {
    use Role::*;
    let mut layout = line_layout(Pixel);
    let iterate = |layout: &Layout, y: [f64; 2]| {
        let mut x: Vec<_> = layout.parameters.iter().map(|p| p.initial).collect();
        for _ in 0..16 {
            let delta = layout.local_step(&x, &line_terms(y, &x)).unwrap();
            x = layout.trial(&x, &delta.shift, 1.);
        }
        x
    };
    for (y, a, n) in [
        ([80., 50.], 0.4, 1.6_f64.ln()),
        ([120., 25.], 0.6, 4.8_f64.ln()),
        ([50., 80.], 0.25, -1.6_f64.ln()),
    ] {
        let x = iterate(&layout, y);
        assert!((x[0] - n).abs() < 1e-10 && (x[1] - a).abs() < 1e-10);
    }
    layout.parameters[0].lower = 0.;
    let x = iterate(&layout, [50., 80.]);
    assert_eq!(x[0], 0.);
    let step = layout.local_step(&x, &line_terms([50., 80.], &x)).unwrap();
    assert_eq!(step.active, [Some(ActiveBound::Lower), None]);
    assert_eq!(step.cov[0], [0., 0.]);
    let released = layout.local_step(&x, &line_terms([80., 50.], &x)).unwrap();
    assert!(released.shift[0] > 0. && released.active[0].is_none());
    let x = layout.trial(&[1., 1.], &[-1.0_f64.next_down(), 0.], 1.);
    assert_eq!(x[0], 0.);
    let mut t = Terms::zero(2);
    t.info = vec![vec![1., 0.], vec![0., 1.]];
    t.score[1] = 1e-14;
    let near = layout.local_step(&[1., 0.05_f64.next_up()], &t).unwrap();
    assert_eq!(near.active[1], Some(ActiveBound::Lower));
    let shared = line_layout(Shared);
    let step = shared.local_step(&x, &line_terms([80., 50.], &x)).unwrap();
    assert!((step.loading[0][0] - 1. / x[1]).abs() < 1e-12);
    let temp = Parameter {
        initial: 300.,
        lower: 50.,
        upper: 900.,
    };
    let p = layout.parameters[0];
    let thermal =
        Layout::new(&[p, temp, layout.parameters[1]], 1, &[Pixel, Pixel, Shared]).unwrap();
    let mut terms = Terms::zero(3);
    terms.info = vec![
        vec![4., 0.02, 2.],
        vec![0.02, 0.0005, 0.03],
        vec![2., 0.03, 4.],
    ];
    terms.score = vec![2., 0.03, 4.];
    let x = [1., 300., 1.];
    let block = thermal.local_step(&x, &terms).unwrap();
    assert!((block.shift[0] - 0.25).abs() < 1e-12);
    assert!((block.shift[1] - 50.).abs() < 1e-12);
    terms.info[1][1] = 0.0001;
    assert!(thermal.local_step(&x, &terms).is_err());
}

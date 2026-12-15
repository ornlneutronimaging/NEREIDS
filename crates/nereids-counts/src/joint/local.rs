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

pub(super) fn block(
    info: &Matrix,
    indices: &[usize],
    params: &[Parameter],
    x: &[f64],
    score: &[f64],
) -> Result<(Matrix, Vec<Option<ActiveBound>>), CountsError> {
    let mut active = Vec::new();
    let mut live = Vec::new();
    for (k, &i) in indices.iter().enumerate() {
        let state = if x[i] == params[i].lower && score[i] <= 0. {
            Some(ActiveBound::Lower)
        } else if x[i] == params[i].upper && score[i] >= 0. {
            Some(ActiveBound::Upper)
        } else {
            live.push(k);
            None
        };
        active.push(state);
    }
    let mut cov = vec![vec![0.; indices.len()]; indices.len()];
    let inv = inverse(info, &live)?;
    for (row, &i) in live.iter().enumerate() {
        for (col, &j) in live.iter().enumerate() {
            cov[i][j] = inv[row][col];
        }
    }
    Ok((cov, active))
}

pub(super) struct Local {
    pub cov: Matrix,
    pub loading: Matrix,
    pub active: Vec<Option<ActiveBound>>,
    pub shift: Vec<f64>,
}

impl Layout {
    pub(super) fn local_step(&self, x: &[f64], terms: &Terms) -> Result<Local, CountsError> {
        let info = self
            .local
            .iter()
            .map(|&i| subset(&terms.info[i], &self.local))
            .collect();
        let (cov, active) = block(&info, &self.local, &self.parameters, x, &terms.score)?;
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
            .map(|((&v, &d), p)| (v + scale * d).clamp(p.lower, p.upper))
            .collect()
    }
}

pub(super) fn line_terms(y: [f64; 2], x: &[f64]) -> Terms {
    let mut t = Terms::zero(2);
    for (k, s) in y.into_iter().enumerate() {
        let r = 2. * x[1] * (-x[0] * k as f64).exp();
        let p = r / (1. + r);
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

pub(crate) fn check_local(mut data: CountsData, cfg: CountsConfig) {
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
    let shared = line_layout(Shared);
    let step = shared.local_step(&x, &line_terms([80., 50.], &x)).unwrap();
    assert!((step.loading[0][0] - 1. / x[1]).abs() < 1e-12);
    data.open.fill(0);
    assert!(matches!(
        crate::fit::check_density_arms(&data, &cfg),
        Err(CountsError::EmptyDensityArm(_))
    ));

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

use super::*;
use crate::model::CountsModel;
use crate::poisson::bin_deviance;

pub(super) struct Reduction {
    pub(super) removed: usize,
    pub(super) norms: Vec<f64>,
    pub(super) scale: Vec<f64>,
}

pub(super) struct Terms {
    pub(super) reduction: Option<Reduction>,
    pub(super) sensitivity: Vec<f64>,
    pub(super) loss: f64,
    pub(super) score: Vec<f64>,
    pub(super) rows: Matrix,
    pub(super) linear: Matrix,
    pub(super) observations: Vec<(f64, f64)>,
}

impl Terms {
    pub(super) fn zero(n: usize) -> Self {
        Self {
            loss: 0.,
            linear: vec![],
            reduction: None,
            sensitivity: vec![],
            observations: vec![],
            score: vec![0.; n],
            rows: vec![],
        }
    }

    pub(super) fn compact(mut self) -> Self {
        let n = self.score.len();
        if self.rows.len() <= n + 1 || self.reduction.is_some() {
            return self;
        }
        let mut triangle = vec![vec![0.; n + 1]; n + 1];
        let mut reduction = Reduction {
            removed: self.rows.len() - triangle.len(),
            norms: super::qr::norms(&self.rows, n),
            scale: vec![0.; n],
        };
        for row in self.rows {
            for (s, &v) in reduction.scale.iter_mut().zip(&row) {
                *s += (v * row[n]).abs();
            }
            super::qr::append(&mut triangle, row);
        }
        self.rows = triangle;
        self.reduction = Some(reduction);
        self
    }

    pub(super) fn row_count(&self) -> usize {
        self.rows.len() + self.reduction.as_ref().map_or(0, |r| r.removed)
    }

    pub(super) fn observe(
        &mut self,
        y: f64,
        mu: f64,
        jac: &[f64],
        parameters: &[Parameter],
    ) -> Result<(), CountsError> {
        if !mu.is_finite() || mu < 0. || (mu == 0. && y != 0.) {
            return Err(CountsError::NumericalRange);
        }
        if mu == 0. {
            let a: Vec<_> = jac
                .iter()
                .zip(parameters)
                .map(|(&v, p)| if p.free() { v } else { 0. })
                .collect();
            if a.iter().any(|&v| v != 0.) {
                for (s, v) in self.score.iter_mut().zip(&a) {
                    *s -= v;
                }
                self.linear.push(a);
            }
        }
        self.observations.push((y, mu));
        self.loss += bin_deviance(y, mu);
        if mu > 0. {
            let root = mu.sqrt();
            let residual = (y - mu) / root;
            let mut row = Vec::with_capacity(jac.len() + 1);
            for (s, &derivative) in self.score.iter_mut().zip(jac) {
                let column = derivative / root;
                *s += derivative * ((y - mu) / mu);
                row.push(column);
            }
            row.push(residual);
            if row.iter().any(|x| !x.is_finite()) {
                return Err(CountsError::NumericalRange);
            }
            self.rows.push(row);
        }
        Ok(())
    }
    pub(super) fn improvement(&self, trial: &Self) -> f64 {
        if self.observations.is_empty() {
            return self.loss - trial.loss;
        }
        self.observations
            .iter()
            .zip(&trial.observations)
            .map(|(&(y, a), &(_, b))| {
                if y == 0. {
                    return a - b;
                }
                let t = (b - a) / a;
                if t.abs() < 1e-4 {
                    (y - a) * t - y * t * t * (0.5 + t * (-1. / 3. + t * (0.25 - t / 5.)))
                } else {
                    bin_deviance(y, a) - bin_deviance(y, b)
                }
            })
            .sum()
    }
    pub(super) fn counts(model: &CountsModel<'_>, values: &[f64]) -> Result<Self, CountsError> {
        let (ratios, rows) = model.evaluate(values, true)?;
        let data = model.data;
        let mut out = Self::zero(values.len());
        let k = model.norm_start;
        if model.parameters[..k - 1]
            .iter()
            .any(|p| !(p.upper - p.lower).is_finite())
        {
            out.sensitivity.resize(k - 1, 0.);
            for (_, row) in rows.iter().enumerate().filter(|(i, _)| data.included(*i)) {
                // The normalization derivatives isolate the transmitted signal from additive backgrounds.
                let signal = super::step::dot(&row[k..k + 3], &values[k..k + 3]);
                for (s, v) in out.sensitivity.iter_mut().zip(row) {
                    if signal > 0. {
                        *s = s.max((v / signal).abs());
                    }
                }
            }
        }
        let jac = model.projected(values, &ratios, rows, 0)?;
        for (i, pair) in model.pairs(values, &ratios, None)?.iter().enumerate() {
            if data.included(i) {
                let (u, v) = pair.means();
                out.observe(data.open[i] as f64, u, &jac[i], &model.parameters)?;
                out.observe(
                    data.sample[i] as f64,
                    v,
                    &jac[i + ratios.len()],
                    &model.parameters,
                )?;
            }
        }
        if !out.loss.is_finite() || out.score.iter().any(|x| !x.is_finite()) {
            return Err(CountsError::NumericalRange);
        }
        Ok(out)
    }
}

fn independent_loss(r: f64, a: f64, d: f64) -> (f64, f64) {
    let (mut low, mut high) = (0., 180.);
    for _ in 0..64 {
        let x = 0.5 * (low + high);
        if 100. / (x + a) + r * 80. / (r * x + d) > 1. + r {
            low = x;
        } else {
            high = x;
        }
    }
    let u = low + a;
    let v = r * low + d;
    (
        low,
        u + v - 180. + 100. * (100. / u).ln() + 80. * (80. / v).ln(),
    )
}

pub(crate) fn check_score(mut data: CountsData, mut cfg: CountsConfig, cal: Calibration) {
    let gram = |t: &Terms, i: usize, j: usize| t.rows.iter().map(|r| r[i] * r[j]).sum::<f64>();
    let mut raw = Terms::zero(2);
    for i in 0..128 {
        raw.rows.push(vec![1., (i % 2) as f64, (i % 4) as f64]);
    }
    let reduced = raw.compact();
    assert_eq!(reduced.rows.len(), 3);
    assert_eq!(reduced.row_count(), 128);
    for (i, expected) in [[128., 64., 192.], [64., 64., 128.], [192., 128., 448.]]
        .iter()
        .enumerate()
    {
        for (j, &v) in expected.iter().enumerate() {
            assert!((gram(&reduced, i, j) - v).abs() <= 2e-12);
        }
    }
    let local = Parameter {
        lower: 0.,
        upper: 0.5,
        initial: 0.,
    };
    let shared = Parameter { upper: 2., ..local };
    let model = Layout::new(&[local, shared], 1, &[Role::Pixel, Role::Shared]).unwrap();
    let step = model.step(&vec![vec![0.; 2]], &[reduced]).unwrap();
    assert_eq!(step.delta[0][0], 0.5);
    assert!((step.delta[0][1] - 1.5).abs() < 1e-14);
    assert!((step.common[0][0] - 1. / 64.).abs() < 1e-15);
    assert!((step.lambda.powi(2) - 304.).abs() < 2e-12);
    let p = [cfg.groups[0].density];
    let mut test = Terms::zero(1);
    assert!(test.observe(1., 0., &[1.], &p).is_err());
    test.observe(0., 0., &[1.], &p).unwrap();
    assert_eq!(test.score, [-1.]);
    assert_eq!(test.linear, [vec![1.]]);
    super::linear::check();
    test.observe(0., 0., &[0.], &p).unwrap();
    test.observe(0., 0., &[1.], &[Parameter::fixed(0.)])
        .unwrap();
    assert!(test.rows.is_empty());
    test.observe(13., 4., &[3.], &p).unwrap();
    assert_eq!(test.rows, [vec![1.5, 4.5]]);
    let pair = crate::profile::Pair {
        b: 1.,
        r: 0.,
        a: 0.,
        d: 0.,
    };
    assert_eq!(pair.project(1., 0.), (0., 0.));
    let one = |mu| {
        let mut t = Terms::zero(1);
        t.observe(1., mu, &[1.], &p).unwrap();
        t.loss += 1.;
        t
    };
    let near = one(1. + 1e-8);
    let best = one(1.);
    assert_eq!(near.loss, best.loss);
    assert!((near.improvement(&best) - 5e-17).abs() < 2e-24);
    cfg.uniform_flux = true;
    data.open[0] = 0;
    data.sample[1] = 0;
    data.excluded = Some([false, false, true].into());
    let model = CountsModel::new(&data, &cal, &cfg).unwrap();
    let x = model.fit_start();
    let terms = Terms::counts(&model, &x).unwrap();
    assert!((terms.sensitivity[0] - 2.).abs() < 1e-12);
    let odds = 2. * (-0.2_f64).exp();
    let p = odds / (1. + odds);
    let weight = 180. * p * (1. - p);
    assert!((terms.score[0] + 2. * (80. - 180. * p)).abs() < 1e-10);
    assert!((gram(&terms, 0, 0) - 4. * weight).abs() < 1e-10);
    assert!((gram(&terms, 0, 2) + 2. * weight).abs() < 1e-10);
    assert!((terms.loss + 80. * p.ln() + 100. * (1. - p).ln()).abs() < 1e-10);

    data.excluded = Some([true, true, false].into());
    data.background = [Some([0., 0., 13.].into()), Some([0., 0., 37.].into())];
    let model = CountsModel::new(&data, &cal, &cfg).unwrap();
    let x = model.fit_start();
    let terms = Terms::counts(&model, &x).unwrap();
    let start = model.detector_start();
    let direct = |p: &[f64]| {
        independent_loss(
            2. * p[2] * (-2. * p[0]).exp(),
            13. * p[start],
            37. * p[start + 1],
        )
    };
    let (b, loss) = direct(&x);
    assert!((terms.loss - loss).abs() < 1e-11);
    let denom = b * odds + 37. + odds * odds * (b + 13.);
    let slope = -2. * b * odds;
    assert!((gram(&terms, 0, 0) - slope * slope / denom).abs() < 1e-10);
    for i in [0, 2, start, start + 1] {
        let mut plus = x.clone();
        let mut minus = x.clone();
        plus[i] += 1e-6;
        minus[i] -= 1e-6;
        let gradient = (direct(&plus).1 - direct(&minus).1) / 2e-6;
        assert!((terms.score[i] + gradient).abs() < 1e-6);
    }
    data.background = [Some([0., 0., 200.].into()), Some([0., 0., 200.].into())];
    let model = CountsModel::new(&data, &cal, &cfg).unwrap();
    let terms = Terms::counts(&model, &x).unwrap();
    assert_eq!(gram(&terms, 0, 0), 0.);
    assert_eq!(terms.rows.len(), 2);
    assert!((terms.rows[0][start] - 200_f64.sqrt()).abs() < 1e-12);
    assert_eq!(terms.rows[0][start + 1], 0.);
    assert_eq!(terms.rows[1][start], 0.);
    assert!((terms.rows[1][start + 1] - 200_f64.sqrt()).abs() < 1e-12);
    assert_eq!(terms.score[start], -100.);
    assert_eq!(terms.score[start + 1], -120.);
}

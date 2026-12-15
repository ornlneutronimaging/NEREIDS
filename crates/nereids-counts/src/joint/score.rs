use super::*;
use crate::model::CountsModel;
use crate::poisson::bin_deviance;

pub(super) struct Terms {
    pub(super) loss: f64,
    pub(super) score: Vec<f64>,
    pub(super) info: Matrix,
    pub(super) observations: Vec<(f64, f64)>,
}

impl Terms {
    pub(super) fn zero(n: usize) -> Self {
        Self {
            loss: 0.,
            observations: vec![],
            score: vec![0.; n],
            info: vec![vec![0.; n]; n],
        }
    }

    fn observe(
        &mut self,
        y: f64,
        mu: f64,
        jac: &[f64],
        parameters: &[Parameter],
    ) -> Result<(), CountsError> {
        if mu == 0.
            && (y != 0.
                || jac
                    .iter()
                    .zip(parameters)
                    .any(|(&v, p)| p.free() && v != 0.))
        {
            return Err(CountsError::Unidentifiable(
                "zero mean with a nonzero fitted derivative or observation",
            ));
        }
        self.observations.push((y, mu));
        self.loss += bin_deviance(y, mu);
        let residual = if y == 0. { -1. } else { (y - mu) / mu };
        for (i, &a) in jac.iter().enumerate() {
            self.score[i] += a * residual;
            if mu > 0. {
                for (cell, &b) in self.info[i].iter_mut().zip(jac) {
                    *cell += (a / mu.sqrt()) * (b / mu.sqrt());
                }
            }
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
        let jac = model.projected(values, &ratios, rows, 0)?;
        let data = model.data;
        let mut out = Self::zero(values.len());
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
        if !out.loss.is_finite()
            || out
                .score
                .iter()
                .chain(out.info.iter().flatten())
                .any(|x| !x.is_finite())
        {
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
    let p = [cfg.groups[0].density];
    let mut test = Terms::zero(1);
    assert!(test.observe(0., 0., &[1.], &p).is_err());
    test.observe(0., 0., &[0.], &p).unwrap();
    test.observe(0., 0., &[1.], &[Parameter::fixed(0.)])
        .unwrap();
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
    let odds = 2. * (-0.2_f64).exp();
    let p = odds / (1. + odds);
    let weight = 180. * p * (1. - p);
    assert!((terms.score[0] + 2. * (80. - 180. * p)).abs() < 1e-10);
    assert!((terms.info[0][0] - 4. * weight).abs() < 1e-10);
    assert!((terms.info[0][2] + 2. * weight).abs() < 1e-10);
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
    assert!((terms.info[0][0] - slope * slope / denom).abs() < 1e-10);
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
    assert_eq!(terms.info[0][0], 0.);
    assert_eq!(terms.score[start], -100.);
    assert_eq!(terms.score[start + 1], -120.);
}

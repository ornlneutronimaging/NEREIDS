use super::score::Terms;
use super::*;
use crate::{ActiveBound, model::CountsModel};

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Empty {
    Sample,
    Open,
}
struct Limit {
    x: Vec<f64>,
    ratios: Vec<f64>,
    rows: Matrix,
    mass: Vec<f64>,
}
impl Empty {
    pub(super) fn arm(d: &CountsData) -> Option<Self> {
        let any = |v: &[u64]| v.iter().enumerate().any(|(i, &y)| y > 0 && d.included(i));
        match (any(&d.sample), any(&d.open)) {
            (false, true) => Some(Self::Sample),
            (true, false) => Some(Self::Open),
            _ => None,
        }
    }
    pub(super) fn bound(self, p: Parameter) -> (f64, ActiveBound) {
        match self {
            Self::Sample => (p.upper, ActiveBound::Upper),
            Self::Open => (p.lower, ActiveBound::Lower),
        }
    }
    pub(super) fn mark(
        self,
        model: &CountsModel<'_>,
        x: &mut [f64],
        layout: &Layout,
        local: &mut projection::Local,
    ) -> Result<(), CountsError> {
        let Limit {
            x: at,
            ratios,
            rows,
            mass,
        } = self.limit(model, x)?;
        let pairs = model.pairs(&at, &ratios, None)?;
        for (k, &j) in layout.local.iter().enumerate() {
            if j >= model.norm_start - 1 {
                continue;
            }
            let (n, side) = self.bound(model.parameters[j]);
            let sensitive = pairs.iter().enumerate().any(|(i, pair)| {
                model.data.included(i)
                    && pair.b > 0.
                    && rows[i][j] != 0.
                    && !(self == Self::Open && mass[i] > 0.)
            });
            if n.is_finite() && sensitive {
                x[j] = n;
                local.missing[k] = false;
                local.active[k] = Some(side);
            } else {
                local.missing[k] = true;
                local.active[k] = None;
            }
        }
        Ok(())
    }

    fn limit(self, model: &CountsModel<'_>, values: &[f64]) -> Result<Limit, CountsError> {
        let groups = model.norm_start - 1;
        let mut x = values.to_vec();
        let mut opaque = vec![false; groups];
        for (j, &p) in model.parameters[..groups].iter().enumerate() {
            if p.free() {
                let n = self.bound(p).0;
                opaque[j] = !n.is_finite();
                x[j] = if opaque[j] { 0. } else { n };
            }
        }
        let mut mass = vec![];
        let (mut ratios, rows) = model.limiting_ratios(&x, &opaque, &mut mass)?;
        if self == Self::Open {
            for (v, &w) in ratios.iter_mut().zip(&mass) {
                if w > 0. {
                    *v = 1.;
                }
            }
        }
        Ok(Limit {
            x,
            ratios,
            rows,
            mass,
        })
    }

    pub(super) fn profile(
        self,
        model: &CountsModel<'_>,
        values: &[f64],
    ) -> Result<Terms, CountsError> {
        let d = model.data;
        let groups = model.norm_start - 1;
        let Limit {
            x,
            ratios,
            mut rows,
            mass,
        } = self.limit(model, values)?;
        let diverges = |i: usize| self == Self::Open && mass[i] > 0.;
        for row in &mut rows {
            for (j, p) in model.parameters[..groups].iter().enumerate() {
                if p.free() {
                    row[j] = 0.;
                }
            }
        }
        let mut jac = model.projected(&x, &ratios, rows, 0)?;
        let mut out = Terms::zero(x.len());
        for (i, pair) in model.pairs(&x, &ratios, None)?.iter().enumerate() {
            if !d.included(i) {
                continue;
            }
            let k = i + ratios.len();
            let y = d.sample[i] as f64;
            let (u, v) = if diverges(i) {
                // As the ratio diverges the beam vanishes but its sample contribution is free.
                jac[i].fill(0.);
                jac[k].fill(0.);
                let mut j = model.detector_start();
                if let Some(a) = &d.background[0] {
                    jac[i][j] = a[i];
                    j += 1;
                }
                if let Some(a) = &d.background[1]
                    && pair.d >= y
                {
                    jac[k][j] = a[i];
                }
                (pair.a, y.max(pair.d))
            } else {
                pair.means()
            };
            out.observe(d.open[i] as f64, u, &jac[i], &model.parameters)?;
            out.observe(y, v, &jac[k], &model.parameters)?;
        }
        if !out.loss.is_finite() || out.score.iter().any(|x| !x.is_finite()) {
            return Err(CountsError::NumericalRange);
        }
        Ok(out)
    }
}

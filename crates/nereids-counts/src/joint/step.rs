use super::projection::{Local, Projection};
use super::score::Terms;
use super::*;
use crate::ActiveBound;

pub(super) fn dot(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len());
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

pub(super) struct Step {
    pub(super) local: Vec<Local>,
    pub(super) common: Matrix,
    pub(super) uncertainty: Vec<f64>,
    pub(super) active: Vec<Option<ActiveBound>>,
    pub(super) delta: Matrix,
    pub(super) lambda: f64,
    pub(super) zero: std::collections::BTreeSet<(Option<usize>, usize)>,
    pub(super) domain: Vec<super::domain::Edge>,
}

#[derive(Clone)]
pub(super) struct Faces {
    pub(super) local: Vec<Vec<Option<ActiveBound>>>,
    pub(super) shared: Vec<Option<ActiveBound>>,
}

impl Layout {
    pub(super) fn interior(&self, n: usize) -> Faces {
        Faces {
            local: vec![vec![None; self.local.len()]; n],
            shared: vec![None; self.shared.len()],
        }
    }

    pub(super) fn restricted(
        &self,
        terms: &[Terms],
        faces: &Faces,
    ) -> Result<Step, (Option<usize>, CountsError)> {
        self.restricted_at(terms, faces, &[])
    }

    pub(super) fn restricted_at(
        &self,
        terms: &[Terms],
        faces: &Faces,
        offset: &[Vec<f64>],
    ) -> Result<Step, (Option<usize>, CountsError)> {
        let m = self.shared.len();
        let mut a = Projection::new(m);
        for (i, (pixel, active)) in terms.iter().zip(&faces.local).enumerate() {
            a.shifted(
                self,
                pixel,
                active.clone(),
                offset.get(i).map(Vec::as_slice),
            )
            .map_err(|e| (Some(i), e))?;
        }
        let live: Vec<_> = (0..m).filter(|&j| faces.shared[j].is_none()).collect();
        let f = a.shared(self, &live).map_err(|e| (None, e))?;
        let mut common = vec![vec![0.; m]; m];
        let mut shared = vec![0.; m];
        let cov = f.covariance();
        let shift = f.solution(live.len());
        for (i, &u) in live.iter().enumerate() {
            shared[u] = shift[i];
            a.lambda = a.lambda.hypot(f.rows[i][live.len()]);
            for (j, &v) in live.iter().enumerate() {
                common[u][v] = cov[i][j];
            }
        }
        let mut delta = vec![vec![0.; self.parameters.len()]; terms.len()];
        for (row, l) in delta.iter_mut().zip(&a.local) {
            for (k, &i) in self.local.iter().enumerate() {
                row[i] = l.shift[k] + dot(&l.loading[k], &shared);
            }
            for (&j, &v) in self.shared.iter().zip(&shared) {
                row[j] = v;
            }
        }
        for (i, (row, l)) in delta.iter().zip(&a.local).enumerate() {
            if row
                .iter()
                .chain(l.cov.iter().chain(&l.loading).flatten())
                .any(|v| !v.is_finite())
            {
                return Err((Some(i), CountsError::NumericalRange));
            }
        }
        if !offset.is_empty() {
            let mut gain = 0.;
            for (i, (row, t)) in delta.iter_mut().zip(terms).enumerate() {
                for (v, d) in row.iter_mut().zip(&offset[i]) {
                    *v += d;
                }
                for r in &t.rows {
                    let v = dot(&r[..row.len()], row);
                    gain += v * (2. * r[row.len()] - v);
                }
                if !gain.is_finite() || row.iter().any(|x| !x.is_finite()) {
                    return Err((Some(i), CountsError::NumericalRange));
                }
            }
            a.lambda = gain.max(0.).sqrt();
        }
        if !a.lambda.is_finite() || common.iter().flatten().any(|v| !v.is_finite()) {
            return Err((None, CountsError::NumericalRange));
        }
        Ok(Step {
            uncertainty: a.uncertainty(),
            local: a.local,
            common,
            active: faces.shared.clone(),
            delta,
            lambda: a.lambda,
            zero: Default::default(),
            domain: vec![],
        })
    }
}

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
    pub(super) active: Vec<Option<ActiveBound>>,
    pub(super) delta: Matrix,
    pub(super) lambda: f64,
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
        let m = self.shared.len();
        let mut a = Projection::new(m);
        for (i, (pixel, active)) in terms.iter().zip(&faces.local).enumerate() {
            a.extend(self, pixel, active.clone())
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
        if !a.lambda.is_finite() || common.iter().flatten().any(|v| !v.is_finite()) {
            return Err((None, CountsError::NumericalRange));
        }
        Ok(Step {
            local: a.local,
            common,
            active: faces.shared.clone(),
            delta,
            lambda: a.lambda,
        })
    }
}

use super::PoissonError;

pub(super) struct Cholesky {
    lower: Vec<Vec<f64>>,
    scale: Vec<f64>,
}

impl Cholesky {
    pub(super) fn factor(matrix: &[Vec<f64>], damping: f64) -> Result<Self, PoissonError> {
        let n = matrix.len();
        let scale: Vec<_> = (0..n).map(|i| matrix[i][i].sqrt()).collect();
        let mut lower = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in 0..=i {
                let product: f64 = (0..j).map(|k| lower[i][k] * lower[j][k]).sum();
                let entry = matrix[i][j] / scale[i] / scale[j] - product;
                lower[i][j] = if i == j {
                    let pivot = entry + damping;
                    if !pivot.is_finite() || pivot <= n as f64 * f64::EPSILON {
                        return Err(PoissonError::SingularInformation);
                    }
                    pivot.sqrt()
                } else {
                    entry / lower[j][j]
                };
            }
        }
        Ok(Self { lower, scale })
    }

    fn forward(&self, rhs: &[f64]) -> Vec<f64> {
        let n = rhs.len();
        let mut x = vec![0.0; n];
        for i in 0..n {
            let product: f64 = (0..i).map(|j| self.lower[i][j] * x[j]).sum();
            x[i] = (rhs[i] / self.scale[i] - product) / self.lower[i][i];
        }
        x
    }

    pub(super) fn score_norm(&self, score: &[f64]) -> f64 {
        self.forward(score).into_iter().fold(0.0, f64::hypot)
    }

    pub(super) fn solve(&self, rhs: &[f64]) -> Result<Vec<f64>, PoissonError> {
        let n = rhs.len();
        let mut x = self.forward(rhs);
        for i in (0..n).rev() {
            let product: f64 = (i + 1..n).map(|j| self.lower[j][i] * x[j]).sum();
            x[i] = (x[i] - product) / self.lower[i][i];
        }
        x.iter_mut().zip(&self.scale).for_each(|(v, s)| *v /= s);
        if x.iter().all(|v| v.is_finite()) {
            Ok(x)
        } else {
            Err(PoissonError::NumericalRange)
        }
    }

    pub(super) fn inverse(&self) -> Result<Vec<Vec<f64>>, PoissonError> {
        let n = self.scale.len();
        let mut inverse = Vec::with_capacity(n);
        for i in 0..n {
            let mut unit = vec![0.0; n];
            unit[i] = 1.0;
            inverse.push(self.solve(&unit)?);
        }
        Ok(inverse)
    }
}

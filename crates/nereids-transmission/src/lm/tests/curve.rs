use super::*;

pub(super) struct Curve<F> {
    pub(super) x: Vec<f64>,
    pub(super) equation: F,
}

impl<F: Fn(f64, &[f64]) -> (f64, Vec<f64>)> Model for Curve<F> {
    fn predict(&self, p: &[f64], values: &mut [f64]) -> Result<(), ModelError> {
        for (&x, v) in self.x.iter().zip(values) {
            *v = (self.equation)(x, p).0;
        }
        Ok(())
    }

    fn jacobian(&self, p: &[f64], derivatives: &mut [f64]) -> Result<(), ModelError> {
        for (&x, row) in self.x.iter().zip(derivatives.chunks_exact_mut(p.len())) {
            row.copy_from_slice(&(self.equation)(x, p).1);
        }
        Ok(())
    }
}

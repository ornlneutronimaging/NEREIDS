use super::*;

impl Prepared<'_> {
    pub(super) fn estimates(
        &self,
        state: &LmState,
        covariance: &[Vec<f64>],
        undetermined: &[usize],
    ) -> Vec<Estimate> {
        let mut fitted = state
            .parameters
            .iter()
            .copied()
            .zip(state.active_bounds.iter().copied())
            .enumerate();
        let mut errors = covariance.iter().enumerate().map(|(i, row)| row[i].sqrt());
        self.entries
            .iter()
            .zip(&self.names)
            .map(|(&(role, parameter), name)| {
                let (value, bound, identified) = match parameter {
                    Parameter::Fixed(x) => (x, ActiveBound::Fixed, false),
                    Parameter::Free { .. } => {
                        let (j, (x, b)) = fitted.next().unwrap();
                        (
                            if self.variance.contains(&j) {
                                x.sqrt()
                            } else {
                                x
                            },
                            b,
                            !undetermined.contains(&j),
                        )
                    }
                };
                let standard_error = if identified && bound == ActiveBound::Free {
                    errors.next()
                } else {
                    None
                };
                Estimate {
                    role,
                    name: name.clone(),
                    value,
                    bound,
                    standard_error,
                }
            })
            .collect()
    }
}

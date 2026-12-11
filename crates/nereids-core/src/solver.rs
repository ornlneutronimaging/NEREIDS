/// Single-fit iteration budget and cancellation callback.
pub struct FitControl<'a> {
    pub max_iterations: usize,
    /// Receives the cumulative iteration, objective and largest fractional parameter change.
    pub progress: &'a dyn Fn(usize, f64, f64) -> bool,
}

impl FitControl<'_> {
    pub fn new(max_iterations: usize) -> Self {
        Self {
            max_iterations,
            progress: &|_, _, _| false,
        }
    }

    pub fn report(
        &self,
        iteration: usize,
        statistic: f64,
        previous: &[f64],
        current: &[f64],
    ) -> bool {
        let largest = previous
            .iter()
            .zip(current)
            .filter(|(a, b)| a != b)
            .map(|(&a, &b)| {
                let scale = a.abs().max(b.abs());
                if a.signum() == b.signum() {
                    (b - a).abs() / scale
                } else {
                    (b / scale - a / scale).abs()
                }
            })
            .fold(0., f64::max);
        (self.progress)(iteration, statistic, largest)
    }
}

/// Projects a trial step, rounding a residual below subtraction precision onto the approached bound.
pub fn project_step(current: f64, step: f64, (lower, upper): (f64, f64)) -> f64 {
    let next = (current + step).clamp(lower, upper);
    let bound = if step < 0. { lower } else { upper };
    if bound.is_finite() && step != 0. && (next - bound).abs() <= 8. * f64::EPSILON * step.abs() {
        bound
    } else {
        next
    }
}

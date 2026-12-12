/// Single-fit iteration budget and cancellation callback.
pub struct FitControl<'a> {
    pub max_iterations: usize,
    /// Counts calibration worker limit, falling back to RAYON_NUM_THREADS or one.
    pub threads: Option<usize>,
    /// Receives the cumulative iteration, objective and largest fractional parameter change.
    pub progress: &'a dyn Fn(usize, f64, f64) -> bool,
}

impl FitControl<'_> {
    pub fn new(max_iterations: usize) -> Self {
        Self {
            max_iterations,
            threads: None,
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

/// Advances a quadratic step to blocking bounds and solves again in each remaining face.
///
/// Supply a feasible point and distinct free indices. The callback returns one finite displacement per remaining index. A blocking bound removes one index for the rest of the step.
///
/// # References
/// Stark and Parker (1995), Bounded-Variable Least-Squares, steps 9–11.
pub fn bounded_quadratic_step<E>(
    parameters: &[f64],
    bounds: &[(f64, f64)],
    free: &[usize],
    mut direction: impl FnMut(&[f64], &[usize]) -> Result<Vec<f64>, E>,
) -> Result<Vec<f64>, E> {
    let mut trial = parameters.to_vec();
    let mut remaining = free.to_vec();
    while !remaining.is_empty() {
        let step = direction(&trial, &remaining)?;
        let blocker = remaining
            .iter()
            .zip(&step)
            .enumerate()
            .filter_map(|(i, (&j, &d))| {
                let limit = if d < 0. { bounds[j].0 } else { bounds[j].1 };
                let fraction = (limit - trial[j]) / d;
                (d != 0. && fraction < 1.).then_some((i, fraction, limit))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1));
        let fraction = blocker.map_or(1., |(_, f, _)| f);
        for (i, (&j, d)) in remaining.iter().zip(step).enumerate() {
            trial[j] = match blocker {
                Some((k, _, limit)) if i == k => limit,
                _ => project_step(trial[j], fraction * d, bounds[j]),
            };
        }
        let Some((i, _, _)) = blocker else { break };
        remaining.remove(i);
    }
    Ok(trial)
}

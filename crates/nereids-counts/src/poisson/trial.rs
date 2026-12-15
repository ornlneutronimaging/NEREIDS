use super::*;

const BISECTIONS: usize = 12;

pub(super) fn feasible_trial(
    model: &impl PoissonModel,
    p: &[f64],
    trial: &mut [f64],
) -> Result<(Vec<f64>, Option<ResolutionError>), PoissonError> {
    let mut reason = match model.expected(trial) {
        Err(PoissonError::Model(CountsError::Resolution(
            e @ ResolutionError::PreOrigin { .. },
        ))) => e,
        result => return result.map(|mu| (mu, None)),
    };
    let end = trial.to_vec();
    let length = p
        .iter()
        .zip(&end)
        .map(|(x, y)| (y - x).abs() / x.abs().max(1.))
        .fold(0., f64::max);
    let mut high = 1.;
    let mut low = f64::EPSILON.sqrt() / length;
    if low >= high {
        return Err(PoissonError::Model(CountsError::PreOriginLimit(reason)));
    }
    let point = |trial: &mut [f64], fraction: f64| {
        for ((x, start), finish) in trial.iter_mut().zip(p).zip(&end) {
            *x = start + fraction * (finish - start);
        }
    };
    point(trial, low);
    let mut feasible = match model.expected(trial) {
        Err(PoissonError::Model(CountsError::Resolution(
            e @ ResolutionError::PreOrigin { .. },
        ))) => return Err(PoissonError::Model(CountsError::PreOriginLimit(e))),
        other => other?,
    };
    // Bisect log length to resolve boundaries many orders below the proposed step.
    for _ in 1..BISECTIONS {
        let fraction = (low * high).sqrt();
        point(trial, fraction);
        match model.expected(trial) {
            Ok(mu) => {
                low = fraction;
                feasible = mu;
            }
            Err(PoissonError::Model(CountsError::Resolution(
                e @ ResolutionError::PreOrigin { .. },
            ))) => {
                high = fraction;
                reason = e;
            }
            Err(e) => return Err(e),
        }
    }
    point(trial, low);
    Ok((feasible, Some(reason)))
}

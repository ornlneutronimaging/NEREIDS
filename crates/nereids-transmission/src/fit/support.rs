use super::*;

/// Evaluates the sampled transmission at a solver quadrature level from zero through five.
pub fn predict_transmission_at_level(
    times_us: &[f64],
    bin_edges_us: Option<&[f64]>,
    incident_flux: Option<&[(f64, f64)]>,
    config: &TransmissionConfig<'_>,
    level: usize,
) -> Result<Vec<f64>, TransmissionError> {
    Ok(predict_with_support(times_us, bin_edges_us, incident_flux, config, level)?.0)
}

pub fn predict_at_level(
    data: &TransmissionData<'_>,
    config: &TransmissionConfig<'_>,
    level: usize,
    domain_excluded: &[bool],
    parameters: &[f64],
) -> Result<Vec<f64>, TransmissionError> {
    Ok(replay_with_support(data, config, level, domain_excluded, parameters)?.0)
}

pub fn replay_with_support(
    data: &TransmissionData<'_>,
    config: &TransmissionConfig<'_>,
    level: usize,
    domain_excluded: &[bool],
    parameters: &[f64],
) -> Result<(Vec<f64>, f64), TransmissionError> {
    let n = data.times_us.len();
    if level > 5 || data.sigma.len() != n || data.excluded.is_some_and(|m| m.len() != n) {
        return Err(TransmissionError::InvalidInput);
    }
    let prepare = |level, previous| {
        Prepared::at_level(
            data.times_us,
            config,
            level,
            data.bin_edges_us,
            data.incident_flux,
            Some(domain_excluded),
            previous,
        )
    };
    let first = prepare(0, None)?;
    if parameters.len() != first.start.len() {
        return Err(TransmissionError::InvalidInput);
    }
    let fine;
    let model = if level == 0 {
        &first
    } else {
        fine = prepare(level, Some(&first))?;
        &fine
    };
    let mut coordinates = parameters.to_vec();
    for &i in &model.variance {
        if coordinates[i] < 0. {
            return Err(TransmissionError::InvalidInput);
        }
        coordinates[i] = coordinates[i].powi(2);
    }
    let mut prediction = model.evaluate(&coordinates, false)?;
    for (i, value) in prediction.iter_mut().enumerate() {
        if data.sigma[i] == f64::INFINITY || data.excluded.is_some_and(|mask| mask[i]) {
            *value = f64::NAN;
        }
    }
    let mut minimum = f64::INFINITY;
    for (range, segment) in &model.segments {
        let missing = prediction[range.clone()]
            .iter()
            .map(|x| x.is_nan())
            .collect::<Vec<_>>();
        minimum = minimum.min(segment.support(&coordinates, Some(&missing))?.1);
    }
    Ok((prediction, minimum))
}

pub(super) fn residuals(data: &TransmissionData<'_>, predicted: &[f64]) -> Vec<Option<f64>> {
    predicted
        .iter()
        .enumerate()
        .map(|(i, p)| {
            p.is_finite()
                .then(|| (data.transmission[i] - p) / data.sigma[i])
        })
        .collect()
}

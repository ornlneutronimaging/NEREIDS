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

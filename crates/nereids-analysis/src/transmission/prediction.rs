use super::*;
pub(crate) fn predict_bins(input: &Inputs, level: usize) -> Result<(Vec<f64>, f64), AnalysisError> {
    let config = TransmissionConfig {
        extend_flux_nearest: input.settings.extend_flux_nearest,
        pre_origin_limit: input.settings.pre_origin_limit,
        groups: &groups(input)?,
        layout: layout(input, &[])?,
    };

    let mut predicted = vec![f64::NAN; input.times.len()];
    let mut minimum = f64::INFINITY;
    let mut i = 0;
    while i < input.times.len() {
        if input.excluded[i] {
            i += 1;
            continue;
        }
        let start = i;
        while i < input.times.len() && !input.excluded[i] {
            i += 1;
        }
        let (segment, low) = predict_with_support(
            &input.times[start..i],
            input.edges.as_ref().map(|e| &e[start..=i]),
            input.dataset.incident_flux.as_deref(),
            &config,
            level,
        )
        .map_err(|e| fit_failure(input, e))?;
        minimum = minimum.min(low);
        predicted[start..i].copy_from_slice(&segment);
    }
    Ok((predicted, minimum))
}

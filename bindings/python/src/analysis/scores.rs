use super::*;

#[derive(serde::Deserialize)]
struct Support {
    excluded: Vec<bool>,
    fit_excluded: Option<Vec<bool>>,
    sample: Vec<u64>,
    open: Vec<u64>,
    shapes: [Option<Vec<f64>>; 2],
    scales: [nereids_core::records::FitParameter; 2],
}

#[pyfunction]
pub(super) fn _checked_scores<'py>(
    py: Python<'py>,
    data: &str,
    estimates: &str,
    names: Vec<String>,
    n: usize,
    support: &str,
    residuals: Vec<Option<f64>>,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let mut scores: analysis::CountSensitivity = parse(data)?;
    let terms: Vec<analysis::Estimate> = parse(estimates)?;
    if !scores.consistent(&terms, &names, n) {
        return Ok(None);
    }
    let support: Support = parse(support)?;
    let mask = &support.excluded;
    let mut fitted: Vec<bool> = residuals
        .iter()
        .map(|r| r.is_some_and(f64::is_finite))
        .collect();
    if let Some(skip) = support.fit_excluded {
        if skip.len() != n
            || (!fitted.is_empty()
                && (fitted.len() != n || fitted.iter().zip(&skip).any(|(a, b)| a == b)))
        {
            return Ok(None);
        }
        fitted = skip.into_iter().map(|v| !v).collect();
    }
    if fitted.is_empty() {
        let masked = mask
            .iter()
            .enumerate()
            .filter_map(|(i, &skip)| skip.then_some(i));
        if (!mask.is_empty() && mask.len() != n)
            || masked.clone().count() > n - scores.bins
            || scores.excluded.as_ref().is_some_and(|indices| {
                masked
                    .into_iter()
                    .any(|i| indices.binary_search(&i).is_err())
            })
        {
            return Ok(None);
        }
    } else if !scores.matches_support(
        n,
        mask,
        &fitted,
        [&support.sample, &support.open],
        &support.shapes,
        support.scales,
    ) {
        return Ok(None);
    }
    scores.complete();
    record(py, &scores).map(Some)
}

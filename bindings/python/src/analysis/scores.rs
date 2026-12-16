use super::*;

#[pyfunction]
pub(super) fn _checked_scores<'py>(
    py: Python<'py>,
    data: &str,
    estimates: &str,
    names: Vec<String>,
    n: usize,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let mut scores: analysis::CountSensitivity = parse(data)?;
    let terms: Vec<analysis::Estimate> = parse(estimates)?;
    if !scores.consistent(&terms, &names, n) {
        return Ok(None);
    }
    scores.complete();
    record(py, &scores).map(Some)
}

use super::*;

pub(super) fn fit_fields<'py>(
    py: Python<'py>,
    fit: &analysis::FitReport,
) -> PyResult<Bound<'py, PyDict>> {
    let d = record(py, fit)?;
    d.set_item(
        "result_notes",
        record(py, &analysis::presentation::fit(fit))?,
    )?;
    if analysis::missing_residual_scale(fit) {
        d.set_item("error_notes", analysis::pixel_error_notes(fit))?;
    }
    Ok(d)
}

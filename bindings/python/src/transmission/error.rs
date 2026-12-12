use super::bound_name;
use nereids_transmission::fit::{ModelError, TransmissionError};
use pyo3::{exceptions::PyValueError, prelude::*};

pub(super) fn error(e: TransmissionError) -> PyErr {
    if matches!(e, TransmissionError::PreOriginLimit(_)) {
        return super::TransmissionPreOriginLimitError::new_err(e.to_string());
    }
    let no_progress = matches!(e, TransmissionError::NoProgress(_));
    let message = e.to_string();
    let (TransmissionError::IterationLimit(last) | TransmissionError::NoProgress(last)) = e else {
        return Python::attach(|py| -> PyResult<PyErr> {
            let err = PyValueError::new_err(message);
            let value = err.value(py);
            match e {
                TransmissionError::InvalidSigma { point }
                | TransmissionError::NonFinitePrediction { point } => {
                    value.setattr("bin", point)?
                }
                TransmissionError::NonFiniteJacobian { point, role } => {
                    value.setattr("bin", point)?;
                    value.setattr("parameter", role.to_string())?;
                }
                TransmissionError::LostSensitivity { role }
                | TransmissionError::Model(
                    ModelError::OutsideBounds(role) | ModelError::DifferenceStep(role),
                ) => value.setattr("parameter", role.to_string())?,
                TransmissionError::InsufficientPoints { included, free } => {
                    value.setattr("included", included)?;
                    value.setattr("free", free)?;
                }
                TransmissionError::GridNotConverged {
                    level,
                    max_grid_shift,
                } => {
                    value.setattr("level", level)?;
                    value.setattr("max_grid_shift", max_grid_shift)?;
                }
                _ => {}
            }
            Ok(err)
        })
        .unwrap_or_else(|err| err);
    };
    let parameters: Vec<_> = last.parameters.iter().map(|p| p.value).collect();
    let parameter_names: Vec<_> = last.parameters.iter().map(|p| p.name.as_str()).collect();
    let bounds: Vec<_> = last
        .parameters
        .iter()
        .map(|p| bound_name(p.bound))
        .collect();
    let moving: Vec<_> = last.moving.iter().collect();
    let statistic = last.chi_square;
    let iterations = last.iterations;
    let cancelled = last.cancelled;
    Python::attach(|py| -> PyResult<PyErr> {
        let class = py
            .import("nereids.solver_errors")?
            .getattr("TransmissionDidNotConverge")?;
        let error = PyErr::from_value(class.call1((message,))?);
        if let Some(reason) = last.response_error {
            error.set_cause(py, Some(PyValueError::new_err(reason.to_string())));
        }
        let value = error.value(py);
        value.setattr("parameters", parameters)?;
        value.setattr("parameter_names", parameter_names)?;
        value.setattr("active_bounds", bounds)?;
        value.setattr("moving", moving)?;
        value.setattr("refinement_level", last.refinement_level)?;
        value.setattr("no_progress", no_progress)?;
        value.setattr(
            "insensitive",
            last.insensitive
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>(),
        )?;
        value.setattr("statistic", statistic)?;
        value.setattr("iterations", iterations)?;
        value.setattr("cancelled", cancelled)?;
        Ok(error)
    })
    .unwrap_or_else(|e| e)
}

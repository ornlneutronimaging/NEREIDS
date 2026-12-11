use nereids_transmission::Role;
use nereids_transmission::fit::{ModelError, TransmissionError};

pub(super) fn parameter(role: Role, groups: &[crate::FitGroup]) -> String {
    match role {
        Role::Density(i) => groups.get(i).map_or_else(
            || format!("density of group {}", i + 1),
            crate::FitGroup::density_name,
        ),
        Role::Temperature => "temperature".into(),
        Role::Normalization(i) => format!("normalization coefficient {}", i + 1),
        Role::Background(i) => format!("background coefficient {}", i + 1),
        Role::TimeZero => "time origin".into(),
        Role::FlightPath => "flight path".into(),
        Role::Resolution(i) => format!("resolution parameter {}", i + 1),
    }
}

pub(super) fn model_error(error: ModelError, groups: &[crate::FitGroup]) -> String {
    match error {
        ModelError::InvalidConfiguration("normalization reference energy") => {
            "Normalization needs a positive reference energy or an included energy bin.".into()
        }
        ModelError::InvalidConfiguration(reason) => {
            format!("Check the transmission settings for {reason}.")
        }
        ModelError::OutsideBounds(role) => {
            format!(
                "Choose a start within the bounds for {}.",
                parameter(role, groups)
            )
        }
        ModelError::InvalidTimes => "Check the detector times, bin edges and time origin.".into(),
        ModelError::NonFiniteOutput => {
            "Check the parameter starts and reduce the fit window.".into()
        }
        ModelError::DifferenceStep(role) => format!(
            "Widen the bounds for {} to evaluate its derivative.",
            parameter(role, groups)
        ),
        ModelError::CrossSection(error) => format!("Check the isotope data. {error}"),
        ModelError::Resolution(error) => format!("Check the pulse shape. {error}"),
    }
}

pub(super) fn fit_error(error: TransmissionError, groups: &[crate::FitGroup]) -> String {
    match error {
        TransmissionError::Model(error) => model_error(error, groups),
        TransmissionError::InvalidInput => "Check the lengths and values of the transmission inputs.".into(),
        TransmissionError::NoResonance => "Include a resonance in the fit window.".into(),
        TransmissionError::InvalidReference => "Reference calibration requires a known composition with positive total density, a valid temperature and a free geometry or resolution parameter.".into(),
        TransmissionError::InvalidSigma { point } => format!("Check the uncertainty at bin {}.", point + 1),
        TransmissionError::NonFinitePrediction { point } => format!("Check the model settings for bin {}.", point + 1),
        TransmissionError::NonFiniteJacobian { point, role } => format!("Check the bounds for {} at bin {}.", parameter(role, groups), point + 1),
        TransmissionError::InsufficientPoints { included, free } => format!("The fit has {included} usable bins for {free} free parameters. Include more bins or fix parameters."),
        TransmissionError::LostSensitivity { role } => format!("Fix {} or extend the fit window.", parameter(role, groups)),
        TransmissionError::SingularNormalMatrix => "Fix one of the correlated parameters or include more data.".into(),
        TransmissionError::ArithmeticOverflow => "Reduce the parameter starts or narrow the energy range.".into(),
        TransmissionError::IterationLimit(last) => format!("The fit reached its limit of {} iterations (chi-square {:.2}).", last.iterations, last.chi_square),
        TransmissionError::GridNotConverged { level, max_grid_shift } => {
            let mut message = format!("Narrow the fit window or refine the pulse grid beyond level {level}.");
            if let Some(shift) = max_grid_shift {
                message.push_str(&format!(" Largest shift: {shift:.3e} standard errors."));
            }
            message
        }
    }
}

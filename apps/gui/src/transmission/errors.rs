use nereids_transmission::Role;
use nereids_transmission::fit::{ModelError, TransmissionError};

fn parameter(role: Role) -> String {
    match role {
        Role::Density(i) => format!("density of group {}", i + 1),
        Role::Temperature => "temperature".into(),
        Role::Normalization(i) => format!("normalization coefficient {}", i + 1),
        Role::Background(i) => format!("background coefficient {}", i + 1),
        Role::TimeZero => "time origin".into(),
        Role::FlightPath => "flight path".into(),
        Role::Resolution(i) => format!("resolution parameter {}", i + 1),
    }
}

pub(super) fn model_error(error: ModelError) -> String {
    match error {
        ModelError::InvalidConfiguration("normalization reference energy") => {
            "Normalization needs a positive reference energy or an included energy bin.".into()
        }
        ModelError::InvalidConfiguration(reason) => {
            format!("Invalid transmission settings: {reason}.")
        }
        ModelError::OutsideBounds(role) => {
            format!("The {} is outside its bounds.", parameter(role))
        }
        ModelError::InvalidTimes => "Check the detector times, bin edges and time origin.".into(),
        ModelError::NonFiniteOutput => "The model predicted a non-finite transmission.".into(),
        ModelError::DifferenceStep(role) => format!(
            "Cannot evaluate the derivative for {} within its bounds.",
            parameter(role)
        ),
        ModelError::CrossSection(error) => error.to_string(),
        ModelError::Resolution(error) => error.to_string(),
    }
}

pub(crate) fn fit_error(error: TransmissionError) -> String {
    match error {
        TransmissionError::PreOriginLimit(error) => format!("The fit is pressing against the pre-origin limit. {error}"),
        TransmissionError::Model(error) => model_error(error),
        TransmissionError::InvalidInput => "Check the lengths and values of the transmission inputs.".into(),
        TransmissionError::NoResonance => "The included energy bins contain no resonance.".into(),
        TransmissionError::InvalidReference => "Reference calibration requires a known composition with positive total density, a valid temperature and a free geometry or resolution parameter.".into(),
        TransmissionError::InvalidSigma { point } => format!("Check the uncertainty at bin {}.", point + 1),
        TransmissionError::NonFinitePrediction { point } => format!("The predicted transmission is non-finite at bin {}.", point + 1),
        TransmissionError::NonFiniteJacobian { point, role } => format!("The derivative for {} is non-finite at bin {}.", parameter(role), point + 1),
        TransmissionError::InsufficientPoints { included, free } => format!("The fit has {included} usable bins for {free} free parameters."),
        TransmissionError::LostSensitivity { role } => format!("The model lost sensitivity to {}.", parameter(role)),
        TransmissionError::SingularNormalMatrix => "The data cannot distinguish the free fit parameters.".into(),
        TransmissionError::ArithmeticOverflow => "The fit exceeded the numerical range.".into(),
        TransmissionError::IterationLimit(last) => format!("The fit reached its limit of {} iterations (chi-square {:.2}).", last.iterations, last.chi_square),
        TransmissionError::GridNotConverged { level, max_grid_shift } => {
            let mut message = format!("The prediction grid did not converge at refinement level {level}.");
            if let Some(shift) = max_grid_shift {
                message.push_str(&format!(" Largest shift: {shift:.3e} standard errors."));
            }
            message
        }
    }
}

use crate::{AnalysisError, Bound, FitPath, FitStop, ModelContext, Statistic};
use nereids_transmission::Role;
use nereids_transmission::fit::ActiveBound;
use nereids_transmission::fit::{ModelError, TransmissionError};

pub(super) fn parameter(role: Role, groups: &[crate::FitGroup]) -> String {
    use crate::EstimateRole as E;
    match role {
        Role::Density(i) => match groups.get(i) {
            Some(g) => E::Density(g),
            None => return format!("density of group {}", i + 1),
        },
        Role::Temperature => E::Temperature,
        Role::Normalization(i) => E::Normalization(i),
        Role::Background(i) => E::Background(i),
        Role::TimeZero => E::TimeOrigin,
        Role::FlightPath => E::FlightPath,
        Role::Resolution(i) => E::Resolution(i),
    }
    .name()
}

pub(super) fn model_error(error: ModelError) -> String {
    match error {
        ModelError::InvalidConfiguration("normalization reference energy") => {
            "Supply a positive normalization reference energy or include an energy bin.".into()
        }
        ModelError::InvalidConfiguration(reason) => {
            format!("Check the transmission settings for {reason}.")
        }
        ModelError::OutsideBounds(role) => {
            format!("Choose a start within the bounds for {}.", role)
        }
        ModelError::InvalidTimes => "Check the detector times, bin edges and time origin.".into(),
        ModelError::NonFiniteOutput => {
            "Check the parameter starts and reduce the fit window.".into()
        }
        ModelError::DifferenceStep(role) => {
            format!("Widen the bounds for {} to evaluate its derivative.", role)
        }
        ModelError::CrossSection(error) => format!("Check the isotope data. {error}"),
        ModelError::Resolution(error) => crate::AnalysisError::from(error).to_string(),
    }
}

fn fit_error(error: TransmissionError) -> String {
    match error {
        TransmissionError::Model(error) => model_error(error),
        TransmissionError::InvalidInput => "Check the lengths and values of the transmission inputs.".into(),
        TransmissionError::NoResonance => "Include a resonance in the fit window.".into(),
        TransmissionError::InvalidReference => "Supply a reference with known composition, positive density and valid temperature. Free a geometry or resolution parameter.".into(),
        TransmissionError::InvalidSigma { point } => format!("Check the uncertainty at bin {}.", point + 1),
        TransmissionError::NonFinitePrediction { point } => format!("Check the model settings for bin {}.", point + 1),
        TransmissionError::NonFiniteJacobian { point, role } => format!("Check the bounds for {role} at bin {}.", point + 1),
        TransmissionError::InsufficientPoints { included, free } => format!("The fit has {included} usable bins for {free} free parameters. Include more bins or fix parameters."),
        TransmissionError::LostSensitivity { role } => format!("Fix {role} or extend the fit window."),
        TransmissionError::SingularNormalMatrix => "Fix one of the correlated parameters or include more data.".into(),
        TransmissionError::ArithmeticOverflow => "Reduce the parameter starts or narrow the energy range.".into(),
        TransmissionError::NoPositiveTransmission | TransmissionError::WorkerStopped(_) | TransmissionError::PreOriginLimit(_) | TransmissionError::IterationLimit(_) | TransmissionError::NoProgress(_) => error.to_string(),
        TransmissionError::GridNotConverged { level, max_grid_shift } => {
            let mut message = format!("Narrow the fit window or refine the pulse grid beyond level {level}.");
            if let Some(shift) = max_grid_shift {
                message.push_str(&format!(" The largest normalized grid change is {shift:.3e} (limit 0.1)."));
            }
            message
        }
    }
}

pub(super) fn bound(value: ActiveBound) -> Bound {
    match value {
        ActiveBound::Free => Bound::Free,
        ActiveBound::Lower => Bound::Lower,
        ActiveBound::Upper => Bound::Upper,
        ActiveBound::Fixed => Bound::Fixed,
    }
}

pub(crate) fn analysis_error(error: TransmissionError) -> AnalysisError {
    use TransmissionError::*;
    if let PreOriginLimit(e) = error {
        return crate::error::pre_origin(e, FitPath::Transmission);
    }
    if let Model(ModelError::Resolution(e)) = error {
        return e.into();
    }
    if matches!(
        error,
        InvalidInput | InvalidReference | Model(ModelError::InvalidConfiguration(_))
    ) {
        return AnalysisError::Input(fit_error(error).into());
    }
    if matches!(error, Model(ModelError::InvalidTimes)) {
        return AnalysisError::Geometry(fit_error(error).into());
    }
    let mut context = ModelContext::default();
    match &error {
        InvalidSigma { point } | NonFinitePrediction { point } => context.bin = Some(*point),
        NonFiniteJacobian { point, role } => {
            context.bin = Some(*point);
            context.parameter = Some(role.clone());
        }
        LostSensitivity { role } => context.parameter = Some(role.clone()),
        Model(ModelError::OutsideBounds(role) | ModelError::DifferenceStep(role)) => {
            context.parameter = Some(role.clone());
        }
        InsufficientPoints { included, free } => {
            context.included = Some(*included);
            context.free = Some(*free);
        }
        GridNotConverged {
            level,
            max_grid_shift,
        } => {
            context.level = Some(*level);
            context.max_grid_shift = *max_grid_shift;
        }
        IterationLimit(last) | NoProgress(last) => {
            return AnalysisError::Convergence {
                message: error.to_string(),
                last: Box::new(FitStop {
                    parameters: last.parameters.iter().map(|p| p.value).collect(),
                    parameter_names: last.parameters.iter().map(|p| p.name.clone()).collect(),
                    active_bounds: last.parameters.iter().map(|p| bound(p.bound)).collect(),
                    moving: last.moving.clone(),
                    insensitive: last.insensitive.clone(),
                    cancelled: last.cancelled,
                    no_progress: matches!(error, NoProgress(_)),
                    refinement_level: last.refinement_level,
                    statistic: Some(Statistic::ChiSquare(last.chi_square)),
                    iterations: last.iterations,
                    cause: last.response_error.as_ref().map(|e| e.to_string()),
                    ..Default::default()
                }),
            };
        }
        _ => {}
    }
    if matches!(
        error,
        InsufficientPoints { .. } | Model(ModelError::OutsideBounds(_))
    ) {
        return AnalysisError::Input(
            crate::Diagnostic::from(fit_error(error)).with_context(context),
        );
    }
    let message = match error {
        Model(ModelError::CrossSection(reason)) => {
            crate::Diagnostic::explained("Check the isotope data.", reason)
        }
        GridNotConverged { .. } => crate::Diagnostic::explained(
            "Narrow the fit window or refine the pulse grid.",
            fit_error(error),
        ),
        _ => fit_error(error).into(),
    };
    AnalysisError::Model {
        message,
        context: Box::new(context),
    }
}

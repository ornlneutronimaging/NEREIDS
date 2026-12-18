use super::{Estimate, ModelError};

#[derive(Debug)]
pub struct LastIterate {
    pub refinement_level: usize,
    pub insensitive: Vec<String>,
    pub moving: Vec<String>,
    pub cancelled: bool,
    pub response_error: Option<Box<nereids_physics::resolution::ResolutionError>>,
    pub parameters: Vec<Estimate>,
    pub chi_square: f64,
    pub iterations: usize,
}

#[derive(Debug, thiserror::Error)]
pub enum TransmissionError {
    #[error("First start — {0} Second start — {1}")]
    BothStarts(Box<Self>, Box<Self>),
    #[error(transparent)]
    WorkerStopped(#[from] nereids_core::solver::PixelWorkerStopped),
    #[error("The fit is pressing against the pre-origin limit. {0}")]
    PreOriginLimit(nereids_physics::resolution::ResolutionError),
    #[error("Check the lengths and values of the transmission inputs.")]
    InvalidInput,
    #[error("{0}")]
    Model(ModelError),
    #[error(
        "Cannot estimate a finite density without a positive transmission. Include bins with transmitted signal."
    )]
    NoPositiveTransmission,
    #[error("The included bins contain no resonance for the temperature fit.")]
    NoResonance,
    #[error(
        "Supply a known positive reference density, a valid temperature and a free instrument parameter."
    )]
    InvalidReference,
    #[error("Invalid standard uncertainty at bin {point}.")]
    InvalidSigma { point: usize },
    #[error("Non-finite prediction at bin {point}.")]
    NonFinitePrediction { point: usize },
    #[error("Non-finite derivative for {role} at bin {point}.")]
    NonFiniteJacobian { point: usize, role: String },
    #[error("The fit has {included} usable bins for {free} free parameters.")]
    InsufficientPoints { included: usize, free: usize },
    #[error("The model lost sensitivity to {role}.")]
    LostSensitivity { role: String },
    #[error("The data cannot distinguish the free fit parameters.")]
    SingularNormalMatrix,
    #[error("The fit exceeded the floating-point range.")]
    ArithmeticOverflow,
    #[error("{0}")]
    IterationLimit(LastIterate),
    #[error("No feasible step reduced chi-square {} after {} iterations. Active bounds ({}), insensitive parameters ({}).{}", .0.chi_square, .0.iterations, .0.bound_names(), names(.0.insensitive.iter()), .0.diagnostic())]
    NoProgress(LastIterate),
    #[error("The prediction grid did not converge at refinement level {level}.")]
    GridNotConverged {
        level: usize,
        max_grid_shift: Option<f64>,
    },
}

fn names<'a>(roles: impl Iterator<Item = &'a String>) -> String {
    let names = roles.map(ToString::to_string).collect::<Vec<_>>();
    if names.is_empty() {
        "none".into()
    } else {
        names.join(", ")
    }
}

impl LastIterate {
    fn diagnostic(&self) -> String {
        self.response_error
            .as_ref()
            .map(|e| format!(" {e}"))
            .unwrap_or_default()
    }

    fn bound_names(&self) -> String {
        use super::ActiveBound;
        names(
            self.parameters
                .iter()
                .filter(|p| matches!(p.bound, ActiveBound::Lower | ActiveBound::Upper))
                .map(|p| &p.name),
        )
    }
}

impl From<ModelError> for TransmissionError {
    fn from(error: ModelError) -> Self {
        match error {
            ModelError::Resolution(
                nereids_physics::resolution::ResolutionError::GridNotConverged { level },
            ) => Self::GridNotConverged {
                level,
                max_grid_shift: None,
            },
            other => Self::Model(other),
        }
    }
}

impl std::fmt::Display for LastIterate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let stop = if self.cancelled {
            "cancelled"
        } else {
            "reached the iteration limit"
        };
        write!(
            f,
            "Fit {stop} after {} iterations at chi-square {:.6}. Inspect the last parameters and active bounds before restarting.{}",
            self.iterations,
            self.chi_square,
            self.diagnostic()
        )
    }
}

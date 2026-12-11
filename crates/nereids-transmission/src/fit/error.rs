use super::{Estimate, ModelError, Role};

#[derive(Debug)]
pub struct LastIterate {
    pub moving: Vec<Role>,
    pub cancelled: bool,
    pub parameters: Vec<Estimate>,
    pub chi_square: f64,
    pub iterations: usize,
}

#[derive(Debug, thiserror::Error)]
pub enum TransmissionError {
    #[error("Check the lengths and values of the transmission inputs.")]
    InvalidInput,
    #[error("{0}")]
    Model(ModelError),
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
    NonFiniteJacobian { point: usize, role: Role },
    #[error("The fit has {included} usable bins for {free} free parameters.")]
    InsufficientPoints { included: usize, free: usize },
    #[error("The model lost sensitivity to {role}.")]
    LostSensitivity { role: Role },
    #[error("The data cannot distinguish the free fit parameters.")]
    SingularNormalMatrix,
    #[error("The fit exceeded the floating-point range.")]
    ArithmeticOverflow,
    #[error("{0}")]
    IterationLimit(LastIterate),
    #[error("The prediction grid did not converge at refinement level {level}.")]
    GridNotConverged {
        level: usize,
        max_grid_shift: Option<f64>,
    },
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
            "Fit {stop} after {} iterations at chi-square {:.6}. Inspect the last parameters and active bounds before restarting.",
            self.iterations, self.chi_square
        )
    }
}

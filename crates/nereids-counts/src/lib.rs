mod beam_spline;
mod fit;
mod flight_time;
mod model;
mod poisson;
mod types;

pub use beam_spline::{BeamSpline, SplineError};
pub use fit::{
    CountsCube, CountsMap, Progress, fit_counts, fit_open_beam_shape, map_counts,
    predict_counts_at_level,
};
pub use flight_time::{FlightTimeGrid, GridError};
pub use poisson::ActiveBound;
pub use types::*;
mod calibrate;
pub use calibrate::{CalibrationKernel, Reference, calibrate_counts};

#[cfg(test)]
mod model_tests;
pub use nereids_core::units::EnergyScale;
pub use nereids_physics::calibration::{Calibration, CalibrationBound, CalibrationRole};
pub use nereids_physics::resolution::{GaussianParams, Resolution};

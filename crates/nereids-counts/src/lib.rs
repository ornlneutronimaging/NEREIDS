mod fit;
mod flight_time;
mod model;
mod poisson;
mod profile;
mod sensitivity;
mod types;

pub use fit::{
    CountsCube, CountsMap, Progress, fit_counts, fit_counts_with_control, map_counts,
    replay_counts_at_level, visit_counts_pixels,
};
pub use flight_time::{FlightTimeGrid, GridError};
pub use poisson::ActiveBound;
pub use types::*;
mod calibrate;

/// Minimum spectrum length for parallel calibration derivatives.
pub const MIN_PARALLEL_CALIBRATION_BINS: usize = 1024;

pub use calibrate::{CalibrationKernel, Reference, calibrate_counts, calibrate_counts_with_cancel};

use nereids_physics::calibration::CalibrationStatistics;
pub fn calibrate_counts_with_control(
    data: &CountsData,
    reference: &Reference,
    config: &CountsConfig,
    control: &FitControl,
) -> Result<(Calibration, CalibrationStatistics), CountsError> {
    calibrate_counts_with_cancel(data, reference, config, control, &|| false)
}

pub use calibrate::{predict_counts_at_level, predict_counts_with_support};

#[cfg(test)]
mod model_tests;
pub use nereids_core::{solver::FitControl, units::EnergyScale};
pub use nereids_physics::calibration::{Calibration, CalibrationBound, CalibrationRole};
pub use nereids_physics::resolution::{GaussianParams, Resolution};

pub(crate) use nereids_analysis::calibration::{load, save};

use nereids_core::records::SavedCalibration;
use nereids_physics::{calibration::Calibration, resolution::Resolution};
use std::sync::Arc;

/// Keep the shared pulse table when taking an input snapshot.
#[derive(Clone)]
pub(crate) enum Input {
    Live(Calibration),
    Recorded(SavedCalibration),
}

impl PartialEq for Input {
    fn eq(&self, other: &Self) -> bool {
        use Input::{Live, Recorded};
        match (self, other) {
            (Live(a), Live(b)) => {
                if let (Resolution::Tabulated(x), Resolution::Tabulated(y)) =
                    (&a.resolution, &b.resolution)
                    && Arc::ptr_eq(x, y)
                {
                    return a.energy_scale == b.energy_scale
                        && a.covariance_roles == b.covariance_roles
                        && a.values == b.values
                        && a.active_bounds == b.active_bounds
                        && a.covariance == b.covariance;
                }
                save(a) == save(b)
            }
            (Recorded(a), Recorded(b)) => a == b,
            (Live(a), Recorded(b)) | (Recorded(b), Live(a)) => save(a) == *b,
        }
    }
}

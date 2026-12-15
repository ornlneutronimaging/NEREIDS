use super::settings::{SavedCalibration, SavedLaw, SavedResolution};
use serde::{Deserialize, Serialize};

type Law = (String, Vec<f64>);
type Pulse = (Law, f64, Law, Option<f64>, Option<f64>);

#[derive(Serialize, Deserialize)]
pub(crate) struct CalibrationRecord {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    reference_support: Option<super::ReferenceSupport>,
    t0_us: f64,
    flight_path_m: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    resolution_path_m: Option<f64>,
    covariance_roles: Vec<String>,
    values: Vec<f64>,
    active_bounds: Vec<Option<String>>,
    covariance: Vec<Vec<Option<f64>>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    gaussian: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    ref_energies: Option<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    kernels: Option<Vec<(Vec<f64>, Vec<f64>)>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    moderator: Option<Pulse>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    grid: Option<(f64, f64, usize, usize)>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    automatic_moderator_grid: bool,
}

fn law(value: SavedLaw) -> Law {
    match value {
        SavedLaw::Constant(x) => ("constant".into(), vec![x]),
        SavedLaw::SqrtE(a, b) => ("sqrt_energy".into(), vec![a, b]),
        SavedLaw::InverseLambda(a, b) => ("inverse_lambda".into(), vec![a, b]),
        SavedLaw::ExpMilliEv(x) => ("exp_mev".into(), vec![x]),
    }
}
fn parse_law((name, p): Law) -> Result<SavedLaw, String> {
    match (name.as_str(), p.as_slice()) {
        ("constant", [x]) => Ok(SavedLaw::Constant(*x)),
        ("sqrt_energy", [a, b]) => Ok(SavedLaw::SqrtE(*a, *b)),
        ("inverse_lambda", [a, b]) => Ok(SavedLaw::InverseLambda(*a, *b)),
        ("exp_mev", [x]) => Ok(SavedLaw::ExpMilliEv(*x)),
        _ => Err("Check the moderator energy law.".into()),
    }
}

impl From<SavedCalibration> for CalibrationRecord {
    fn from(c: SavedCalibration) -> Self {
        let mut record = Self {
            reference_support: c.reference_support,
            t0_us: c.time_zero_us,
            flight_path_m: c.flight_path_m,
            resolution_path_m: (c.resolution_path_m != c.flight_path_m)
                .then_some(c.resolution_path_m),
            covariance_roles: c.roles,
            values: c.values,
            active_bounds: c.bounds,
            covariance: c.covariance,
            gaussian: None,
            kernels: None,
            ref_energies: None,
            moderator: None,
            grid: None,
            automatic_moderator_grid: false,
        };
        match c.resolution {
            SavedResolution::Gaussian { widths } => record.gaussian = Some(widths),
            SavedResolution::Tabulated { energies, kernels } => {
                record.ref_energies = Some(energies);
                record.kernels = Some(kernels);
            }
            SavedResolution::Moderator {
                automatic,
                alpha,
                beta,
                storage,
                burst_sigma_us,
                channel_fwhm_us,
                energy_bounds: [lo, hi],
                grid_shape: [n, m],
            } => {
                record.moderator = Some((
                    law(alpha),
                    beta,
                    law(storage),
                    burst_sigma_us,
                    channel_fwhm_us,
                ));
                record.automatic_moderator_grid = automatic;
                record.grid = Some((lo, hi, n, m));
            }
        }
        record
    }
}
impl TryFrom<CalibrationRecord> for SavedCalibration {
    type Error = String;
    fn try_from(c: CalibrationRecord) -> Result<Self, String> {
        let resolution = match (c.gaussian, c.ref_energies, c.kernels, c.moderator, c.grid) {
            (Some(widths), None, None, None, None) => SavedResolution::Gaussian { widths },
            (None, Some(energies), Some(kernels), None, None) => {
                SavedResolution::Tabulated { energies, kernels }
            }
            (
                None,
                None,
                None,
                Some((a, beta, r, burst_sigma_us, channel_fwhm_us)),
                Some((lo, hi, n, m)),
            ) => SavedResolution::Moderator {
                automatic: c.automatic_moderator_grid,
                alpha: parse_law(a)?,
                beta,
                storage: parse_law(r)?,
                burst_sigma_us,
                channel_fwhm_us,
                energy_bounds: [lo, hi],
                grid_shape: [n, m],
            },
            _ => return Err("Supply a single complete resolution family.".into()),
        };
        Ok(Self {
            reference_support: c.reference_support,
            time_zero_us: c.t0_us,
            flight_path_m: c.flight_path_m,
            resolution_path_m: c.resolution_path_m.unwrap_or(c.flight_path_m),
            resolution,
            roles: c.covariance_roles,
            values: c.values,
            bounds: c.active_bounds,
            covariance: c.covariance,
        })
    }
}

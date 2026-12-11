use crate::AnalysisError;
use nereids_core::units::EnergyScale;

pub(crate) fn resolution_error(
    error: nereids_physics::resolution::ResolutionError,
) -> AnalysisError {
    use nereids_physics::resolution::ResolutionError::*;
    match error {
        InvalidFlightPath => {
            AnalysisError::Geometry("Supply a finite positive flight path.".into())
        }
        InvalidTime | FlightGrid(_) => {
            AnalysisError::Geometry(format!("Check the detector times and bin edges. {error}"))
        }
        _ => AnalysisError::Input(format!(
            "Check the pulse shape and resolution grid. {error}"
        )),
    }
}
use nereids_io::settings::{SavedCalibration, SavedLaw, SavedResolution};
use nereids_physics::calibration::{Calibration, CalibrationBound, CalibrationRole};
use nereids_physics::resolution::ikeda_carpenter::{
    EnergyLaw, IkedaCarpenterParams, SynthesisGrid,
};
use nereids_physics::resolution::{
    GaussianParams, IkedaCarpenter, Resolution, TabulatedResolution,
};

fn save_law(law: &EnergyLaw) -> SavedLaw {
    match *law {
        EnergyLaw::Const(c) => SavedLaw::Constant(c),
        EnergyLaw::SqrtE { a0, a1 } => SavedLaw::SqrtE(a0, a1),
        EnergyLaw::InverseLambda { a0, a1 } => SavedLaw::InverseLambda(a0, a1),
        EnergyLaw::ExpMilliEv { kappa } => SavedLaw::ExpMilliEv(kappa),
    }
}

fn load_law(law: SavedLaw) -> EnergyLaw {
    match law {
        SavedLaw::Constant(c) => EnergyLaw::Const(c),
        SavedLaw::SqrtE(a0, a1) => EnergyLaw::SqrtE { a0, a1 },
        SavedLaw::InverseLambda(a0, a1) => EnergyLaw::InverseLambda { a0, a1 },
        SavedLaw::ExpMilliEv(kappa) => EnergyLaw::ExpMilliEv { kappa },
    }
}

pub fn save_resolution(resolution: &Resolution) -> SavedResolution {
    match resolution {
        Resolution::Gaussian(g) => SavedResolution::Gaussian {
            widths: [g.delta_t_us(), g.delta_l_m(), g.delta_e_us()],
        },
        Resolution::Tabulated(t) => SavedResolution::Tabulated {
            energies: t.ref_energies().to_vec(),
            kernels: t.kernels().to_vec(),
        },
        Resolution::IkedaCarpenter(ic) => {
            let p = ic.params();
            let g = ic.synthesis_grid();
            SavedResolution::Moderator {
                alpha: save_law(&p.alpha),
                beta: p.beta,
                storage: save_law(&p.r),
                burst_sigma_us: p.burst_sigma_us,
                channel_fwhm_us: p.channel_fwhm_us,
                energy_bounds: [g.e_min_ev, g.e_max_ev],
                grid_shape: [g.n_energies, g.n_tau],
            }
        }
    }
}

pub fn save(cal: &Calibration) -> SavedCalibration {
    let resolution = save_resolution(&cal.resolution);
    SavedCalibration {
        time_zero_us: cal.energy_scale.t0_us,
        flight_path_m: cal.energy_scale.flight_path_m,
        resolution_path_m: cal.resolution.flight_path_m(),
        resolution,
        roles: cal
            .covariance_roles
            .iter()
            .map(|r| format!("{r:?}"))
            .collect(),
        values: cal.values.clone(),
        bounds: cal
            .active_bounds
            .iter()
            .map(|b| b.map(|b| format!("{b:?}")))
            .collect(),
        covariance: cal.covariance.clone(),
    }
}

pub fn resolution(stored: SavedResolution, path: f64) -> Result<Resolution, AnalysisError> {
    match stored {
        SavedResolution::Gaussian { widths: [t, l, e] } => {
            GaussianParams::new(path, t, l, e).map(Resolution::Gaussian)
        }
        SavedResolution::Tabulated { energies, kernels } => {
            TabulatedResolution::from_kernels(energies, kernels, path)
                .map(|t| Resolution::Tabulated(t.into()))
        }
        SavedResolution::Moderator {
            alpha,
            beta,
            storage,
            burst_sigma_us,
            channel_fwhm_us,
            energy_bounds: [e_min_ev, e_max_ev],
            grid_shape: [n_energies, n_tau],
        } => IkedaCarpenter::new(
            IkedaCarpenterParams {
                alpha: load_law(alpha),
                beta,
                r: load_law(storage),
                burst_sigma_us,
                channel_fwhm_us,
            },
            path,
            &SynthesisGrid {
                e_min_ev,
                e_max_ev,
                n_energies,
                n_tau,
            },
        )
        .map(|ic| Resolution::IkedaCarpenter(ic.into())),
    }
    .map_err(resolution_error)
}

pub fn load(cal: SavedCalibration) -> Result<Calibration, AnalysisError> {
    use CalibrationRole::*;
    let resolution = resolution(cal.resolution, cal.resolution_path_m)?;
    let roles = [
        TimeZero,
        FlightPath,
        TimingWidth,
        PathWidth,
        DecayTime,
        WidthScale,
        WidthExponent,
        AlphaSqrt,
        AlphaConstant,
        Beta,
        StorageFraction,
        BurstSigma,
        ChannelFwhm,
    ];
    let covariance_roles = cal
        .roles
        .iter()
        .map(|s| {
            roles
                .iter()
                .copied()
                .find(|r| format!("{r:?}") == *s)
                .ok_or_else(|| {
                    AnalysisError::Input(format!("Check the unknown calibration parameter {s}."))
                })
        })
        .collect::<Result<_, _>>()?;
    let active_bounds = cal
        .bounds
        .into_iter()
        .map(|s| match s.as_deref() {
            None => Ok(None),
            Some("Lower") => Ok(Some(CalibrationBound::Lower)),
            Some("Upper") => Ok(Some(CalibrationBound::Upper)),
            Some(s) => Err(AnalysisError::Input(format!(
                "Check the unknown calibration bound {s}."
            ))),
        })
        .collect::<Result<_, _>>()?;
    if !(cal.flight_path_m.is_finite() && cal.flight_path_m > 0.) {
        return Err(AnalysisError::Geometry(
            "Supply a positive calibrated flight path.".into(),
        ));
    }
    Ok(Calibration {
        energy_scale: EnergyScale {
            flight_path_m: cal.flight_path_m,
            t0_us: cal.time_zero_us,
        },
        resolution,
        covariance_roles,
        active_bounds,
        values: cal.values,
        covariance: cal.covariance,
    })
}

pub fn standard_errors(calibration: &Calibration) -> Vec<Option<f64>> {
    calibration
        .covariance
        .iter()
        .enumerate()
        .map(|(i, row)| {
            row.get(i)
                .copied()
                .flatten()
                .filter(|v| v.is_finite() && *v >= 0.)
                .map(f64::sqrt)
        })
        .collect()
}

pub fn gaussian(path: f64, time: f64, length: f64) -> Result<Resolution, AnalysisError> {
    GaussianParams::new(path, time, length, 0.)
        .map(Resolution::Gaussian)
        .map_err(resolution_error)
}
pub fn tabulated(
    table: std::sync::Arc<TabulatedResolution>,
    path: f64,
) -> Result<Resolution, AnalysisError> {
    Resolution::Tabulated(table)
        .with_flight_path(path)
        .map_err(resolution_error)
}

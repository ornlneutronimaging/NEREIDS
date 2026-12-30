use crate::AnalysisError;
use nereids_core::units::EnergyScale;

use nereids_io::settings::{SavedCalibration, SavedLaw, SavedResolution};
use nereids_physics::calibration::{Calibration, CalibrationBound, CalibrationRole};
use nereids_physics::resolution::ikeda_carpenter::{
    EnergyLaw, IkedaCarpenterParams, SynthesisGrid,
};
use nereids_physics::resolution::{
    GaussianParams, IkedaCarpenter, Resolution, TabulatedResolution,
};

/// A previous calibration always supplies the measured scale for bin selection.
pub enum Prior<'a> {
    Fixed(Option<&'a Calibration>),
    ScaleOnly(&'a Calibration),
}

/// Calibrate counts at known temperature with bounded reference densities.
pub fn calibrate_foil<'a>(
    dataset: &crate::Dataset,
    selection: &crate::Selection,
    reference: &crate::Isotopes,
    settings: &crate::FitSettings,
    progress: impl Into<crate::RunControl<'a>>,
) -> Result<crate::CalibrationReport, AnalysisError> {
    if settings.path != crate::FitPath::Counts {
        return Err(AnalysisError::Input(
            "Supply paired counts for foil calibration.".into(),
        ));
    }
    progress.into().checked(|run| {
        crate::run::calibrate_reference(
            dataset,
            selection,
            reference,
            settings,
            Prior::Fixed(None),
            true,
            run,
        )
    })
}

impl<'a> From<Option<&'a Calibration>> for Prior<'a> {
    fn from(c: Option<&'a Calibration>) -> Self {
        Self::Fixed(c)
    }
}

pub const MODERATOR_UNITS: [(&str, &str); 6] = [
    ("slowing-down rate slope", "µs⁻¹ eV⁻¹ᐟ²"),
    ("slowing-down rate intercept", "µs⁻¹"),
    ("storage decay rate", "µs⁻¹"),
    ("storage fraction", "1"),
    ("burst width", "µs"),
    ("channel width", "µs"),
];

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

pub(crate) fn resolution(stored: SavedResolution, path: f64) -> Result<Resolution, AnalysisError> {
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
    .map_err(AnalysisError::from)
}

pub fn load(cal: SavedCalibration) -> Result<Calibration, AnalysisError> {
    use CalibrationRole::*;
    let n = cal.roles.len();
    if !cal.time_zero_us.is_finite()
        || cal.values.len() != n
        || cal.bounds.len() != n
        || cal.covariance.len() != n
        || cal.covariance.iter().any(|row| row.len() != n)
    {
        return Err(AnalysisError::Input(
            "Check the calibration metadata and covariance dimensions.".into(),
        ));
    }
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
                .find(|r| format!("{r:?}") == *s || r.to_string() == *s)
                .ok_or_else(|| {
                    AnalysisError::Input(
                        format!("Check the unknown calibration parameter {s}.").into(),
                    )
                })
        })
        .collect::<Result<_, _>>()?;
    let active_bounds = cal
        .bounds
        .into_iter()
        .map(|s| match s.as_deref() {
            None | Some("free") => Ok(None),
            Some("Undetermined" | "undetermined") => Ok(Some(CalibrationBound::Undetermined)),
            Some("Lower" | "lower") => Ok(Some(CalibrationBound::Lower)),
            Some("Upper" | "upper") => Ok(Some(CalibrationBound::Upper)),
            Some(s) => Err(AnalysisError::Input(
                format!("Check the unknown calibration bound {s}.").into(),
            )),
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

pub fn moderator(
    path: f64,
    values: [f64; 6],
    energy_bounds: [f64; 2],
    grid_shape: [usize; 2],
) -> Result<Resolution, AnalysisError> {
    let [a, b, beta, storage, burst, channel] = values;
    if !burst.is_finite() || !channel.is_finite() || burst < 0. || channel < 0. {
        return Err(AnalysisError::Input(
            "Choose nonnegative moderator widths.".into(),
        ));
    }
    resolution(
        SavedResolution::Moderator {
            alpha: SavedLaw::SqrtE(a, b),
            beta,
            storage: SavedLaw::Constant(storage),
            burst_sigma_us: (burst > 0.).then_some(burst),
            channel_fwhm_us: (channel > 0.).then_some(channel),
            energy_bounds,
            grid_shape,
        },
        path,
    )
}

pub fn gaussian(path: f64, time: f64, length: f64) -> Result<Resolution, AnalysisError> {
    GaussianParams::new(path, time, length, 0.)
        .map(Resolution::Gaussian)
        .map_err(AnalysisError::from)
}
pub fn tabulated(
    table: std::sync::Arc<TabulatedResolution>,
    path: f64,
) -> Result<Resolution, AnalysisError> {
    Resolution::Tabulated(table)
        .with_flight_path(path)
        .map_err(AnalysisError::from)
}

pub fn select_instrument(
    settings: &mut crate::FitSettings,
    calibration: Option<&Calibration>,
    selected: impl FnOnce() -> Result<Option<Resolution>, AnalysisError>,
) -> Result<(), AnalysisError> {
    if calibration.is_none() && settings.instrument.is_none() {
        let pulse = selected()?.as_ref().map(save_resolution);
        use crate::{Param::Fixed, TransmissionInstrument};
        settings.instrument = pulse.map(|r| match r {
            SavedResolution::Gaussian { widths } => {
                TransmissionInstrument::Gaussian(widths.map(Fixed))
            }
            SavedResolution::Tabulated { energies, kernels } => TransmissionInstrument::Tabulated {
                energies,
                kernels,
                reference_ev: crate::defaults::REFERENCE_ENERGY_EV,
                width: crate::defaults::TABLE_WIDTHS.map(Fixed),
            },
            saved => TransmissionInstrument::Measured(saved),
        });
    }
    Ok(())
}

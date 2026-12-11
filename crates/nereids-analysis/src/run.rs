use crate::*;
use nereids_endf::resonance::ResonanceData;
use nereids_io::spectrum::SpectrumUnit;
use nereids_physics::calibration::Calibration;
use nereids_physics::resolution::{GaussianParams, Resolution};
use std::{collections::BTreeMap, sync::Arc};
pub type Isotopes = BTreeMap<(u32, u32), Arc<ResonanceData>>;
pub type Progress<'a> = dyn Fn(usize, usize, Option<f64>) -> bool + 'a;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum FlightPathReason {
    MeasuredTime,
    Calibration,
    Broadening,
    EnergyScale,
}

impl FlightPathReason {
    pub const fn message(self) -> &'static str {
        match self {
            Self::MeasuredTime => {
                "A flight path is required to convert measured times to energy. Enter it in Configure."
            }
            Self::Calibration => {
                "A flight path is required to apply the reference calibration. Enter it in Configure."
            }
            Self::Broadening => {
                "A flight path is required for instrument broadening. Enter it in Configure."
            }
            Self::EnergyScale => {
                "A flight path is required to fit the energy scale. Enter it in Configure."
            }
        }
    }
    pub fn missing(self, geometry: Geometry) -> Option<&'static str> {
        if !geometry
            .flight_path_m
            .is_some_and(|v| v.is_finite() && v > 0.)
        {
            Some(self.message())
        } else if !geometry.time_zero_us.is_some_and(f64::is_finite) {
            Some("Enter a time origin in Configure.")
        } else {
            None
        }
    }
}

pub fn flight_path_reason(
    unit: SpectrumUnit,
    calibrated: bool,
    resolution: bool,
    energy_scale: bool,
) -> Option<FlightPathReason> {
    if unit == SpectrumUnit::TofMicroseconds {
        Some(FlightPathReason::MeasuredTime)
    } else if calibrated {
        Some(FlightPathReason::Calibration)
    } else if resolution {
        Some(FlightPathReason::Broadening)
    } else if energy_scale {
        Some(FlightPathReason::EnergyScale)
    } else {
        None
    }
}

pub fn has_broadening(settings: &FitSettings) -> bool {
    use nereids_io::settings::TransmissionInstrument;
    !matches!(
        &settings.instrument,
        None | Some(TransmissionInstrument::Gaussian([
            Param::Fixed(0.),
            Param::Fixed(0.),
            Param::Fixed(0.)
        ]))
    )
}

pub fn requires_flight_path(dataset: &Dataset, settings: &FitSettings) -> Option<FlightPathReason> {
    flight_path_reason(
        dataset.axis.unit,
        false,
        has_broadening(settings),
        matches!(settings.flight_path_m, Some(Param::Free { .. }))
            || matches!(settings.time_zero_us, Some(Param::Free { .. })),
    )
}

pub(crate) struct Inputs<'a> {
    pub(crate) dataset: &'a Dataset,
    pub(crate) isotopes: &'a Isotopes,
    pub(crate) settings: &'a FitSettings,
    pub(crate) calibration: Option<&'a Calibration>,
    pub(crate) provenance: Arc<Provenance>,
    pub(crate) scale: nereids_core::units::EnergyScale,
    pub(crate) times: Vec<f64>,
    pub(crate) edges: Option<Vec<f64>>,
    pub(crate) excluded: Vec<bool>,
}

impl<'a> Inputs<'a> {
    fn new(
        dataset: &'a Dataset,
        isotopes: &'a Isotopes,
        settings: &'a FitSettings,
        calibration: Option<&'a Calibration>,
    ) -> Result<Self, AnalysisError> {
        if settings.pre_origin_limit != 1e-6 {
            return Err(AnalysisError::Input(
                "Use the supported pulse omission limit of 1e-6.".into(),
            ));
        }
        if settings.path == FitPath::Transmission && settings.max_iterations != 500 {
            return Err(AnalysisError::Input(
                "Use the supported transmission iteration limit of 500.".into(),
            ));
        }
        let reason = requires_flight_path(dataset, settings)
            .or(calibration.map(|_| FlightPathReason::Calibration));
        if let Some(message) = reason.and_then(|r| r.missing(dataset.geometry)) {
            return Err(AnalysisError::Geometry(message.into()));
        }
        let scale = dataset.geometry.scale(reason.is_some())?;
        let measured = calibration.map_or(scale, |c| c.energy_scale);
        let times = dataset.axis.detector_times(scale)?;
        let energies = if measured == scale {
            dataset.axis.energies(scale)?
        } else {
            times.iter().map(|&t| measured.energy_ev(t)).collect()
        };
        let excluded = axis::exclusion_mask(
            &energies,
            &settings.spectrum.excluded,
            settings.spectrum.energy_range_ev,
        )?;
        let edges = dataset.axis.bin_edges_us(scale)?;
        let spec = &settings.spectrum;
        if settings.path == FitPath::Transmission && spec.groups.is_empty() {
            return Err(AnalysisError::Input(
                "Select a loaded isotope or group".into(),
            ));
        }
        settings.validate()?;
        let provenance = Arc::new(Provenance {
            axis: dataset.axis.clone(),
            settings: settings.clone(),
            geometry: dataset.geometry,
            calibration: calibration.map(crate::calibration::save),
        });
        Ok(Self {
            dataset,
            isotopes,
            settings,
            calibration,
            provenance,
            scale,
            times,
            edges,
            excluded,
        })
    }

    pub(crate) fn member(&self, z: u32, a: u32) -> Result<&Arc<ResonanceData>, AnalysisError> {
        self.isotopes
            .get(&(z, a))
            .ok_or_else(|| AnalysisError::Input(format!("Load resonance data for Z={z}, A={a}.")))
    }

    pub(crate) fn counts_calibration(&self) -> Result<Calibration, AnalysisError> {
        if let Some(c) = self.calibration {
            return Ok(c.clone());
        }
        let path = self.scale.flight_path_m;
        let resolution = match &self.settings.instrument {
            None => Resolution::Gaussian(
                GaussianParams::new(path, 0., 0., 0.)
                    .map_err(|e| AnalysisError::Geometry(e.to_string()))?,
            ),
            Some(nereids_io::settings::TransmissionInstrument::Measured(saved)) => {
                calibration::resolution(saved.clone(), path).map_err(AnalysisError::Geometry)?
            }
            Some(nereids_io::settings::TransmissionInstrument::Gaussian(p)) => {
                Resolution::Gaussian(
                    GaussianParams::new(path, p[0].start(), p[1].start(), p[2].start())
                        .map_err(|e| AnalysisError::Geometry(e.to_string()))?,
                )
            }
            Some(nereids_io::settings::TransmissionInstrument::Tabulated {
                energies,
                kernels,
                reference_ev,
                width,
            }) => {
                let table = nereids_physics::resolution::TabulatedResolution::from_kernels(
                    energies.clone(),
                    kernels.clone(),
                    path,
                )
                .and_then(|t| t.width_corrected(width[0].start(), width[1].start(), *reference_ev))
                .map_err(|e| AnalysisError::Input(format!("Check the tabulated pulse. {e}")))?;
                Resolution::Tabulated(Arc::new(table))
            }
            Some(nereids_io::settings::TransmissionInstrument::Moderator {
                energy_bounds,
                grid_shape,
                shape,
            }) => {
                use nereids_io::settings::{SavedLaw, SavedResolution};
                let [a, b, beta, storage, burst, channel] = shape.map(Param::start);
                if burst < 0. || channel < 0. {
                    return Err(AnalysisError::Input(
                        "Choose nonnegative moderator widths.".into(),
                    ));
                }
                calibration::resolution(
                    SavedResolution::Moderator {
                        alpha: SavedLaw::SqrtE(a, b),
                        beta,
                        storage: SavedLaw::Constant(storage),
                        burst_sigma_us: (burst > 0.).then_some(burst),
                        channel_fwhm_us: (channel > 0.).then_some(channel),
                        energy_bounds: *energy_bounds,
                        grid_shape: *grid_shape,
                    },
                    path,
                )
                .map_err(|e| AnalysisError::Input(format!("Check the moderator pulse. {e}")))?
            }
        };
        Ok(Calibration::new(self.scale, resolution))
    }
}

pub fn fit(
    dataset: &Dataset,
    selection: &Selection,
    isotopes: &Isotopes,
    settings: &FitSettings,
    calibration: Option<&Calibration>,
    progress: &Progress<'_>,
) -> Result<FitReport, AnalysisError> {
    let inputs = Inputs::new(dataset, isotopes, settings, calibration)?;
    let data = spectrum(dataset, selection)?;
    if progress(0, settings.max_iterations, None) {
        return Err(cancelled());
    }
    match settings.path {
        FitPath::Transmission => transmission::fit(&inputs, &data),
        FitPath::Counts => counts::fit(&inputs, &data),
    }
}

pub fn calibrate(
    dataset: &Dataset,
    selection: &Selection,
    reference: &Isotopes,
    settings: &FitSettings,
    calibration: Option<&Calibration>,
    progress: &Progress<'_>,
) -> Result<CalibrationReport, AnalysisError> {
    dataset.geometry.scale(true)?;
    let inputs = Inputs::new(dataset, reference, settings, calibration)?;
    let data = spectrum(dataset, selection)?;
    if progress(0, settings.max_iterations, None) {
        return Err(cancelled());
    }
    let (mut cal, stats) = match settings.path {
        FitPath::Transmission => transmission::calibrate(&inputs, &data)?,
        FitPath::Counts => counts::calibrate(&inputs, &data)?,
    };
    let unweighted = matches!(
        dataset.measurement,
        Measurement::Transmission {
            uncertainty: Uncertainty::Unweighted,
            ..
        }
    );
    if unweighted
        && let nereids_physics::calibration::FitStatistic::ChiSquare(value) = stats.statistic
    {
        let variance = Statistic::ChiSquare(value).reduced(stats.degrees_of_freedom);
        for v in cal.covariance.iter_mut().flatten() {
            *v = v.zip(variance).map(|(c, f)| c * f);
        }
    }
    Ok(crate::report::calibration_report(
        (cal, stats),
        inputs.edges.is_some(),
        unweighted,
    ))
}

pub fn map(
    dataset: &Dataset,
    mask: &ndarray::Array2<bool>,
    isotopes: &Isotopes,
    settings: &FitSettings,
    calibration: Option<&Calibration>,
    progress: &Progress<'_>,
) -> Result<MapReport, AnalysisError> {
    let inputs = Inputs::new(dataset, isotopes, settings, calibration)?;
    let coords = dataset.selected(&Selection::Map(mask.clone()))?;
    let fits = if coords.is_empty() {
        Vec::new()
    } else {
        match settings.path {
            FitPath::Transmission => transmission::map(&inputs, &coords, progress)?,
            FitPath::Counts => counts::map(&inputs, &coords, progress)?,
        }
    };
    let (_, h, w) = dataset.shape();
    Ok(crate::report::collect_map(
        inputs.provenance,
        (h, w),
        coords.into_iter().zip(fits),
    ))
}
pub(crate) fn cancelled() -> AnalysisError {
    AnalysisError::Convergence {
        message: "Analysis cancelled. Run again to finish.".into(),
        parameters: vec![],
        statistic: None,
        iterations: 0,
    }
}

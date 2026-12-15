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
                "A flight path is required to convert measured times to energy. Supply its value in metres."
            }
            Self::Calibration => {
                "A flight path is required to apply the reference calibration. Supply its value in metres."
            }
            Self::Broadening => {
                "A flight path is required for instrument broadening. Supply its value in metres."
            }
            Self::EnergyScale => {
                "A flight path is required to fit the energy scale. Supply its value in metres."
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
            Some("Enter the detector time origin in microseconds.")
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
    !matches!(
        settings.instrument,
        None | Some(crate::TransmissionInstrument::NoBroadening)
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

#[derive(Clone)]
pub(crate) struct Inputs<'a> {
    pub(crate) coverage: nereids_physics::resolution::KernelCoverage,
    pub(crate) dataset: &'a Dataset,
    pub(crate) isotopes: &'a Isotopes,
    pub(crate) settings: &'a FitSettings,
    pub(crate) temperature: Param,
    pub(crate) calibration: Option<&'a Calibration>,
    pub(crate) provenance: Arc<Provenance>,
    pub(crate) scale: nereids_core::units::EnergyScale,
    pub(crate) times: Vec<f64>,
    pub(crate) edges: Option<Vec<f64>>,
    pub(crate) excluded: Vec<bool>,
}

enum Operation {
    Fit,
    Calibration,
}

impl<'a> Inputs<'a> {
    pub(super) fn new(
        dataset: &'a Dataset,
        isotopes: &'a Isotopes,
        settings: &'a FitSettings,
        calibration: Option<&'a Calibration>,
    ) -> Result<Self, AnalysisError> {
        Self::for_operation(dataset, isotopes, settings, calibration, Operation::Fit)
    }

    fn for_operation(
        dataset: &'a Dataset,
        isotopes: &'a Isotopes,
        settings: &'a FitSettings,
        calibration: Option<&'a Calibration>,
        operation: Operation,
    ) -> Result<Self, AnalysisError> {
        if settings.instrument.is_none() && calibration.is_none() {
            return Err(AnalysisError::Input(
                "Choose an instrument response or explicitly select None for no broadening.".into(),
            ));
        }
        let calibrating = matches!(operation, Operation::Calibration);
        defaults::validate_pulse(settings)?;
        if !(settings.pre_origin_limit > 0. && settings.pre_origin_limit < 1.) {
            return Err(AnalysisError::Input(
                "Set pre_origin_limit strictly between zero and one.".into(),
            ));
        }
        for (param, measured, name) in [
            (
                settings.time_zero_us,
                dataset.geometry.time_zero_us,
                "time origin",
            ),
            (
                settings.flight_path_m,
                dataset.geometry.flight_path_m,
                "flight path",
            ),
        ] {
            if let Some(param) = param
                && measured != Some(param.start())
            {
                return Err(AnalysisError::Geometry(
                    format!("Use the dataset {name} as the fixed value or starting point.").into(),
                ));
            }
        }
        if settings.path == FitPath::Counts {
            if settings.uniform_flux && dataset.incident_flux.is_some() {
                return Err(AnalysisError::Input(
                    "Choose uniform weighting or incident rates.".into(),
                ));
            }
            if settings.region_nuisance.is_some() {
                return Err(AnalysisError::Input(
                    "Use the transmission path for a regional nuisance fit.".into(),
                ));
            }
            if !calibrating
                && [settings.time_zero_us, settings.flight_path_m]
                    .iter()
                    .any(|p| matches!(p, Some(Param::Free { .. })))
            {
                return Err(AnalysisError::Input(
                    "Use a reference calibration to vary the counts geometry.".into(),
                ));
            }
            use nereids_core::records::TransmissionInstrument::*;
            let instrument: &[Param] = match &settings.instrument {
                Some(Gaussian(p)) => p,
                Some(Tabulated { width, .. }) => width,
                Some(Moderator { .. }) => &[],
                _ => &[],
            };
            if !calibrating && instrument.iter().any(|p| matches!(p, Param::Free { .. })) {
                return Err(AnalysisError::Input(
                    "Fix the counts instrument parameters or use a reference calibration.".into(),
                ));
            }
        }
        if settings.path == FitPath::Transmission {
            if dataset.incident_flux.is_some() && dataset.axis.kind != SpectrumValueKind::BinEdges {
                return Err(AnalysisError::Input(
                    "Supply measured detector bin edges to use an incident flux.".into(),
                ));
            }
            let counts = defaults::fit(vec![], FitPath::Counts);
            if settings.background_shapes.iter().any(Option::is_some)
                || settings.background_scales != counts.background_scales
            {
                return Err(AnalysisError::Input(
                    "Use the counts path for detector background shapes and scales.".into(),
                ));
            }
            if settings.uniform_flux || settings.nodes_per_bin != counts.nodes_per_bin {
                return Err(AnalysisError::Input(
                    "Use the counts path for count quadrature settings.".into(),
                ));
            }
        }
        let reason = requires_flight_path(dataset, settings)
            .or(calibration.map(|_| FlightPathReason::Calibration));
        if let Some(message) = reason.and_then(|r| r.missing(dataset.geometry)) {
            return Err(AnalysisError::Geometry(message.into()));
        }
        let scale = energy_scale(dataset.geometry, reason.is_some())?;
        let measured = calibration.map_or(scale, |c| c.energy_scale);
        let windowed_times = settings.path == FitPath::Transmission
            && settings.spectrum.energy_range_ev.is_some()
            && dataset.axis.unit == SpectrumUnit::TofMicroseconds
            && dataset.axis.kind == SpectrumValueKind::BinCenters;
        let times = if windowed_times {
            dataset.axis.values.clone()
        } else {
            dataset.axis.detector_times(scale)?
        };
        let energies = if windowed_times {
            times
                .iter()
                .map(|&t| {
                    if t <= measured.t0_us {
                        f64::NAN
                    } else {
                        measured.energy_ev(t)
                    }
                })
                .collect()
        } else if measured == scale {
            dataset.axis.energies(scale)?
        } else {
            times.iter().map(|&t| measured.energy_ev(t)).collect()
        };
        let excluded = axis::exclusion_mask(
            &energies,
            &settings.spectrum.excluded,
            settings.spectrum.energy_range_ev,
        )?;
        if settings.spectrum.energy_range_ev.is_some() && excluded.iter().all(|v| *v) {
            return Err(AnalysisError::Input(
                crate::Diagnostic::from(
                    "The fit window contains no usable bins. Widen the fit window.",
                )
                .with_remedy(crate::Remedy::WidenFitRange),
            ));
        }
        let edges = dataset.axis.bin_edges_us(scale)?;
        let spec = &settings.spectrum;
        if settings.path == FitPath::Transmission && spec.groups.is_empty() {
            return Err(AnalysisError::Input(
                "Select a loaded isotope or group".into(),
            ));
        }
        let mut seen = std::collections::BTreeSet::new();
        for group in &spec.groups {
            if !seen.insert(&group.name) {
                return Err(AnalysisError::Input(
                    format!("Duplicate group name '{}'.", group.name).into(),
                ));
            }
        }
        settings.validate()?;
        let temperature = spec.temperature.ok_or_else(|| {
            AnalysisError::Input(
                "Supply the free-gas effective temperature in kelvin or its starting value for a free fit.".into(),
            )
        })?;
        let provenance = Arc::new(Provenance {
            calibration_coverage: Default::default(),
            calibration_transfer: Default::default(),
            residual_screen: Default::default(),
            thickness: Default::default(),
            first_collision: None,
            temperature_model: crate::TEMPERATURE_MODEL.into(),
            scattering_limit: None,
            library_spread_assessed: false,
            evaluations: spec
                .groups
                .iter()
                .flat_map(|g| &g.members)
                .map(|&(z, a, _)| {
                    isotopes
                        .get(&(z, a))
                        .map(|r| r.identity())
                        .ok_or_else(|| AnalysisError::missing_isotope(z, a))
                })
                .collect::<Result<_, _>>()?,
            extensions: axis::flux_extensions(dataset, settings, edges.as_deref(), &excluded)?,
            flux_weighting: if dataset.incident_flux.is_some() {
                "explicit"
            } else if settings.path == FitPath::Counts && !settings.uniform_flux {
                "open"
            } else {
                "uniform"
            }
            .into(),
            endf_library: dataset.endf_library.clone(),
            detected_count: dataset.detected_count,
            axis: dataset.axis.clone(),
            incident_flux: dataset.incident_flux.clone(),
            exposure: match dataset.measurement {
                Measurement::Counts { exposure, .. } => Some(exposure.into()),
                _ => None,
            },
            settings: settings.clone(),
            geometry: dataset.geometry,
            calibration: calibration.map(crate::calibration::save),
        });
        Ok(Self {
            coverage: if settings.extend_response_nearest {
                nereids_physics::resolution::KernelCoverage::nearest()
            } else {
                Default::default()
            },
            dataset,
            isotopes,
            settings,
            temperature,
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
            .ok_or_else(|| AnalysisError::missing_isotope(z, a))
    }

    pub(crate) fn counts_calibration(&self) -> Result<Calibration, AnalysisError> {
        if let Some(c) = self.calibration {
            let mut copy = c.clone();
            copy.resolution.set_coverage(self.coverage.clone());
            return Ok(copy);
        }
        let path = self.scale.flight_path_m;
        let mut resolution = match &self.settings.instrument {
            None | Some(crate::TransmissionInstrument::NoBroadening) => {
                Resolution::Gaussian(GaussianParams::new(path, 0., 0., 0.)?)
            }
            Some(nereids_io::settings::TransmissionInstrument::Measured(saved)) => {
                calibration::resolution(saved.clone(), path)?
            }
            Some(nereids_io::settings::TransmissionInstrument::Gaussian(p)) => {
                Resolution::Gaussian(GaussianParams::new(
                    path,
                    p[0].start(),
                    p[1].start(),
                    p[2].start(),
                )?)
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
                .and_then(|t| {
                    t.width_corrected(width[0].start(), width[1].start(), *reference_ev)
                })?;
                Resolution::Tabulated(Arc::new(table))
            }
            Some(nereids_io::settings::TransmissionInstrument::Moderator {
                energy_bounds,
                grid_shape,
                shape,
            }) => {
                calibration::moderator(path, shape.map(Param::start), *energy_bounds, *grid_shape)?
            }
        };
        resolution.set_coverage(self.coverage.clone());
        Ok(Calibration::new(self.scale, resolution))
    }
}

pub fn predict_bins(
    dataset: &Dataset,
    selection: &Selection,
    isotopes: &Isotopes,
    settings: &FitSettings,
    calibration: Option<&Calibration>,
    beam: &[f64],
    level: usize,
) -> Result<PredictionReport<Arc<Provenance>>, AnalysisError> {
    let inputs = Inputs::new(dataset, isotopes, settings, calibration)?;
    let mut provenance = inputs.provenance.clone();
    if settings.path == FitPath::Transmission && inputs.excluded.iter().any(|&skip| skip) {
        Arc::make_mut(&mut provenance).extensions = axis::flux_extensions(
            dataset,
            settings,
            inputs.edges.as_deref(),
            &vec![false; inputs.times.len()],
        )?;
    }
    let (predicted, minimum) = match settings.path {
        FitPath::Transmission => transmission::predict_bins(&inputs, level),
        FitPath::Counts => counts::predict(&inputs, selection, beam, level),
    }?;
    inputs.record_extensions(&mut provenance);
    Ok(PredictionReport {
        predicted,
        provenance: crate::report::with_support(&provenance, minimum),
    })
}

fn check_estimator(dataset: &Dataset, path: FitPath) -> Result<(), AnalysisError> {
    match (&dataset.measurement, path) {
        (Measurement::Counts { .. }, FitPath::Transmission) => Err(AnalysisError::Input(
            "Use the counts likelihood for paired sample and open-beam data.".into(),
        )),
        (Measurement::Transmission { .. }, FitPath::Counts) => Err(AnalysisError::Input(
            "Use the transmission fit for supplied transmission data.".into(),
        )),
        _ => Ok(()),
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
    check_estimator(dataset, settings.path)?;
    if settings.region_nuisance.is_some() {
        return Err(AnalysisError::Input(
            "Run a transmission map to hold regional nuisance estimates.".into(),
        ));
    }
    let inputs = Inputs::new(dataset, isotopes, settings, calibration)?;
    let notify = |done, value, _| progress(done, settings.max_iterations, Some(value));
    let control = settings.control(&notify);
    let mut result = match settings.path {
        FitPath::Transmission => transmission::fit(
            &inputs,
            &dataset::fit_spectrum(&inputs, selection)?,
            &control,
        ),
        FitPath::Counts => counts::fit(&inputs, selection, &control),
    }?;
    crate::transfer::attach(&inputs, &mut result);
    inputs.record_extensions(&mut result.provenance);
    Ok(result)
}

pub(super) fn parallel_control<'a>(
    settings: &FitSettings,
    progress: &'a dyn Fn(usize, f64, f64) -> bool,
) -> nereids_core::solver::FitControl<'a> {
    let mut control = settings.control(progress);
    control.threads.get_or_insert_with(|| {
        std::env::var("RAYON_NUM_THREADS")
            .ok()
            .and_then(|s| s.parse().ok())
            .filter(|&n| n > 0)
            .unwrap_or_else(|| {
                let cores = std::thread::available_parallelism().map_or(1, usize::from);
                cores.saturating_sub(1).clamp(1, 4)
            })
    });
    control
}

pub(super) fn calibrate_once(
    dataset: &Dataset,
    selection: &Selection,
    reference: &Isotopes,
    settings: &FitSettings,
    calibration: Option<&Calibration>,
    progress: &Progress<'_>,
) -> Result<CalibrationReport, AnalysisError> {
    check_estimator(dataset, settings.path)?;
    if settings.region_nuisance.is_some() {
        return Err(AnalysisError::Input(
            "Run a transmission map to hold regional nuisance estimates.".into(),
        ));
    }
    let mut settings = settings.clone();
    if calibration.is_some() {
        settings.instrument = None;
    }
    let mut settings = defaults::reference(settings, dataset.geometry)?;
    let known = settings.reference.take().unwrap_or_default();
    let temperature = known
        .temperature_k
        .filter(|t| t.is_finite() && *t >= 0.)
        .ok_or_else(|| {
            AnalysisError::Input(
                "Enter the reference temperature in kelvin (free-gas effective temperature)."
                    .into(),
            )
        })?;
    settings.spectrum.temperature = Some(Param::Fixed(temperature));
    let groups = &mut settings.spectrum.groups;
    if known.densities.len() != groups.len() {
        return Err(AnalysisError::Input(
            "Supply one reference density per isotope or group.".into(),
        ));
    }
    for (group, density) in groups.iter_mut().zip(known.densities) {
        group.density = Param::Fixed(density.filter(|d| d.is_finite() && *d >= 0.).ok_or_else(
            || {
                AnalysisError::Input(
                    format!(
                        "Enter the reference density of {} in atoms/barn.",
                        group.name
                    )
                    .into(),
                )
            },
        )?);
    }
    let inputs = Inputs::for_operation(
        dataset,
        reference,
        &settings,
        calibration,
        Operation::Calibration,
    )?;
    let notify = |done, value, _| progress(done, settings.max_iterations, Some(value));
    let control = if settings.path == FitPath::Counts
        && dataset.shape().0 >= nereids_counts::MIN_PARALLEL_CALIBRATION_BINS
    {
        parallel_control(&settings, &notify)
    } else {
        settings.control(&notify)
    };
    let mut region_warning = None;
    let (mut cal, stats) = match settings.path {
        FitPath::Transmission => {
            let data = dataset::fit_spectrum(&inputs, selection)?;
            let fit = transmission::calibrate(&inputs, &data, &control)?;
            region_warning = data.region_warning;
            fit
        }
        FitPath::Counts => counts::calibrate(&inputs, selection, &control)?,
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
    cal.reference_support = crate::support::reference(&inputs, &cal, &stats.residuals, unweighted);
    let mut provenance = inputs.provenance.clone();
    inputs.record_extensions(&mut provenance);
    Ok(crate::report::calibration_report(
        (cal, stats),
        region_warning,
        inputs.edges.is_some(),
        unweighted,
        provenance,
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
    map_with_region(
        dataset,
        mask,
        isotopes,
        settings,
        calibration,
        progress,
        None,
    )
    .map(|(map, _)| map)
}

pub fn map_with_region(
    dataset: &Dataset,
    mask: &ndarray::Array2<bool>,
    isotopes: &Isotopes,
    settings: &FitSettings,
    calibration: Option<&Calibration>,
    progress: &Progress<'_>,
    excluded: Option<&ndarray::Array3<bool>>,
) -> Result<(MapReport, RegionalFit), AnalysisError> {
    check_estimator(dataset, settings.path)?;
    let inputs = Inputs::new(dataset, isotopes, settings, calibration)?;
    if excluded
        .is_some_and(|m| settings.path != FitPath::Transmission || m.dim() != dataset.shape())
    {
        return Err(AnalysisError::Input(
            "Match the exclusion mask to the transmission cube.".into(),
        ));
    }
    let coords = dataset::selected_pixels(dataset, &Selection::Map(mask.clone()))?;
    let mut out = crate::report::empty_map(&inputs, &coords);
    let mut region = RegionalFit::default();
    if !coords.is_empty() {
        match settings.path {
            FitPath::Transmission => {
                region = transmission::map(&inputs, &coords, progress, &mut out, excluded)?
            }
            FitPath::Counts => counts::map(&inputs, &coords, progress, &mut out)?,
        }
    }
    inputs.record_extensions(&mut out.provenance);
    Arc::make_mut(&mut out.provenance).calibration_coverage =
        crate::support::coverage(&inputs, |i| {
            !inputs.excluded[i] && out.domain_excluded.get(i) != Some(&true)
        });
    if let Some(fit) = &mut region.fit {
        inputs.record_extensions(&mut fit.provenance);
        crate::transfer::attach(&inputs, fit);
    }
    out.region_warning = region.fit.as_ref().and_then(|f| f.region_warning.clone());
    out.status_counts = counts_by_status(&out.status);
    out.complete = out.status_counts["unvisited"] == 0;
    crate::spread::attach(&inputs, &mut out, region.fit.as_mut(), excluded.is_some());
    Ok((out, region))
}
pub fn predict_pixel(
    dataset: &Dataset,
    isotopes: &Isotopes,
    map: &MapReport,
    row: usize,
    column: usize,
) -> Result<FitReport, AnalysisError> {
    predict_pixel_with_exclusions(Some(dataset), isotopes, map, row, column, None, None)
}

pub fn predict_pixel_with_exclusions(
    dataset: Option<&Dataset>,
    isotopes: &Isotopes,
    map: &MapReport,
    row: usize,
    column: usize,
    excluded: Option<&[bool]>,
    missing: Option<&[bool]>,
) -> Result<FitReport, AnalysisError> {
    let p = (row, column);
    let estimates = map
        .pixel(row, column)
        .ok_or_else(|| AnalysisError::Input("Select a fitted map pixel.".into()))?
        .map_err(|e| {
            let index = row * map.status.ncols() + column;
            let message = map
                .failure_messages
                .get(&index)
                .cloned()
                .unwrap_or_else(|| e.to_string());
            let details = map.solver_failures.get(&index);
            match e {
                PixelFailure::Input => AnalysisError::Input(match details {
                    Some(SolverFailure::InputContext(context)) => {
                        crate::Diagnostic::from(message).with_context(context.clone())
                    }
                    Some(SolverFailure::Input(detail)) => {
                        crate::Diagnostic::explained(message, detail)
                    }
                    _ => message.into(),
                }),
                PixelFailure::Geometry => AnalysisError::Geometry(message.into()),
                PixelFailure::Model => {
                    let (message, context) = match details {
                        Some(SolverFailure::Model(c, detail)) => {
                            (crate::Diagnostic::explained(message, detail), c.clone())
                        }
                        _ => (message.into(), ModelContext::default()),
                    };
                    AnalysisError::Model {
                        message,
                        context: Box::new(context),
                    }
                }
                PixelFailure::Convergence => AnalysisError::Convergence {
                    message,
                    last: Box::new(match details {
                        Some(SolverFailure::Stopped(last)) => last.clone(),
                        _ => FitStop {
                            iterations: map.iterations[p],
                            ..Default::default()
                        },
                    }),
                },
                PixelFailure::Io => AnalysisError::Io(message.into()),
                PixelFailure::Cancelled => AnalysisError::Cancelled,
            }
        })?;
    let provenance = &map.provenance;
    let bins = provenance.axis.values.len().saturating_sub(usize::from(
        provenance.axis.kind == SpectrumValueKind::BinEdges,
    ));
    let observed = dataset.is_some();
    let mut measurement = if let Some(data) = dataset {
        data.measurement.clone()
    } else {
        let empty = Arc::new(ndarray::Array3::zeros((0, 0, 0)));
        match provenance.exposure {
            Some(exposure) => Measurement::Counts {
                sample: empty.clone(),
                open_beam: empty,
                exposure: exposure.for_replay(),
            },
            None => Measurement::Transmission {
                values: empty,
                uncertainty: Uncertainty::Unweighted,
            },
        }
    };
    match (&mut measurement, provenance.exposure) {
        (Measurement::Counts { exposure, .. }, Some(stored)) => *exposure = stored.for_replay(),
        (Measurement::Transmission { uncertainty, .. }, None) => {
            if map.unweighted {
                *uncertainty = Uncertainty::Unweighted;
            } else if observed && matches!(uncertainty, Uncertainty::Unweighted) {
                return Err(AnalysisError::Input(
                    "Supply the uncertainties used when fitting this map.".into(),
                ));
            }
        }
        _ => {
            return Err(AnalysisError::Input(
                "Supply the measurement used for this map.".into(),
            ));
        }
    }
    let dataset = Dataset {
        endf_library: provenance.endf_library.clone(),
        detected_count: provenance.detected_count,
        axis: provenance.axis.clone(),
        geometry: provenance.geometry,
        measurement,
        pixel_mask: None,
        incident_flux: provenance.incident_flux.clone(),
    };
    let cal = provenance
        .calibration
        .clone()
        .map(calibration::load)
        .transpose()?;
    let mut settings = provenance.settings.clone();
    // Replay reproduces the constant endpoints used by the saved map.
    settings.extend_flux_nearest = true;
    settings.extend_response_nearest = true;
    if cal.is_none() && settings.instrument.is_none() {
        settings.instrument = Some(crate::TransmissionInstrument::NoBroadening);
    }
    let mut inputs = Inputs::new(&dataset, isotopes, &settings, cal.as_ref())?;
    if let Some(mask) = excluded {
        if mask.len() != bins {
            return Err(AnalysisError::Input(
                "Match the exclusion mask to the transmission spectrum.".into(),
            ));
        }
        for (flag, &extra) in inputs.excluded.iter_mut().zip(mask) {
            *flag |= extra;
        }
    }
    let mut report = FitReport {
        pixel_checks: map.checks(row, column).cloned(),
        region_warning: map.region_warning.clone(),
        low_count_warning: weights::replay(map, p),
        weight_warning: map.weight_warning.clone(),
        fitted_calibration: None,
        parameter_names: map.parameter_names.clone(),
        selection: Selection::Pixel(row, column),
        provenance: if provenance.extensions.is_empty() && !inputs.provenance.extensions.is_empty()
        {
            Arc::new(Provenance {
                extensions: inputs.provenance.extensions.clone(),
                ..(**provenance).clone()
            })
        } else {
            provenance.clone()
        },
        undetermined: map
            .names
            .iter()
            .filter(|n| map.estimates[*n].determined[p] == 0)
            .cloned()
            .collect(),
        covariance_names: vec![],
        covariance: vec![],
        default_bound_parameters: crate::report::policy_hits(&settings, &estimates),
        estimates,
        statistic: map.pixel_statistic(p),
        degrees_of_freedom: map.degrees_of_freedom[p],
        termination: match map.termination[p] {
            1 => STATISTICAL,
            2 => STEP_SIZE,
            ROUNDOFF_CODE => ROUNDOFF,
            _ => STATIONARY,
        }
        .into(),
        iterations: map.iterations[p],
        grid: GridDiagnostics {
            uniform_fallback_bins: map.uniform_fallback_bins[p],
            bin_averaged: inputs.edges.is_some(),
            level: usize::from(map.refinement_level[p]),
            max_shift: map.max_shift[p].is_finite().then_some(map.max_shift[p]),
            max_pre_origin_fraction: map
                .max_pre_origin_fraction
                .as_ref()
                .map(|a| a[p])
                .filter(|n| n.is_finite()),
        },
        dropped_bins: map.dropped_bins[p],
        predicted: vec![],
        residuals: crate::report::residuals(std::iter::empty()),
        standardized_residuals: None,
        reference_energy_ev: map.reference_ev[p],
        errors_scaled_by_residual_variance: map.unweighted,
        counts: None,
    };
    match provenance.settings.path {
        FitPath::Transmission => transmission::replay(
            &inputs,
            &map.domain_excluded,
            &mut report,
            observed,
            missing,
        )?,
        FitPath::Counts => counts::replay(&inputs, &mut report, observed)?,
    }
    if observed {
        crate::transfer::attach(&inputs, &mut report);
    }
    if !provenance.extensions.iter().any(|x| x.unit == "eV") {
        inputs.record_extensions(&mut report.provenance);
    }
    Ok(report)
}

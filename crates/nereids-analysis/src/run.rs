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

pub(crate) struct Inputs<'a> {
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
        let prior = calibration.into();
        let mut fit = Self::for_operation(dataset, isotopes, settings, prior, Operation::Fit)?;
        axis::check_tables(&mut fit);
        Ok(fit)
    }

    fn for_operation(
        dataset: &'a Dataset,
        isotopes: &'a Isotopes,
        settings: &'a FitSettings,
        prior: calibration::Prior<'a>,
        operation: Operation,
    ) -> Result<Self, AnalysisError> {
        let (calibration, measured) = match prior {
            calibration::Prior::Fixed(c) => (c, c),
            calibration::Prior::ScaleOnly(c) => (None, Some(c)),
        };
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
        let g = dataset.geometry;
        for (param, measured, name, tolerance) in [
            (settings.time_zero_us, g.time_zero_us, "time origin", 0.),
            (settings.flight_path_m, g.flight_path_m, "flight path", 1e-6),
        ] {
            if let Some(param) = param
                && !measured.is_some_and(|value| {
                    let start = param.start();
                    value == start
                        || (value - start).abs() < tolerance * value.abs().max(start.abs())
                })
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
                return Err(AnalysisError::Input(REGION_COUNTS.into()));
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
        let (scale, axis) = axis::configured_axis(dataset, settings, measured)?;
        let axis::FitAxis {
            times,
            edges,
            excluded,
            light_time_note,
            ..
        } = axis;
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
        let evaluations = spec
            .groups
            .iter()
            .flat_map(|g| &g.members)
            .map(|&(z, a, _)| {
                isotopes
                    .get(&(z, a))
                    .map(|r| r.identity())
                    .ok_or_else(|| AnalysisError::missing_isotope(z, a))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let provenance = Arc::new(Provenance {
            warnings: Vec::new(),
            light_time_note,
            temperature_model: crate::TEMPERATURE_MODEL.into(),
            scattering_limit: None,
            library_spread_assessed: false,
            endf_library: crate::report::evaluation_library(&evaluations, dataset),
            evaluations,
            flux_weighting: if dataset.incident_flux.is_some() {
                "explicit"
            } else if settings.path == FitPath::Counts && !settings.uniform_flux {
                "open"
            } else {
                "uniform"
            }
            .into(),
            detected_count: dataset.detected_count,
            axis: dataset.axis.clone(),
            incident_flux: dataset.incident_flux.clone(),
            exposure: match dataset.measurement {
                Measurement::Counts { exposure, .. } => Some(exposure),
                _ => None,
            },
            settings: settings.clone(),
            geometry: dataset.geometry,
            calibration: measured.map(crate::calibration::save),
        });
        Ok(Self {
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

    pub(crate) fn unweighted(&self) -> bool {
        matches!(
            self.dataset.measurement,
            Measurement::Transmission {
                uncertainty: Uncertainty::Unweighted,
                ..
            }
        )
    }

    pub(crate) fn member(&self, z: u32, a: u32) -> Result<&Arc<ResonanceData>, AnalysisError> {
        self.isotopes
            .get(&(z, a))
            .ok_or_else(|| AnalysisError::missing_isotope(z, a))
    }

    pub(crate) fn counts_calibration(&self) -> Result<Calibration, AnalysisError> {
        if let Some(c) = self.calibration {
            return Ok(c.clone());
        }
        let path = self.scale.flight_path_m;
        let resolution = match &self.settings.instrument {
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
    let (predicted, minimum) = match settings.path {
        FitPath::Transmission => transmission::predict_bins(&inputs, level),
        FitPath::Counts => counts::predict(&inputs, selection, beam, level),
    }?;
    Ok(PredictionReport {
        predicted,
        provenance: crate::report::with_support(&inputs.provenance, minimum),
    })
}

const REGION_COUNTS: &str = "Use the counts fit for paired whole counts. For shared terms, fit the region, then fix its estimates in the counts map at the same reference energy.";

fn check_estimator(data: &Dataset, settings: &FitSettings, map: bool) -> Result<(), AnalysisError> {
    if settings.path == FitPath::Counts {
        return Ok(());
    }
    if let Measurement::Counts {
        sample, open_beam, ..
    } = &data.measurement
        && nereids_io::reduce::counts_pair(&data.axis, sample, open_beam)
    {
        return Err(AnalysisError::Input(REGION_COUNTS.into()));
    }
    if !map && settings.region_nuisance.is_some() {
        return Err(AnalysisError::Input(
            "Run a transmission map to hold regional nuisance estimates.".into(),
        ));
    }
    Ok(())
}

pub fn fit<'a>(
    dataset: &Dataset,
    selection: &Selection,
    isotopes: &Isotopes,
    settings: &FitSettings,
    calibration: Option<&Calibration>,
    progress: impl Into<RunControl<'a>>,
) -> Result<FitReport, AnalysisError> {
    progress.into().checked(|RunControl { progress, stop }| {
        check_estimator(dataset, settings, false)?;
        let inputs = Inputs::new(dataset, isotopes, settings, calibration)?;
        let notify = |done, value, _| progress(done, settings.max_iterations, Some(value));
        let mut control = settings.control(&notify);
        control.stop = stop;
        control.relative_weights = inputs.unweighted();
        match settings.path {
            FitPath::Transmission => transmission::fit(
                &inputs,
                &dataset::masked_spectrum(dataset, selection, Some(&inputs.excluded), stop)
                    .map_err(|e| transmission::at_bin(&inputs, e))?,
                &control,
            ),
            FitPath::Counts => counts::fit(&inputs, selection, &control),
        }
    })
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

/// Start at the dataset geometry and hold any supplied calibration’s pulse unless
/// passed as [`calibration::Prior::ScaleOnly`] to use the response in settings.
pub fn calibrate<'a, 'b>(
    dataset: &Dataset,
    selection: &Selection,
    reference: &Isotopes,
    settings: &FitSettings,
    prior: impl Into<calibration::Prior<'b>>,
    progress: impl Into<RunControl<'a>>,
) -> Result<CalibrationReport, AnalysisError> {
    progress.into().checked(|run| {
        calibrate_reference(dataset, selection, reference, settings, prior.into(), run)
    })
}

fn calibrate_reference(
    dataset: &Dataset,
    selection: &Selection,
    reference: &Isotopes,
    settings: &FitSettings,
    prior: calibration::Prior<'_>,
    RunControl { progress, stop }: RunControl<'_>,
) -> Result<CalibrationReport, AnalysisError> {
    check_estimator(dataset, settings, false)?;
    let mut settings = settings.clone();
    if matches!(prior, calibration::Prior::Fixed(Some(_))) {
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
        let Some(value) = density.filter(|d| d.is_finite() && *d >= 0.) else {
            let message = format!(
                "Enter the reference density of {} in atoms/barn.",
                group.name
            );
            return Err(AnalysisError::Input(message.into()));
        };
        group.density = Param::Fixed(value);
    }
    if groups.iter().all(|group| group.density.start() == 0.) {
        return Err(AnalysisError::Input(
            "Supply a reference with positive total density.".into(),
        ));
    }
    let mut inputs =
        Inputs::for_operation(dataset, reference, &settings, prior, Operation::Calibration)?;
    let notify = |done, value, _| progress(done, settings.max_iterations, Some(value));
    let mut control = if settings.path == FitPath::Counts
        && dataset.shape().0 >= nereids_counts::MIN_PARALLEL_CALIBRATION_BINS
    {
        parallel_control(&settings, &notify)
    } else {
        settings.control(&notify)
    };
    control.stop = stop;
    control.relative_weights = inputs.unweighted();
    let mut region_warning = None;
    let (mut cal, stats) = match settings.path {
        FitPath::Transmission => {
            let data = dataset::masked_spectrum(dataset, selection, Some(&inputs.excluded), stop)
                .map_err(|e| transmission::at_bin(&inputs, e))?;
            let fit = transmission::calibrate(&inputs, &data, &control)?;
            let low = report::spectrum_low(&inputs, &data);
            report::warn_ratio(&mut inputs.provenance, low, None);
            region_warning = data.region_warning;
            fit
        }
        FitPath::Counts => counts::calibrate(&inputs, selection, &control)?,
    };
    counts::warn_floor(&mut inputs.provenance, stats.opaque_floor);
    let unweighted = inputs.unweighted();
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
        region_warning,
        inputs.edges.is_some(),
        unweighted,
        inputs.provenance,
    ))
}

pub fn map<'a>(
    data: &Dataset,
    mask: &ndarray::Array2<bool>,
    isotopes: &Isotopes,
    settings: &FitSettings,
    calibration: Option<&Calibration>,
    run: impl Into<RunControl<'a>>,
) -> Result<MapReport, AnalysisError> {
    map_with_region(data, mask, isotopes, settings, calibration, run, None).map(|(map, _)| map)
}

pub fn map_with_region<'a>(
    dataset: &Dataset,
    mask: &ndarray::Array2<bool>,
    isotopes: &Isotopes,
    settings: &FitSettings,
    calibration: Option<&Calibration>,
    progress: impl Into<RunControl<'a>>,
    excluded: Option<&ndarray::Array3<bool>>,
) -> Result<(MapReport, RegionalFit), AnalysisError> {
    let mut partial = None;
    let mut region = RegionalFit::default();
    let result = progress.into().checked(|run| {
        if excluded
            .is_some_and(|m| settings.path != FitPath::Transmission || m.dim() != dataset.shape())
        {
            return Err(AnalysisError::Input(
                "Match the exclusion mask to the transmission cube.".into(),
            ));
        }
        let coords = dataset::selected_pixels(dataset, &Selection::Map(mask.clone()))?;
        if !excluded.is_some_and(|cube| cube.outer_iter().any(|bin| coords.iter().any(|&p| bin[p])))
        {
            check_estimator(dataset, settings, true)?;
        }
        let mut inputs = Inputs::new(dataset, isotopes, settings, calibration)?;
        if coords.is_empty() {
            Arc::make_mut(&mut inputs.provenance).warnings.clear();
        }
        let out = crate::report::empty_map(&inputs, &coords);
        let (out, inputs, coords) = partial.insert((out, inputs, coords));
        match settings.path {
            _ if coords.is_empty() || (run.stop)() => Ok(()),
            FitPath::Transmission => {
                transmission::map(inputs, coords, run, out, excluded).map(|r| region = r)
            }
            FitPath::Counts => counts::map(inputs, coords, run, out),
        }
    });
    let cancelled = matches!(result, Err(AnalysisError::Cancelled));
    if !cancelled {
        result?;
    }
    let (mut out, inputs, coords) = partial.ok_or(AnalysisError::Cancelled)?;
    if cancelled && out.threads_used == Some(0) {
        out = crate::report::empty_map(&inputs, &coords);
        region = RegionalFit::default();
    }
    let unvisited = out.status.iter().filter(|&&s| s == UNVISITED).count();
    out.complete = unvisited == 0;
    out.status_counts.insert("unvisited".into(), unvisited);
    Ok((out, region))
}
pub(super) fn replay(
    dataset: Option<&Dataset>,
    isotopes: &Isotopes,
    map: &MapReport,
    p: (usize, usize),
    excluded: Option<&[bool]>,
    missing: Option<&[bool]>,
    stop: &(dyn Fn() -> bool + Sync),
) -> Result<FitReport, AnalysisError> {
    let (row, column) = p;
    let estimates = map
        .pixel(row, column)
        .ok_or_else(|| {
            let reason = match map.status.get(p) {
                Some(&pixel_status::MASKED) => "This pixel was masked.",
                Some(&UNVISITED) => "This pixel was not visited.",
                _ => "Select a fitted map pixel.",
            };
            AnalysisError::Input(reason.into())
        })?
        .map_err(|e| {
            let message = map
                .failure_messages
                .get(&(row * map.status.ncols() + column))
                .cloned()
                .unwrap_or_else(|| e.to_string());
            let details = map
                .solver_failures
                .get(&(row * map.status.ncols() + column));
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
                exposure,
            },
            None => Measurement::Transmission {
                values: empty,
                uncertainty: Uncertainty::Unweighted,
            },
        }
    };
    match (&mut measurement, provenance.exposure) {
        (Measurement::Counts { exposure, .. }, Some(stored)) => *exposure = stored,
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
    if cal.is_none() && settings.instrument.is_none() {
        settings.instrument = Some(crate::TransmissionInstrument::NoBroadening);
    }
    let mut inputs = Inputs::new(&dataset, isotopes, &settings, cal.as_ref())?;
    report::check_replay(provenance, Arc::make_mut(&mut inputs.provenance))?;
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
    let stop_message = map.stop_messages.get(&(row * map.status.ncols() + column));
    let mut report = FitReport {
        region_warning: None,
        fitted_calibration: None,
        parameter_names: map.parameter_names.clone(),
        selection: Selection::Pixel(row, column),
        provenance: provenance.clone(),
        undetermined: map
            .names
            .iter()
            .filter(|n| map.estimates[*n].determined[p] == 0)
            .cloned()
            .collect(),
        covariance_names: vec![],
        covariance: vec![],
        estimates,
        statistic: map.pixel_statistic(p),
        degrees_of_freedom: map.degrees_of_freedom[p],
        stop_message: stop_message.cloned(),
        termination: match map.termination[p] {
            ROUNDOFF_CODE if stop_message.is_some() => SEARCH_STOP,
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
    // Keep setup warnings on replay, without the map-wide count of low-count pixels.
    if provenance.warnings != inputs.provenance.warnings {
        Arc::make_mut(&mut report.provenance)
            .warnings
            .clone_from(&inputs.provenance.warnings);
    }
    match provenance.settings.path {
        FitPath::Transmission => {
            transmission::replay(&inputs, map, &mut report, observed, missing, stop)?
        }
        FitPath::Counts => counts::replay(&inputs, &mut report, observed, stop)?,
    }
    Ok(report)
}

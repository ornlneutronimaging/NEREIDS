use crate::run::Inputs;
use crate::*;
use Parameter::{Fixed, Free};
use nereids_core::units::EnergyScale;
use nereids_endf::resonance::ResonanceData;
use nereids_io::settings::{FitParameter, TransmissionInstrument};
use nereids_physics::calibration::CalibrationStatistics;
use nereids_physics::resolution::Resolution;
use nereids_transmission::fit::*;
use nereids_transmission::{Instrument, Layout, Normalization, Parameter};

mod errors;
fn bound(value: ActiveBound) -> Bound {
    match value {
        ActiveBound::Free => Bound::Free,
        ActiveBound::Lower => Bound::Lower,
        ActiveBound::Upper => Bound::Upper,
        ActiveBound::Fixed => Bound::Fixed,
    }
}

fn parameter(p: FitParameter) -> Parameter {
    match p {
        FitParameter::Fixed(x) => Fixed(x),
        FitParameter::Free {
            start,
            lower,
            upper,
            ..
        } => Free {
            start,
            lower: lower.unwrap_or(f64::NEG_INFINITY),
            upper: upper.unwrap_or(f64::INFINITY),
        },
    }
}
fn instrument(saved: TransmissionInstrument, path: f64) -> Result<Instrument, AnalysisError> {
    use nereids_physics::resolution::{TabulatedResolution, ikeda_carpenter::SynthesisGrid};
    Ok(match saved {
        TransmissionInstrument::NoBroadening => Instrument::Gaussian([Fixed(0.); 3]),
        TransmissionInstrument::Measured(res) => {
            Instrument::Fixed(crate::calibration::resolution(res, path)?)
        }
        TransmissionInstrument::Gaussian(p) => Instrument::Gaussian(p.map(parameter)),
        TransmissionInstrument::Tabulated {
            energies,
            kernels,
            reference_ev,
            width,
        } => Instrument::Tabulated {
            base: TabulatedResolution::from_kernels(energies, kernels, path)?.into(),
            reference_ev,
            width: width.map(parameter),
        },
        TransmissionInstrument::Moderator {
            energy_bounds: [e_min_ev, e_max_ev],
            grid_shape: [n_energies, n_tau],
            shape,
        } => Instrument::Moderator(nereids_physics::resolution::Moderator::new(
            SynthesisGrid {
                e_min_ev,
                e_max_ev,
                n_energies,
                n_tau,
            },
            shape.map(parameter),
        )),
    })
}

fn value(p: Parameter) -> f64 {
    match p {
        Fixed(x) | Free { start: x, .. } => x,
    }
}
fn blank_layout(scale: EnergyScale, temperature: f64, resolution: Option<Resolution>) -> Layout {
    Layout {
        density_scales: vec![],
        densities: vec![],
        temperature_k: Fixed(temperature),
        normalization: Normalization {
            reference_ev: 1.,
            coefficients: [Fixed(1.), Fixed(0.), Fixed(0.)],
        },
        background: [Fixed(0.); 5],
        time_zero_us: Fixed(scale.t0_us),
        path_m: Fixed(scale.flight_path_m),
        instrument: resolution.map_or(Instrument::Gaussian([Fixed(0.); 3]), Instrument::Fixed),
    }
}

pub fn predict(
    energies: &[f64],
    materials: &[(ResonanceData, f64)],
    temp: f64,
    response: &InstrumentResponse,
) -> Result<PredictionReport, AnalysisError> {
    let response = response.for_prediction();
    let resolution = response.resolution();
    let scale = EnergyScale::nominal(resolution.map_or(1., Resolution::flight_path_m));
    let times: Vec<_> = energies.iter().map(|&e| scale.tof_us(e)).collect();
    let groups = materials
        .iter()
        .map(|(r, _)| vec![(r, 1.)])
        .collect::<Vec<_>>();
    let mut layout = blank_layout(scale, temp, resolution.cloned());
    layout.densities = materials.iter().map(|(_, n)| Fixed(*n)).collect();
    let predicted = predict_transmission(&times, &TransmissionConfig::new(&groups, layout))
        .map_err(analysis_error)?;
    Ok(PredictionReport {
        predicted,
        provenance: response.at_temperature(temp, energies, materials, None)?,
    })
}

pub(super) fn analysis_error(error: TransmissionError) -> AnalysisError {
    use TransmissionError::*;
    if let PreOriginLimit(e) = error {
        return crate::error::pre_origin(e, FitPath::Transmission);
    }
    if let Model(ModelError::Resolution(e)) = error {
        return e.into();
    }
    if matches!(
        error,
        InvalidInput | InvalidReference | Model(ModelError::InvalidConfiguration(_))
    ) {
        return AnalysisError::Input(errors::fit_error(error).into());
    }
    if matches!(error, Model(ModelError::InvalidTimes)) {
        return AnalysisError::Geometry(errors::fit_error(error).into());
    }
    let mut context = ModelContext::default();
    match &error {
        InvalidSigma { point } | NonFinitePrediction { point } => context.bin = Some(*point),
        NonFiniteJacobian { point, role } => {
            context.bin = Some(*point);
            context.parameter = Some(role.clone());
        }
        LostSensitivity { role } => context.parameter = Some(role.clone()),
        Model(ModelError::OutsideBounds(role) | ModelError::DifferenceStep(role)) => {
            context.parameter = Some(role.clone());
        }
        InsufficientPoints { included, free } => {
            context.included = Some(*included);
            context.free = Some(*free);
        }
        GridNotConverged {
            level,
            max_grid_shift,
        } => {
            context.level = Some(*level);
            context.max_grid_shift = *max_grid_shift;
        }
        IterationLimit(last) | NoProgress(last) => {
            return AnalysisError::Convergence {
                message: error.to_string(),
                last: Box::new(FitStop {
                    parameters: last.parameters.iter().map(|p| p.value).collect(),
                    parameter_names: last.parameters.iter().map(|p| p.name.clone()).collect(),
                    active_bounds: last.parameters.iter().map(|p| bound(p.bound)).collect(),
                    moving: last.moving.clone(),
                    insensitive: last.insensitive.clone(),
                    cancelled: last.cancelled,
                    no_progress: matches!(error, NoProgress(_)),
                    refinement_level: last.refinement_level,
                    statistic: Some(Statistic::ChiSquare(last.chi_square)),
                    iterations: last.iterations,
                    cause: last.response_error.as_ref().map(|e| e.to_string()),
                    ..Default::default()
                }),
            };
        }
        _ => {}
    }
    if matches!(
        error,
        InsufficientPoints { .. } | Model(ModelError::OutsideBounds(_))
    ) {
        return AnalysisError::Input(
            crate::Diagnostic::from(errors::fit_error(error)).with_context(context),
        );
    }
    let message = match error {
        Model(ModelError::CrossSection(reason)) => {
            crate::Diagnostic::explained("Check the isotope data.", reason)
        }
        GridNotConverged { .. } => crate::Diagnostic::explained(
            "Narrow the fit window or refine the pulse grid.",
            errors::fit_error(error),
        ),
        _ => errors::fit_error(error).into(),
    };
    AnalysisError::Model {
        message,
        context: Box::new(context),
    }
}

fn fit_failure(input: &Inputs<'_>, err: TransmissionError) -> AnalysisError {
    let mut error = analysis_error(err);
    if let AnalysisError::Model { context, .. } = &mut error
        && let Some(bin) = context.bin
        && let Some(&t) = input.times.get(bin)
    {
        context.time_us = Some(t);
        context.energy_ev = Some(
            input
                .calibration
                .map_or(input.scale, |c| c.energy_scale)
                .energy_ev(t),
        );
    }
    error
}

pub(super) fn layout(input: &Inputs<'_>, missing: &[bool]) -> Result<Layout, AnalysisError> {
    let s = input.settings;
    let mut l = blank_layout(input.scale, input.temperature.start(), None);
    let groups = &s.spectrum.groups;
    l.densities = groups.iter().map(|g| parameter(g.density)).collect();
    l.density_scales = groups.iter().map(|g| g.density_scale()).collect();
    l.temperature_k = parameter(input.temperature);
    l.background = s.background.map(parameter);
    if let Some(p) = s.time_zero_us {
        l.time_zero_us = parameter(p);
    }
    if let Some(p) = s.flight_path_m {
        l.path_m = parameter(p);
    }
    if let Some(i) = &s.instrument {
        l.instrument = instrument(i.clone(), input.scale.flight_path_m)?;
    }
    let scale = input.calibration.map_or(input.scale, |c| c.energy_scale);
    let mut excluded = input.excluded.clone();
    for (flag, &absent) in excluded.iter_mut().zip(missing) {
        *flag |= absent;
    }
    l.normalization = Normalization::new(
        s.spectrum.normalization.map(parameter),
        s.spectrum.reference_ev,
        &input.times,
        scale,
        Some(&excluded),
    )
    .map_err(|e| analysis_error(TransmissionError::Model(e)))?;
    if let Some(c) = input.calibration {
        l.apply_calibration(c);
    }
    input.track_instrument(&mut l.instrument);
    Ok(l)
}

fn groups<'a>(input: &'a Inputs<'_>) -> Result<Vec<Vec<(&'a ResonanceData, f64)>>, AnalysisError> {
    input
        .settings
        .spectrum
        .groups
        .iter()
        .map(|g| {
            g.members
                .iter()
                .map(|&(z, a, f)| Ok((input.member(z, a)?.as_ref(), f)))
                .collect()
        })
        .collect()
}

fn observations<'a>(input: &'a Inputs<'_>, data: &'a SpectrumData) -> TransmissionData<'a> {
    TransmissionData {
        times_us: &input.times,
        bin_edges_us: input.edges.as_deref(),
        incident_flux: input.dataset.incident_flux.as_deref(),
        transmission: &data.values,
        sigma: &data.uncertainty,
        excluded: Some(&input.excluded),
    }
}

fn report(
    input: &Inputs<'_>,
    selection: Selection,
    observed: &[f64],
    sigma: &[f64],
    excluded: &[bool],
    f: TransmissionFit,
) -> FitReport {
    let scaled = matches!(
        input.dataset.measurement,
        Measurement::Transmission {
            uncertainty: Uncertainty::Unweighted,
            ..
        }
    );
    let statistic = Statistic::ChiSquare(f.chi_square);
    let variance = if scaled {
        statistic.reduced(f.degrees_of_freedom)
    } else {
        Some(1.)
    };
    let name = |role| errors::parameter(role, &input.settings.spectrum.groups);
    let estimates: Vec<_> = f
        .parameters
        .iter()
        .map(|p| crate::Estimate {
            name: name(p.role),
            value: p.value,
            standard_error: p.standard_error.zip(variance).map(|(s, v)| s * v.sqrt()),
            bound: bound(p.bound),
        })
        .collect();
    let residuals = crate::report::residuals(
        observed
            .iter()
            .zip(&f.predicted)
            .enumerate()
            .map(|(i, (a, b))| (!input.excluded[i] && sigma[i] != f64::INFINITY).then_some(a - b)),
    );
    let indices: Vec<_> = f
        .parameters
        .iter()
        .enumerate()
        .filter_map(|(i, p)| {
            (p.bound == ActiveBound::Free && !f.undetermined.contains(&p.role)).then_some(i)
        })
        .collect();
    let mut covariance = vec![vec![None; estimates.len()]; estimates.len()];
    for (&i, row) in indices.iter().zip(&f.covariance) {
        for (&j, &value) in indices.iter().zip(row) {
            covariance[i][j] = variance.map(|k| k * value);
        }
    }
    let retry = f.temperature_retry;
    let mut result = FitReport {
        weight_warning: None,
        pixel_checks: PixelChecks::from_fit(f.shape, f.bound_effects, retry, &covariance),
        region_warning: f.region_warning.map(String::from),
        fitted_calibration: None,
        parameter_names: f.parameters.iter().map(|p| p.name.clone()).collect(),
        selection,
        provenance: crate::report::with_support(&input.provenance, f.minimum_energy_ev),
        covariance_names: estimates.iter().map(|e| e.name.clone()).collect(),
        default_bound_parameters: crate::report::policy_hits(input.settings, &estimates),
        estimates,
        statistic,
        degrees_of_freedom: f.degrees_of_freedom,
        termination: match f.termination {
            Termination::Statistical => STATISTICAL,
            Termination::StepSize => STEP_SIZE,
        }
        .into(),
        iterations: f.iterations,
        grid: GridDiagnostics {
            uniform_fallback_bins: 0,
            bin_averaged: f.bin_averaged,
            level: f.refinement_level,
            max_shift: f.max_grid_shift,
            max_pre_origin_fraction: Some(f.max_pre_origin_fraction),
        },
        undetermined: f.undetermined.into_iter().map(name).collect(),
        dropped_bins: f.dropped_infinite_sigma,
        predicted: f.predicted,
        standardized_residuals: standardized(&residuals, sigma, variance),
        residuals,
        covariance,
        reference_energy_ev: f.reference_energy_ev,
        errors_scaled_by_residual_variance: scaled,
        counts: None,
    };
    let count = weights::check(input.dataset, &result, observed, sigma, excluded);
    if let Some(checks) = &mut result.pixel_checks {
        checks.weight_counts = count;
    } else {
        result.weight_warning = count.map(weights::warning);
    }
    result
}

pub(super) fn replay(
    input: &Inputs<'_>,
    domain_excluded: &[bool],
    report: &mut FitReport,
    observed: bool,
    missing: Option<&[bool]>,
) -> Result<(), AnalysisError> {
    let measured = observed
        .then(|| spectrum(input.dataset, &report.selection))
        .transpose()?;
    let groups = groups(input)?;
    let mut layout = layout(input, domain_excluded)?;
    layout.normalization.reference_ev = report.reference_energy_ev;
    if let Some(r) = &input.settings.region_nuisance {
        let value = |role| -> Result<Parameter, AnalysisError> {
            let name = errors::parameter(role, &input.settings.spectrum.groups);
            report
                .estimates
                .iter()
                .find(|e| e.name == name)
                .map(|e| Fixed(e.value))
                .ok_or_else(|| {
                    AnalysisError::Input(
                        format!("Restore the regional estimate for {name}.").into(),
                    )
                })
        };
        use nereids_transmission::Role;
        if r.temperature {
            layout.temperature_k = value(Role::Temperature)?;
        }
        if r.normalization {
            for (i, p) in layout.normalization.coefficients.iter_mut().enumerate() {
                *p = value(Role::Normalization(i))?;
            }
        }
        if r.background {
            for (i, p) in layout.background.iter_mut().enumerate() {
                *p = value(Role::Background(i))?;
            }
        }
    }
    let config = TransmissionConfig {
        pre_origin_limit: input.settings.pre_origin_limit,
        extend_flux_nearest: input.settings.extend_flux_nearest,
        groups: &groups,
        layout,
    };
    let parameters: Vec<_> = report
        .estimates
        .iter()
        .filter(|e| e.bound != Bound::Fixed)
        .map(|e| e.value)
        .collect();
    let sigma;
    let data = if let Some(data) = &measured {
        observations(input, data)
    } else {
        sigma = (0..input.times.len())
            .map(|j| match missing.and_then(|m| m.get(j)) {
                Some(true) => f64::INFINITY,
                _ => 1.,
            })
            .collect::<Vec<_>>();
        TransmissionData {
            times_us: &input.times,
            bin_edges_us: input.edges.as_deref(),
            incident_flux: input.dataset.incident_flux.as_deref(),
            transmission: &[],
            sigma: &sigma,
            excluded: Some(&input.excluded),
        }
    };
    let domain = domain_excluded
        .iter()
        .enumerate()
        .map(|(i, &global)| {
            global
                || input.excluded[i]
                || (data.bin_edges_us.is_some() && data.sigma[i] == f64::INFINITY)
        })
        .collect::<Vec<_>>();
    let minimum;
    (report.predicted, minimum) =
        replay_with_support(&data, &config, report.grid.level, &domain, &parameters)
            .map_err(|e| fit_failure(input, e))?;
    report.provenance = crate::report::with_support(&report.provenance, minimum);
    let Some(data) = measured else {
        return Ok(());
    };
    report.residuals = crate::report::residuals(
        data.values
            .iter()
            .zip(&report.predicted)
            .enumerate()
            .map(|(i, (v, p))| (!input.excluded[i] && !data.missing[i]).then_some(v - p)),
    );
    let variance = if report.errors_scaled_by_residual_variance {
        report.statistic.reduced(report.degrees_of_freedom)
    } else {
        Some(1.)
    };
    report.standardized_residuals = standardized(&report.residuals, &data.uncertainty, variance);
    Ok(())
}

pub(super) fn fit(
    input: &Inputs<'_>,
    data: &SpectrumData,
    control: &FitControl,
) -> Result<FitReport, AnalysisError> {
    let groups = groups(input)?;
    let config = TransmissionConfig {
        pre_origin_limit: input.settings.pre_origin_limit,
        extend_flux_nearest: input.settings.extend_flux_nearest,
        groups: &groups,
        layout: layout(input, &data.missing)?,
    };
    fit_transmission_with_control(&observations(input, data), &config, control)
        .map(|mut f| {
            f.region_warning = data.region_warning.as_ref().map(|_| PIXEL_MEAN_WARNING);
            report(
                input,
                data.selection.clone(),
                &data.values,
                &data.uncertainty,
                &input.excluded,
                f,
            )
        })
        .map_err(|e| fit_failure(input, e))
}

pub(super) fn calibrate(
    input: &Inputs<'_>,
    data: &SpectrumData,
    control: &FitControl,
) -> Result<(Calibration, CalibrationStatistics), AnalysisError> {
    let mut l = layout(input, &data.missing)?;
    let groups = groups(input)?;
    let densities = l.densities.iter().copied().map(value).collect::<Vec<_>>();
    let reference = Reference {
        densities: &densities,
        temperature_k: value(l.temperature_k),
    };
    l.time_zero_us = parameter(input.settings.time_zero_us.unwrap());
    l.path_m = parameter(input.settings.flight_path_m.unwrap());
    calibrate_transmission_with_control(
        &observations(input, data),
        &reference,
        &TransmissionConfig {
            pre_origin_limit: input.settings.pre_origin_limit,
            extend_flux_nearest: input.settings.extend_flux_nearest,
            groups: &groups,
            layout: l,
        },
        control,
    )
    .map_err(|e| fit_failure(input, e))
}

pub(super) fn map(
    input: &Inputs<'_>,
    coords: &[(usize, usize)],
    progress: &crate::Progress<'_>,
    out: &mut MapReport,
    excluded: Option<&ndarray::Array3<bool>>,
) -> Result<RegionalFit, AnalysisError> {
    let bins = input.times.len();
    let mut valid = coords.to_vec();
    let mut all_missing = vec![false; bins];
    let omitted = |i, (r, c)| excluded.is_some_and(|m| m[[i, r, c]]);
    match &input.dataset.measurement {
        Measurement::Transmission {
            uncertainty: Uncertainty::Supplied(sigma),
            values,
        } => {
            if sigma.dim() != values.dim() {
                return Err(AnalysisError::Input(
                    "Supply one uncertainty for each transmission observation.".into(),
                ));
            }
            for (i, (missing, frame)) in all_missing.iter_mut().zip(sigma.outer_iter()).enumerate()
            {
                *missing = valid
                    .iter()
                    .all(|&p| omitted(i, p) || frame[p] == f64::INFINITY);
            }
        }
        Measurement::Transmission { .. } => {
            for (i, m) in all_missing.iter_mut().enumerate() {
                *m = valid.iter().all(|&p| omitted(i, p));
            }
        }
        Measurement::Counts {
            sample, open_beam, ..
        } => {
            if sample.dim() != open_beam.dim() {
                return Err(AnalysisError::Input(
                    "Supply paired sample and open-beam cubes with the same dimensions.".into(),
                ));
            }
            for frame in sample.outer_iter().chain(open_beam.outer_iter()) {
                valid.retain(|&p| {
                    if let Err(error) = nereids_io::reduce::check_signal(frame[p]) {
                        crate::report::store_pixel(out, p, Err(error.into()));
                        return false;
                    }
                    true
                });
            }
            for (i, (missing, frame)) in all_missing
                .iter_mut()
                .zip(open_beam.outer_iter())
                .enumerate()
            {
                *missing = valid.iter().all(|&p| omitted(i, p) || frame[p] == 0.);
            }
        }
    }
    if valid.is_empty() {
        return Ok(RegionalFit::default());
    }
    out.domain_excluded = input
        .excluded
        .iter()
        .zip(all_missing)
        .map(|(&user, missing)| user || missing)
        .collect();
    let groups = groups(input)?;
    let config = TransmissionConfig {
        pre_origin_limit: input.settings.pre_origin_limit,
        extend_flux_nearest: input.settings.extend_flux_nearest,
        groups: &groups,
        layout: layout(input, &out.domain_excluded)?,
    };
    let region = input.settings.region_nuisance.as_ref();
    if region
        .is_some_and(|r| r.included.dim() != (input.dataset.shape().1, input.dataset.shape().2))
    {
        return Err(AnalysisError::Input(
            "Supply a regional selection matching the detector dimensions.".into(),
        ));
    }
    let active = region.map(|r| valid.iter().map(|&p| r.included[p]).collect::<Vec<_>>());
    let nuisance = region.zip(active.as_deref()).map(|(r, pixels)| {
        nereids_transmission::fit::RegionNuisance {
            pixels,
            normalization: r.normalization,
            background: r.background,
            temperature: r.temperature,
        }
    });
    let pooled = dataset::pooled_region(input, &valid, active.as_deref(), excluded)?;
    let invalid = coords.len() - valid.len();
    let domain = out.domain_excluded.clone();
    let control = crate::run::parallel_control(input.settings, &|_, _, _| false);
    let (regional, held) = visit_transmission_pixels_scaled(
        PixelAxis {
            count: valid.len(),
            times: &input.times,
            edges: input.edges.as_deref(),
            flux: input.dataset.incident_flux.as_deref(),
            global: &domain,
        },
        &config,
        &nereids_transmission::fit::Progress {
            cancel: &|d, total| progress(invalid + d, invalid + total, None),
        },
        nuisance.as_ref().map(|r| (r, pooled)),
        &control,
        out.unweighted,
        |i| {
            let (y, x) = valid[i];
            let data = spectrum(input.dataset, &Selection::Pixel(y, x))
                .map_err(|_| TransmissionError::InvalidInput)?;
            let mut flags = input.excluded.clone();
            if let Some(cube) = excluded {
                for (j, flag) in flags.iter_mut().enumerate() {
                    *flag |= cube[[j, y, x]];
                }
            }
            Ok((data.values, data.uncertainty, Some(flags)))
        },
        |i, data, f| {
            if i == 0 {
                out.threads_used = Some(control.pixel_workers(valid.len()));
            }
            let p = valid[i];
            let result = f
                .map(|f| {
                    report(
                        input,
                        Selection::Pixel(p.0, p.1),
                        data.transmission,
                        data.sigma,
                        data.excluded.unwrap_or(&input.excluded),
                        f,
                    )
                })
                .map_err(|e| fit_failure(input, e));
            crate::report::store_pixel(out, p, result);
        },
    )
    .map_err(|e| fit_failure(input, e))?;
    let fit = regional.map(|(fit, data)| {
        let selected = region.expect("regional fit requires a selection");
        let mut included = ndarray::Array2::from_elem(selected.included.dim(), false);
        for &p in &valid {
            included[p] = selected.included[p];
        }
        report(
            input,
            Selection::Map(included),
            &data.values,
            &data.sigma,
            &data.excluded,
            fit,
        )
    });
    let held = held
        .into_iter()
        .map(|(role, bound, determined)| {
            let bound = match bound {
                ActiveBound::Free => "Free",
                ActiveBound::Lower => "Lower",
                ActiveBound::Upper => "Upper",
                ActiveBound::Fixed => "Fixed",
            };
            (
                errors::parameter(role, &input.settings.spectrum.groups),
                bound.into(),
                determined,
            )
        })
        .collect();
    Ok(RegionalFit { fit, held })
}

pub fn detectability<K>(
    matrix: &[(ResonanceData, f64)],
    traces: impl IntoIterator<Item = (K, ResonanceData, f64)>,
    energies: &[f64],
    temperature_k: f64,
    response: &InstrumentResponse,
    i0: f64,
    snr_threshold: f64,
) -> (Vec<(K, DetectabilityReport)>, Vec<(K, AnalysisError)>) {
    use nereids_transmission::detectability::{TraceConfig, TraceWindow, trace_detectability};
    let members = matrix.iter().map(|(rd, n)| (rd, *n)).collect::<Vec<_>>();
    let response = response.for_prediction();
    let window = TraceWindow {
        matrix: &members,
        energies,
        temperature_k,
        resolution: response.resolution(),
        i0,
        snr_threshold,
    };
    let mut results = Vec::new();
    let mut errors = Vec::new();
    for (name, trace, trace_ppm) in traces {
        let invalid = if !trace_ppm.is_finite() || trace_ppm < 0. {
            Some("Trace concentration must be finite and nonnegative.")
        } else if !i0.is_finite() || i0 <= 0. {
            Some("Incident counts must be finite and positive.")
        } else if !snr_threshold.is_finite() || snr_threshold < 0. {
            Some("The signal-to-noise threshold must be finite and nonnegative.")
        } else {
            None
        };
        if let Some(message) = invalid {
            errors.push((name, AnalysisError::Input(message.into())));
            continue;
        }
        let provenance = || response.at_temperature(temperature_k, energies, matrix, Some(&trace));
        let result = trace_detectability(&TraceConfig {
            window: &window,
            trace: &trace,
            trace_ppm,
        })
        .map_err(analysis_error)
        .and_then(|m| Ok((m, provenance()?)));
        match result {
            Ok((m, provenance)) => results.push((
                name,
                DetectabilityReport {
                    provenance,
                    energies: m.energies,
                    delta_t_spectrum: m.delta_t_spectrum,
                    peak_delta_t_per_ppm: m.peak_delta_t_per_ppm,
                    peak_energy_ev: m.peak_energy_ev,
                    peak_snr: m.peak_snr,
                    detectable: m.detectable,
                    opaque_fraction: m.opaque_fraction,
                    threshold: snr_threshold / i0.sqrt(),
                    opaque: m.opaque_fraction > 0.5,
                },
            )),
            Err(e) => errors.push((name, e)),
        }
    }
    results.sort_by(|(_, a), (_, b)| b.peak_snr.total_cmp(&a.peak_snr));
    (results, errors)
}

pub(super) fn predict_bins(input: &Inputs, level: usize) -> Result<(Vec<f64>, f64), AnalysisError> {
    let config = TransmissionConfig {
        pre_origin_limit: input.settings.pre_origin_limit,
        extend_flux_nearest: input.settings.extend_flux_nearest,
        groups: &groups(input)?,
        layout: layout(input, &[])?,
    };
    predict_with_support(
        &input.times,
        input.edges.as_deref(),
        input.dataset.incident_flux.as_deref(),
        &config,
        level,
    )
    .map_err(|e| fit_failure(input, e))
}

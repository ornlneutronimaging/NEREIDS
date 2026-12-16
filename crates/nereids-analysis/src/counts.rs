use crate::run::Inputs;
use crate::*;
use nereids_counts::{
    ActiveBound, Calibration, CalibrationKernel, CountsConfig, CountsData, CountsError, CountsFit,
    CountsGroup, FitControl, Parameter, Reference, calibrate_counts_with_control,
    fit_counts_with_control, visit_counts_pixels,
};
use nereids_physics::calibration::CalibrationStatistics;
use std::sync::Arc;

pub(super) fn error(e: CountsError) -> AnalysisError {
    if let CountsError::BothStarts(first, second) = e {
        return error(*first).both_starts(second);
    }
    let no_progress = matches!(e, CountsError::NoProgress(_));
    let detail = e.to_string();
    let exhausted = matches!(e, CountsError::OmissionLimit { .. });
    match e {
        CountsError::Resolution(e) => return e.into(),
        CountsError::PreOriginLimit(e) => return crate::error::pre_origin(e, FitPath::Counts),
        CountsError::IterationLimit(last)
        | CountsError::NoProgress(last)
        | CountsError::OmissionLimit { state: last, .. } => {
            let names = |indices: &[usize]| {
                indices
                    .iter()
                    .map(|&i| last.parameter_names[i].clone())
                    .collect()
            };
            AnalysisError::Convergence {
                message: detail,
                last: Box::new(FitStop {
                    max_pre_origin_fraction: last.omission.map(|o| o.0),
                    pre_origin_limit: last.omission.map(|o| o.1),
                    omission_repeats: last.omission.map(|o| o.2),
                    omission_limit_reached: exhausted,
                    cause: last
                        .last_invalid
                        .as_ref()
                        .map(|e| e.to_string())
                        .or_else(|| last.response_error.as_ref().map(|e| e.to_string())),
                    moving: names(&last.moving),
                    insensitive: names(&last.insensitive),
                    parameters: last.parameters,
                    parameter_names: last.parameter_names,
                    active_bounds: last.active_bounds.into_iter().map(bound).collect(),
                    cancelled: last.cancelled,
                    no_progress,
                    refinement_level: last.refinement_level,
                    statistic: Some(Statistic::Deviance(last.deviance)),
                    iterations: last.iterations,
                }),
            }
        }
        CountsError::EdgesRequired => {
            AnalysisError::Input("Supply measured time-bin edges in microseconds.".into())
        }
        CountsError::NoCounts => AnalysisError::Input(
            Diagnostic::explained(
                "There are no counts in the selected bins. Widen the fit range.",
                detail,
            )
            .with_remedy(Remedy::WidenFitRange),
        ),
        CountsError::WorkerStopped(worker) => worker.into(),
        CountsError::EmptyDensityArm(_) | CountsError::FreeModeratorMap => {
            AnalysisError::Input(detail.into())
        }
        CountsError::InvalidInput(reason) => AnalysisError::Input(Diagnostic::explained(
            "Check the counts and fit settings.",
            reason,
        )),
        e => {
            let summary = match e {
                CountsError::Unidentifiable(_) | CountsError::UnidentifiableParameters(_) => {
                    "The data cannot distinguish all free parameters. Fix a parameter or widen the fit range."
                }
                CountsError::GridNotConverged { .. } => {
                    "The prediction is sensitive to bin spacing. Reduce the energy grid spacing."
                }
                CountsError::DerivativeWorker { .. } => {
                    "A calibration worker failed. Retry with threads=1 or set RAYON_NUM_THREADS=1."
                }
                _ => "The count prediction is invalid. Check the fit range and pulse settings.",
            };
            let mut context = ModelContext::default();
            match &e {
                CountsError::InvalidBin {
                    arm,
                    bin,
                    time_us,
                    quantity,
                    value,
                } => {
                    context.arm = Some((*arm).into());
                    context.bin = Some(*bin);
                    context.time_us = Some(*time_us);
                    context.quantity = Some(quantity.clone());
                    context.value = Some(*value);
                }
                CountsError::GridNotConverged { max_grid_shift } => {
                    context.max_grid_shift = Some(*max_grid_shift)
                }
                CountsError::DerivativeWorker { parameter, .. } => {
                    context.parameter = Some(parameter.clone())
                }
                _ => {}
            }
            AnalysisError::Model {
                message: Diagnostic::explained(summary, e).with_remedy(Remedy::AdjustParameters),
                context: Box::new(context),
            }
        }
    }
}

fn bound(value: Option<ActiveBound>) -> Bound {
    match value {
        Some(ActiveBound::Lower) => Bound::Lower,
        Some(ActiveBound::Upper) => Bound::Upper,
        Some(ActiveBound::Both) => Bound::Fixed,
        None => Bound::Free,
    }
}

fn parameter(p: Param) -> Parameter {
    match p {
        Param::Fixed(v) => Parameter::fixed(v),
        Param::Free {
            start,
            lower,
            upper,
            ..
        } => Parameter {
            initial: start,
            lower: lower.unwrap_or(f64::NEG_INFINITY),
            upper: upper.unwrap_or(f64::INFINITY),
        },
    }
}

pub(super) fn config(input: &Inputs<'_>) -> Result<CountsConfig, AnalysisError> {
    let s = input.settings;
    let groups = s
        .spectrum
        .groups
        .iter()
        .map(|g| {
            let members = g
                .members
                .iter()
                .map(|&(z, a, f)| Ok((input.member(z, a)?.clone(), f)))
                .collect::<Result<_, AnalysisError>>()?;
            Ok(CountsGroup {
                density_scale: g.density_scale(),
                members,
                density: parameter(g.density),
            })
        })
        .collect::<Result<_, AnalysisError>>()?;
    let mut moderator = match &s.instrument {
        Some(TransmissionInstrument::Moderator {
            energy_bounds: [lo, hi],
            grid_shape: [ne, nt],
            shape,
        }) if input.calibration.is_none() => Some(nereids_physics::resolution::Moderator::new(
            nereids_physics::resolution::ikeda_carpenter::SynthesisGrid {
                e_min_ev: *lo,
                e_max_ev: *hi,
                n_energies: *ne,
                n_tau: *nt,
            },
            shape.map(parameter),
        )),
        _ => None,
    };
    if let Some(m) = &mut moderator {
        m.automatic = input.settings.automatic_moderator_grid;
        m.coverage = input.coverage.clone();
    }
    Ok(CountsConfig {
        moderator,
        pre_origin_limit: s.pre_origin_limit,
        groups,
        reference_energy_ev: s.spectrum.reference_ev,
        max_iterations: s.max_iterations,
        temperature: parameter(input.temperature),
        normalization: s.spectrum.normalization.map(parameter),
        background: s.background.map(parameter),
        background_scales: s.background_scales.map(parameter),
        uniform_flux: s.uniform_flux,
        extend_flux_nearest: s.extend_flux_nearest,
        incident_flux: input.dataset.incident_flux.as_deref().map(Arc::from),
        nodes_per_bin: s.nodes_per_bin,
        keep_map_spectra: false,
    })
}

fn region(input: &Inputs<'_>, selection: &Selection) -> Result<CountsData, AnalysisError> {
    let Measurement::Counts {
        exposure,
        sample,
        open_beam,
    } = &input.dataset.measurement
    else {
        return Err(AnalysisError::Input(
            "Supply sample and open-beam counts.".into(),
        ));
    };
    let edges = input.edges.as_ref().ok_or_else(|| {
        AnalysisError::Input("Supply measured detector time-bin edges in microseconds.".into())
    })?;
    if sample.dim() != open_beam.dim() {
        return Err(AnalysisError::Input(
            "Supply paired sample and open-beam cubes with the same dimensions.".into(),
        ));
    }
    let pixels = dataset::selected_pixels(input.dataset, selection)?;
    Ok(CountsData {
        sample: nereids_io::reduce::pool_counts_masked(sample.view(), &pixels, &input.excluded)?,
        open: nereids_io::reduce::pool_counts_masked(open_beam.view(), &pixels, &input.excluded)?,
        bin_edges_us: edges.clone().into(),
        exposure_ratio: exposure.ratio(),
        excluded: Some(input.excluded.clone().into()),
        background: input.settings.background_shapes.each_ref().map(|shape| {
            shape.as_ref().map(|v| {
                v.iter()
                    .map(|b| b * pixels.len() as f64)
                    .collect::<Arc<_>>()
            })
        }),
    })
}

fn ratio(sample: f64, open: f64, exposure: f64) -> f64 {
    if open > 0. {
        sample / (exposure * open)
    } else {
        f64::NAN
    }
}

fn report(
    selection: Selection,
    input: &Inputs<'_>,
    data: &CountsData,
    mut f: CountsFit,
) -> FitReport {
    let mut values = input
        .settings
        .spectrum
        .groups
        .iter()
        .zip(f.densities.iter().copied())
        .map(|(g, v)| (g.density_name(), v))
        .collect::<Vec<_>>();
    values.push((EstimateRole::Temperature.name(), f.temperature_k));
    values.extend(
        f.normalization
            .into_iter()
            .enumerate()
            .map(|(i, v)| (EstimateRole::Normalization(i).name(), v)),
    );
    values.extend(
        f.background
            .into_iter()
            .enumerate()
            .map(|(i, v)| (EstimateRole::Background(i).name(), v)),
    );
    values.extend(
        ["open background", "sample background"]
            .into_iter()
            .zip(f.fitted_background)
            .filter_map(|(name, v)| v.map(|v| (name.into(), v))),
    );
    if let Some(cal) = &f.fitted_calibration {
        values.extend(
            cal.covariance_roles
                .iter()
                .zip(&cal.values)
                .map(|(role, &value)| (role.to_string(), value)),
        );
    }
    let estimates: Vec<_> = values
        .into_iter()
        .enumerate()
        .map(|(i, (name, value))| Estimate {
            name,
            value,
            standard_error: if f
                .bound_effects
                .as_ref()
                .is_some_and(|effects| effects.iter().any(|e| e.target == i))
            {
                None
            } else {
                match i.cmp(&f.densities.len()) {
                    std::cmp::Ordering::Less => f.density_errors[i],
                    std::cmp::Ordering::Equal => f.temperature_error,
                    std::cmp::Ordering::Greater => f.covariance[i][i].map(f64::sqrt),
                }
            },
            bound: bound(f.active_bounds[i]),
        })
        .collect();
    crate::report::name_effects(
        &mut f.bound_effects,
        f.parameter_names.iter().map(String::as_str),
        &estimates,
    );
    let retry = f.temperature_retry;
    let mut report = FitReport {
        pixel_checks: PixelChecks::from_fit(f.shape, f.bound_effects, retry, &f.covariance),
        region_warning: None,
        weight_warning: None,
        low_count_warning: None,
        fitted_calibration: f.fitted_calibration.as_ref().map(calibration::save),
        parameter_names: f.parameter_names,
        selection,
        provenance: crate::report::with_support(&input.provenance, f.minimum_energy_ev),
        covariance_names: estimates.iter().map(|e| e.name.clone()).collect(),
        default_bound_parameters: crate::report::policy_hits(input.settings, &estimates),
        estimates,
        statistic: Statistic::Deviance(2. * f.half_deviance),
        degrees_of_freedom: f.degrees_of_freedom,
        stop_message: f.remaining_se.map(crate::report::stop_message),
        termination: match f.termination {
            nereids_counts::CountsTermination::Stationary => STATIONARY,
            nereids_counts::CountsTermination::Roundoff if f.remaining_se.is_some() => SEARCH_STOP,
            nereids_counts::CountsTermination::Roundoff => ROUNDOFF,
        }
        .into(),
        iterations: f.iterations,
        grid: GridDiagnostics {
            uniform_fallback_bins: f.uniform_fallback_bins,
            bin_averaged: true,
            level: f.refinement_level,
            max_shift: f.max_grid_shift,
            max_pre_origin_fraction: Some(f.max_pre_origin_fraction),
        },
        undetermined: vec![],
        dropped_bins: 0,
        predicted: vec![],
        residuals: crate::report::residuals(std::iter::empty()),
        standardized_residuals: None,
        covariance: f.covariance,
        reference_energy_ev: f.reference_energy_ev,
        errors_scaled_by_residual_variance: false,
        counts: None,
    };
    if !f.expected_open.is_empty() {
        attach_spectra(
            input,
            data,
            &mut report,
            nereids_counts::CountPrediction {
                minimum_energy_ev: f.minimum_energy_ev,
                open: f.expected_open,
                sample: f.expected_sample,
                transmission: f.transmission,
                residuals: f.residuals,
            },
        );
        let mut sensitivity = f.sensitivity;
        if let Some(scores) = &mut sensitivity
            && report.termination == STATIONARY
            && let Ok(reference) = deviance_reference(&report)
            && let Statistic::Deviance(value) = report.statistic
            && reference.spread > 0.
            && value > reference.mean + 3. * reference.spread
        {
            let ratio = report
                .statistic
                .reduced(report.degrees_of_freedom)
                .map(|x| format!("Deviance per degree of freedom is {x:.2}."))
                .unwrap_or_else(|| "No degrees of freedom remain.".into());
            scores.cautions.insert(0, format!(
                "High deviance. {ratio} Counts may depend on each other, or the model may not describe the spectrum. Check the residuals. Structure at the resonance lines points to a model mismatch. Neither error accounts for model bias."
            ));
        }
        if let Some(counts) = &mut report.counts {
            Arc::make_mut(counts).sensitivity = sensitivity;
        }
    }
    report
}

/// Restore intact measured arms in acquisition order, including bins outside the fit.
pub fn restore_observations(
    dataset: &Dataset,
    report: &mut FitReport,
) -> Result<(), AnalysisError> {
    let Some(arms) = report.counts.as_mut() else {
        return Ok(());
    };
    let Measurement::Counts {
        sample, open_beam, ..
    } = &dataset.measurement
    else {
        return Err(AnalysisError::Input(
            "Reload both measured count arrays.".into(),
        ));
    };
    let exposure = report
        .provenance
        .exposure
        .ok_or_else(|| AnalysisError::Input("The saved fit lacks its exposure.".into()))?
        .for_replay()
        .ratio();
    let pixels = dataset::selected_pixels(dataset, &report.selection)?;
    if sample.dim() != open_beam.dim() || sample.dim().0 != report.residuals.values.len() {
        return Err(AnalysisError::Input(
            "The measured counts do not match the saved fit.".into(),
        ));
    }
    let sample = nereids_io::reduce::pool_counts_masked(sample.view(), &pixels, &[])?;
    let open = nereids_io::reduce::pool_counts_masked(open_beam.view(), &pixels, &[])?;
    let a = Arc::make_mut(arms);
    a.scaled_open = open.iter().map(|&o| exposure * o as f64).collect();
    a.observed_transmission = sample
        .iter()
        .zip(&open)
        .map(|(&s, &o)| ratio(s as f64, o as f64, exposure))
        .collect();
    a.sample = sample;
    a.open = open;
    Ok(())
}

fn attach_spectra(
    input: &Inputs<'_>,
    data: &CountsData,
    report: &mut FitReport,
    spectra: nereids_counts::CountPrediction,
) {
    report.predicted = spectra.transmission;
    report.residuals = crate::report::residuals(
        spectra
            .residuals
            .into_iter()
            .enumerate()
            .map(|(i, r)| (!input.excluded[i]).then_some(r)),
    );
    report.counts = Some(Arc::new(CountSpectra {
        sensitivity: None,
        densities: report.estimates[..input.settings.spectrum.groups.len()]
            .iter()
            .map(|e| e.value)
            .collect(),
        half_deviance: match report.statistic {
            Statistic::Deviance(d) => 0.5 * d,
            _ => unreachable!(),
        },
        degrees_of_freedom: report.degrees_of_freedom,
        iterations: report.iterations,
        observed_transmission: data
            .sample
            .iter()
            .zip(&data.open)
            .map(|(&s, &o)| ratio(s as f64, o as f64, data.exposure_ratio))
            .collect(),
        scaled_open: data
            .open
            .iter()
            .map(|&v| data.exposure_ratio * v as f64)
            .collect(),
        expected_open: spectra.open,
        expected_sample: spectra.sample,
        open: data.open.clone(),
        sample: data.sample.clone(),
    }));
    if !data.sample.is_empty()
        && input.excluded.iter().any(|&x| x)
        && restore_observations(input.dataset, report).is_err()
    {
        let a = Arc::make_mut(report.counts.as_mut().unwrap());
        a.sample.clear();
        a.open.clear();
        a.observed_transmission.clear();
        a.scaled_open.clear();
    }
}

pub(super) fn replay(
    input: &Inputs<'_>,
    report: &mut FitReport,
    observed: bool,
) -> Result<(), AnalysisError> {
    let mut data = if observed {
        region(input, &report.selection)?
    } else {
        let edges = input
            .edges
            .as_ref()
            .ok_or_else(|| AnalysisError::Input("Supply measured time edges.".into()))?;
        CountsData {
            sample: vec![0; input.times.len()],
            open: vec![0; input.times.len()],
            bin_edges_us: edges.clone().into(),
            exposure_ratio: input
                .provenance
                .exposure
                .ok_or_else(|| AnalysisError::Input("Supply the count exposure.".into()))?
                .for_replay()
                .ratio(),
            excluded: Some(input.excluded.clone().into()),
            background: input
                .settings
                .background_shapes
                .each_ref()
                .map(|v| v.clone().map(Into::into)),
        }
    };
    let mut config = config(input)?;
    config.reference_energy_ev = Some(report.reference_energy_ev);
    let parameters: Vec<_> = report.estimates.iter().map(|v| v.value).collect();
    let mut result = nereids_counts::replay_counts_at_level(
        &data,
        &input.counts_calibration()?,
        &config,
        report.grid.level,
        &parameters,
    )
    .map_err(error)?;
    if !observed {
        data.open.clear();
        data.sample.clear();
        result.open.clear();
        result.sample.clear();
        result.residuals.clear();
    }
    report.provenance = crate::report::with_support(&report.provenance, result.minimum_energy_ev);
    attach_spectra(input, &data, report, result);
    Ok(())
}
pub(super) fn fit(
    input: &Inputs<'_>,
    selection: &Selection,
    control: &FitControl,
) -> Result<FitReport, AnalysisError> {
    fit_using(input, selection, control, fit_counts_with_control)
}

pub(super) fn mixture(
    input: &Inputs<'_>,
    selection: &Selection,
    spectrum: &[f64],
    control: &FitControl,
) -> Result<FitReport, AnalysisError> {
    let mut data = region(input, selection)?;
    // Common exposure scaling preserves the profiled likelihood optimum before integer rounding.
    let scale = 65536_u64;
    for ((o, y), t) in data.open.iter_mut().zip(&mut data.sample).zip(spectrum) {
        *o = o
            .checked_mul(scale)
            .ok_or_else(|| AnalysisError::Input("Mixture exposure overflow.".into()))?;
        let value = *o as f64 * data.exposure_ratio * t;
        if !value.is_finite() || value < 0. || value >= u64::MAX as f64 {
            return Err(AnalysisError::Input("Invalid mixture counts.".into()));
        }
        *y = value.round() as u64;
    }
    let f = nereids_counts::fit_counts_for_projection(
        &data,
        &input.counts_calibration()?,
        &config(input)?,
        control,
    )
    .map_err(error)?;
    Ok(report(selection.clone(), input, &data, f))
}

pub(super) fn fit_using(
    input: &Inputs<'_>,
    selection: &Selection,
    control: &FitControl,
    solve: fn(
        &CountsData,
        &Calibration,
        &CountsConfig,
        &FitControl,
    ) -> Result<CountsFit, CountsError>,
) -> Result<FitReport, AnalysisError> {
    let data = region(input, selection)?;
    let config = config(input)?;
    let f = solve(&data, &input.counts_calibration()?, &config, control).map_err(error)?;
    Ok(report(selection.clone(), input, &data, f))
}

pub(super) fn calibrate(
    input: &Inputs<'_>,
    selection: &Selection,
    control: &FitControl,
) -> Result<(Calibration, CalibrationStatistics), AnalysisError> {
    let c = input.counts_calibration()?;
    let mut config = config(input)?;
    let explicit = input
        .settings
        .instrument
        .as_ref()
        .filter(|_| input.calibration.is_none());
    let mut kernel = match (explicit, &c.resolution) {
        (Some(TransmissionInstrument::Gaussian(p)), _) => {
            CalibrationKernel::Gaussian(p.map(parameter))
        }
        (
            Some(TransmissionInstrument::Tabulated {
                energies,
                kernels,
                reference_ev,
                width,
            }),
            _,
        ) => CalibrationKernel::Tabulated {
            table: Arc::new(
                nereids_physics::resolution::TabulatedResolution::from_kernels(
                    energies.clone(),
                    kernels.clone(),
                    c.energy_scale.flight_path_m,
                )?,
            ),
            reference_ev: *reference_ev,
            widths: width.map(parameter),
        },
        (Some(TransmissionInstrument::Moderator { .. }), _) => {
            CalibrationKernel::Moderator(config.moderator.take().unwrap())
        }
        _ => CalibrationKernel::Fixed(c.resolution.clone()),
    };
    if let CalibrationKernel::Tabulated { table, .. } = &mut kernel {
        Arc::make_mut(table).coverage = input.coverage.clone();
    }
    let mut composition = config.groups.clone();
    for g in &mut composition {
        g.density = Parameter::fixed(g.density.initial);
    }
    let reference = Reference {
        composition,
        temperature_k: config.temperature.initial,
        t0_us: parameter(input.settings.time_zero_us.unwrap()),
        flight_path_m: parameter(input.settings.flight_path_m.unwrap()),
        kernel,
    };
    calibrate_counts_with_control(&region(input, selection)?, &reference, &config, control)
        .map_err(error)
}

pub(super) fn map(
    input: &Inputs<'_>,
    coords: &[(usize, usize)],
    progress: &Progress<'_>,
    out: &mut MapReport,
) -> Result<(), AnalysisError> {
    let calibration = input.counts_calibration()?;
    let mut config = config(input)?;
    let total = coords.len();
    if !config.uniform_flux && config.incident_flux.is_none() {
        let Measurement::Counts { open_beam, .. } = &input.dataset.measurement else {
            return Err(AnalysisError::Input(
                "Supply sample and open-beam counts.".into(),
            ));
        };
        let edges = input.edges.as_ref().ok_or_else(|| {
            AnalysisError::Input("Supply measured detector time-bin edges in microseconds.".into())
        })?;
        let pool = |pixels: &[(usize, usize)]| {
            nereids_io::reduce::pool_counts_masked(open_beam.view(), pixels, &input.excluded)
        };
        let open = match pool(coords) {
            Ok(open) => open,
            Err(_) => {
                let valid: Vec<_> = coords
                    .iter()
                    .copied()
                    .filter(|p| pool(std::slice::from_ref(p)).is_ok())
                    .collect();
                if valid.is_empty() {
                    for &p in coords {
                        crate::report::store_pixel(
                            out,
                            p,
                            Err(AnalysisError::Input(
                                "Supply usable integer open-beam counts.".into(),
                            )),
                        );
                    }
                    progress(total, total, None);
                    return Ok(());
                }
                pool(&valid)?
            }
        };
        let rates: Vec<_> = edges
            .windows(2)
            .zip(open)
            .enumerate()
            .filter(|(i, _)| !input.excluded[*i])
            .map(|(_, (w, v))| (w[0].midpoint(w[1]), v as f64 / (w[1] - w[0])))
            .collect();
        let provenance = Arc::make_mut(&mut out.provenance);
        provenance.flux_weighting = "pooled_open".into();
        config.extend_flux_nearest = true;
        config.incident_flux = Some(Arc::from(rates.as_slice()));
        provenance.incident_flux = Some(rates);
    }
    let mut done = 0;
    let control = crate::run::parallel_control(input.settings, &|_, _, _| false);
    visit_counts_pixels(
        total,
        &calibration,
        &config,
        &control,
        &|i, n| progress(i, n, None),
        |i| {
            let (y, x) = coords[i];
            region(input, &Selection::Pixel(y, x))
        },
        |i, result| {
            if i == 0 {
                out.threads_used = Some(control.pixel_workers(total));
            }
            let p = coords[i];
            let result = result.and_then(|(data, fit)| {
                fit.map(|f| report(Selection::Pixel(p.0, p.1), input, &data, f))
                    .map_err(error)
            });
            crate::report::store_pixel(out, p, result);
            done += 1;
        },
    )
    .map_err(error)?;
    if done == total {
        progress(total, total, None);
    }
    Ok(())
}

pub(super) fn predict(
    input: &Inputs<'_>,
    selection: &Selection,
    beam: &[f64],
    level: usize,
) -> Result<(Vec<f64>, f64), AnalysisError> {
    nereids_counts::predict_counts_with_support(
        &region(input, selection)?,
        &input.counts_calibration()?,
        &config(input)?,
        beam,
        level,
    )
    .map_err(error)
}

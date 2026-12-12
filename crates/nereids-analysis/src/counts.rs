use crate::run::Inputs;
use crate::*;
use nereids_counts::{
    ActiveBound, Beam, BeamShape, Calibration, CalibrationKernel, CountsConfig, CountsCube,
    CountsData, CountsError, CountsFit, CountsGroup, FitControl, Parameter, Reference,
    calibrate_counts_with_control, fit_counts, fit_counts_with_control, fit_open_beam_shape,
    map_counts,
};
use nereids_physics::calibration::CalibrationStatistics;
use std::sync::Arc;

pub(super) fn error(e: CountsError) -> AnalysisError {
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
        CountsError::FreeModeratorMap => AnalysisError::Input(detail.into()),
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
        } => Parameter {
            initial: start,
            lower: lower.unwrap_or(f64::NEG_INFINITY),
            upper: upper.unwrap_or(f64::INFINITY),
        },
    }
}

pub(super) fn config(input: &Inputs<'_>) -> Result<CountsConfig, AnalysisError> {
    let s = input.settings;
    if s.beam_shape
        .as_ref()
        .is_some_and(|shape| shape.knots_us.is_empty())
    {
        return Err(AnalysisError::Input(
            "Fixed beam shape has no knots. Refit the open-beam shape.".into(),
        ));
    }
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
                members,
                density: parameter(g.density),
            })
        })
        .collect::<Result<_, AnalysisError>>()?;
    let moderator = match &s.instrument {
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
    Ok(CountsConfig {
        moderator,
        pre_origin_limit: s.pre_origin_limit,
        groups,
        reference_energy_ev: s.spectrum.reference_ev,
        max_iterations: s.max_iterations,
        temperature: parameter(s.spectrum.temperature),
        normalization: s.spectrum.normalization.map(parameter),
        background_scales: s.background_scales.map(parameter),
        beam: s.beam_shape.clone().map_or(Beam::Free, Beam::FixedShape),
        shared_beam_shape: s.shared_beam_shape,
        interior_knots: s.interior_knots,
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
        sample: nereids_io::reduce::pool_counts(sample.view(), &pixels)?,
        open: nereids_io::reduce::pool_counts(open_beam.view(), &pixels)?,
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
    config: &CountsConfig,
    f: CountsFit,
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
    match &config.beam {
        Beam::FixedShape(_) => values.push(("beam gain".into(), f.beam_gain.unwrap())),
        Beam::Free => values.extend(
            f.beam_shape
                .coefficients
                .iter()
                .enumerate()
                .map(|(i, &v)| (format!("beam coefficient {}", i + 1), v)),
        ),
    }
    values.extend(
        f.normalization
            .into_iter()
            .enumerate()
            .map(|(i, v)| (EstimateRole::Normalization(i).name(), v)),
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
            standard_error: match i.cmp(&f.densities.len()) {
                std::cmp::Ordering::Less => f.density_errors[i],
                std::cmp::Ordering::Equal => f.temperature_error,
                std::cmp::Ordering::Greater => f.covariance[i][i].map(f64::sqrt),
            },
            bound: bound(f.active_bounds[i]),
        })
        .collect();
    let mut report = FitReport {
        fitted_calibration: f.fitted_calibration.as_ref().map(calibration::save),
        parameter_names: f.parameter_names,
        selection,
        provenance: input.provenance.clone(),
        covariance_names: estimates.iter().map(|e| e.name.clone()).collect(),
        estimates,
        statistic: Statistic::Deviance(2. * f.half_deviance),
        degrees_of_freedom: f.degrees_of_freedom,
        termination: STATIONARY.into(),
        iterations: f.iterations,
        grid: GridDiagnostics {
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
            f.expected_open,
            f.expected_sample,
            f.beam_shape,
            f.beam_shape_held,
        );
    }
    report
}

fn attach_spectra(
    input: &Inputs<'_>,
    data: &CountsData,
    report: &mut FitReport,
    open: Vec<f64>,
    sample: Vec<f64>,
    beam_shape: BeamShape,
    beam_shape_held: bool,
) {
    let residual = |values: &[u64], expected: &[f64]| {
        crate::report::residuals(
            values
                .iter()
                .zip(expected)
                .enumerate()
                .map(|(i, (&v, &e))| (!input.excluded[i]).then_some(v as f64 - e)),
        )
    };
    let predicted = sample
        .iter()
        .zip(&open)
        .map(|(&s, &o)| ratio(s, o, data.exposure_ratio))
        .collect::<Vec<_>>();
    let residuals = crate::report::residuals(
        data.sample
            .iter()
            .zip(&data.open)
            .zip(&predicted)
            .enumerate()
            .map(|(i, ((&s, &o), &p))| {
                (!input.excluded[i] && o > 0)
                    .then(|| ratio(s as f64, o as f64, data.exposure_ratio) - p)
            }),
    );
    report.predicted = predicted;
    report.residuals = residuals;
    report.standardized_residuals = Some(crate::report::residuals(
        data.sample
            .iter()
            .zip(&sample)
            .enumerate()
            .map(|(i, (&v, &e))| (!input.excluded[i] && e > 0.).then(|| (v as f64 - e) / e.sqrt())),
    ));
    report.counts = Some(Arc::new(CountSpectra {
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
        open_residuals: residual(&data.open, &open),
        sample_residuals: residual(&data.sample, &sample),
        expected_open: open,
        expected_sample: sample,
        open: data.open.clone(),
        sample: data.sample.clone(),
        beam_coefficients: beam_shape.coefficients,
        beam_knots_us: beam_shape.knots_us,
        beam_shape_held,
    }));
}

pub(super) fn replay(
    input: &Inputs<'_>,
    map: &MapReport,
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
    if let Some(shape) = &map.shared_beam {
        config.beam = Beam::FixedShape(BeamShape {
            knots_us: map.beam_knots_us.clone(),
            coefficients: shape.clone(),
        });
    }
    let parameters: Vec<_> = report.estimates.iter().map(|v| v.value).collect();
    let (open, sample) = nereids_counts::replay_counts_at_level(
        &data,
        &input.counts_calibration()?,
        &config,
        report.grid.level,
        &parameters,
    )
    .map_err(error)?;
    let beam_start = config.groups.len() + 1;
    let (coefficients, held) = match &config.beam {
        Beam::FixedShape(shape) => (
            shape
                .coefficients
                .iter()
                .map(|s| s + parameters[beam_start])
                .collect(),
            true,
        ),
        Beam::Free => (
            parameters[beam_start..]
                .iter()
                .zip(&report.estimates[beam_start..])
                .take_while(|(_, e)| e.name.starts_with("beam coefficient "))
                .map(|(&v, _)| v)
                .collect(),
            false,
        ),
    };
    if !observed {
        data.open = Vec::new();
        data.sample = Vec::new();
    }
    attach_spectra(
        input,
        &data,
        report,
        open,
        sample,
        BeamShape {
            knots_us: map.beam_knots_us.clone(),
            coefficients,
        },
        held,
    );
    Ok(())
}
pub(super) fn fit(
    input: &Inputs<'_>,
    selection: &Selection,
    control: &FitControl,
) -> Result<FitReport, AnalysisError> {
    let data = region(input, selection)?;
    let config = config(input)?;
    let f = fit_counts_with_control(&data, &input.counts_calibration()?, &config, control)
        .map_err(error)?;
    Ok(report(selection.clone(), input, &data, &config, f))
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
    let kernel = match (explicit, &c.resolution) {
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
    if config.shared_beam_shape && matches!(config.beam, Beam::Free) {
        if progress(0, total, None) {
            return Ok(());
        }
        let Measurement::Counts { open_beam, .. } = &input.dataset.measurement else {
            return Err(AnalysisError::Input(
                "Supply sample and open-beam counts.".into(),
            ));
        };
        let edges = input.edges.as_ref().ok_or_else(|| {
            AnalysisError::Input("Supply measured detector time-bin edges in microseconds.".into())
        })?;
        let pool =
            |pixels: &[(usize, usize)]| nereids_io::reduce::pool_counts(open_beam.view(), pixels);
        let (open, contributors) = match pool(coords) {
            Ok(open) => (open, total),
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
                    return Ok(());
                }
                (pool(&valid)?, valid.len())
            }
        };
        let pooled = CountsData {
            open,
            sample: vec![],
            bin_edges_us: edges.clone().into(),
            exposure_ratio: 1.,
            excluded: Some(input.excluded.clone().into()),
            background: [
                input.settings.background_shapes[0]
                    .as_ref()
                    .map(|b| b.iter().map(|v| v * contributors as f64).collect()),
                None,
            ],
        };
        config.beam =
            Beam::FixedShape(fit_open_beam_shape(pooled, &calibration, &config).map_err(error)?);
    }
    if let Beam::FixedShape(shape) = &config.beam {
        out.shared_beam = Some(shape.coefficients.clone());
        out.beam_knots_us = shape.knots_us.clone();
    }
    let store = |out: &mut MapReport, p: (usize, usize), data: &CountsData, f: CountsFit| {
        if out.beam_knots_us.is_empty() {
            out.beam_knots_us.clone_from(&f.beam_shape.knots_us);
        }
        report(Selection::Pixel(p.0, p.1), input, data, &config, f)
    };
    let mut done = 0;
    for chunk in coords.chunks(8) {
        let regions = chunk
            .iter()
            .map(|&(y, x)| region(input, &Selection::Pixel(y, x)))
            .collect::<Vec<_>>();
        if regions.iter().any(Result::is_err) {
            for (&(y, x), region) in chunk.iter().zip(regions) {
                if progress(done, total, None) {
                    return Ok(());
                }
                let result = region.and_then(|d| {
                    fit_counts(&d, &calibration, &config)
                        .map(|f| store(out, (y, x), &d, f))
                        .map_err(error)
                });
                crate::report::store_pixel(out, (y, x), result);
                done += 1;
            }
            if done == total {
                progress(total, total, None);
            }
            continue;
        }
        let cube = CountsCube {
            regions: regions.into_iter().collect::<Result<_, _>>()?,
        };
        let base = done;
        let part = map_counts(&cube, &calibration, &config, &|i, n| {
            (i < n || base + i == total) && progress(base + i, total, None)
        })
        .map_err(error)?;
        for ((f, d), &p) in part.fits.into_iter().zip(&cube.regions).zip(chunk) {
            let result = f.map(|f| store(out, p, d, f)).map_err(error);
            crate::report::store_pixel(out, p, result);
            done += 1;
        }
        if !part.complete {
            break;
        }
    }
    Ok(())
}

pub fn open_beam_shape(
    dataset: &Dataset,
    selection: &Selection,
    settings: &FitSettings,
    calibration: Option<&Calibration>,
    progress: &Progress<'_>,
) -> Result<BeamShape, AnalysisError> {
    let isotopes = Isotopes::new();
    let input = Inputs::new(dataset, &isotopes, settings, calibration)?;
    let mut data = region(&input, selection)?;
    data.sample.clear();
    nereids_counts::fit_open_beam_shape_with_control(
        data,
        &input.counts_calibration()?,
        &config(&input)?,
        &settings.control(&|done, value, _| progress(done, settings.max_iterations, Some(value))),
    )
    .map(|fit| fit.beam_shape)
    .map_err(error)
}

pub(super) fn predict(
    input: &Inputs<'_>,
    selection: &Selection,
    beam: &[f64],
    level: usize,
) -> Result<Vec<f64>, AnalysisError> {
    nereids_counts::predict_counts_at_level(
        &region(input, selection)?,
        &input.counts_calibration()?,
        &config(input)?,
        beam,
        level,
    )
    .map_err(error)
}

use crate::run::Inputs;
use crate::*;
use nereids_counts::{
    ActiveBound, Beam, Calibration, CalibrationKernel, CountsConfig, CountsCube, CountsData,
    CountsError, CountsFit, CountsGroup, Parameter, Reference, Resolution, calibrate_counts,
    fit_counts, fit_open_beam_shape, map_counts,
};
use nereids_physics::calibration::CalibrationStatistics;
use std::sync::Arc;

fn error(e: CountsError) -> AnalysisError {
    match e {
        CountsError::IterationLimit {
            parameters,
            half_deviance,
            iterations,
        } => AnalysisError::Convergence {
            message: "Increase the iteration limit or adjust the starting parameters.".into(),
            parameters,
            statistic: Some(Statistic::Deviance(2. * half_deviance)),
            iterations,
        },
        CountsError::EdgesRequired | CountsError::NoCounts | CountsError::InvalidInput(_) => {
            AnalysisError::Input(format!(
                "Check the counts, measured edges and fit settings. {e}"
            ))
        }
        e => AnalysisError::Model {
            message: format!("Check the counts and fit settings. {e}"),
            bin: None,
            time_us: None,
            energy_ev: None,
            parameter: None,
        },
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

fn config(input: &Inputs<'_>) -> Result<CountsConfig, AnalysisError> {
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
                members,
                density: parameter(g.density),
            })
        })
        .collect::<Result<_, AnalysisError>>()?;
    Ok(CountsConfig {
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
        keep_map_spectra: true,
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
    let pixels = input.dataset.selected(selection)?;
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
    values.push(("temperature".into(), f.temperature_k));
    match &config.beam {
        Beam::FixedShape(shape) => {
            values.push(("beam gain".into(), f.beam_coefficients[0] - shape[0]))
        }
        Beam::Free => values.extend(
            f.beam_coefficients
                .iter()
                .enumerate()
                .map(|(i, &v)| (format!("beam coefficient {}", i + 1), v)),
        ),
    }
    values.extend(
        f.normalization
            .into_iter()
            .enumerate()
            .map(|(i, v)| (format!("normalization coefficient {}", i + 1), v)),
    );
    values.extend(
        ["open background", "sample background"]
            .into_iter()
            .zip(f.fitted_background)
            .filter_map(|(name, v)| v.map(|v| (name.into(), v))),
    );
    let estimates: Vec<_> = values
        .into_iter()
        .enumerate()
        .map(|(i, (name, value))| Estimate {
            name,
            value,
            standard_error: f.covariance[i][i].map(f64::sqrt),
            bound: match f.active_bounds[i] {
                Some(ActiveBound::Lower) => Bound::Lower,
                Some(ActiveBound::Upper) => Bound::Upper,
                Some(ActiveBound::Both) => Bound::Fixed,
                None => Bound::Free,
            },
        })
        .collect();
    let residual = |values: &[u64], expected: &[f64]| {
        crate::report::residuals(
            values
                .iter()
                .zip(expected)
                .enumerate()
                .map(|(i, (&v, &e))| (!input.excluded[i]).then_some(v as f64 - e)),
        )
    };
    let predicted = f
        .expected_sample
        .iter()
        .zip(&f.expected_open)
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
    FitReport {
        selection,
        provenance: input.provenance.clone(),
        covariance_names: estimates.iter().map(|e| e.name.clone()).collect(),
        estimates,
        statistic: Statistic::Deviance(2. * f.half_deviance),
        degrees_of_freedom: f.degrees_of_freedom,
        termination: "Stationary Poisson score".into(),
        iterations: f.iterations,
        grid: GridDiagnostics {
            bin_averaged: true,
            level: f.refinement_level,
            max_shift: f.max_grid_shift,
            max_pre_origin_fraction: None,
        },
        undetermined: vec![],
        dropped_bins: 0,
        predicted,
        residuals,
        covariance: f.covariance,
        reference_energy_ev: f.reference_energy_ev,
        errors_scaled_by_residual_variance: false,
        counts: Some(Arc::new(CountSpectra {
            densities: f.densities,
            half_deviance: f.half_deviance,
            degrees_of_freedom: f.degrees_of_freedom,
            iterations: f.iterations,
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
            open_residuals: residual(&data.open, &f.expected_open),
            sample_residuals: residual(&data.sample, &f.expected_sample),
            expected_open: f.expected_open,
            expected_sample: f.expected_sample,
            open: data.open.clone(),
            sample: data.sample.clone(),
            beam_coefficients: f.beam_coefficients,
            beam_shape_held: f.beam_shape_held,
        })),
    }
}

pub(super) fn fit(input: &Inputs<'_>, selection: &Selection) -> Result<FitReport, AnalysisError> {
    let data = region(input, selection)?;
    let config = config(input)?;
    let f = fit_counts(&data, &input.counts_calibration()?, &config).map_err(error)?;
    Ok(report(selection.clone(), input, &data, &config, f))
}

pub(super) fn calibrate(
    input: &Inputs<'_>,
    selection: &Selection,
) -> Result<(Calibration, CalibrationStatistics), AnalysisError> {
    let c = input.counts_calibration()?;
    let config = config(input)?;
    let kernel = match &c.resolution {
        Resolution::Gaussian(g) => CalibrationKernel::Gaussian(
            defaults::gaussian_calibration(g.delta_t_us(), g.delta_l_m(), g.delta_e_us())
                .map(parameter),
        ),
        Resolution::Tabulated(table) => CalibrationKernel::Tabulated {
            table: table.clone(),
            reference_ev: config
                .reference_energy_ev
                .unwrap_or_else(|| table.ref_energies()[0]),
            widths: defaults::table_calibration().map(parameter),
        },
        Resolution::IkedaCarpenter(_) => {
            return Err(AnalysisError::Input(
                "Select a Gaussian or tabulated reference kernel.".into(),
            ));
        }
    };
    let mut composition = config.groups.clone();
    for g in &mut composition {
        g.density = Parameter::fixed(g.density.initial);
    }
    let scale = c.energy_scale;
    let (t, p) = defaults::calibration(scale.t0_us, scale.flight_path_m);
    let spec = &input.settings.spectrum;
    let reference = Reference {
        composition,
        temperature_k: config.temperature.initial,
        t0_us: if spec.calibrate_time_zero {
            parameter(t)
        } else {
            Parameter::fixed(scale.t0_us)
        },
        flight_path_m: if spec.calibrate_flight_path {
            parameter(p)
        } else {
            Parameter::fixed(scale.flight_path_m)
        },
        kernel,
    };
    calibrate_counts(&region(input, selection)?, &reference, &config).map_err(error)
}

pub(super) fn map(
    input: &Inputs<'_>,
    coords: &[(usize, usize)],
    progress: &Progress<'_>,
) -> Result<Vec<Result<FitReport, AnalysisError>>, AnalysisError> {
    let calibration = input.counts_calibration()?;
    let mut config = config(input)?;
    let total = coords.len();
    if config.shared_beam_shape && matches!(config.beam, Beam::Free) {
        if progress(0, total, None) {
            return Ok(vec![]);
        }
        let Measurement::Counts { open_beam, .. } = &input.dataset.measurement else {
            return Err(AnalysisError::Input(
                "Supply sample and open-beam counts.".into(),
            ));
        };
        let edges = input.edges.as_ref().ok_or_else(|| {
            AnalysisError::Input("Supply measured detector time-bin edges in microseconds.".into())
        })?;
        let pooled = CountsData {
            open: nereids_io::reduce::pool_counts(open_beam.view(), coords)?,
            sample: vec![],
            bin_edges_us: edges.clone().into(),
            exposure_ratio: 1.,
            excluded: Some(input.excluded.clone().into()),
            background: [
                input.settings.background_shapes[0]
                    .as_ref()
                    .map(|b| b.iter().map(|v| v * total as f64).collect()),
                None,
            ],
        };
        config.beam =
            Beam::FixedShape(fit_open_beam_shape(pooled, &calibration, &config).map_err(error)?);
    }
    let mut fits = Vec::with_capacity(total);
    for chunk in coords.chunks(8) {
        let regions = chunk
            .iter()
            .map(|&(y, x)| region(input, &Selection::Pixel(y, x)))
            .collect::<Vec<_>>();
        if regions.iter().any(Result::is_err) {
            for (&(y, x), region) in chunk.iter().zip(regions) {
                if progress(fits.len(), total, None) {
                    return Ok(fits);
                }
                fits.push(region.and_then(|d| {
                    fit_counts(&d, &calibration, &config)
                        .map(|f| report(Selection::Pixel(y, x), input, &d, &config, f))
                        .map_err(error)
                }));
            }
            if fits.len() == total {
                progress(total, total, None);
            }
            continue;
        }
        let cube = CountsCube {
            regions: regions.into_iter().collect::<Result<_, _>>()?,
        };
        let base = fits.len();
        let part = map_counts(&cube, &calibration, &config, &|i, n| {
            (i < n || base + i == total) && progress(base + i, total, None)
        })
        .map_err(error)?;
        fits.extend(part.fits.into_iter().zip(&cube.regions).zip(chunk).map(
            |((f, d), &(y, x))| {
                f.map(|f| report(Selection::Pixel(y, x), input, d, &config, f))
                    .map_err(error)
            },
        ));
        if !part.complete {
            break;
        }
    }
    Ok(fits)
}

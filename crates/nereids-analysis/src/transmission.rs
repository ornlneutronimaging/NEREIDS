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
use errors::fit_error;
fn parameter(p: FitParameter) -> Parameter {
    match p {
        FitParameter::Fixed(x) => Fixed(x),
        FitParameter::Free {
            start,
            lower,
            upper,
        } => free(
            start,
            lower.unwrap_or(f64::NEG_INFINITY),
            upper.unwrap_or(f64::INFINITY),
        ),
    }
}
fn instrument(saved: TransmissionInstrument, path: f64) -> Result<Instrument, AnalysisError> {
    use nereids_physics::resolution::{TabulatedResolution, ikeda_carpenter::SynthesisGrid};
    Ok(match saved {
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
        } => Instrument::Moderator {
            grid: SynthesisGrid {
                e_min_ev,
                e_max_ev,
                n_energies,
                n_tau,
            },
            shape: shape.map(parameter),
        },
    })
}

fn free(start: f64, lower: f64, upper: f64) -> Parameter {
    Free {
        start,
        lower,
        upper,
    }
}
fn value(p: Parameter) -> f64 {
    match p {
        Fixed(x) | Free { start: x, .. } => x,
    }
}
fn blank_layout(scale: EnergyScale, temperature: f64, resolution: Option<Resolution>) -> Layout {
    Layout {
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
    resolution: Option<&Resolution>,
) -> Result<PredictionReport, AnalysisError> {
    let scale = EnergyScale::nominal(resolution.map_or(1., Resolution::flight_path_m));
    let times = energies
        .iter()
        .map(|&e| scale.tof_us(e))
        .collect::<Vec<_>>();
    let groups = materials
        .iter()
        .map(|(r, _)| vec![(r, 1.)])
        .collect::<Vec<_>>();
    let mut layout = blank_layout(scale, temp, resolution.cloned());
    layout.densities = materials.iter().map(|(_, n)| Fixed(*n)).collect();
    predict_transmission(
        &times,
        &TransmissionConfig {
            groups: &groups,
            layout,
        },
    )
    .map(|predicted| PredictionReport { predicted })
    .map_err(|e| analysis_error(e, &[]))
}

pub(super) fn analysis_error(error: TransmissionError, groups: &[FitGroup]) -> AnalysisError {
    use TransmissionError::*;
    if let Model(ModelError::Resolution(e)) = error {
        return e.into();
    }
    if matches!(
        error,
        InvalidInput
            | InvalidReference
            | InsufficientPoints { .. }
            | Model(ModelError::InvalidConfiguration(_))
            | Model(ModelError::OutsideBounds(_))
    ) {
        return AnalysisError::Input(fit_error(error, groups));
    }
    if matches!(error, Model(ModelError::InvalidTimes)) {
        return AnalysisError::Geometry(fit_error(error, groups));
    }
    let (bin, role) = match &error {
        InvalidSigma { point } | NonFinitePrediction { point } => (Some(*point), None),
        NonFiniteJacobian { point, role } => (Some(*point), Some(errors::parameter(*role, groups))),
        LostSensitivity { role } => (None, Some(errors::parameter(*role, groups))),
        IterationLimit(last) => {
            return AnalysisError::Convergence {
                message: "Adjust the starting parameters and retry the fit.".into(),
                parameters: last.parameters.iter().map(|p| p.value).collect(),
                statistic: Some(Statistic::ChiSquare(last.chi_square)),
                iterations: last.iterations,
            };
        }
        _ => (None, None),
    };
    let message = fit_error(error, groups);
    AnalysisError::Model {
        message,
        bin,
        time_us: None,
        energy_ev: None,
        parameter: role,
    }
}

fn fit_failure(input: &Inputs<'_>, err: TransmissionError) -> AnalysisError {
    let mut error = analysis_error(err, &input.settings.spectrum.groups);
    if let AnalysisError::Model {
        bin: Some(bin),
        time_us,
        energy_ev,
        ..
    } = &mut error
        && let Some(&t) = input.times.get(*bin)
    {
        *time_us = Some(t);
        *energy_ev = Some(
            input
                .calibration
                .map_or(input.scale, |c| c.energy_scale)
                .energy_ev(t),
        );
    }
    error
}

pub(super) fn layout(input: &Inputs<'_>) -> Result<Layout, AnalysisError> {
    let s = input.settings;
    let mut l = blank_layout(input.scale, s.spectrum.temperature.start(), None);
    l.densities = s
        .spectrum
        .groups
        .iter()
        .map(|g| parameter(g.density))
        .collect();
    l.temperature_k = parameter(s.spectrum.temperature);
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
    l.normalization = Normalization::new(
        s.spectrum.normalization.map(parameter),
        s.spectrum.reference_ev,
        &input.times,
        scale,
        Some(&input.excluded),
    )
    .map_err(|e| analysis_error(TransmissionError::Model(e), &s.spectrum.groups))?;
    if let Some(c) = input.calibration {
        l.apply_calibration(c);
    }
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
            bound: match p.bound {
                ActiveBound::Free => Bound::Free,
                ActiveBound::Lower => Bound::Lower,
                ActiveBound::Upper => Bound::Upper,
                ActiveBound::Fixed => Bound::Fixed,
            },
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
        .filter_map(|(i, p)| p.standard_error.map(|_| i))
        .collect();
    let mut covariance = vec![vec![None; estimates.len()]; estimates.len()];
    for (&i, row) in indices.iter().zip(&f.covariance) {
        for (&j, &value) in indices.iter().zip(row) {
            covariance[i][j] = variance.map(|k| k * value);
        }
    }
    FitReport {
        selection,
        provenance: input.provenance.clone(),
        covariance_names: estimates.iter().map(|e| e.name.clone()).collect(),
        estimates,
        statistic,
        degrees_of_freedom: f.degrees_of_freedom,
        termination: match f.termination {
            Termination::Statistical => "Statistical convergence",
            Termination::StepSize => "Step-size convergence",
        }
        .into(),
        iterations: f.iterations,
        grid: GridDiagnostics {
            bin_averaged: f.bin_averaged,
            level: f.refinement_level,
            max_shift: f.max_grid_shift,
            max_pre_origin_fraction: None,
        },
        undetermined: f.undetermined.into_iter().map(name).collect(),
        dropped_bins: f.dropped_infinite_sigma,
        predicted: f.predicted,
        residuals,
        covariance,
        reference_energy_ev: f.reference_energy_ev,
        errors_scaled_by_residual_variance: scaled,
        counts: None,
    }
}

pub(super) fn replay(
    input: &Inputs<'_>,
    map: &MapReport,
    report: &mut FitReport,
) -> Result<(), AnalysisError> {
    let data = spectrum(input.dataset, &report.selection)?;
    let groups = groups(input)?;
    let mut layout = layout(input)?;
    if let Some(r) = &input.settings.region_nuisance {
        let value = |role| -> Result<Parameter, AnalysisError> {
            let name = errors::parameter(role, &input.settings.spectrum.groups);
            report
                .estimates
                .iter()
                .find(|e| e.name == name)
                .map(|e| Fixed(e.value))
                .ok_or_else(|| {
                    AnalysisError::Input(format!("Restore the regional estimate for {name}."))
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
        groups: &groups,
        layout,
    };
    let parameters: Vec<_> = report
        .estimates
        .iter()
        .filter(|e| e.bound != Bound::Fixed)
        .map(|e| e.value)
        .collect();
    let domain = input
        .excluded
        .iter()
        .zip(&map.domain_excluded)
        .map(|(&a, &b)| a || b)
        .collect::<Vec<_>>();
    report.predicted = predict_at_level(
        &observations(input, &data),
        &config,
        report.grid.level,
        &domain,
        &parameters,
    )
    .map_err(|e| fit_failure(input, e))?;
    report.residuals = crate::report::residuals(
        data.values
            .iter()
            .zip(&report.predicted)
            .enumerate()
            .map(|(i, (v, p))| (!input.excluded[i] && !data.missing[i]).then_some(v - p)),
    );
    Ok(())
}

pub(super) fn fit(input: &Inputs<'_>, data: &SpectrumData) -> Result<FitReport, AnalysisError> {
    let groups = groups(input)?;
    let config = TransmissionConfig {
        groups: &groups,
        layout: layout(input)?,
    };
    fit_transmission(&observations(input, data), &config)
        .map(|f| {
            report(
                input,
                data.selection.clone(),
                &data.values,
                &data.uncertainty,
                f,
            )
        })
        .map_err(|e| fit_failure(input, e))
}

pub(super) fn calibrate(
    input: &Inputs<'_>,
    data: &SpectrumData,
) -> Result<(Calibration, CalibrationStatistics), AnalysisError> {
    let mut l = layout(input)?;
    let groups = groups(input)?;
    let densities = l.densities.iter().copied().map(value).collect::<Vec<_>>();
    let reference = Reference {
        densities: &densities,
        temperature_k: value(l.temperature_k),
    };
    let scale = input.calibration.map_or(input.scale, |c| c.energy_scale);
    let (time, path) = defaults::calibration(scale.t0_us, scale.flight_path_m);
    let s = &input.settings.spectrum;
    l.time_zero_us = if s.calibrate_time_zero {
        parameter(input.settings.time_zero_us.unwrap_or(time))
    } else {
        Fixed(scale.t0_us)
    };
    l.path_m = if s.calibrate_flight_path {
        parameter(input.settings.flight_path_m.unwrap_or(path))
    } else {
        Fixed(scale.flight_path_m)
    };
    l.instrument = match l.instrument {
        Instrument::Fixed(Resolution::Gaussian(g)) => Instrument::Gaussian(
            defaults::gaussian_calibration(g.delta_t_us(), g.delta_l_m(), g.delta_e_us())
                .map(parameter),
        ),
        Instrument::Fixed(Resolution::Tabulated(base)) => Instrument::Tabulated {
            base,
            reference_ev: l.normalization.reference_ev,
            width: defaults::table_calibration().map(parameter),
        },
        i => i,
    };
    calibrate_transmission(
        &observations(input, data),
        &reference,
        &TransmissionConfig {
            groups: &groups,
            layout: l,
        },
    )
    .map_err(|e| fit_failure(input, e))
}

pub(super) fn map(
    input: &Inputs<'_>,
    coords: &[(usize, usize)],
    progress: &crate::Progress<'_>,
    out: &mut MapReport,
    excluded: Option<&ndarray::Array3<bool>>,
) -> Result<Option<FitReport>, AnalysisError> {
    let bins = input.times.len();
    let mut values = Vec::with_capacity(coords.len() * bins);
    let mut sigma = Vec::with_capacity(values.capacity());
    let mut valid = Vec::with_capacity(coords.len());
    let mut all_missing = vec![true; bins];
    for &p in coords {
        match spectrum(input.dataset, &Selection::Pixel(p.0, p.1)) {
            Ok(data) => {
                for (missing, &s) in all_missing.iter_mut().zip(&data.uncertainty) {
                    *missing &= s == f64::INFINITY;
                }
                valid.push(p);
                values.extend(data.values);
                sigma.extend(data.uncertainty);
            }
            Err(e) => crate::report::store_pixel(out, p, Err(e)),
        }
    }
    if valid.is_empty() {
        return Ok(None);
    }
    out.domain_excluded = input
        .excluded
        .iter()
        .zip(all_missing)
        .map(|(&user, missing)| user || missing)
        .collect();
    let mut mask = input.excluded.repeat(valid.len());
    if let Some(cube) = excluded {
        for (&(y, x), flags) in valid.iter().zip(mask.chunks_mut(bins)) {
            for (i, flag) in flags.iter_mut().enumerate() {
                *flag |= cube[[i, y, x]];
            }
        }
    }
    let cube = TransmissionCube {
        rows: 1,
        columns: valid.len(),
        times_us: &input.times,
        bin_edges_us: input.edges.as_deref(),
        incident_flux: input.dataset.incident_flux.as_deref(),
        transmission: &values,
        sigma: &sigma,
        excluded: Some(&mask),
    };
    let groups = groups(input)?;
    let config = TransmissionConfig {
        groups: &groups,
        layout: layout(input)?,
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
    let invalid = coords.len() - valid.len();
    let (regional, _) = visit_transmission_map(
        &cube,
        &config,
        &nereids_transmission::fit::Progress {
            cancel: &|d, _| progress(invalid + d, coords.len(), None),
        },
        nuisance.as_ref(),
        |i, f| {
            let p = valid[i];
            let range = i * bins..(i + 1) * bins;
            let result = f
                .map(|f| {
                    report(
                        input,
                        Selection::Pixel(p.0, p.1),
                        &values[range.clone()],
                        &sigma[range],
                        f,
                    )
                })
                .map_err(|e| fit_failure(input, e));
            crate::report::store_pixel(out, p, result);
        },
    )
    .map_err(|e| fit_failure(input, e))?;
    regional
        .map(|fit| {
            let selected = region.expect("regional fit requires a selection");
            let mut included = ndarray::Array2::from_elem(selected.included.dim(), false);
            for &p in &valid {
                included[p] = selected.included[p];
            }
            let data = spectrum(input.dataset, &Selection::Map(included))?;
            Ok(report(
                input,
                data.selection,
                &data.values,
                &data.uncertainty,
                fit,
            ))
        })
        .transpose()
}

pub fn detectability(
    matrix: &[(ResonanceData, f64)],
    traces: impl IntoIterator<Item = (String, ResonanceData, f64)>,
    energies: &[f64],
    temperature_k: f64,
    resolution: Option<&Resolution>,
    i0: f64,
    snr_threshold: f64,
) -> (
    Vec<(String, DetectabilityReport)>,
    Vec<(String, AnalysisError)>,
) {
    use nereids_transmission::detectability::{TraceConfig, TraceWindow, trace_detectability};
    let members = matrix.iter().map(|(rd, n)| (rd, *n)).collect::<Vec<_>>();
    let window = TraceWindow {
        matrix: &members,
        energies,
        temperature_k,
        resolution,
        i0,
        snr_threshold,
    };
    let mut results = Vec::new();
    let mut errors = Vec::new();
    for (name, trace, trace_ppm) in traces {
        match trace_detectability(&TraceConfig {
            window: &window,
            trace: &trace,
            trace_ppm,
        }) {
            Ok(m) => results.push((
                name,
                DetectabilityReport {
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
            Err(e) => errors.push((name, analysis_error(e, &[]))),
        }
    }
    results.sort_by(|(_, a), (_, b)| b.peak_snr.total_cmp(&a.peak_snr));
    (results, errors)
}

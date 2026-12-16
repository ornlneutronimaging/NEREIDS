use super::*;

pub struct TransmissionCube<'a> {
    pub rows: usize,
    pub columns: usize,
    /// One shared detector axis for pixel-major spectra in row-major pixel order.
    pub times_us: &'a [f64],
    /// Measured time-bin edges in microseconds, in observation order.
    pub bin_edges_us: Option<&'a [f64]>,
    /// Incident rate versus unbroadened detector-clock time (µs), linearly interpolated with constant endpoints.
    pub incident_flux: Option<&'a [(f64, f64)]>,
    pub transmission: &'a [f64],
    pub sigma: &'a [f64],
    pub excluded: Option<&'a [bool]>,
}

pub struct Progress<'a> {
    /// Receives completed and total pixels, including a cancellation check between starts.
    pub cancel: &'a dyn Fn(usize, usize) -> bool,
}

#[derive(Debug)]
pub struct TransmissionMap {
    pub rows: usize,
    pub columns: usize,
    pub pixels: Vec<Result<TransmissionFit, TransmissionError>>,
    pub complete: bool,
    pub region_fit: Option<TransmissionFit>,
    /// Regional free roles held in pixels, their regional bounds and whether they have an interior determined estimate.
    pub held_nuisance: Vec<(Role, ActiveBound, bool)>,
}

/// Fit each pixel, omitting its infinite-uncertainty detector bins from the integration domain.
pub fn map_transmission(
    cube: &TransmissionCube<'_>,
    config: &TransmissionConfig<'_>,
    progress: &Progress<'_>,
) -> Result<TransmissionMap, TransmissionError> {
    map_transmission_with_region(cube, config, progress, None)
}

/// Select nuisance parameters from a region spectrum for all pixel fits.
///
/// Pixel uncertainties are conditional on the held values and omit their regional estimation uncertainty.
pub struct RegionNuisance<'a> {
    pub pixels: &'a [bool],
    pub normalization: bool,
    pub background: bool,
    pub temperature: bool,
}

/// Fit each pixel with regional nuisance estimates and its own detector-bin exclusions.
pub fn map_transmission_with_region(
    cube: &TransmissionCube<'_>,
    config: &TransmissionConfig<'_>,
    progress: &Progress<'_>,
    region: Option<&RegionNuisance<'_>>,
) -> Result<TransmissionMap, TransmissionError> {
    map_transmission_with_control(cube, config, progress, region, &FitControl::new(500))
}

pub fn map_transmission_with_control(
    cube: &TransmissionCube<'_>,
    config: &TransmissionConfig<'_>,
    progress: &Progress<'_>,
    region: Option<&RegionNuisance<'_>>,
    control: &FitControl,
) -> Result<TransmissionMap, TransmissionError> {
    let mut pixels = Vec::new();
    let (region_fit, held_nuisance) =
        visit_transmission_map(cube, config, progress, region, control, |_, fit| {
            pixels.push(fit)
        })?;
    Ok(TransmissionMap {
        rows: cube.rows,
        columns: cube.columns,
        complete: pixels.len() == cube.rows * cube.columns,
        pixels,
        region_fit,
        held_nuisance,
    })
}

pub fn visit_transmission_map(
    cube: &TransmissionCube<'_>,
    config: &TransmissionConfig<'_>,
    progress: &Progress<'_>,
    region: Option<&RegionNuisance<'_>>,
    control: &FitControl,
    sink: impl FnMut(usize, Result<TransmissionFit, TransmissionError>),
) -> Result<RegionalFit, TransmissionError> {
    let count = cube
        .rows
        .checked_mul(cube.columns)
        .filter(|&n| n > 0)
        .ok_or(TransmissionError::InvalidInput)?;
    let n = cube.times_us.len();
    let len = count
        .checked_mul(n)
        .ok_or(TransmissionError::InvalidInput)?;
    if cube.bin_edges_us.is_some_and(|e| e.len() != n + 1)
        || cube.transmission.len() != len
        || cube.sigma.len() != len
        || cube.excluded.is_some_and(|m| m.len() != len)
    {
        return Err(TransmissionError::InvalidInput);
    }
    crate::model::validate_axis(cube.times_us, cube.bin_edges_us)?;
    let mut global = vec![true; n];
    for (i, spectrum) in cube.sigma.chunks(n).enumerate() {
        for (j, (excluded, &sigma)) in global.iter_mut().zip(spectrum).enumerate() {
            *excluded &= sigma == f64::INFINITY || cube.excluded.is_some_and(|m| m[i * n + j]);
        }
    }
    let mut sink = sink;
    visit_transmission_pixels(
        PixelAxis {
            times: cube.times_us,
            edges: cube.bin_edges_us,
            flux: cube.incident_flux,
            count,
            global: &global,
        },
        config,
        progress,
        region,
        control,
        |i| {
            let range = i * n..(i + 1) * n;
            Ok((
                &cube.transmission[range.clone()],
                &cube.sigma[range.clone()],
                cube.excluded.map(|m| &m[range]),
            ))
        },
        |i, _, fit| sink(i, fit),
    )
}

type RegionalFit = (Option<TransmissionFit>, Vec<(Role, ActiveBound, bool)>);

pub struct PixelAxis<'a> {
    pub times: &'a [f64],
    pub edges: Option<&'a [f64]>,
    pub flux: Option<&'a [(f64, f64)]>,
    pub count: usize,
    pub global: &'a [bool],
}

pub fn visit_transmission_pixels<V: AsRef<[f64]> + Send, M: AsRef<[bool]> + Send>(
    axis: PixelAxis<'_>,
    config: &TransmissionConfig<'_>,
    progress: &Progress<'_>,
    region: Option<&RegionNuisance<'_>>,
    control: &FitControl,
    read: impl Fn(usize) -> Result<(V, V, Option<M>), TransmissionError> + Sync,
    sink: impl FnMut(usize, &TransmissionData<'_>, Result<TransmissionFit, TransmissionError>),
) -> Result<RegionalFit, TransmissionError> {
    let (fit, held) = visit_transmission_pixels_with_spectrum(
        axis,
        config,
        progress,
        region.map(|r| (r, None)),
        control,
        read,
        sink,
    )?;
    Ok((fit.map(|(fit, _)| fit), held))
}

pub struct RegionSpectrum {
    pub values: Vec<f64>,
    pub sigma: Vec<f64>,
    pub excluded: Vec<bool>,
}

type SpectrumFit = (
    Option<(TransmissionFit, RegionSpectrum)>,
    Vec<(Role, ActiveBound, bool)>,
);

/// Fit regional nuisance parameters from pooled counts when supplied, or from mean pixel transmissions.
pub fn visit_transmission_pixels_with_spectrum<V: AsRef<[f64]> + Send, M: AsRef<[bool]> + Send>(
    axis: PixelAxis<'_>,
    config: &TransmissionConfig<'_>,
    progress: &Progress<'_>,
    region: Option<(&RegionNuisance<'_>, Option<RegionSpectrum>)>,
    control: &FitControl,
    read: impl Fn(usize) -> Result<(V, V, Option<M>), TransmissionError> + Sync,
    sink: impl FnMut(usize, &TransmissionData<'_>, Result<TransmissionFit, TransmissionError>),
) -> Result<SpectrumFit, TransmissionError> {
    visit_transmission_pixels_scaled(axis, config, progress, region, control, false, read, sink)
}

/// Fit pixels with absolute or relative weights.
///
/// With relative weights, compare starts using the first residual variance and test bounds using the selected variance. Without a positive variance, only exact ties favour convergence.
pub fn visit_transmission_pixels_scaled<'a, V: AsRef<[f64]> + Send, M: AsRef<[bool]> + Send>(
    axis: PixelAxis<'_>,
    config: &TransmissionConfig<'a>,
    progress: &Progress<'_>,
    region: Option<(&RegionNuisance<'_>, Option<RegionSpectrum>)>,
    control: &FitControl,
    unweighted: bool,
    read: impl Fn(usize) -> Result<(V, V, Option<M>), TransmissionError> + Sync,
    mut sink: impl FnMut(usize, &TransmissionData<'_>, Result<TransmissionFit, TransmissionError>),
) -> Result<SpectrumFit, TransmissionError> {
    let n = axis.times.len();
    let count = axis.count;
    if n == 0 || count == 0 || axis.global.len() != n {
        return Err(TransmissionError::InvalidInput);
    }
    crate::model::validate_axis(axis.times, axis.edges)?;
    let pixel = |i| {
        let (values, sigma, mask) = read(i)?;
        if values.as_ref().len() != n
            || sigma.as_ref().len() != n
            || mask.as_ref().is_some_and(|m| m.as_ref().len() != n)
        {
            return Err(TransmissionError::InvalidInput);
        }
        Ok((values, sigma, mask))
    };
    let mut layout = config.layout.clone();
    let mut region_fit = None;
    let mut held_nuisance = Vec::new();
    let average = |region: &RegionNuisance<'_>| {
        let mut excluded = vec![true; n];
        let mut mean = vec![0.; n];
        let mut sigma = vec![0_f64; n];
        let mut contributors = vec![0_usize; n];
        for (index, &selected) in region.pixels.iter().enumerate() {
            if !selected {
                continue;
            }
            let (values, errors, mask) = pixel(index)?;
            for i in 0..n {
                let s = errors.as_ref()[i];
                if mask.as_ref().is_some_and(|m| m.as_ref()[i]) {
                    continue;
                }
                excluded[i] = false;
                if s == f64::INFINITY {
                    continue;
                }
                if !s.is_finite() || s <= 0. {
                    return Err(TransmissionError::InvalidSigma { point: i });
                }
                let x = values.as_ref()[i];
                if !x.is_finite() {
                    return Err(TransmissionError::InvalidInput);
                }
                contributors[i] += 1;
                let count = contributors[i] as f64;
                let previous = (count - 1.) / count;
                mean[i] = mean[i] * previous + x / count;
                sigma[i] = (sigma[i] * previous).hypot(s / count);
            }
        }
        for (s, count) in sigma.iter_mut().zip(contributors) {
            if count == 0 {
                *s = f64::INFINITY;
            }
        }
        Ok(RegionSpectrum {
            values: mean,
            sigma,
            excluded,
        })
    };
    if let Some((region, pooled)) = region {
        if region.pixels.len() != count || !region.pixels.contains(&true) {
            return Err(TransmissionError::InvalidInput);
        }
        let averaged = pooled.is_none() && region.pixels.iter().filter(|&&on| on).count() > 1;
        let data = match pooled {
            Some(data) => data,
            None => average(region)?,
        };
        let mut fit = match fit_transmission_with_control(
            &TransmissionData {
                transmission: &data.values,
                sigma: &data.sigma,
                excluded: Some(&data.excluded),
                times_us: axis.times,
                bin_edges_us: axis.edges,
                incident_flux: axis.flux,
            },
            config,
            control,
        ) {
            Err(TransmissionError::IterationLimit(s)) if s.cancelled => {
                return Ok((None, held_nuisance));
            }
            other => other?,
        };
        for p in &fit.parameters {
            let value = Parameter::Fixed(p.value);
            match p.role {
                Role::Normalization(i) if region.normalization => {
                    layout.normalization.coefficients[i] = value
                }
                Role::Background(i) if region.background => layout.background[i] = value,
                Role::Temperature if region.temperature => layout.temperature_k = value,
                _ => continue,
            }
            if p.bound != ActiveBound::Fixed {
                held_nuisance.push((p.role, p.bound, p.standard_error.is_some()));
            }
        }
        fit.region_warning = averaged.then_some(nereids_core::records::PIXEL_MEAN_WARNING);
        region_fit = Some((fit, data));
    }
    let config = &TransmissionConfig { layout, ..*config };
    let shared = Mutex::default();
    fn data<'a, V: AsRef<[f64]>, M: AsRef<[bool]>>(
        axis: &'a PixelAxis<'_>,
        (values, errors, mask): &'a (V, V, Option<M>),
    ) -> TransmissionData<'a> {
        TransmissionData {
            times_us: axis.times,
            bin_edges_us: axis.edges,
            incident_flux: axis.flux,
            transmission: values.as_ref(),
            sigma: errors.as_ref(),
            excluded: mask.as_ref().map(AsRef::as_ref),
        }
    }
    let retry = matches!(config.layout.temperature_k, Parameter::Free { .. });
    let mut delivered = 0;
    control.visit_starts(
        count,
        retry,
        |i| (progress.cancel)(i, count),
        |i, (previous, exceptional): &mut (Vec<bool>, Mutex<_>), local, checkpoint| {
            let values = pixel(i)?;
            let data = data(&axis, &values);
            let domain: Vec<_> = axis
                .global
                .iter()
                .enumerate()
                .map(|(j, &unused)| {
                    unused || data.excluded.is_some_and(|m| m[j]) || data.sigma[j] == f64::INFINITY
                })
                .collect();
            let levels = if domain == axis.global {
                &shared
            } else {
                if domain != *previous {
                    *exceptional = Mutex::default();
                    previous.clone_from(&domain);
                }
                &*exceptional
            };
            let run =
                |cfg: &TransmissionConfig<'a>| fit_cached(&data, cfg, levels, Some(&domain), local);
            let first = run(config);
            if retry && checkpoint() {
                return Ok((values, first));
            }
            let result = if let Parameter::Free {
                start,
                lower,
                upper,
            } = config.layout.temperature_k
            {
                use nereids_core::records::{StartResult, TemperatureRetry};
                let second = TemperatureRetry::start(start, (lower, upper)).map(|k| {
                    let mut layout = config.layout.clone();
                    layout.temperature_k = Parameter::Free {
                        start: k,
                        lower,
                        upper,
                    };
                    (k, run(&TransmissionConfig { layout, ..*config }))
                });
                let variance = if unweighted {
                    first
                        .as_ref()
                        .ok()
                        .filter(|f| f.degrees_of_freedom > 0)
                        .map(|f| f.chi_square / f.degrees_of_freedom as f64)
                        .filter(|v| v.is_finite() && *v > 0.)
                } else {
                    Some(1.)
                };
                let first = match (first, &second) {
                    (Err(e), Some((_, Err(other)))) => Err(TransmissionError::BothStarts(
                        Box::new(e),
                        other.to_string(),
                    )),
                    (first, _) => first,
                };
                TemperatureRetry::choose(
                    first,
                    second,
                    start,
                    variance,
                    |f| StartResult {
                        level: f.refinement_level,
                        loss: f.chi_square,
                        status: format!("{:?}", f.termination),
                    },
                    |fit, level| {
                        let model = levels.lock().ok()?.get(level)?.clone();
                        let mut x: Vec<_> = fit
                            .parameters
                            .iter()
                            .filter(|p| p.bound != ActiveBound::Fixed)
                            .map(|p| p.value)
                            .collect();
                        for &j in &model.variance {
                            x[j] = x[j].powi(2);
                        }
                        let y = model.evaluate(&x, false).ok()?;
                        Some(
                            (0..data.times_us.len())
                                .filter(|&j| {
                                    data.sigma[j].is_finite()
                                        && !data.excluded.is_some_and(|m| m[j])
                                })
                                .map(|j| ((y[j] - data.transmission[j]) / data.sigma[j]).powi(2))
                                .sum(),
                        )
                    },
                )
                .map(|(mut fit, record)| {
                    fit.temperature_retry = Some(record);
                    fit
                })
            } else {
                first
            };
            let result = result.map(|mut fit| {
                fit.screen(&config.layout, unweighted, data.bin_edges_us.is_none());
                let model = levels.lock().unwrap()[fit.refinement_level].clone();
                fit.shape = Some(model.shapes(&data, &fit, unweighted));
                fit
            });
            Ok((values, result))
        },
        |i, result: Result<_, TransmissionError>| {
            delivered += 1;
            match result {
                Ok((values, fit)) => sink(i, &data(&axis, &values), fit),
                Err(error) => sink(
                    i,
                    &TransmissionData {
                        times_us: axis.times,
                        bin_edges_us: axis.edges,
                        incident_flux: axis.flux,
                        transmission: &[],
                        sigma: &[],
                        excluded: None,
                    },
                    Err(error),
                ),
            }
        },
    );
    if delivered == count {
        (progress.cancel)(count, count);
    }
    Ok((region_fit, held_nuisance))
}

impl<'a> Prepared<'a> {
    pub(super) fn start_at(&self, temperature: Parameter) -> Vec<f64> {
        let mut values = self.start.clone();
        if let Parameter::Free { start, .. } = temperature {
            let index = self
                .entries
                .iter()
                .filter(|(_, p)| matches!(p, Parameter::Free { .. }))
                .position(|(r, _)| *r == Role::Temperature)
                .unwrap();
            values[index] = start;
        }
        values
    }
    #[cfg(test)]
    pub(super) fn new(
        times: &[f64],
        config: &TransmissionConfig<'a>,
    ) -> Result<Self, TransmissionError> {
        Self::at_level(times, config, 0, None, None, None, None)
    }
}

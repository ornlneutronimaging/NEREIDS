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
    /// Receives completed and total pixel counts and returns true to cancel remaining fits.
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
        region.map(|r| (r, None, false)),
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
///
/// The region flag requests equal bin weights when the input has no uncertainties.
pub fn visit_transmission_pixels_with_spectrum<V: AsRef<[f64]> + Send, M: AsRef<[bool]> + Send>(
    axis: PixelAxis<'_>,
    config: &TransmissionConfig<'_>,
    progress: &Progress<'_>,
    region: Option<(&RegionNuisance<'_>, Option<RegionSpectrum>, bool)>,
    control: &FitControl,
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
    let average = |region: &RegionNuisance<'_>, unweighted| {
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
            } else if unweighted {
                *s = 1.;
            }
        }
        Ok(RegionSpectrum {
            values: mean,
            sigma,
            excluded,
        })
    };
    if let Some((region, pooled, unweighted)) = region {
        if region.pixels.len() != count || !region.pixels.contains(&true) {
            return Err(TransmissionError::InvalidInput);
        }
        let averaged = pooled.is_none() && region.pixels.iter().filter(|&&on| on).count() > 1;
        let data = match pooled {
            Some(data) => data,
            None => average(region, unweighted)?,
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
    let config = &TransmissionConfig {
        pre_origin_limit: config.pre_origin_limit,
        groups: config.groups,
        layout,
    };
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    // A free-temperature spectrum can cost about 90 MiB per extra worker.
    let shared: [Mutex<_>; 3] = Default::default();
    let next = AtomicUsize::new(0);
    // Shared models outlive the worker-local control that builds them.
    let cancelled = AtomicBool::new(false);
    let requested = &|| cancelled.load(Ordering::Relaxed) || (control.stop)();
    let cache = controlled_levels(requested);
    let fixed = matches!(config.layout.temperature_k, Parameter::Fixed(_));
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
    control.visit_pixels(
        count,
        |i| {
            let cancel = (progress.cancel)(i, count);
            cancelled.fetch_or(cancel, Ordering::Relaxed);
            #[cfg(test)]
            if cancel && let Some(sent) = crate::fixture::CANCEL_SENT.take() {
                sent.send(()).unwrap();
            }
            cancel
        },
        |i, (previous, exceptional, slot): &mut (Vec<bool>, Mutex<_>, Option<usize>), local| {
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
            // A shared last-temperature cache serializes independent temperature searches.
            let common = domain == axis.global;
            let levels = if common && fixed {
                &shared[0]
            } else if common {
                let index = slot.get_or_insert_with(|| next.fetch_add(1, Ordering::Relaxed));
                &shared[*index % shared.len()]
            } else {
                if domain != *previous {
                    *exceptional = Mutex::default();
                    previous.clone_from(&domain);
                }
                &*exceptional
            };
            // Only matching masks have the same grid for each segment.
            let cache = if common || fixed {
                &cache
            } else {
                &controlled_levels(requested)
            };
            let result = fit_cached(&data, config, levels, cache, Some(&domain), local);
            Ok((values, result))
        },
        |i, result: Result<_, TransmissionError>| match result {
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
        },
    );
    Ok((region_fit, held_nuisance))
}

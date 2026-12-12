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
    /// Called with completed and total pixels before each fit; true requests cancellation.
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

/// Select nuisance parameters from an arithmetic region spectrum for all pixel fits.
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
    let pixel = |i| {
        let range = i * n..(i + 1) * n;
        TransmissionData {
            times_us: cube.times_us,
            bin_edges_us: cube.bin_edges_us,
            incident_flux: cube.incident_flux,
            transmission: &cube.transmission[range.clone()],
            sigma: &cube.sigma[range.clone()],
            excluded: cube.excluded.map(|m| &m[range]),
        }
    };
    let mut layout = config.layout.clone();
    let mut region_fit = None;
    let mut held_nuisance = Vec::new();
    if let Some(region) = region {
        if region.pixels.len() != count || !region.pixels.contains(&true) {
            return Err(TransmissionError::InvalidInput);
        }
        let mut excluded = vec![true; n];
        let mut mean = vec![0.; n];
        let mut sigma = vec![0_f64; n];
        let mut contributors = vec![0_usize; n];
        for (index, &selected) in region.pixels.iter().enumerate() {
            if !selected {
                continue;
            }
            let data = pixel(index);
            for i in 0..n {
                let s = data.sigma[i];
                if data.excluded.is_some_and(|m| m[i]) {
                    continue;
                }
                excluded[i] = false;
                if s == f64::INFINITY {
                    continue;
                }
                if !s.is_finite() || s <= 0. {
                    return Err(TransmissionError::InvalidSigma { point: i });
                }
                let x = data.transmission[i];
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
        let fit = match fit_transmission_with_control(
            &TransmissionData {
                transmission: &mean,
                sigma: &sigma,
                excluded: Some(&excluded),
                ..pixel(0)
            },
            config,
            control,
        ) {
            Err(TransmissionError::IterationLimit(s)) if s.cancelled => {
                return Ok(TransmissionMap {
                    rows: cube.rows,
                    columns: cube.columns,
                    pixels: vec![],
                    complete: false,
                    region_fit: None,
                    held_nuisance,
                });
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
        region_fit = Some(fit);
    }
    let config = &TransmissionConfig {
        pre_origin_limit: config.pre_origin_limit,
        groups: config.groups,
        layout,
    };
    let mut global = vec![true; n];
    for i in 0..count {
        let data = pixel(i);
        for (j, unused) in global.iter_mut().enumerate() {
            *unused &= data.sigma[j] == f64::INFINITY || data.excluded.is_some_and(|m| m[j]);
        }
    }
    let mut shared = Vec::new();
    let mut previous = Vec::new();
    let mut exceptional = Vec::new();
    let mut pixels = Vec::new();
    for i in 0..count {
        if (progress.cancel)(i, count) {
            break;
        }
        let data = pixel(i);
        let domain: Vec<_> = global
            .iter()
            .enumerate()
            .map(|(j, &unused)| {
                unused
                    || data.excluded.is_some_and(|m| m[j])
                    || (data.bin_edges_us.is_some() && data.sigma[j] == f64::INFINITY)
            })
            .collect();
        if domain != previous {
            exceptional.clear();
        }
        let levels = if domain == global {
            &mut shared
        } else {
            &mut exceptional
        };
        let result = fit_cached(&data, config, levels, Some(&domain), control);
        previous = domain;
        if matches!(&result, Err(TransmissionError::IterationLimit(s)) if s.cancelled) {
            break;
        }
        pixels.push(result);
    }
    Ok(TransmissionMap {
        rows: cube.rows,
        columns: cube.columns,
        region_fit,
        held_nuisance,
        complete: pixels.len() == count,
        pixels,
    })
}

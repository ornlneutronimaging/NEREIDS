use crate::{
    AnalysisError, Axis, Dataset, Exposure, Measurement, Selection, SpectrumData, Uncertainty,
};
use ndarray::{Array2, Array3};
use nereids_io::reduce;
pub fn resolve_exposure(
    charges: Option<(f64, f64)>,
    override_ratio: Option<f64>,
) -> Result<Exposure, AnalysisError> {
    reduce::resolve_exposure(charges, override_ratio).map_err(|err| match err {
        nereids_io::error::IoError::InvalidParameter(message) => {
            AnalysisError::Input(message.into())
        }
        _ => err.into(),
    })
}
use std::sync::Arc;

pub fn transmission_uncertainty(
    supplied: Option<Arc<Array3<f64>>>,
    unweighted: bool,
) -> Result<Uncertainty, AnalysisError> {
    match supplied {
        Some(cube) => Ok(Uncertainty::Supplied(cube)),
        None if unweighted && crate::defaults::EXPLICIT_UNWEIGHTED => Ok(Uncertainty::Unweighted),
        None => Err(AnalysisError::Input(
            "Supply transmission uncertainties or choose an unweighted fit.".into(),
        )),
    }
}
pub fn prepare_transmission(
    uncertainty: &Uncertainty,
    values: &Array3<f64>,
) -> Result<reduce::NormalizedData, AnalysisError> {
    let uncertainty = match uncertainty {
        Uncertainty::Supplied(cube) if cube.dim() == values.dim() => cube.as_ref().clone(),
        Uncertainty::Supplied(_) => {
            return Err(AnalysisError::Input(
                "Supply one uncertainty for each transmission observation.".into(),
            ));
        }
        Uncertainty::Unweighted => Array3::ones(values.raw_dim()),
    };
    Ok(reduce::NormalizedData {
        transmission: values.clone(),
        uncertainty,
    })
}

pub(crate) fn selected_pixels(
    dataset: &Dataset,
    selection: &Selection,
) -> Result<Vec<(usize, usize)>, AnalysisError> {
    selected(
        &dataset.axis,
        dataset.shape(),
        dataset.pixel_mask.as_ref(),
        selection,
    )
}
fn selected(
    axis: &Axis,
    (bins, h, w): (usize, usize, usize),
    mask: Option<&Array2<bool>>,
    selection: &Selection,
) -> Result<Vec<(usize, usize)>, AnalysisError> {
    if axis.values.len()
        != bins + usize::from(axis.kind == nereids_io::spectrum::SpectrumValueKind::BinEdges)
    {
        return Err(AnalysisError::Input(
            "Supply an axis matching the number of measured bins.".into(),
        ));
    }
    if mask.is_some_and(|mask| mask.dim() != (h, w))
        || matches!(selection, Selection::Map(mask) if mask.dim() != (h,w))
    {
        return Err(AnalysisError::Input(
            "Check the detector mask dimensions.".into(),
        ));
    }
    let usable = |p| mask.is_none_or(|m| !m[p]);
    if let Selection::Pixel(y, x) = *selection {
        return if y < h && x < w && usable((y, x)) {
            Ok(vec![(y, x)])
        } else {
            Err(AnalysisError::Input(
                "Select a usable detector pixel.".into(),
            ))
        };
    }
    if matches!(selection,Selection::Region(rects) if rects.is_empty()) {
        return Err(AnalysisError::Input("Select a detector region.".into()));
    }
    let pixels = region_mask((h, w), selection, mask)?
        .indexed_iter()
        .filter_map(|(p, &included)| included.then_some(p))
        .collect::<Vec<_>>();
    if pixels.is_empty() && !matches!(selection, Selection::Map(_)) {
        return Err(AnalysisError::Input(
            "Select a region containing usable detector pixels.".into(),
        ));
    }
    Ok(pixels)
}

pub fn spectrum(dataset: &Dataset, selection: &Selection) -> Result<SpectrumData, AnalysisError> {
    masked_spectrum(dataset, selection, None, &|| false)
}

pub(super) fn check_pair(
    sample: &Array3<f64>,
    open_beam: &Array3<f64>,
) -> Result<(), AnalysisError> {
    if sample.dim() != open_beam.dim() {
        return Err(AnalysisError::Input(
            "Supply paired sample and open-beam cubes with the same dimensions.".into(),
        ));
    }
    Ok(())
}

pub(super) fn pool<T>(
    cube: &Array3<f64>,
    pixels: &[(usize, usize)],
    excluded: &[bool],
    stop: &dyn Fn() -> bool,
    reduce: impl Fn(
        ndarray::ArrayView3<'_, f64>,
        &[(usize, usize)],
        &[bool],
    ) -> Result<Vec<T>, nereids_io::error::IoError>,
) -> Result<Vec<T>, AnalysisError> {
    if pixels.len() == 1 {
        return Ok(reduce(cube.view(), pixels, excluded)?);
    }
    let mut counts = Vec::with_capacity(cube.dim().0);
    for block in cube.axis_chunks_iter(ndarray::Axis(0), 64) {
        if stop() {
            return Err(AnalysisError::Cancelled);
        }
        counts.extend(reduce(
            block,
            pixels,
            excluded.get(counts.len()..).unwrap_or_default(),
        )?);
    }
    Ok(counts)
}

pub(crate) fn masked_spectrum(
    dataset: &Dataset,
    selection: &Selection,
    excluded: Option<&[bool]>,
    stop: &dyn Fn() -> bool,
) -> Result<SpectrumData, AnalysisError> {
    match &dataset.measurement {
        Measurement::Transmission {
            values,
            uncertainty,
        } => transmission_spectrum(
            &dataset.axis,
            dataset.pixel_mask.as_ref(),
            selection,
            values,
            uncertainty.supplied(),
            excluded,
            stop,
        ),
        Measurement::Counts {
            sample,
            open_beam,
            exposure,
            ..
        } => {
            let pixels = selected_pixels(dataset, selection)?;
            check_pair(sample, open_beam)?;
            let excluded = excluded.unwrap_or_default();
            let arm = |cube| pool(cube, &pixels, excluded, stop, reduce::pool_signal_masked);
            let arms = [arm(sample)?, arm(open_beam)?];
            let (values, uncertainty, missing) = reduce::normalize_pooled(&arms, exposure.ratio())?;
            Ok(SpectrumData {
                region_warning: None,
                selection: selection.clone(),
                axis: dataset.axis.clone(),
                values,
                uncertainty,
                missing,
                counts: Some(arms),
                pixels: pixels.len(),
            })
        }
    }
}

pub fn normalized_spectrum(
    axis: &Axis,
    mask: Option<&Array2<bool>>,
    selection: &Selection,
    values: &Array3<f64>,
    uncertainty: Option<&Array3<f64>>,
) -> Result<SpectrumData, AnalysisError> {
    transmission_spectrum(axis, mask, selection, values, uncertainty, None, &|| false)
}

fn transmission_spectrum(
    axis: &Axis,
    mask: Option<&Array2<bool>>,
    selection: &Selection,
    values: &Array3<f64>,
    supplied: Option<&Array3<f64>>,
    excluded: Option<&[bool]>,
    stop: &dyn Fn() -> bool,
) -> Result<SpectrumData, AnalysisError> {
    let pixels = selected(axis, values.dim(), mask, selection)?;
    let unit = ndarray::arr0(1.);
    let weights = match supplied {
        Some(cube) if cube.dim() == values.dim() => cube.view(),
        None => unit.broadcast(values.raw_dim()).unwrap(),
        Some(_) => {
            return Err(AnalysisError::Input(
                "Supply one uncertainty for each transmission observation.".into(),
            ));
        }
    };
    let (mut means, mut errors, missing, support) = reduce::region_spectrum(
        values.view(),
        weights,
        pixels.iter().copied().take_while(|_| !stop()),
        excluded,
    )?;
    if stop() {
        return Err(AnalysisError::Cancelled);
    }
    for ((v, e), &absent) in means.iter_mut().zip(&mut errors).zip(&missing) {
        if absent {
            *v = if excluded.is_some() { 0. } else { f64::NAN };
            *e = f64::INFINITY;
        } else if supplied.is_none() {
            *e = 1.;
        }
    }
    let mut warning = region_warning(pixels.len() > 1, support.missing);
    if excluded.is_none()
        && let Err(e) = support.check()
    {
        warning = Some(warning.map_or_else(|| e.to_string(), |w| format!("{w} {e}")));
    }
    Ok(SpectrumData {
        region_warning: warning,
        selection: selection.clone(),
        axis: axis.clone(),
        values: means,
        uncertainty: errors,
        missing,
        counts: None,
        pixels: pixels.len(),
    })
}

pub(super) fn region_warning(averaged: bool, absent: usize) -> Option<String> {
    let mut message = averaged.then(|| crate::PIXEL_MEAN_WARNING.to_owned());
    if absent > 0 {
        let noun = if absent == 1 { "value" } else { "values" };
        let text = message.get_or_insert_default();
        if averaged {
            text.push(' ');
        }
        text.push_str(&format!("Omitted {absent} missing transmission {noun}. Give measured zero-count bins a positive uncertainty."));
    }
    message
}

pub fn region_mask(
    shape: (usize, usize),
    selection: &Selection,
    dead: Option<&Array2<bool>>,
) -> Result<Array2<bool>, AnalysisError> {
    if dead.is_some_and(|m| m.dim() != shape)
        || matches!(selection,Selection::Map(m) if m.dim()!=shape)
    {
        return Err(AnalysisError::Input(
            "Check the detector mask dimensions.".into(),
        ));
    }
    Ok(Array2::from_shape_fn(shape, |(y, x)| {
        !dead.is_some_and(|m| m[[y, x]])
            && match selection {
                Selection::Pixel(r, c) => (*r, *c) == (y, x),
                Selection::Map(m) => m[[y, x]],
                Selection::Region(rects) => {
                    rects.is_empty()
                        || rects.iter().any(|r| {
                            (r.y_start..r.y_end).contains(&y) && (r.x_start..r.x_end).contains(&x)
                        })
                }
            }
    }))
}

pub fn scaled_open(open: &[f64], exposure: f64) -> Vec<f64> {
    open.iter().map(|&v| exposure * v).collect()
}

pub fn member_density(group_density: f64, fraction: f64) -> f64 {
    group_density * fraction
}

pub fn detected_mask(
    sample: &Array3<f64>,
    open: Option<&Array3<f64>>,
    enabled: bool,
) -> Result<Array2<bool>, AnalysisError> {
    if !enabled {
        return Ok(Array2::from_elem((sample.dim().1, sample.dim().2), false));
    }
    Ok(reduce::detect_bad_pixels(
        sample,
        open,
        Some(reduce::HOT_PIXEL_K_MAD),
    )?)
}

pub struct NormalizationResult {
    pub data: reduce::NormalizedData,
    pub detected: Result<Array2<bool>, AnalysisError>,
}

pub fn normalize(
    sample: &Array3<f64>,
    open: &Array3<f64>,
    exposure: Exposure,
    detect: bool,
) -> Result<NormalizationResult, AnalysisError> {
    let params = reduce::NormalizationParams {
        proton_charge_sample: exposure.ratio(),
        proton_charge_ob: 1.,
    };
    Ok(NormalizationResult {
        data: reduce::normalize(sample, open, &params, None)?,
        detected: detected_mask(sample, Some(open), detect),
    })
}

pub fn effective_pixel_mask(
    declared: Option<&Array2<bool>>,
    detected: Option<&Array2<bool>>,
) -> (Option<Array2<bool>>, Option<String>) {
    match reduce::combine_masks(declared, detected) {
        Ok(mask) => (mask, None),
        Err(_) if let (Some(declared), Some(mask)) = (declared, detected) => {
            let (h, w) = declared.dim();
            let (dh, dw) = mask.dim();
            (
                detected.cloned(),
                Some(format!(
                    "Declared pixel mask {h} × {w} does not match the data geometry {dh} × {dw}; declared mask ignored for this recomputation — detected-only mask applied"
                )),
            )
        }
        Err(error) => (None, Some(error.to_string())),
    }
}

pub(crate) fn pooled_region(
    input: &crate::run::Inputs<'_>,
    valid: &[(usize, usize)],
    included: Option<&[bool]>,
    omitted: Option<&Array3<bool>>,
    stop: &dyn Fn() -> bool,
) -> Result<Option<nereids_transmission::fit::RegionSpectrum>, AnalysisError> {
    let Measurement::Counts {
        sample,
        open_beam,
        exposure,
    } = &input.dataset.measurement
    else {
        return Ok(None);
    };
    let Some(included) = included else {
        return Ok(None);
    };
    let global = &input.excluded;
    let mut arms = [vec![0.; global.len()], vec![0.; global.len()]];
    let mut excluded = vec![true; global.len()];
    for (&(y, x), &selected) in valid.iter().zip(included) {
        if stop() {
            return Err(AnalysisError::Cancelled);
        }
        if !selected {
            continue;
        }
        for (i, flag) in excluded.iter_mut().enumerate() {
            let p = [i, y, x];
            if global[i] || omitted.is_some_and(|mask| mask[p]) {
                continue;
            }
            *flag = false;
            arms[0][i] += sample[p];
            arms[1][i] += open_beam[p];
        }
    }
    let (values, sigma, _) = reduce::normalize_pooled(&arms, exposure.ratio())?;
    Ok(Some(nereids_transmission::fit::RegionSpectrum {
        values,
        sigma,
        excluded,
    }))
}

pub(super) fn check_map_pixels(
    input: &crate::run::Inputs<'_>,
    data: (&Array3<f64>, Option<&Array3<f64>>),
    stop: &dyn Fn() -> bool,
    valid: &mut Vec<(usize, usize)>,
    out: &mut crate::MapReport,
    omitted: impl Fn(usize, (usize, usize)) -> bool,
    all_missing: &mut [bool],
) -> (usize, usize, bool) {
    let (values, sigma) = data;
    let selected = input.settings.region_nuisance.as_ref().map(|r| &r.included);
    let mut absent = 0;
    let mut shared_absent = 0;
    let mut shared_data = false;
    let mut used = vec![false; all_missing.len()];
    all_missing.fill(true);
    valid.retain(|&p| {
        if stop() {
            return false;
        }
        let mut support = reduce::TransmissionSupport::default();
        for (i, &skip) in input.excluded.iter().enumerate() {
            let at = [i, p.0, p.1];
            used[i] = !skip
                && !omitted(i, p)
                && support.record(p, i, values[at], sigma.map_or(1., |s| s[at]));
        }
        absent += support.missing;
        if let Err(e) = support.check() {
            let err = crate::transmission::at_bin(input, e.into());
            crate::report::store_pixel(out, p, Err(err));
            return false;
        }
        for (missing, &present) in all_missing.iter_mut().zip(&used) {
            *missing &= !present;
        }
        if selected.is_some_and(|r| r[p]) {
            shared_data |= used.contains(&true);
            shared_absent += support.missing;
        }
        true
    });
    (absent, shared_absent, shared_data)
}

use ndarray::{Array2, Array3, Axis, Zip, s};

use crate::error::{IoError, format_shape};

#[derive(Debug, Clone)]
pub struct NormalizationParams {
    /// Integrated sample proton charge in the same units as the open beam.
    pub proton_charge_sample: f64,
    /// Integrated open-beam proton charge.
    pub proton_charge_ob: f64,
}

#[derive(Debug)]
pub struct NormalizedData {
    /// Transmission by frame, row and column.
    pub transmission: Array3<f64>,
    /// Absolute standard uncertainty by frame, row and column.
    pub uncertainty: Array3<f64>,
}

/// Normalize sample counts by open-beam counts and proton charge.
///
/// T = (S/O) × (PC_ob/PC_sample), with relative variance 1/S + 1/O for positive counts.
/// A zero sample uses count variance 0.5. A zero open beam yields zero transmission and infinite uncertainty.
///
/// # Arguments
/// * `sample` — Raw sample counts, shape (n_tof, height, width).
/// * `open_beam` — Open-beam counts, shape (n_tof, height, width).
/// * `params` — Normalization parameters (proton charges).
/// * `dark_current` — Optional dark-current image to subtract, shape (height, width).
///   If provided, it is subtracted from each TOF frame of both sample and OB.
///
/// # Returns
/// Normalized transmission and uncertainty arrays.
pub fn normalize(
    sample: &Array3<f64>,
    open_beam: &Array3<f64>,
    params: &NormalizationParams,
    dark_current: Option<&ndarray::Array2<f64>>,
) -> Result<NormalizedData, IoError> {
    normalize_with_dark_scales(sample, open_beam, params, dark_current, [1., 1.])
}

/// Normalize counts using the sample and open-beam exposures relative to the dark exposure.
///
/// The same Poisson dark image contributes correlated uncertainty to both corrected counts.
pub fn normalize_with_dark_scales(
    sample: &Array3<f64>,
    open_beam: &Array3<f64>,
    params: &NormalizationParams,
    dark_current: Option<&Array2<f64>>,
    dark_scales: [f64; 2],
) -> Result<NormalizedData, IoError> {
    let [a, b] = dark_scales;
    if !dark_scales.iter().all(|v| v.is_finite() && *v >= 0.) {
        return Err(IoError::InvalidParameter(
            "dark exposure ratios must be finite and nonnegative".into(),
        ));
    }
    if sample.shape() != open_beam.shape() {
        return Err(IoError::ShapeMismatch(format!(
            "Sample shape {} does not match open-beam shape {}",
            format_shape(sample.shape()),
            format_shape(open_beam.shape())
        )));
    }

    if !(params.proton_charge_sample > 0.0
        && params.proton_charge_sample.is_finite()
        && params.proton_charge_ob > 0.0
        && params.proton_charge_ob.is_finite())
    {
        return Err(IoError::InvalidParameter(
            "Proton charges must be finite and positive".into(),
        ));
    }

    if let Some(dc) = dark_current {
        let dc_shape = dc.shape();
        let s_shape = sample.shape();
        if dc_shape[0] != s_shape[1] || dc_shape[1] != s_shape[2] {
            return Err(IoError::ShapeMismatch(format!(
                "dark_current shape {} does not match spatial dimensions {}",
                format_shape(dc_shape),
                format_shape(&s_shape[1..]),
            )));
        }
    }

    validate_counts(sample, "sample")?;
    validate_counts(open_beam, "open_beam")?;
    if let Some(dc) = dark_current {
        validate_counts(dc, "dark_current")?;
    }

    let shape = sample.shape();
    let (n_tof, height, width) = (shape[0], shape[1], shape[2]);

    let pc_ratio = params.proton_charge_ob / params.proton_charge_sample;

    let mut transmission = Array3::<f64>::zeros((n_tof, height, width));
    let mut uncertainty = Array3::<f64>::zeros((n_tof, height, width));

    for t in 0..n_tof {
        for y in 0..height {
            for x in 0..width {
                let dc = dark_current.map_or(0.0, |dc| dc[[y, x]]);
                let c_s = (sample[[t, y, x]] - a * dc).max(0.0);
                let c_o = (open_beam[[t, y, x]] - b * dc).max(0.0);

                if c_o > 0.0 {
                    let t_val = (c_s / c_o) * pc_ratio;
                    transmission[[t, y, x]] = t_val;

                    let sample_raw = sample[[t, y, x]];
                    let var_s = if sample_raw == 0. { 0.5 } else { sample_raw };
                    let ratio = c_s / c_o;
                    let abs_var_t = (pc_ratio / c_o).powi(2)
                        * (var_s
                            + ratio.powi(2) * open_beam[[t, y, x]]
                            + (a - b * ratio).powi(2) * dc);
                    uncertainty[[t, y, x]] = abs_var_t.sqrt();
                } else {
                    transmission[[t, y, x]] = 0.0;
                    uncertainty[[t, y, x]] = f64::INFINITY;
                }
            }
        }
    }

    Ok(NormalizedData {
        transmission,
        uncertainty,
    })
}

fn validate_counts<D: ndarray::Dimension>(
    counts: &ndarray::ArrayBase<impl ndarray::Data<Elem = f64>, D>,
    field: &str,
) -> Result<(), IoError> {
    first_non_finite_or_negative(counts.iter().copied()).map_err(|(i, v)| {
        IoError::InvalidParameter(format!(
            "{field} counts at flat index {i} must be finite and >= 0, got {v}"
        ))
    })
}

pub fn missing_transmission(v: f64, s: f64) -> bool {
    s == f64::INFINITY || v.is_nan() || v == 0. && (s == 0. || s.is_nan())
}

#[derive(Default)]
pub struct TransmissionSupport {
    pub missing: usize,
    invalid: usize,
    first: Option<((usize, usize), usize, bool)>,
}

impl TransmissionSupport {
    pub fn record(&mut self, p: (usize, usize), i: usize, v: f64, s: f64) -> bool {
        if missing_transmission(v, s) {
            self.missing += usize::from(s != f64::INFINITY);
        } else if !v.is_finite() || s.is_nan() || s <= 0. {
            self.invalid += 1;
            self.first.get_or_insert((p, i, v.is_infinite()));
        } else {
            return true;
        }
        false
    }

    pub fn check(&self) -> Result<(), IoError> {
        if let Some(((row, column), bin, infinite)) = self.first {
            return Err(IoError::InvalidUncertainty {
                count: self.invalid,
                row,
                column,
                bin,
                infinite,
            });
        }
        Ok(())
    }
}

type RegionData = (Vec<f64>, Vec<f64>, Vec<bool>, usize);

/// Return per-bin means, uncertainties, gaps and the number of missing values.
///
/// None previews invalid bins as gaps. Fits supply a full mask or an empty slice.
pub fn region_spectrum(
    transmission: ndarray::ArrayView3<'_, f64>,
    uncertainty: ndarray::ArrayView3<'_, f64>,
    pixels: impl IntoIterator<Item = (usize, usize)>,
    excluded: Option<&[bool]>,
) -> Result<RegionData, IoError> {
    let mut support = TransmissionSupport::default();
    if transmission.dim() != uncertainty.dim() {
        return Err(IoError::ShapeMismatch(
            "transmission and uncertainty dimensions must agree".into(),
        ));
    }
    let (bins, rows, columns) = transmission.dim();
    if excluded.is_some_and(|m| !m.is_empty() && m.len() != bins) {
        return Err(IoError::ShapeMismatch(
            "Match the exclusion mask to the transmission spectrum.".into(),
        ));
    }
    let mut means = vec![0.; bins];
    let mut errors = vec![0_f64; bins];
    let mut counts = vec![0_usize; bins];
    let mut gaps = vec![false; bins];
    for (y, x) in pixels {
        if y >= rows || x >= columns {
            return Err(IoError::InvalidParameter(
                "region exceeds detector dimensions".into(),
            ));
        }
        for k in 0..bins {
            if excluded.and_then(|m| m.get(k)) == Some(&true) {
                continue;
            }
            let v = transmission[[k, y, x]];
            let s = uncertainty[[k, y, x]];
            if support.record((y, x), k, v, s) {
                if counts[k] == 0 {
                    (means[k], errors[k]) = (v, s);
                } else {
                    means[k] += v;
                    errors[k] = errors[k].hypot(s);
                }
                counts[k] += 1;
            } else if excluded.is_none() && !missing_transmission(v, s) {
                gaps[k] = true;
            }
        }
    }
    for k in 0..bins {
        gaps[k] |= counts[k] == 0;
        if counts[k] > 1 {
            means[k] /= counts[k] as f64;
            errors[k] /= counts[k] as f64;
        }
    }
    if excluded.is_some() {
        support.check()?;
    }
    Ok((means, errors, gaps, support.missing))
}

/// Identify pixels with zero counts in every frame.
///
/// Counts must be finite and nonnegative. An empty time axis marks every pixel dead.
///
/// # Arguments
/// * `data` — 3D array with shape (n_tof, height, width).
///
/// # Returns
/// 2D boolean mask, shape (height, width). `true` = dead pixel.
pub fn detect_dead_pixels(data: &Array3<f64>) -> ndarray::Array2<bool> {
    let shape = data.shape();
    let (height, width) = (shape[1], shape[2]);
    let mut mask = ndarray::Array2::from_elem((height, width), false);

    for y in 0..height {
        for x in 0..width {
            let all_zero = (0..shape[0]).all(|t| data[[t, y, x]] == 0.0);
            mask[[y, x]] = all_zero;
        }
    }

    mask
}

/// Default upper-tail threshold in robust standard deviations.
pub const HOT_PIXEL_K_MAD: f64 = 6.0;

const HOT_LOCAL_FACTOR: f64 = 10.0;

fn validate_n_tof(data: &Array3<f64>, field: &str) -> Result<(), IoError> {
    if data.shape()[0] == 0 {
        return Err(IoError::InvalidParameter(format!(
            "{field} has an empty TOF axis (shape[0] == 0) — dead/hot detection \
             over zero bins is vacuous and would mask every pixel"
        )));
    }
    Ok(())
}

/// Identify pixels dead in at least one acquisition chunk.
///
/// # Arguments
/// * `chunks` — One 3D counts array per acquisition chunk, each with shape
///   (n_tof, height, width).  `n_tof` may differ between chunks; (height,
///   width) must not.
///
/// # Returns
/// 2D boolean mask, shape (height, width). `true` = dead in at least one
/// chunk.
///
/// # Errors
/// Rejects an empty chunk list, empty time axes, invalid counts or unequal spatial dimensions.
pub fn detect_dead_pixels_chunked(chunks: &[Array3<f64>]) -> Result<Array2<bool>, IoError> {
    if chunks.is_empty() {
        return Err(IoError::InvalidParameter(
            "detect_dead_pixels_chunked requires at least one chunk".into(),
        ));
    }

    let first = chunks[0].shape();
    let (height, width) = (first[1], first[2]);
    for (i, chunk) in chunks.iter().enumerate() {
        let s = chunk.shape();
        if s[1] != height || s[2] != width {
            return Err(IoError::ShapeMismatch(format!(
                "chunks[{i}] spatial dims ({}, {}) != chunks[0] spatial dims ({height}, {width})",
                s[1], s[2],
            )));
        }
        validate_counts(chunk, &format!("chunks[{i}]"))?;
        validate_n_tof(chunk, &format!("chunks[{i}]"))?;
    }

    let mut mask = Array2::from_elem((height, width), false);
    for chunk in chunks {
        let dead = detect_dead_pixels(chunk);
        Zip::from(&mut mask)
            .and(&dead)
            .for_each(|m, &d| *m = *m || d);
    }
    Ok(mask)
}

/// Identify hot pixels by their log total and local contrast.
///
/// # Arguments
/// * `data` — 3D raw-counts array with shape (n_tof, height, width).
/// * `k_mad` — Robust-σ multiplier for the stage-1 upper-tail cut; use
///   [`HOT_PIXEL_K_MAD`] unless you have a reason not to.
///
/// # Returns
/// 2D boolean mask, shape (height, width). `true` = hot pixel.
///
/// # Errors
/// Returns `IoError::InvalidParameter` if `data` contains a non-finite or
/// negative value or has an empty TOF axis (`shape[0] == 0`), or if `k_mad`
/// is not finite and positive.
pub fn detect_hot_pixels(data: &Array3<f64>, k_mad: f64) -> Result<Array2<bool>, IoError> {
    validate_counts(data, "data")?;
    validate_n_tof(data, "data")?;
    if !(k_mad.is_finite() && k_mad > 0.0) {
        return Err(IoError::InvalidParameter(format!(
            "k_mad must be finite and > 0, got {k_mad}"
        )));
    }

    let totals = data.sum_axis(Axis(0));
    let mut mask = Array2::from_elem(totals.raw_dim(), false);

    let log_totals: Vec<f64> = totals
        .iter()
        .filter(|&&t| t > 0.0)
        .map(|&t| t.ln())
        .collect();
    let Some(med) = median(&log_totals) else {
        return Ok(mask);
    };
    let mad = median_abs_deviation(&log_totals, med).unwrap();

    let sigma = f64::max(MAD_TO_SIGMA * mad, (-med / 2.0).exp());
    let threshold = med + k_mad * sigma;

    let (height, width) = totals.dim();
    let mut candidates: Vec<(usize, usize)> = Vec::new();
    for y in 0..height {
        for x in 0..width {
            let total = totals[[y, x]];
            if total > 0.0 && total.ln() > threshold {
                candidates.push((y, x));
            }
        }
    }

    let max_passes = height * width;
    let mut neighbor_totals: Vec<f64> = Vec::with_capacity(8);
    for _pass in 0..max_passes {
        let mut newly_flagged: Vec<(usize, usize)> = Vec::new();
        for &(y, x) in &candidates {
            if mask[[y, x]] {
                continue;
            }
            let total = totals[[y, x]];
            neighbor_totals.clear();
            for ny in y.saturating_sub(1)..=(y + 1).min(height - 1) {
                for nx in x.saturating_sub(1)..=(x + 1).min(width - 1) {
                    if (ny, nx) == (y, x) {
                        continue;
                    }
                    if mask[[ny, nx]] {
                        neighbor_totals.push(0.0);
                    } else {
                        let t = totals[[ny, nx]];
                        if t > 0.0 {
                            neighbor_totals.push(t);
                        }
                    }
                }
            }
            let flagged = match median(&neighbor_totals) {
                Some(local_med) => total > HOT_LOCAL_FACTOR * local_med,
                None => true,
            };
            if flagged {
                newly_flagged.push((y, x));
            }
        }
        if newly_flagged.is_empty() {
            break;
        }
        for &(y, x) in &newly_flagged {
            mask[[y, x]] = true;
        }
    }
    Ok(mask)
}

/// Combine the dead and optional hot masks across both acquisitions.
///
/// # Arguments
/// * `sample` — Raw sample counts, shape (n_tof, height, width).
/// * `open_beam` — Optional raw open-beam counts, shape
///   (n_tof', height, width).
/// * `hot_k_mad` — `Some(k)` to include the [`detect_hot_pixels`] screen
///   with multiplier `k` (use [`HOT_PIXEL_K_MAD`]); `None` for dead-only
///   detection.
///
/// # Returns
/// 2D boolean mask, shape (height, width). `true` = exclude pixel.
///
/// # Errors
/// Rejects invalid counts, empty time axes, unequal spatial dimensions or a nonpositive or non-finite threshold.
pub fn detect_bad_pixels(
    sample: &Array3<f64>,
    open_beam: Option<&Array3<f64>>,
    hot_k_mad: Option<f64>,
) -> Result<Array2<bool>, IoError> {
    validate_counts(sample, "sample")?;
    validate_n_tof(sample, "sample")?;
    if let Some(ob) = open_beam {
        validate_counts(ob, "open_beam")?;
        validate_n_tof(ob, "open_beam")?;
        let (ss, os) = (sample.shape(), ob.shape());
        if ss[1] != os[1] || ss[2] != os[2] {
            return Err(IoError::ShapeMismatch(format!(
                "sample spatial dims ({}, {}) != open_beam spatial dims ({}, {})",
                ss[1], ss[2], os[1], os[2],
            )));
        }
    }
    if let Some(k) = hot_k_mad
        && !(k.is_finite() && k > 0.0)
    {
        return Err(IoError::InvalidParameter(format!(
            "hot_k_mad must be finite and > 0, got {k}"
        )));
    }

    let mut mask = detect_dead_pixels(sample);
    if let Some(k) = hot_k_mad {
        let hot = detect_hot_pixels(sample, k)?;
        Zip::from(&mut mask)
            .and(&hot)
            .for_each(|m, &h| *m = *m || h);
    }
    if let Some(ob) = open_beam {
        let ob_dead = detect_dead_pixels(ob);
        Zip::from(&mut mask)
            .and(&ob_dead)
            .for_each(|m, &d| *m = *m || d);
        if let Some(k) = hot_k_mad {
            let ob_hot = detect_hot_pixels(ob, k)?;
            Zip::from(&mut mask)
                .and(&ob_hot)
                .for_each(|m, &h| *m = *m || h);
        }
    }
    Ok(mask)
}

/// Gaussian scale factor 1/Φ⁻¹(0.75).
const MAD_TO_SIGMA: f64 = 1.482_602_218_505_601_8;

fn median(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    let n = sorted.len();
    if n % 2 == 1 {
        Some(sorted[n / 2])
    } else {
        Some(sorted[n / 2 - 1].midpoint(sorted[n / 2]))
    }
}

fn median_abs_deviation(values: &[f64], center: f64) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let deviations: Vec<f64> = values.iter().map(|v| (v - center).abs()).collect();
    median(&deviations)
}

pub(crate) fn first_non_finite_or_negative<I>(values: I) -> Result<(), (usize, f64)>
where
    I: IntoIterator<Item = f64>,
{
    for (i, v) in values.into_iter().enumerate() {
        if !v.is_finite() || v < 0.0 {
            return Err((i, v));
        }
    }
    Ok(())
}

/// Sum consecutive frames, retaining the final partial group.
///
/// Factors below two preserve the input. Non-finite values propagate through the sum.
pub fn rebin_counts(data: &Array3<f64>, factor: usize) -> Array3<f64> {
    if factor < 2 {
        return data.clone();
    }
    let n_old = data.shape()[0];
    let height = data.shape()[1];
    let width = data.shape()[2];
    let n_new = n_old.div_ceil(factor);
    let mut out = Array3::<f64>::zeros((n_new, height, width));
    for i in 0..n_new {
        let start = i * factor;
        let end = start.saturating_add(factor).min(n_old);
        out.slice_mut(s![i, .., ..])
            .assign(&data.slice(s![start..end, .., ..]).sum_axis(Axis(0)));
    }
    out
}

/// Select every factor-th edge and include the final boundary.
pub fn rebin_edges(edges: &[f64], factor: usize) -> Vec<f64> {
    if factor < 2 || edges.len() <= 1 {
        return edges.to_vec();
    }
    let mut out: Vec<f64> = edges.iter().step_by(factor).copied().collect();
    if out.last() != edges.last() {
        out.push(*edges.last().unwrap());
    }
    out
}

/// Require equal axis lengths and exactly equal values in acquisition order.
pub fn require_matching_edges(sample: &[f64], open_beam: &[f64]) -> Result<(), IoError> {
    let shared = sample.len().min(open_beam.len());
    let first = sample.iter().zip(open_beam).position(|(s, o)| s != o);
    if let Some(index) = first.or_else(|| (sample.len() != open_beam.len()).then_some(shared)) {
        return Err(IoError::EdgeMismatch {
            index,
            sample: sample.get(index).copied(),
            open_beam: open_beam.get(index).copied(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests;

mod region;
pub use region::{
    Exposure, check_signal, combine_masks, counts_pair, normalize_pooled, pool_counts_masked,
    pool_signal_masked, resolve_exposure,
};

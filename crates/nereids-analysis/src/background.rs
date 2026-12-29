use crate::{AnalysisError, Dataset, Measurement, SpectrumUnit, energy_scale};
use ndarray::{Array1, Array2, Array3, Axis};
use std::f64::consts::PI;

pub struct DetectorBackground {
    pub background_shapes: [Vec<f64>; 2],
    pub empty_pixels: usize,
    pub strength: f64,
    pub standard_error: f64,
    pub level: f64,
    pub chi_square: f64,
    pub degrees_of_freedom: usize,
}

fn input(message: &str) -> AnalysisError {
    AnalysisError::Input(message.into())
}

const PATHS: usize = 64;

fn selected(mask: &Array2<bool>) -> Vec<(usize, usize)> {
    mask.indexed_iter()
        .filter_map(|(p, &v)| v.then_some(p))
        .collect()
}

fn weights(
    target: &Array2<bool>,
    pitch: f64,
    h: f64,
    (dy, dx): (usize, usize),
) -> (Array2<f64>, f64) {
    let (rows, cols) = target.dim();
    let pixels = selected(target);
    let diagonal = pitch * ((rows + dy) as f64).hypot((cols + dx) as f64);
    let step = (h.hypot(diagonal) - h) / (PATHS - 1) as f64;
    // Split each source between adjacent paths to preserve the first delay moment.
    let kernel = Array2::from_shape_fn((rows + dy, cols + dx), |(y, x)| {
        let r = h.hypot(pitch * (y as f64).hypot(x as f64));
        let weight = (pitch / r).powi(2) / (4. * PI * pixels.len() as f64);
        let u = ((r - h) / step).min((PATHS - 1) as f64);
        let i = (u as usize).min(PATHS - 2);
        let b = weight * (u - i as f64);
        (i, weight - b, b)
    });
    let mut matrix = Array2::zeros((rows * cols, PATHS));
    for y in 0..rows + 2 * dy {
        for x in 0..cols + 2 * dx {
            let row = y.saturating_sub(dy).min(rows - 1);
            let col = x.saturating_sub(dx).min(cols - 1);
            let mut source = matrix.row_mut(row * cols + col);
            for &(j, k) in &pixels {
                let (i, a, b) = kernel[(y.abs_diff(j + dy), x.abs_diff(k + dx))];
                source[i] += a;
                source[i + 1] += b;
            }
        }
    }
    (matrix, step)
}

fn project(
    counts: &Array3<f64>,
    open: &Array3<f64>,
    empty: &Array2<bool>,
    ratio: f64,
    weights: &Array2<f64>,
) -> Array2<f64> {
    let mut output = Array2::zeros((counts.dim().0, PATHS));
    for ((a, b), mut dst) in counts
        .axis_chunks_iter(Axis(0), 16)
        .zip(open.axis_chunks_iter(Axis(0), 16))
        .zip(output.axis_chunks_iter_mut(Axis(0), 16))
    {
        let mut source = Array2::zeros((a.dim().0, empty.len()));
        for (((v, &s), &o), &clear) in source.iter_mut().zip(a).zip(b).zip(empty.iter().cycle()) {
            *v = if clear { ratio * o } else { s };
        }
        dst.assign(&source.dot(weights));
    }
    output
}

/// Estimate the detector return in open and sample counts per bin per region pixel.
pub fn detector_background(
    data: &Dataset,
    empty: &Array2<bool>,
    region: &Array2<bool>,
    pixel_pitch_mm: f64,
    depth_mm: f64,
    energy_exponent: f64,
    margin: (usize, usize),
) -> Result<DetectorBackground, AnalysisError> {
    let Measurement::Counts {
        sample,
        open_beam,
        exposure,
    } = &data.measurement
    else {
        return Err(input("Supply paired count images."));
    };
    let c = exposure.ratio();
    let (n, rows, cols) = sample.dim();
    crate::dataset::check_pair(sample, open_beam)?;
    let edges = &data.axis.values;
    if edges.len() != n + 1
        || data.axis.unit != SpectrumUnit::TofMicroseconds
        || !data.axis.increasing_time_edges()
    {
        return Err(input(
            "Supply increasing detector time edges in microseconds.",
        ));
    }
    let scale = energy_scale(data.geometry, true)?;
    let times = data.axis.detector_times(scale)?;
    let widths: Vec<_> = edges.windows(2).map(|e| e[1] - e[0]).collect();
    if [empty, region]
        .iter()
        .any(|m| m.dim() != (rows, cols) || !m.iter().any(|&v| v))
    {
        return Err(input(
            "Supply nonempty empty-area and region masks matching the images.",
        ));
    }
    let (dy, dx) = margin;
    let footprint = rows
        .checked_add(dy.saturating_mul(2))
        .zip(cols.checked_add(dx.saturating_mul(2)))
        .and_then(|(y, x)| y.checked_mul(x));
    if [pixel_pitch_mm, depth_mm, c]
        .iter()
        .any(|x| !x.is_finite() || *x <= 0.)
        || !energy_exponent.is_finite()
        || footprint.is_none_or(|n| n > isize::MAX as usize / size_of::<(usize, f64, f64)>())
    {
        return Err(input(
            "Check the pitch, depth, energy exponent, exposure ratio and margins.",
        ));
    }
    if sample
        .iter()
        .chain(open_beam.iter())
        .any(|x| !x.is_finite() || *x < 0.)
    {
        return Err(input("Supply finite nonnegative count images."));
    }
    let mask = nereids_io::reduce::detect_dead_pixels(open_beam);
    let dead = mask.iter().filter(|&&v| v).count();
    if dead > 0 {
        return Err(input(&format!("No open counts at {dead} locations.")));
    }
    let templates = |target| {
        let (matrix, step) = weights(target, pixel_pitch_mm, depth_mm, margin);
        let arm = |counts, ratio| {
            let rates = project(counts, open_beam, empty, ratio, &matrix);
            let mut shape = vec![0.; n];
            for (k, spectrum) in rates.columns().into_iter().enumerate() {
                let stretch =
                    1. + (2. * depth_mm + k as f64 * step) / (1000. * scale.flight_path_m);
                let mut j = 0;
                for (i, &t) in times.iter().enumerate() {
                    let u = scale.t0_us + (t - scale.t0_us) / stretch;
                    while j + 1 < n && times[j + 1] <= u {
                        j += 1;
                    }
                    let rate = |a: usize| spectrum[a] / widths[a];
                    let mut v = rate(j);
                    if u > times[j] && j + 1 < n {
                        v += (rate(j + 1) - v) * (u - times[j]) / (times[j + 1] - times[j]);
                    }
                    shape[i] += v;
                }
            }
            for (i, v) in shape.iter_mut().enumerate() {
                *v *= widths[i] * (scale.energy_ev(times[i]) / 20.).powf(energy_exponent);
            }
            shape
        };
        [arm(open_beam, 1.), arm(sample, c)]
    };
    let [ho, hs] = templates(empty);
    let pixels = selected(empty);
    let pooled =
        |image: &Array3<f64>, i| pixels.iter().map(|&(y, x)| image[(i, y, x)]).sum::<f64>();
    let mut rows = Vec::new();
    for i in 0..n {
        let o = pooled(open_beam, i);
        let s = pooled(sample, i);
        if o > 0. && s > 0. {
            let y = s / (c * o);
            let w = 1. / (y * y * (1. / s + 1. / o));
            let x = (hs[i] / c - ho[i]) * pixels.len() as f64 / o;
            rows.push([w, times[i], x, y]);
        }
    }
    if rows.len() < 4 {
        return Err(input(
            "Supply at least four empty-area bins with counts in both arms.",
        ));
    }
    let column = |i: usize| Array1::from_iter(rows.iter().map(|r| r[i]));
    let w = column(0);
    let mean = |a: &Array1<f64>| w.dot(a) / w.sum();
    let time = column(1);
    let t = &time - mean(&time);
    let wt = &w * &t;
    let detrend = |a: &Array1<f64>| a - mean(a) - &t * (wt.dot(a) / wt.dot(&t));
    let x = column(2);
    let y = column(3);
    let contrast = detrend(&x);
    let signal = detrend(&y);
    let wx = &w * &contrast;
    let info = wx.dot(&contrast);
    // Equal arms can differ by roundoff after separate exposure scaling.
    if !info.is_finite() || info <= f64::EPSILON * (w.sum() + w.dot(&(&x * &x))) {
        return Err(input(
            "Empty-area contrast cannot determine detector strength.",
        ));
    }
    let slope = wx.dot(&signal) / info;
    let strength = slope.max(0.);
    let residual = signal - contrast * strength;
    let chi_square = w.dot(&residual.mapv(|v| v * v));
    let degrees_of_freedom = rows.len() - 3;
    let variance = (chi_square / degrees_of_freedom as f64).max(1.) / info;
    let offset = slope.min(0.);
    let standard_error = variance / (offset.hypot(variance.sqrt()) - offset);
    let level = mean(&y) - strength * mean(&x);
    let mut background_shapes = templates(region);
    for v in background_shapes.iter_mut().flatten() {
        *v *= strength;
    }
    if ![slope, standard_error, level, chi_square]
        .iter()
        .all(|x| x.is_finite())
        || background_shapes
            .iter()
            .flatten()
            .any(|x| !x.is_finite() || *x < 0.)
    {
        return Err(input(
            "Check the count and geometry scales for numerical overflow.",
        ));
    }
    Ok(DetectorBackground {
        background_shapes,
        empty_pixels: pixels.len(),
        strength,
        standard_error,
        level,
        chi_square,
        degrees_of_freedom,
    })
}

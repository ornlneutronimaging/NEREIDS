use crate::{AnalysisError, Dataset, Exposure, Measurement, SpectrumUnit, energy_scale};
use ndarray::{Array1, Array2, Array3};
use nereids_io::reduce::{combine_masks, detect_dead_pixels};
use std::f64::consts::PI;
use std::ops::Range;

#[derive(Clone)]
pub struct DetectorBackground {
    pub background_shapes: Vec<[Vec<f64>; 2]>,
    /// Minimum number of empty locations over the series.
    pub empty_pixels: usize,
    pub empty_counts: Vec<usize>,
    pub strengths: Vec<f64>,
    pub strength: f64,
    pub standard_error: f64,
    pub level: Vec<f64>,
    pub chi_square: f64,
    pub degrees_of_freedom: usize,
}

pub(super) fn input(message: &str) -> AnalysisError {
    AnalysisError::Input(message.into())
}

const PATHS: usize = 64;
pub(super) type Pixels = [(usize, usize)];
pub(super) type Templates = [Vec<f64>; 2];

pub(super) fn selected(mask: &Array2<bool>) -> Vec<(usize, usize)> {
    mask.indexed_iter()
        .filter_map(|(p, &v)| v.then_some(p))
        .collect()
}

fn weights(
    (rows, cols): (usize, usize),
    pitch: f64,
    h: f64,
    (dy, dx): (usize, usize),
) -> (impl Fn(&Pixels) -> Array2<f64>, f64) {
    let diagonal = pitch * ((rows + dy) as f64).hypot((cols + dx) as f64);
    let step = (h.hypot(diagonal) - h) / (PATHS - 1) as f64;
    // Split each source between adjacent paths to preserve the first delay moment.
    let kernel = Array2::from_shape_fn((rows + dy, cols + dx), |(y, x)| {
        let r = h.hypot(pitch * (y as f64).hypot(x as f64));
        let weight = (pitch / r).powi(2) / (4. * PI);
        let u = ((r - h) / step).min((PATHS - 1) as f64);
        let i = (u as usize).min(PATHS - 2);
        let b = weight * (u - i as f64);
        (i, weight - b, b)
    });
    let build = move |pixels: &Pixels| {
        let mut matrix = Array2::zeros((rows * cols, PATHS));
        for y in 0..rows + 2 * dy {
            for x in 0..cols + 2 * dx {
                let row = y.saturating_sub(dy).min(rows - 1);
                let col = x.saturating_sub(dx).min(cols - 1);
                let mut source = matrix.row_mut(row * cols + col);
                for &(j, k) in pixels {
                    let (i, a, b) = kernel[(y.abs_diff(j + dy), x.abs_diff(k + dx))];
                    source[i] += a;
                    source[i + 1] += b;
                }
            }
        }
        matrix / pixels.len() as f64
    };
    (build, step)
}

struct Profile {
    shapes: [Vec<f64>; 2],
    mean_x: f64,
    mean_y: f64,
    info: f64,
    slope: f64,
    chi_square: f64,
    bins: usize,
}

pub(super) fn paired(data: &Dataset) -> Result<([&Array3<f64>; 2], Exposure), AnalysisError> {
    let Measurement::Counts {
        sample,
        open_beam,
        exposure,
    } = &data.measurement
    else {
        return Err(input("Supply paired count images."));
    };
    Ok(([sample, open_beam], *exposure))
}

pub(super) fn projection<'a>(
    data: &'a Dataset,
    geometry: crate::Geometry,
    (empty, region): (&Array2<bool>, &Array2<bool>),
    bins: Range<usize>,
    pixel_pitch_mm: f64,
    depth_mm: f64,
    energy_exponent: f64,
    margin: (usize, usize),
) -> Result<impl Fn(&Pixels) -> Templates + 'a, AnalysisError> {
    let ([sample, open_beam], exposure) = paired(data)?;
    let c = exposure.ratio();
    let (n, rows, cols) = sample.dim();
    crate::dataset::check_pair(sample, open_beam)?;
    let edges = &data.axis.values;
    if edges.len() != n + 1
        || data.axis.unit != SpectrumUnit::TofMicroseconds
        || !data.axis.increasing_time_edges()
        || edges.iter().any(|t| !t.is_finite())
    {
        return Err(input(
            "Supply increasing detector time edges in microseconds.",
        ));
    }
    let scale = energy_scale(geometry, true)?;
    let axis = crate::Axis {
        values: edges[bins.start..=bins.end].to_vec(),
        ..data.axis
    };
    let targets = axis.detector_times(scale)?;
    // Only delayed source interpolation may reach outside the fitted bins.
    let times: Vec<_> = edges.windows(2).map(|e| e[0].midpoint(e[1])).collect();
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
    let mask = combine_masks(
        data.pixel_mask.as_ref(),
        Some(&detect_dead_pixels(open_beam)),
    )?;
    let missing = mask.iter().flatten().filter(|&&v| v).count();
    if missing > 0 {
        return Err(input(&format!(
            "Missing detector sources ({missing} masked or without open counts)."
        )));
    }
    let (weights, step) = weights((rows, cols), pixel_pitch_mm, depth_mm, margin);
    let open = open_beam
        .to_shape((n, empty.len()))
        .map_err(|_| input(crate::defaults::SHAPE_INPUT))?;
    let mut source = Array2::zeros(open.dim());
    for (((v, &s), &o), &clear) in source
        .iter_mut()
        .zip(sample)
        .zip(&open)
        .zip(empty.iter().cycle())
    {
        *v = if clear { c * o } else { s };
    }
    let delays = Array2::from_shape_fn((PATHS, targets.len()), |(k, i)| {
        let stretch = 1. + (2. * depth_mm + k as f64 * step) / (1000. * scale.flight_path_m);
        let u = scale.t0_us + (targets[i] - scale.t0_us) / stretch;
        let j = times.partition_point(|&t| t <= u).saturating_sub(1);
        let fraction = if u > times[j] && j + 1 < n {
            (u - times[j]) / (times[j + 1] - times[j])
        } else {
            0.
        };
        (j, fraction)
    });
    let factors: Vec<_> = targets
        .iter()
        .zip(&widths[bins])
        .map(|(&t, w)| w * (scale.energy_ev(t) / 20.).powf(energy_exponent))
        .collect();
    Ok(move |pixels: &Pixels| {
        let matrix = weights(pixels);
        let arm = |rates: Array2<f64>| {
            let mut shape = vec![0.; factors.len()];
            for (spectrum, path) in rates.columns().into_iter().zip(delays.rows()) {
                let rate = |a: usize| spectrum[a] / widths[a];
                for (v, &(j, f)) in shape.iter_mut().zip(path) {
                    let r = rate(j);
                    *v += if f == 0. {
                        r
                    } else {
                        r + (rate(j + 1) - r) * f
                    };
                }
            }
            for (v, scale) in shape.iter_mut().zip(&factors) {
                *v *= scale;
            }
            shape
        };
        [arm(open.dot(&matrix)), arm(source.dot(&matrix))]
    })
}

fn profile(
    data: &Dataset,
    empty: &Array2<bool>,
    region: &Array2<bool>,
    bins: Range<usize>,
    templates: impl Fn(&Pixels) -> Templates,
    window: Option<(usize, (f64, f64))>,
) -> Result<Profile, AnalysisError> {
    let ([sample, open_beam], exposure) = paired(data)?;
    let c = exposure.ratio();
    let edges = &data.axis.values;
    let pixels = selected(empty);
    let [ho, hs] = templates(&pixels);
    let pooled =
        |image: &Array3<f64>, i| pixels.iter().map(|&(y, x)| image[(i, y, x)]).sum::<f64>();
    let mut rows = Vec::new();
    for (j, i) in bins.enumerate() {
        let o = pooled(open_beam, i);
        let s = pooled(sample, i);
        if o > 0. && s > 0. {
            let y = s / (c * o);
            let w = 1. / (y * y * (1. / s + 1. / o));
            let x = (hs[j] / c - ho[j]) * pixels.len() as f64 / o;
            rows.push([w, edges[i].midpoint(edges[i + 1]), x, y]);
        }
    }
    if rows.len() < 4 {
        return Err(match window {
            Some((pair, (lo, hi))) => input(&format!(
                "Pair {pair} has fewer than four empty-area bins with counts in both arms in the {lo}–{hi} eV window. Try a wider window or a larger empty area."
            )),
            None => input("Supply at least four empty-area bins with counts in both arms."),
        });
    }
    let [w, time, x, y] = [0, 1, 2, 3].map(|i| Array1::from_iter(rows.iter().map(|r| r[i])));
    let mean = |a: &Array1<f64>| w.dot(a) / w.sum();
    let t = &time - mean(&time);
    let wt = &w * &t;
    let detrend = |a: &Array1<f64>| a - mean(a) - &t * (wt.dot(a) / wt.dot(&t));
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
    let residual = signal - contrast * slope;
    Ok(Profile {
        shapes: templates(&selected(region)),
        mean_x: mean(&x),
        mean_y: mean(&y),
        info,
        slope,
        chi_square: w.dot(&residual.mapv(|v| v * v)),
        bins: rows.len(),
    })
}

/// Fit one detector strength with a separate level and drift for each pair.
pub fn detector_background(
    pairs: &[&Dataset],
    empty: &Array2<bool>,
    region: &Array2<bool>,
    pitch_mm: f64,
    depth_mm: f64,
    exponent: f64,
    margin: (usize, usize),
) -> Result<DetectorBackground, AnalysisError> {
    detector_background_regions(
        pairs,
        &vec![(empty, region); pairs.len()],
        pitch_mm,
        depth_mm,
        exponent,
        margin,
    )
}

/// Fit one detector strength with separate empty and foil regions per pair.
pub fn detector_background_regions(
    pairs: &[&Dataset],
    regions: &[(&Array2<bool>, &Array2<bool>)],
    pitch_mm: f64,
    depth_mm: f64,
    exponent: f64,
    margin: (usize, usize),
) -> Result<DetectorBackground, AnalysisError> {
    fit_regions(pairs, regions, None, pitch_mm, depth_mm, exponent, margin)
}

pub(super) fn fit_regions(
    pairs: &[&Dataset],
    regions: &[(&Array2<bool>, &Array2<bool>)],
    window: Option<(Range<usize>, (f64, f64))>,
    pitch_mm: f64,
    depth_mm: f64,
    exponent: f64,
    margin: (usize, usize),
) -> Result<DetectorBackground, AnalysisError> {
    if pairs.is_empty() || pairs.len() != regions.len() {
        return Err(input(
            "Supply at least one sample and open pair and one region per pair.",
        ));
    }
    let fits = pairs
        .iter()
        .zip(regions)
        .enumerate()
        .map(|(i, (d, &(empty, region)))| {
            if empty.dim() == region.dim() {
                let overlap = empty.iter().zip(region).filter(|&(&a, &b)| a && b).count();
                if overlap > 0 {
                    return Err(input(&format!(
                        "Pair {} has {overlap} locations in both masks.",
                        i + 1
                    )));
                }
            }
            let (bins, context) = match &window {
                Some((bins, ev)) => (bins.clone(), Some((i + 1, *ev))),
                None => (0..d.shape().0, None),
            };
            let templates = projection(
                d,
                d.geometry,
                (empty, region),
                bins.clone(),
                pitch_mm,
                depth_mm,
                exponent,
                margin,
            )?;
            profile(d, empty, region, bins, templates, context)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let info = fits.iter().map(|p| p.info).sum::<f64>();
    let slope = fits.iter().map(|p| p.info * p.slope).sum::<f64>() / info;
    let strength = slope.max(0.);
    let mut between = 0.;
    let mut chi_square = 0.;
    let mut degrees_of_freedom = 0;
    let mut level = Vec::new();
    let mut background_shapes = Vec::new();
    let strengths = fits.iter().map(|p| p.slope.max(0.)).collect();
    let empty_counts: Vec<_> = regions
        .iter()
        .map(|(m, _)| m.iter().filter(|&&v| v).count())
        .collect();
    for mut p in fits {
        between += p.info * (p.slope - slope).powi(2);
        chi_square += p.chi_square + p.info * (p.slope - strength).powi(2);
        degrees_of_freedom += p.bins - 2;
        level.push(p.mean_y - strength * p.mean_x);
        for v in p.shapes.iter_mut().flatten() {
            *v *= strength;
        }
        background_shapes.push(p.shapes);
    }
    degrees_of_freedom -= 1;
    // Between-pair scatter can be hidden by many well-fitted bins.
    let scatter = between / (pairs.len() - 1).max(1) as f64;
    let variance = (chi_square / degrees_of_freedom as f64)
        .max(scatter)
        .max(1.)
        / info;
    let offset = slope.min(0.);
    let standard_error = variance / (offset.hypot(variance.sqrt()) - offset);
    if ![slope, standard_error, chi_square, info]
        .iter()
        .chain(&level)
        .all(|x| x.is_finite())
        || background_shapes
            .iter()
            .flatten()
            .flatten()
            .any(|x| !x.is_finite() || *x < 0.)
    {
        return Err(input(
            "Check the count and geometry scales for numerical overflow.",
        ));
    }
    Ok(DetectorBackground {
        background_shapes,
        empty_pixels: empty_counts.iter().copied().min().unwrap_or_default(),
        empty_counts,
        strengths,
        strength,
        standard_error,
        level,
        chi_square,
        degrees_of_freedom,
    })
}

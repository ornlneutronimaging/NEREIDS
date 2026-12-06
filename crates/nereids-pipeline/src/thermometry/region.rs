//! The pixels behind a foil alone, found from a sample and open-beam pair.
//!
//! On resonance a frame, the foil and the open beam show as three levels of
//! transmission.  The foil is the largest joined set of pixels at the middle
//! level, trimmed to the depth at which a ring's transmission reaches that of
//! the foil's interior, and kept clear of spots.
//!
//! # References
//! N. Otsu, IEEE Trans. Syst. Man Cybern. 9 (1979) 62: the three-class cuts.

use std::collections::VecDeque;

use ndarray::{Array2, ArrayView2, ArrayView3, Axis};

use super::{general, pairwise_sum, plain};
use crate::error::PipelineError;

/// The `tolerance` for a caller that has none of its own.
pub const DEFAULT_TOLERANCE: f64 = 0.01;

/// Share of the time bins, lowest in detector-summed transmission, taken as on resonance.
const ON_SHARE: f64 = 0.02;
/// Share of the time bins, highest in detector-summed transmission, taken as off resonance.
const OFF_SHARE: f64 = 0.25;
/// Fewest time bins with open-beam counts.
const MIN_BINS: usize = 100;
/// Side in pixels of the box whose counts are summed before pixels are classed.
const BOX: usize = 5;
/// Share of the foil's pixels, the innermost, whose transmission is the plateau.
const PLATEAU_SHARE: f64 = 0.25;
/// Largest histogram count at a cut, over the smaller of the two peaks beside it.
const VALLEY: f64 = 0.5;
/// Histogram bins of the on-resonance transmission.
const BINS: usize = 200;
/// Largest sd of the region's on-resonance transmission, over its step to the nearer level.
const SPREAD: f64 = 0.1;
/// Time bins summed at once when a cube is reduced to images.
const CHUNK: usize = 64;
/// Robust sds of the foil's boxes by which one box's transmission may leave their median.
const OUTLIER: f64 = 8.0;

/// The pixels behind a foil alone, and how they were found.
#[derive(Debug, Clone, PartialEq)]
pub struct FoilRegion {
    /// The region, in (row, column).
    pub pixels: Array2<bool>,
    /// The foil's pixels before the edge was trimmed.
    pub foil: Array2<bool>,
    /// Each foil pixel's distance in pixels to the nearest pixel with counts off the foil; 0 off the foil.
    pub depth: Array2<i64>,
    /// Least distance in pixels kept from a pixel with counts off the foil, a spot, and outside the image.
    pub margin: usize,
    /// On-resonance transmissions that part the frame, the foil and the open beam.
    pub cuts: (f64, f64),
    /// Mean on-resonance transmission of the frame, the foil and the open beam.
    pub levels: (f64, f64, f64),
    /// Transmission of the foil's innermost pixels, on and off resonance.
    pub plateau: (f64, f64),
    /// The limit given on the outermost kept ring's departure from the plateau, as a share of the step to the frame.
    pub tolerance: f64,
}

fn invalid(message: String) -> PipelineError {
    PipelineError::InvalidParameter(message)
}

fn refusal(detail: &str) -> PipelineError {
    invalid(format!(
        "the pair does not show three levels of transmission at resonance \
         (a frame, the foil and the open beam): {detail}; pass region"
    ))
}

/// The later of `a` and `b` when it is the larger; `a` when either is NaN.
fn larger(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

/// The sum of `image` over the `size`-square box about each pixel, from a summed-area table.
fn box_sum(image: &Array2<f64>, size: usize) -> Array2<f64> {
    let half = size / 2;
    let (rows, cols) = image.dim();
    let (padded_rows, padded_cols) = (rows + 2 * half, cols + 2 * half);
    let mut down = Array2::<f64>::zeros((padded_rows, padded_cols));
    for i in 0..padded_rows {
        for j in 0..padded_cols {
            let inside = (half..half + rows).contains(&i) && (half..half + cols).contains(&j);
            let value = if inside {
                image[[i - half, j - half]]
            } else {
                0.0
            };
            down[[i, j]] = if i == 0 {
                value
            } else {
                down[[i - 1, j]] + value
            };
        }
    }
    // table[[i + 1, j + 1]] sums the padded image over rows ..=i and columns ..=j.
    let mut table = Array2::<f64>::zeros((padded_rows + 1, padded_cols + 1));
    for i in 0..padded_rows {
        for j in 0..padded_cols {
            table[[i + 1, j + 1]] = if j == 0 {
                down[[i, 0]]
            } else {
                table[[i + 1, j]] + down[[i, j]]
            };
        }
    }
    Array2::from_shape_fn((rows, cols), |(r, c)| {
        table[[r + size, c + size]] - table[[r, c + size]] - table[[r + size, c]] + table[[r, c]]
    })
}

/// The `percent`-th percentile of ascending `sorted`, by linear interpolation between order statistics.
fn percentile(sorted: &[f64], percent: f64) -> f64 {
    let last = sorted.len() - 1;
    let position = last as f64 * (percent / 100.0);
    if position >= last as f64 {
        return sorted[last];
    }
    let below = position.floor();
    let share = position - below;
    let (a, b) = (sorted[below as usize], sorted[below as usize + 1]);
    // The upper form keeps the result at `b` as the share nears 1.
    if share >= 0.5 {
        b - (b - a) * (1.0 - share)
    } else {
        a + (b - a) * share
    }
}

/// The middle value of `values`, the mean of the two middle ones for an even count; NaN if one is NaN.
fn median(mut values: Vec<f64>) -> f64 {
    if values.iter().any(|v| v.is_nan()) {
        return f64::NAN;
    }
    values.sort_by(f64::total_cmp);
    let n = values.len();
    if n % 2 == 1 {
        values[n / 2]
    } else {
        (values[n / 2 - 1] + values[n / 2]) / 2.0
    }
}

/// Two cuts in the valleys between three levels of `values` (Otsu 1979, three classes).
fn cuts(values: &[f64]) -> Result<(f64, f64), PipelineError> {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let (first, last) = (percentile(&sorted, 0.05), percentile(&sorted, 99.95));
    let undefined = values.iter().any(|v| v.is_nan());
    if undefined || last.partial_cmp(&first) != Some(std::cmp::Ordering::Greater) {
        return Err(refusal("every pixel has the same transmission"));
    }
    if !last.is_finite() {
        return Err(refusal("a transmission is not finite"));
    }
    let span = last - first;
    let step = span / BINS as f64;
    let edges: Vec<f64> = (0..=BINS)
        .map(|k| match k {
            BINS => last,
            // A span too small for a step is divided after the index is.
            _ if step == 0.0 => (k as f64 / BINS as f64) * span + first,
            _ => k as f64 * step + first,
        })
        .collect();
    if edges.windows(2).any(|w| w[0] >= w[1]) {
        return Err(refusal(&format!(
            "the transmissions differ too little to part into {BINS} bins"
        )));
    }
    let mut hist = vec![0usize; BINS];
    for &x in values.iter().filter(|x| (first..=last).contains(*x)) {
        let mut bin = ((((x - first) / span) * BINS as f64) as usize).min(BINS - 1);
        // The index can be one off within rounding of an edge; the last bin holds its upper edge.
        if x < edges[bin] {
            bin -= 1;
        }
        if x >= edges[bin + 1] && bin != BINS - 1 {
            bin += 1;
        }
        hist[bin] += 1;
    }
    let mids: Vec<f64> = edges.windows(2).map(|w| 0.5 * (w[0] + w[1])).collect();
    let total = hist.iter().sum::<usize>() as f64;
    let (mut weight, mut moment) = (vec![0.0; BINS + 1], vec![0.0; BINS + 1]);
    for k in 0..BINS {
        let share = hist[k] as f64 / total;
        let (w, m) = (share, share * mids[k]);
        weight[k + 1] = if k == 0 { w } else { weight[k] + w };
        moment[k + 1] = if k == 0 { m } else { moment[k] + m };
    }
    let mean = moment[BINS];
    let mut best: Option<(f64, usize, usize)> = None;
    for low in 1..BINS - 1 {
        for high in low + 1..BINS {
            let (w0, w1, w2) = (weight[low], weight[high] - weight[low], 1.0 - weight[high]);
            let between = if w0 > 0.0 && w1 > 0.0 && w2 > 0.0 {
                let m0 = moment[low] / w0;
                let m1 = (moment[high] - moment[low]) / w1;
                let m2 = (moment[BINS] - moment[high]) / w2;
                w0 * ((m0 - mean) * (m0 - mean))
                    + w1 * ((m1 - mean) * (m1 - mean))
                    + w2 * ((m2 - mean) * (m2 - mean))
            } else {
                -1.0
            };
            // The first undefined variance is kept, as the first largest one is.
            if best
                .is_none_or(|(most, _, _)| !most.is_nan() && (between > most || between.is_nan()))
            {
                best = Some((between, low, high));
            }
        }
    }
    let filled = |between: f64| between.partial_cmp(&0.0) != Some(std::cmp::Ordering::Less);
    let Some((_, first_cut, second_cut)) = best.filter(|(between, _, _)| filled(*between)) else {
        return Err(refusal("the transmissions do not fill three classes"));
    };
    let peak = |range: std::ops::Range<usize>| {
        let mut at = range.start;
        for k in range {
            if hist[k] > hist[at] {
                at = k;
            }
        }
        at
    };
    let peaks = [
        peak(0..first_cut),
        peak(first_cut..second_cut),
        peak(second_cut..BINS),
    ];
    let mut found = [0.0; 2];
    for (cut, (&below, &above)) in found.iter_mut().zip(peaks.iter().zip(&peaks[1..])) {
        let gap = &hist[below + 1..above];
        let Some(&least) = gap.iter().min() else {
            return Err(refusal(&format!(
                "the levels at {:.3} and {:.3} touch",
                mids[below], mids[above]
            )));
        };
        let lowest: Vec<usize> = (0..gap.len()).filter(|&k| gap[k] == least).collect();
        let valley = below + 1 + lowest[lowest.len() / 2];
        if hist[valley] as f64 > VALLEY * hist[below].min(hist[above]) as f64 {
            return Err(refusal(&format!(
                "between {:.3} and {:.3} the histogram falls only to {} pixels per bin, from peaks of {} and {}",
                mids[below], mids[above], hist[valley], hist[below], hist[above]
            )));
        }
        *cut = mids[valley];
    }
    Ok((found[0], found[1]))
}

/// The largest set of true pixels joined edge to edge.
fn largest_part(mask: &Array2<bool>) -> Array2<bool> {
    let (rows, cols) = mask.dim();
    let mut label = Array2::<usize>::zeros((rows, cols));
    // (pixels, last pixel in row order) of each part; among equal parts the one that ends first is kept.
    let mut parts: Vec<(usize, usize)> = Vec::new();
    let mut queue = VecDeque::new();
    for start in ndarray::indices((rows, cols)) {
        if !mask[start] || label[start] != 0 {
            continue;
        }
        parts.push((0, 0));
        let id = parts.len();
        label[start] = id;
        queue.push_back(start);
        while let Some((r, c)) = queue.pop_front() {
            let part = &mut parts[id - 1];
            *part = (part.0 + 1, part.1.max(r * cols + c));
            let mut join = |r: usize, c: usize| {
                if mask[[r, c]] && label[[r, c]] == 0 {
                    label[[r, c]] = id;
                    queue.push_back((r, c));
                }
            };
            if r > 0 {
                join(r - 1, c);
            }
            if r + 1 < rows {
                join(r + 1, c);
            }
            if c > 0 {
                join(r, c - 1);
            }
            if c + 1 < cols {
                join(r, c + 1);
            }
        }
    }
    let kept = (1..=parts.len()).min_by(|&a, &b| {
        let ((size_a, end_a), (size_b, end_b)) = (parts[a - 1], parts[b - 1]);
        size_b.cmp(&size_a).then(end_a.cmp(&end_b))
    });
    label.mapv(|id| kept == Some(id) && id != 0)
}

/// The pixels within `pixels` of a true one, diagonals counted as 1.
fn grown(mask: &Array2<bool>, pixels: usize) -> Array2<bool> {
    let (rows, cols) = mask.dim();
    let mut wide = mask.clone();
    for _ in 0..pixels {
        let before = wide.clone();
        for (r, c) in ndarray::indices((rows, cols)) {
            wide[[r, c]] = (r.saturating_sub(1)..(r + 2).min(rows))
                .any(|i| (c.saturating_sub(1)..(c + 2).min(cols)).any(|j| before[[i, j]]));
        }
    }
    wide
}

/// Each true pixel's distance to the nearest false one, diagonals counted as 1; the image's border counts as false.
fn depth_of(mask: &Array2<bool>) -> Array2<i64> {
    let (rows, cols) = mask.dim();
    let mut depth = Array2::<i64>::zeros((rows, cols));
    let at = |depth: &Array2<i64>, r: isize, c: isize| {
        let inside = (0..rows as isize).contains(&r) && (0..cols as isize).contains(&c);
        if inside {
            depth[[r as usize, c as usize]]
        } else {
            0
        }
    };
    // Two sweeps give the exact distance when every neighbour is one step away.
    for r in 0..rows as isize {
        for c in 0..cols as isize {
            if mask[[r as usize, c as usize]] {
                let before = [(r - 1, c - 1), (r - 1, c), (r - 1, c + 1), (r, c - 1)];
                let least = before
                    .iter()
                    .map(|&(i, j)| at(&depth, i, j))
                    .min()
                    .unwrap_or(0);
                depth[[r as usize, c as usize]] = least + 1;
            }
        }
    }
    for r in (0..rows as isize).rev() {
        for c in (0..cols as isize).rev() {
            if mask[[r as usize, c as usize]] {
                let after = [(r + 1, c + 1), (r + 1, c), (r + 1, c - 1), (r, c + 1)];
                let least = after
                    .iter()
                    .map(|&(i, j)| at(&depth, i, j))
                    .min()
                    .unwrap_or(0);
                let here = &mut depth[[r as usize, c as usize]];
                *here = (*here).min(least + 1);
            }
        }
    }
    depth
}

/// The values of `image` at the true pixels of `mask`, in row order.
fn masked(image: &Array2<f64>, mask: &Array2<bool>) -> Vec<f64> {
    image
        .iter()
        .zip(mask)
        .filter(|(_, m)| **m)
        .map(|(v, _)| *v)
        .collect()
}

fn checked(
    name: &str,
    image: ArrayView2<'_, f64>,
    shape: Option<(usize, usize)>,
) -> Result<Array2<f64>, PipelineError> {
    if shape.is_some_and(|shape| image.dim() != shape) {
        return Err(PipelineError::ShapeMismatch(format!(
            "{name} must be an image of the shape of the others"
        )));
    }
    if image.is_empty() {
        return Err(invalid(format!("{name} must hold at least one pixel")));
    }
    if image.iter().any(|v| !(v.is_finite() && *v >= 0.0)) {
        return Err(invalid(format!(
            "{name} must hold finite counts of at least 0"
        )));
    }
    Ok(image.to_owned())
}

/// Find the pixels behind a foil alone from counts images on and off resonance.
///
/// The foil is the largest joined set of pixels between the frame's and the open
/// beam's on-resonance transmission.  A spot smaller than the 5 by 5 box can stay
/// in the region.
///
/// # Arguments
/// * `sample_on`, `open_on` — Counts per pixel of the two runs, summed over the time bins on resonance, in (row, column).
/// * `sample_off`, `open_off` — The same, summed over time bins off resonance.
/// * `charge_ratio` — Proton charge of the sample run over the open-beam run, above 0.
/// * `excluded` — Pixels left out; a pixel with no open-beam counts in either image is left out as well.
/// * `tolerance` — Largest departure of the outermost kept ring's transmission from the plateau, as a share of the step from the frame; above 0 and below 1.
///
/// # Errors
/// [`PipelineError::ShapeMismatch`] if the images or `excluded` differ in shape;
/// [`PipelineError::InvalidParameter`] if an input is invalid, the images do not
/// show three levels of on-resonance transmission, the plateau's counts cannot
/// show the tolerance, no depth reaches the plateau, or the foil is not uniform.
pub fn foil_region_from_images(
    sample_on: ArrayView2<'_, f64>,
    open_on: ArrayView2<'_, f64>,
    sample_off: ArrayView2<'_, f64>,
    open_off: ArrayView2<'_, f64>,
    charge_ratio: f64,
    excluded: Option<ArrayView2<'_, bool>>,
    tolerance: f64,
) -> Result<FoilRegion, PipelineError> {
    from_images(
        [sample_on, open_on, sample_off, open_off],
        charge_ratio,
        excluded,
        tolerance,
        OUTLIER,
    )
}

fn from_images(
    images: [ArrayView2<'_, f64>; 4],
    charge_ratio: f64,
    excluded: Option<ArrayView2<'_, bool>>,
    tolerance: f64,
    outlier: f64,
) -> Result<FoilRegion, PipelineError> {
    let sample_on = checked("sample_on", images[0], None)?;
    let shape = sample_on.dim();
    let open_on = checked("open_on", images[1], Some(shape))?;
    let sample_off = checked("sample_off", images[2], Some(shape))?;
    let open_off = checked("open_off", images[3], Some(shape))?;
    if !(charge_ratio.is_finite() && charge_ratio > 0.0) {
        return Err(invalid(format!(
            "the charge ratio must be finite and above 0, got {}",
            plain(charge_ratio)
        )));
    }
    if !(tolerance > 0.0 && tolerance < 1.0) {
        return Err(invalid(format!(
            "the tolerance must be above 0 and below 1, got {}",
            plain(tolerance)
        )));
    }
    if excluded.is_some_and(|excluded| excluded.dim() != shape) {
        return Err(PipelineError::ShapeMismatch(
            "excluded must have the shape of the images".into(),
        ));
    }
    let live = Array2::from_shape_fn(shape, |at| {
        !excluded.is_some_and(|excluded| excluded[at]) && open_on[at] > 0.0 && open_off[at] > 0.0
    });
    if !live.iter().any(|&l| l) {
        return Err(invalid(
            "no pixel has open-beam counts on and off resonance".into(),
        ));
    }
    let boxed = |image: &Array2<f64>| {
        box_sum(
            &Array2::from_shape_fn(shape, |at| if live[at] { image[at] } else { 0.0 }),
            BOX,
        )
    };
    let boxes = [
        boxed(&sample_on),
        boxed(&open_on),
        boxed(&sample_off),
        boxed(&open_off),
    ];
    let smoothed = |sample: &Array2<f64>, open: &Array2<f64>| {
        Array2::from_shape_fn(shape, |at| {
            if live[at] {
                sample[at] / (charge_ratio * open[at])
            } else {
                f64::NAN
            }
        })
    };
    let smooth = smoothed(&boxes[0], &boxes[1]);
    let smooth_off = smoothed(&boxes[2], &boxes[3]);
    let cuts = cuts(&masked(&smooth, &live))?;
    let classed = |keep: &dyn Fn(f64) -> bool| {
        Array2::from_shape_fn(shape, |at| live[at] && keep(smooth[at]))
    };
    let frame = classed(&|t| t < cuts.0);
    let beam = classed(&|t| t >= cuts.1);
    let foil = largest_part(&classed(&|t| t >= cuts.0 && t < cuts.1));
    let foil_pixels = foil.iter().filter(|&&f| f).count();
    if foil_pixels == 0 {
        return Err(refusal("no pixel lies between the cuts"));
    }
    // A pixel without counts is not the foil's edge.
    let depth = depth_of(&Array2::from_shape_fn(shape, |at| foil[at] || !live[at]));

    let transmission = |mask: &Array2<bool>, sample: &Array2<f64>, open: &Array2<f64>| {
        pairwise_sum(&masked(sample, mask)) / (charge_ratio * pairwise_sum(&masked(open, mask)))
    };
    let levels = (
        transmission(&frame, &sample_on, &open_on),
        transmission(&foil, &sample_on, &open_on),
        transmission(&beam, &sample_on, &open_on),
    );
    let deepest = depth
        .iter()
        .zip(&foil)
        .filter(|(_, f)| **f)
        .map(|(d, _)| *d)
        .max()
        .unwrap_or(0) as usize;
    let mut ring_pixels = vec![0usize; deepest + 1];
    let mut ring_sums = vec![[0.0; 4]; deepest + 1];
    for at in ndarray::indices(shape) {
        if foil[at] {
            let ring = depth[at] as usize;
            ring_pixels[ring] += 1;
            for (sum, image) in
                ring_sums[ring]
                    .iter_mut()
                    .zip([&sample_on, &open_on, &sample_off, &open_off])
            {
                *sum += image[at];
            }
        }
    }
    let mut within = 0usize;
    let mut core_depth = None;
    for ring in (1..=deepest).rev() {
        within += ring_pixels[ring];
        if within as f64 <= PLATEAU_SHARE * foil_pixels as f64 {
            core_depth = Some(ring);
        }
    }
    let Some(core_depth) = core_depth else {
        return Err(refusal(&format!(
            "the {foil_pixels} pixels between the cuts have no interior"
        )));
    };
    let core = Array2::from_shape_fn(shape, |at| foil[at] && depth[at] >= core_depth as i64);
    let plateau = (
        transmission(&core, &sample_on, &open_on),
        transmission(&core, &sample_off, &open_off),
    );
    let steps = (
        (plateau.0 - levels.0).abs(),
        (plateau.1 - transmission(&frame, &sample_off, &open_off)).abs(),
    );
    // Counting sd of the core's transmission; at least one sample count, so a dark core is not exact.
    let counting_sd = |sample: &Array2<f64>, open: &Array2<f64>| {
        let counted = larger(pairwise_sum(&masked(sample, &core)), 1.0);
        let opened = pairwise_sum(&masked(open, &core));
        (counted * (1.0 + counted / opened)).sqrt() / (charge_ratio * opened)
    };
    let shown = |step: f64, sd: f64| if step > 0.0 { sd / step } else { f64::INFINITY };
    // The plateau must be counted well enough, on both images, for the tolerance to mean something.
    let counting = larger(
        shown(steps.0, counting_sd(&sample_on, &open_on)),
        shown(steps.1, counting_sd(&sample_off, &open_off)),
    );
    if counting > tolerance / 2.0 {
        return Err(refusal(&format!(
            "the counts of the innermost quarter of the {foil_pixels} pixels between the cuts fix its \
             transmission to {counting:.4} of the step from the frame, and the tolerance is {}",
            general(tolerance, 6)
        )));
    }
    // Each ring's departure from the plateau, as a share of the step from the frame; a depth can hold no pixel.
    let margin = (1..core_depth.min(deepest + 1)).find(|&ring| {
        let [s_on, o_on, s_off, o_off] = ring_sums[ring];
        let away_on = (s_on / (charge_ratio * o_on) - plateau.0).abs() / steps.0;
        let away_off = (s_off / (charge_ratio * o_off) - plateau.1).abs() / steps.1;
        away_on <= tolerance && away_off <= tolerance
    });
    let Some(margin) = margin else {
        return Err(refusal(&format!(
            "no depth into the {foil_pixels} pixels between the cuts {:.3} and {:.3} reaches \
             their innermost transmission ({:.4} on resonance, {:.4} off) within {} of the step from the frame",
            cuts.0,
            cuts.1,
            plateau.0,
            plateau.1,
            general(tolerance, 6)
        )));
    };
    let kept = Array2::from_shape_fn(shape, |at| foil[at] && depth[at] >= margin as i64);
    // A box far from the others of its ring, or of the kept pixels, is a spot. Pixel noise can be above counting noise.
    let floor = |sample: &Array2<f64>, open: &Array2<f64>| {
        Array2::from_shape_fn(shape, |at| {
            (1.0 / sample[at].max(1.0) + 1.0 / open[at].max(1.0)).sqrt()
        })
    };
    let floors = [floor(&boxes[0], &boxes[1]), floor(&boxes[2], &boxes[3])];
    let mut spots = Array2::from_elem(shape, false);
    let rings = (1..margin)
        .map(|ring| Array2::from_shape_fn(shape, |at| foil[at] && depth[at] == ring as i64));
    for group in rings.chain(std::iter::once(kept.clone())) {
        if !group.iter().any(|&g| g) {
            continue;
        }
        for (image, floor) in [&smooth, &smooth_off].into_iter().zip(&floors) {
            let values = masked(image, &group);
            let centre = median(values.clone());
            let spread = median(values.iter().map(|v| (v - centre).abs()).collect());
            let scale = larger(1.4826 * spread, centre * median(masked(floor, &group)));
            for at in ndarray::indices(shape) {
                if group[at] && (image[at] - centre).abs() > outlier * scale {
                    spots[at] = true;
                }
            }
        }
    }
    let open_step = (levels.2 - plateau.0).abs();
    let near_spot = grown(&spots, margin - 1);
    let region = Array2::from_shape_fn(shape, |at| kept[at] && !near_spot[at]);
    if !region.iter().any(|&r| r) {
        return Err(refusal(
            "no pixel of the foil is far enough from its edge and from its spots",
        ));
    }
    let values = masked(&smooth, &region);
    let mean = pairwise_sum(&values) / values.len() as f64;
    let squares: Vec<f64> = values.iter().map(|v| (v - mean) * (v - mean)).collect();
    let spread = (pairwise_sum(&squares) / values.len() as f64).sqrt();
    let nearer = if open_step < steps.0 {
        open_step
    } else {
        steps.0
    };
    if spread > SPREAD * nearer {
        return Err(invalid(format!(
            "the foil is not uniform: its transmission at resonance has a standard deviation of {spread:.3} \
             about {:.3}, with the frame at {:.3} and open beam at {:.3}; pass region",
            plateau.0, levels.0, levels.2
        )));
    }
    Ok(FoilRegion {
        pixels: region,
        depth: Array2::from_shape_fn(shape, |at| if foil[at] { depth[at] } else { 0 }),
        foil,
        margin,
        cuts,
        levels,
        plateau,
        tolerance,
    })
}

/// The time bins on resonance and off it, by the detector-summed transmission of each bin.
fn bands(sample_sum: &[f64], open_sum: &[f64]) -> Result<(Vec<usize>, Vec<usize>), PipelineError> {
    let counted: Vec<usize> = (0..open_sum.len()).filter(|&k| open_sum[k] > 0.0).collect();
    if counted.len() < MIN_BINS {
        return Err(invalid(format!(
            "only {} time bins have open-beam counts",
            counted.len()
        )));
    }
    let transmission = |k: usize| sample_sum[k] / open_sum[k];
    let mut order = counted;
    // A stable sort keeps bins of equal transmission in time order; an undefined transmission sorts last.
    order.sort_by(|&a, &b| {
        let (a, b) = (transmission(a), transmission(b));
        a.partial_cmp(&b).unwrap_or(a.is_nan().cmp(&b.is_nan()))
    });
    // A share that falls halfway between two counts takes the even one.
    let share = |share: f64| ((share * order.len() as f64).round_ties_even() as usize).max(1);
    let mut on = order[..share(ON_SHARE)].to_vec();
    let mut off = order[order.len() - share(OFF_SHARE)..].to_vec();
    on.sort_unstable();
    off.sort_unstable();
    Ok((on, off))
}

/// A run's counts in (time bin, row, column), read a few time bins at a time.
pub trait Frames {
    /// What a read fails with.
    type Error: From<PipelineError>;

    /// The counts' shape in (time bin, row, column).
    fn dim(&self) -> (usize, usize, usize);

    /// Gives `frame` the counts of each of `bins`, in their order, in (row, column).
    ///
    /// # Errors
    /// A read that fails, or the first error of `frame`.
    fn each(
        &self,
        bins: &[usize],
        frame: &mut dyn FnMut(ArrayView2<'_, f64>) -> Result<(), PipelineError>,
    ) -> Result<(), Self::Error>;
}

impl Frames for ArrayView3<'_, f64> {
    type Error = PipelineError;

    fn dim(&self) -> (usize, usize, usize) {
        ArrayView3::dim(self)
    }

    fn each(
        &self,
        bins: &[usize],
        frame: &mut dyn FnMut(ArrayView2<'_, f64>) -> Result<(), PipelineError>,
    ) -> Result<(), PipelineError> {
        bins.iter()
            .try_for_each(|&bin| frame(self.index_axis(Axis(0), bin)))
    }
}

/// Find the pixels behind a foil alone from the counts of a sample and open-beam pair.
///
/// Time bins are ranked by the detector-summed transmission: the lowest 2 %
/// are taken as on resonance and the highest 25 % as off resonance.
///
/// # Arguments
/// * `sample_counts`, `open_counts` — Raw counts of the two runs in (time bin, row, column), on the same bins.
/// * `charge_ratio` — Proton charge of the sample run over the open-beam run.
/// * `excluded` — Pixels left out, in (row, column).
/// * `tolerance` — As [`foil_region_from_images`] takes it.
///
/// # Errors
/// [`PipelineError::ShapeMismatch`] if the two runs or `excluded` differ in shape;
/// [`PipelineError::InvalidParameter`] if a count is negative or not finite, fewer
/// than 100 time bins have open-beam counts, or [`foil_region_from_images`] refuses.
pub fn foil_region(
    sample_counts: ArrayView3<'_, f64>,
    open_counts: ArrayView3<'_, f64>,
    charge_ratio: f64,
    excluded: Option<ArrayView2<'_, bool>>,
    tolerance: f64,
) -> Result<FoilRegion, PipelineError> {
    let (sample, open) = (&sample_counts, &open_counts);
    foil_region_of(sample, open, charge_ratio, excluded, tolerance)
}

/// A function of a frame of counts and of the frame's place among the bins named.
type Placed<'a> = dyn FnMut(usize, ArrayView2<'_, f64>) -> Result<(), PipelineError> + 'a;

/// Gives `frame` each of `chosen`'s frames of `cube`, of `shape`, with its place among them.
fn placed<S: Frames>(
    cube: &S,
    shape: (usize, usize),
    chosen: &[usize],
    frame: &mut Placed<'_>,
) -> Result<(), S::Error> {
    let unasked = || {
        PipelineError::ShapeMismatch("a run gave time bins or pixels other than those named".into())
    };
    let mut given = 0;
    cube.each(chosen, &mut |counts| {
        if given == chosen.len() || counts.dim() != shape {
            return Err(unasked());
        }
        given += 1;
        frame(given - 1, counts)
    })?;
    if given != chosen.len() {
        return Err(unasked().into());
    }
    Ok(())
}

/// Find the pixels behind a foil alone from two runs read a few time bins at a time.
///
/// As [`foil_region`], for counts that are not held as one array of `f64`: a run gives
/// at most 64 time bins in one read.
///
/// # Errors
/// As [`foil_region`]'s, a [`PipelineError::ShapeMismatch`] if a run gives time bins
/// or pixels other than those named, and a run's own read errors.
pub fn foil_region_of<S: Frames>(
    sample: &S,
    open: &S,
    charge_ratio: f64,
    excluded: Option<ArrayView2<'_, bool>>,
    tolerance: f64,
) -> Result<FoilRegion, S::Error> {
    if sample.dim() != open.dim() {
        return Err(PipelineError::ShapeMismatch(
            "the two runs must share (time bin, row, column)".into(),
        )
        .into());
    }
    let (bins, rows, cols) = sample.dim();
    if bins * rows * cols == 0 {
        return Err(
            invalid("the runs must hold at least one time bin and one pixel".into()).into(),
        );
    }
    if excluded.is_some_and(|excluded| excluded.dim() != (rows, cols)) {
        return Err(PipelineError::ShapeMismatch(
            "excluded must have the shape of one time bin".into(),
        )
        .into());
    }
    let kept: Vec<(usize, usize)> = ndarray::indices((rows, cols))
        .into_iter()
        .filter(|&at| !excluded.is_some_and(|excluded| excluded[at]))
        .collect();
    let read = |cube: &S, chosen: &[usize], frame: &mut Placed<'_>| {
        placed(cube, (rows, cols), chosen, frame)
    };
    let (mut sample_sum, mut open_sum) = (vec![0.0; bins], vec![0.0; bins]);
    for start in (0..bins).step_by(CHUNK) {
        let stop = (start + CHUNK).min(bins);
        let chunk: Vec<usize> = (start..stop).collect();
        for (cube, total) in [(sample, &mut sample_sum), (open, &mut open_sum)] {
            read(cube, &chunk, &mut |at, frame| {
                if frame.iter().any(|v| !(v.is_finite() && *v >= 0.0)) {
                    return Err(invalid(format!(
                        "time bins {start} to {} hold a count that is negative or not finite",
                        stop - 1
                    )));
                }
                total[start + at] = kept.iter().fold(0.0, |sum, &at| sum + frame[at]);
                Ok(())
            })?;
        }
    }
    let (on, off) = bands(&sample_sum, &open_sum)?;
    let image = |cube: &S, chosen: &[usize]| -> Result<Array2<f64>, S::Error> {
        let mut total = Array2::<f64>::zeros((rows, cols));
        for chunk in chosen.chunks(CHUNK) {
            let mut sum = Array2::<f64>::zeros((0, 0));
            read(cube, chunk, &mut |at, frame| {
                if at == 0 {
                    sum = frame.to_owned();
                } else {
                    sum += &frame;
                }
                Ok(())
            })?;
            total += &sum;
        }
        Ok(total)
    };
    let images = [
        image(sample, &on)?,
        image(open, &on)?,
        image(sample, &off)?,
        image(open, &off)?,
    ];
    Ok(foil_region_from_images(
        images[0].view(),
        images[1].view(),
        images[2].view(),
        images[3].view(),
        charge_ratio,
        excluded,
        tolerance,
    )?)
}

#[cfg(test)]
mod tests {
    use ndarray::Array3;

    use super::*;

    const SIZE: usize = 128;
    /// On-resonance transmission of the frame, the foil and the open beam.
    const ON: (f64, f64, f64) = (0.10, 0.33, 0.90);
    /// Off-resonance transmission of the same three.
    const OFF: (f64, f64, f64) = (0.85, 0.97, 0.97);
    /// Share of the frame's level in the foil's three outermost rings.
    const BLUR: [f64; 3] = [0.30, 0.10, 0.03];

    /// A foil pixel's distance to the foil's edge, from 1; 0 off the foil.
    fn true_depth(r: usize, c: usize) -> usize {
        let foil = SIZE / 4..SIZE - SIZE / 4;
        if !(foil.contains(&r) && foil.contains(&c)) {
            return 0;
        }
        1 + (r - foil.start)
            .min(foil.end - 1 - r)
            .min(c - foil.start)
            .min(foil.end - 1 - c)
    }

    /// Whole counts of a square foil in a frame with open beam around it, `open_on` open-beam counts a pixel on resonance.
    fn scene(open_on: f64, frame: bool) -> [Array2<f64>; 4] {
        let level = |levels: (f64, f64, f64), r: usize, c: usize| {
            let framed = SIZE / 9..SIZE - SIZE / 9;
            let outside = if frame && framed.contains(&r) && framed.contains(&c) {
                levels.0
            } else {
                levels.2
            };
            match true_depth(r, c) {
                0 => outside,
                depth => {
                    levels.1 + (levels.0 - levels.1) * BLUR.get(depth - 1).copied().unwrap_or(0.0)
                }
            }
        };
        let counts = |open: f64, levels: Option<(f64, f64, f64)>| {
            Array2::from_shape_fn((SIZE, SIZE), |(r, c)| {
                (open * levels.map_or(1.0, |levels| level(levels, r, c))).round()
            })
        };
        [
            counts(open_on, Some(ON)),
            counts(open_on, None),
            counts(5.0 * open_on, Some(OFF)),
            counts(5.0 * open_on, None),
        ]
    }

    fn find(
        images: &[Array2<f64>; 4],
        excluded: Option<&Array2<bool>>,
    ) -> Result<FoilRegion, PipelineError> {
        foil_region_from_images(
            images[0].view(),
            images[1].view(),
            images[2].view(),
            images[3].view(),
            1.0,
            excluded.map(|excluded| excluded.view()),
            DEFAULT_TOLERANCE,
        )
    }

    fn refused(result: Result<FoilRegion, PipelineError>, text: &str) {
        let message = result.expect_err(text).to_string();
        assert!(message.contains(text), "{message:?} lacks {text:?}");
    }

    #[test]
    fn the_region_is_the_foil_s_interior_clear_of_its_blurred_edge() {
        let images = scene(4000.0, true);
        let found = find(&images, None).unwrap();
        assert!((found.levels.0 - ON.0).abs() < 0.02 && (found.levels.2 - ON.2).abs() < 0.02);
        assert!((found.levels.1 - ON.1).abs() < 0.02, "{:?}", found.levels);
        assert!((found.plateau.0 - ON.1).abs() < 2e-3 && (found.plateau.1 - OFF.1).abs() < 2e-3);
        assert!(
            found.cuts.0 > ON.0
                && found.cuts.0 < ON.1
                && found.cuts.1 > ON.1
                && found.cuts.1 < ON.2
        );
        let mut kept = 0;
        for at in ndarray::indices((SIZE, SIZE)) {
            let (r, c) = at;
            assert_eq!(found.depth[at] > 0, found.foil[at]);
            if found.pixels[at] {
                kept += 1;
                assert!(true_depth(r, c) > BLUR.len(), "pixel {at:?} is blurred");
                assert!(found.depth[at] >= found.margin as i64);
            }
        }
        assert!(
            found.margin >= 2 && kept > 60 * 60 / 2,
            "margin {}, {kept} pixels",
            found.margin
        );

        // A pixel without counts is left out and is not an edge; an excluded one changes nothing but itself.
        let mut dead = images.clone();
        for image in &mut dead {
            image[[64, 64]] = 0.0;
        }
        let without = find(&dead, None).unwrap();
        assert!(!without.pixels[[64, 64]] && without.pixels[[64, 66]] && without.pixels[[62, 64]]);
        assert_eq!(without.margin, found.margin);
        let mut hot = images.clone();
        hot[0][[70, 70]] = 1e7;
        let excluded = Array2::from_shape_fn((SIZE, SIZE), |at| at == (70, 70));
        let masked = find(&hot, Some(&excluded)).unwrap();
        let changed = masked
            .pixels
            .iter()
            .zip(&found.pixels)
            .filter(|(a, b)| a != b)
            .count();
        assert!(!masked.pixels[[70, 70]] && changed == 1 && masked.margin == found.margin);
    }

    #[test]
    fn a_cube_is_read_through_its_bins_lowest_and_highest_in_transmission() {
        // 200 bins with open-beam counts but one; four dips; a beam that falls threefold.
        let beam = |k: usize| 3.0 - 2.0 * k as f64 / 199.0;
        let open: Vec<f64> = (0..200)
            .map(|k| if k == 5 { 0.0 } else { 1000.0 * beam(k) })
            .collect();
        let sample: Vec<f64> = (0..200)
            .map(|k| match k {
                20 => 300.0,
                21 => 310.0,
                90 => 320.0,
                91 => 330.0,
                _ => 900.0 + 90.0 * k as f64 / 199.0,
            } * beam(k))
            .collect();
        let (on, off) = bands(&sample, &open).unwrap();
        assert_eq!(on, [20, 21, 90, 91]);
        assert_eq!(off, (150..200).collect::<Vec<_>>());
        // A bin whose transmission is undefined sorts last, among the highest.
        let (mut wild_sample, mut wild_open) = (sample.clone(), open.clone());
        (wild_sample[30], wild_open[30]) = (f64::INFINITY, f64::INFINITY);
        let (on, off) = bands(&wild_sample, &wild_open).unwrap();
        assert!(on == [20, 21, 90, 91] && off.contains(&30) && off.len() == 50);
        assert!(
            bands(&sample[..50], &open[..50])
                .unwrap_err()
                .to_string()
                .contains("only 49 time bins")
        );
        // A share halfway between two counts takes the even one: 2.5 of 125 bins is 2.
        let flat = vec![1.0; 125];
        assert_eq!(bands(&flat, &flat).unwrap().0, [0, 1]);

        // Bins 10 and 50 are on resonance; of the others, equal in transmission, the last 30 are taken.
        let images = scene(4000.0, true);
        let bins = 120;
        let mut cubes = [
            Array3::<f64>::zeros((bins, SIZE, SIZE)),
            Array3::<f64>::zeros((bins, SIZE, SIZE)),
        ];
        for bin in 0..bins {
            let on = bin == 10 || bin == 50;
            for (cube, image) in cubes
                .iter_mut()
                .zip(if on { &images[..2] } else { &images[2..] })
            {
                cube.index_axis_mut(Axis(0), bin).assign(image);
            }
        }
        let found = foil_region(
            cubes[0].view(),
            cubes[1].view(),
            1.0,
            None,
            DEFAULT_TOLERANCE,
        )
        .unwrap();
        let summed = [
            &images[0] * 2.0,
            &images[1] * 2.0,
            &images[2] * 30.0,
            &images[3] * 30.0,
        ];
        assert_eq!(found, find(&summed, None).unwrap());

        // Whole-number counts are read 64 time bins at a time, to the same region.
        struct Whole<'a> {
            counts: Array3<u16>,
            most: &'a std::cell::Cell<usize>,
            short: bool,
        }
        impl Frames for Whole<'_> {
            type Error = PipelineError;

            fn dim(&self) -> (usize, usize, usize) {
                self.counts.dim()
            }

            fn each(
                &self,
                bins: &[usize],
                frame: &mut dyn FnMut(ArrayView2<'_, f64>) -> Result<(), PipelineError>,
            ) -> Result<(), PipelineError> {
                self.most.set(self.most.get().max(bins.len()));
                let given = &bins[..bins.len() - usize::from(self.short)];
                given.iter().try_for_each(|&bin| {
                    let counts = self.counts.index_axis(Axis(0), bin).mapv(f64::from);
                    frame(counts.view())
                })
            }
        }
        let most = std::cell::Cell::new(0);
        let whole = |cube: &Array3<f64>, short| Whole {
            counts: cube.mapv(|count| count as u16),
            most: &most,
            short,
        };
        let through = |short| {
            let (sample, open) = (whole(&cubes[0], short), whole(&cubes[1], short));
            foil_region_of(&sample, &open, 1.0, None, DEFAULT_TOLERANCE)
        };
        assert_eq!(through(false).unwrap(), found);
        assert_eq!(most.get(), 64);
        refused(
            through(true),
            "a run gave time bins or pixels other than those named",
        );

        let cube = |shape| Array3::<f64>::zeros(shape);
        let run = |sample: &Array3<f64>, open: &Array3<f64>| {
            foil_region(sample.view(), open.view(), 1.0, None, DEFAULT_TOLERANCE)
        };
        refused(
            run(&cubes[0], &cube((bins, SIZE, SIZE / 2))),
            "share (time bin, row, column)",
        );
        refused(
            run(&cube((bins, 0, 5)), &cube((bins, 0, 5))),
            "at least one time bin and one pixel",
        );
        let mut spoiled = cubes[1].clone();
        spoiled[[100, 5, 5]] = f64::NAN;
        refused(
            run(&cubes[0], &spoiled),
            "time bins 64 to 119 hold a count that is negative or not finite",
        );
        let few = |cube: &Array3<f64>| cube.slice(ndarray::s![..50, .., ..]).to_owned();
        refused(run(&few(&cubes[0]), &few(&cubes[1])), "only 50 time bins");
        let excluded = Array2::from_elem((4, 4), false);
        refused(
            foil_region(
                cubes[0].view(),
                cubes[1].view(),
                1.0,
                Some(excluded.view()),
                DEFAULT_TOLERANCE,
            ),
            "excluded must have the shape of one time bin",
        );
    }

    #[test]
    fn images_that_cannot_give_a_foil_are_refused() {
        let images = scene(4000.0, true);
        let with = |change: &dyn Fn(&mut [Array2<f64>; 4])| {
            let mut changed = images.clone();
            change(&mut changed);
            changed
        };
        refused(
            find(&with(&|i| i[1] = Array2::zeros((SIZE, SIZE / 2))), None),
            "open_on must be an image of the shape",
        );
        refused(
            find(&with(&|i| i[2][[3, 3]] = -1.0), None),
            "sample_off must hold finite counts",
        );
        refused(
            find(&with(&|i| i[1].fill(0.0)), None),
            "no pixel has open-beam counts",
        );
        let empty = Array2::<f64>::zeros((0, 5));
        refused(
            find(&[empty.clone(), empty.clone(), empty.clone(), empty], None),
            "sample_on must hold at least one pixel",
        );
        refused(
            find(&images, Some(&Array2::from_elem((4, 4), false))),
            "excluded must have the shape of the images",
        );
        let ratio = |charge_ratio: f64, tolerance: f64| {
            foil_region_from_images(
                images[0].view(),
                images[1].view(),
                images[2].view(),
                images[3].view(),
                charge_ratio,
                None,
                tolerance,
            )
        };
        refused(
            ratio(f64::NAN, 0.01),
            "the charge ratio must be finite and above 0, got nan",
        );
        refused(ratio(0.0, 0.01), "got 0.0");
        refused(
            ratio(1.0, 1.0),
            "the tolerance must be above 0 and below 1, got 1.0",
        );

        refused(find(&scene(4000.0, false), None), "three levels");
        refused(find(&scene(40.0, true), None), "fix its transmission to");
        // Every box is a spot when none may leave the median.
        let all_spots = from_images(
            [
                images[0].view(),
                images[1].view(),
                images[2].view(),
                images[3].view(),
            ],
            1.0,
            None,
            DEFAULT_TOLERANCE,
            -1.0,
        );
        refused(all_spots, "far enough from its edge and from its spots");

        for (x, text) in [
            (0.01, "0.01"),
            (0.5, "0.5"),
            (1e-5, "1e-05"),
            (123456789.0, "1.23457e+08"),
            (1e5, "100000"),
            (1e6, "1e+06"),
            (0.0, "0"),
            (-0.0, "-0"),
        ] {
            assert_eq!(general(x, 6), text);
        }
        for (x, text) in [
            (0.0, "0.0"),
            (-1.02, "-1.02"),
            (1e-4, "0.0001"),
            (-1e-8, "-1e-08"),
            (1e15, "1000000000000000.0"),
            (1.5e16, "1.5e+16"),
            (f64::NAN, "nan"),
        ] {
            assert_eq!(plain(x), text);
        }

        // An undefined transmission, and transmissions too close for 200 bins, are not three levels.
        assert!(median(vec![1.0, f64::NAN, 3.0]).is_nan());
        let text = |values: &[f64]| cuts(values).unwrap_err().to_string();
        assert!(text(&[1.0, f64::NAN, 2.0]).contains("every pixel has the same transmission"));
        assert!(text(&[1.0, 2.0, f64::INFINITY]).contains("every pixel has the same transmission"));
        let close: Vec<f64> = (0..12)
            .map(|k| if k < 6 { 1.0 } else { 1.0 + 1e-15 })
            .collect();
        assert!(text(&close).contains("differ too little to part into 200 bins"));
        assert!(text(&[0.2, 0.2, 0.8, 0.8]).contains("do not fill three classes"));
    }
}

use crate::Measurement::Counts;
use crate::{
    AnalysisError, Dataset, DetectorBackground, Geometry, Param,
    background::{Pixels, Templates, fit_regions, input, paired, projection, selected},
    defaults::{BLOCK_INPUT, COUNTS_INPUT, IMAGE_INPUT, SHAPE_INPUT},
    display_energies, energy_scale,
};
use ndarray::{Array1, Array2, Array3, ArrayView3, ArrayViewMut3, Axis, s};
use nereids_io::reduce::{pool_signal_masked, require_matching_edges};
use std::sync::Arc;

fn check_counts(image: ArrayView3<'_, f64>) -> Result<(), AnalysisError> {
    let (_, rows, cols) = image.dim();
    if image.is_empty() {
        return Err(input(IMAGE_INPUT));
    }
    let limit = ((1_u64 << 53) / (rows * cols) as u64) as f64;
    if !image
        .iter()
        .all(|&v| (0. ..=limit).contains(&v) && v.fract() == 0.)
    {
        return Err(input(COUNTS_INPUT));
    }
    Ok(())
}

/// Sum a chunk of complete time frames into the matching slice of the blocked cube.
pub fn block_sums(
    image: ArrayView3<'_, f64>,
    block: usize,
    mut out: ArrayViewMut3<'_, f64>,
) -> Result<(), AnalysisError> {
    let (n, rows, cols) = image.dim();
    if block == 0 {
        return Err(input(BLOCK_INPUT));
    }
    let expected = (n, rows / block, cols / block);
    if !rows.is_multiple_of(block) || !cols.is_multiple_of(block) || out.dim() != expected {
        return Err(input(IMAGE_INPUT));
    }
    check_counts(image)?;
    out.fill(0.);
    for ((i, y, x), &v) in image.indexed_iter() {
        out[[i, y / block, x / block]] += v;
    }
    Ok(())
}

/// Paired block sums on matching time edges, with masks in blocks.
pub struct Pair {
    pub data: Dataset,
    pub empty: Array2<bool>,
    pub foil: Array2<bool>,
}

#[derive(Clone, Copy)]
pub struct GeometrySettings {
    /// Pitch after summing square blocks.
    pub pixel_pitch_mm: f64,
    pub margin: (usize, usize),
    pub depth_mm: f64,
    pub energy_exponent: f64,
    pub flight_path_m: Param,
    pub t0_us: Param,
    pub window_ev: (f64, f64),
}

#[derive(Clone)]
pub struct Spectrum {
    pub data: Dataset,
    pub background: Arc<DetectorBackground>,
    pub index: usize,
    pub shapes: [Vec<f64>; 2],
    pub geometry: GeometrySettings,
    pub(super) bins: std::ops::Range<usize>,
    edges: Vec<f64>,
    empty: Array2<bool>,
    foil: Array2<bool>,
}

impl Spectrum {
    /// Supply this spectrum's original blocked pair to project summed templates
    /// for another target without refitting the background.
    pub fn templates(
        &self,
        pair: &Pair,
        target: &Array2<bool>,
    ) -> Result<[Vec<f64>; 2], AnalysisError> {
        if target.dim() != self.foil.dim() || !target.iter().any(|&v| v) {
            return Err(input(SHAPE_INPUT));
        }
        Ok(self.projector(pair)?(&selected(target)))
    }

    pub(super) fn projector<'a>(
        &'a self,
        pair: &'a Pair,
    ) -> Result<impl Fn(&Pixels) -> Templates + 'a, AnalysisError> {
        let g = self.geometry;
        let (arms, exposure) = paired(&pair.data)?;
        let (sums, original) = paired(&self.data)?;
        let pixels = selected(&self.foil);
        let mismatch = || input("Supply the original pair used for this spectrum.");
        if pair.foil != self.foil
            || pair.empty != self.empty
            || pair.data.axis.values != self.edges
            || self.data.axis.values != self.edges[self.bins.start..=self.bins.end]
            || exposure.ratio() != original.ratio()
        {
            return Err(mismatch());
        }
        let (rows, cols) = self.foil.dim();
        for (arm, sum) in arms.into_iter().zip(sums) {
            if arm.dim() != (self.edges.len() - 1, rows, cols) {
                return Err(mismatch());
            }
            check_counts(arm.view())?;
            let counts =
                pool_signal_masked(arm.slice(s![self.bins.clone(), .., ..]), &pixels, &[])?;
            if counts.iter().ne(sum.iter()) {
                return Err(mismatch());
            }
        }
        let project = projection(
            &pair.data,
            self.data.geometry,
            (&pair.empty, &pair.foil),
            self.bins.clone(),
            g.pixel_pitch_mm,
            g.depth_mm,
            g.energy_exponent,
            g.margin,
        )?;
        Ok(move |target: &Pixels| {
            let scale = |x: &f64| x * self.background.strength * target.len() as f64;
            project(target).map(|arm| arm.iter().map(scale).collect())
        })
    }

    pub(super) fn scaled(&self, scale: f64) -> [Option<Vec<f64>>; 2] {
        self.shapes
            .each_ref()
            .map(|s| Some(s.iter().map(|v| v * scale).collect()))
    }
}

/// Fit the detector return and sum the foil counts over the same measured bins.
pub fn spectra(pairs: &[Pair], g: &GeometrySettings) -> Result<Vec<Spectrum>, AnalysisError> {
    let first = pairs
        .first()
        .ok_or_else(|| input("Supply a reference and sample pairs."))?;
    let axis = &first.data.axis.values;
    let path = g.flight_path_m.start();
    let origin = g.t0_us.start();
    let mut images = Vec::new();
    let mut masks = Vec::new();
    for (i, pair) in pairs.iter().enumerate() {
        require_matching_edges(axis, &pair.data.axis.values).map_err(|error| {
            let mut failure = crate::IoFailure::from(format!(
                "Pair {} has different time edges from pair 1. Supply matching time edges.",
                i + 1
            ));
            failure.source = Some(Arc::new(error));
            AnalysisError::Io(failure)
        })?;
        let (n, rows, cols) = pair.data.shape();
        if pair.empty.dim() != first.empty.dim() || axis.len() != n + 1 {
            return Err(input(SHAPE_INPUT));
        }
        for (name, mask) in [("empty", &pair.empty), ("foil", &pair.foil)] {
            if mask.dim() != (rows, cols) || mask.is_empty() {
                return Err(input(SHAPE_INPUT));
            }
            if !mask.iter().any(|&v| v) {
                let number = i + 1;
                return Err(input(&format!(
                    "Pair {number} has no blocks in the {name} mask."
                )));
            }
        }
        let mut data = pair.data.clone();
        for arm in paired(&data)?.0 {
            check_counts(arm.view())?;
        }
        data.geometry = Geometry {
            flight_path_m: Some(path),
            time_zero_us: Some(origin),
        };
        images.push(data);
        masks.push((&pair.empty, &pair.foil));
    }
    let scale = energy_scale(images[0].geometry, true)?;
    let energy = display_energies(&first.data.axis, scale)?;
    let (lo, hi) = g.window_ev;
    let in_window = |e: &f64| lo > 0. && hi.is_finite() && (lo..=hi).contains(e);
    let mut bins = energy.iter().enumerate().filter(|(_, e)| in_window(e));
    let (start, _) = bins
        .next()
        .ok_or_else(|| input("Supply a positive energy window containing measured bins."))?;
    let stop = bins.next_back().map_or(start, |(i, _)| i) + 1;
    let background = Arc::new(fit_regions(
        &images.iter().collect::<Vec<_>>(),
        &masks,
        Some((start..stop, g.window_ev)),
        g.pixel_pitch_mm,
        g.depth_mm,
        g.energy_exponent,
        g.margin,
    )?);
    let mut result = Vec::new();
    for (index, (mut data, (empty, foil))) in images.into_iter().zip(masks).enumerate() {
        let ([sample, open_beam], exposure) = paired(&data)?;
        let pixels = selected(foil);
        let sum = |cube: &Array3<f64>| -> Result<_, AnalysisError> {
            let counts = pool_signal_masked(cube.slice(s![start..stop, .., ..]), &pixels, &[])?;
            let v = Array1::from(counts);
            Ok(Arc::new(v.insert_axis(Axis(1)).insert_axis(Axis(2))))
        };
        data.measurement = Counts {
            sample: sum(sample)?,
            open_beam: sum(open_beam)?,
            exposure,
        };
        let edges = std::mem::replace(&mut data.axis.values, axis[start..=stop].to_vec());
        data.pixel_mask = None;
        let size = pixels.len() as f64;
        let shapes = background.background_shapes[index]
            .each_ref()
            .map(|v| v.iter().map(|x| x * size).collect());
        result.push(Spectrum {
            data,
            index,
            background: background.clone(),
            shapes,
            geometry: *g,
            bins: start..stop,
            edges,
            empty: empty.clone(),
            foil: foil.clone(),
        });
    }
    Ok(result)
}

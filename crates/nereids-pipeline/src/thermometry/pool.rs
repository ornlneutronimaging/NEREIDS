//! Counts of a region's pixels pooled per time bin, with the live fraction of the pooled counts.

use std::ops::Range;

use ndarray::{Array2, ArrayView2, ArrayView3, Zip, s};

use super::general;
use crate::counts_map::region_live;
use crate::error::PipelineError;
use crate::live::{Shutter, live_fractions, shutter_of_frames};

/// Most mean arrivals per trigger of one pixel in one bin that pooled counts take.
pub const MAX_ARRIVALS_PER_TRIGGER: f64 = 0.05;

/// The counts of one region in a sample run and its open-beam run.
#[derive(Debug, Clone, PartialEq)]
pub struct Pooled {
    /// Time-bin edges in µs, one more than the bins.
    pub time_edges_us: Vec<f64>,
    /// Raw open-beam counts of the region per bin.
    pub open_counts: Vec<f64>,
    /// Raw sample counts of the region per bin.
    pub sample_counts: Vec<f64>,
    /// Proton charge of the sample run over the open-beam run.
    pub charge_ratio: f64,
    /// Pixels pooled.
    pub pixels: f64,
    /// Live fraction of the region per bin in the open-beam run; `None` for 1.
    pub open_live: Option<Vec<f64>>,
    /// Live fraction of the region per bin in the sample run; `None` for 1.
    pub sample_live: Option<Vec<f64>>,
    /// Chunk loaded of the sample run and of the open-beam run; `None` for counts from no run folder.
    pub chunks: Option<(String, String)>,
}

/// One raw frame-mode run of a pair.
#[derive(Debug, Clone, Copy)]
pub struct Run<'a> {
    /// Raw counts in (time bin, row, column), finite and 0 or more.
    pub counts: ArrayView3<'a, f64>,
    /// The run's shutters in time order, their triggers the pulses that carried beam.
    pub shutters: &'a [Shutter],
}

fn shape((rows, columns): (usize, usize)) -> String {
    format!("({rows}, {columns})")
}

/// The region's counts per bin and its live fraction per bin in one run.
fn pooled(
    run: Run<'_>,
    edges_us: &[f64],
    (rows, columns): (Range<usize>, Range<usize>),
    inside: &Array2<bool>,
    cells: &[[usize; 2]],
) -> Result<(Vec<f64>, Vec<f64>), PipelineError> {
    let mut cut = run.counts.slice(s![.., rows, columns]).to_owned();
    // A pixel outside the region gets no counts, so it cannot fail the live fractions.
    for frame in cut.outer_iter_mut() {
        Zip::from(frame).and(inside).for_each(|count, &kept| {
            if !kept {
                *count = 0.0;
            }
        });
    }
    let mut live = live_fractions(cut.view(), edges_us, run.shutters)?;
    let owner = shutter_of_frames(edges_us, run.shutters)?;
    let (mut most, mut at) = (0.0, (0, 0));
    for (bin, &shutter) in owner.iter().enumerate() {
        let triggers = run.shutters[shutter].triggers;
        for (pixel, &[row, column]) in cells.iter().enumerate() {
            let exposed = triggers * live[[bin, row, column]];
            let q = if exposed > 0.0 {
                (cut[[bin, row, column]] / exposed).min(1.0)
            } else {
                0.0
            };
            // A live pixel records a bin with chance q = 1 − e^(−λ) for λ mean arrivals per trigger.
            let arrivals = -(-q).ln_1p();
            if arrivals > most {
                (most, at) = (arrivals, (bin, pixel));
            }
            if arrivals > 0.0 {
                live[[bin, row, column]] *= q / arrivals;
            }
        }
    }
    if most > MAX_ARRIVALS_PER_TRIGGER {
        return Err(PipelineError::InvalidParameter(format!(
            "pixel {} of the region holds {} mean arrivals per trigger in bin {}, above the \
             {MAX_ARRIVALS_PER_TRIGGER} that pooled first-hit counts represent; fit its pixels singly",
            at.1,
            general(most, 3),
            at.0
        )));
    }
    let counts = cut
        .outer_iter()
        .map(|frame| {
            cells
                .iter()
                .fold(0.0, |sum, &[row, column]| sum + frame[[row, column]])
        })
        .collect();
    // Σ C / Σ (C / (L q/λ)) is the region's counts over its arrivals.
    Ok((counts, region_live(cut.view(), live.view(), cells)?))
}

/// Pools the counts of a region's pixels in a sample and open-beam pair, bad pixels left out.
///
/// Each pixel's live fraction is multiplied by the share q/λ of its arrivals that it
/// records, so that the region's live fraction is its counts over its arrivals; a bin
/// without counts takes the mean of its pixels' live fractions.
///
/// # Arguments
/// * `sample`, `open` — The two runs, of one shape.
/// * `time_edges_us` — Time-bin edges of both runs in µs, ascending, one more than the bins.
/// * `charge_ratio` — Proton charge of the sample run over the open-beam run.
/// * `bad` — Pixels to leave out, in (row, column).
/// * `region` — The pixels to pool, in (row, column).
/// * `chunks` — Chunk loaded of the sample run and of the open-beam run.
///
/// # Errors
/// [`PipelineError::ShapeMismatch`] if the runs, `bad` and `region` do not share pixels and
/// bins. [`PipelineError::InvalidParameter`] if `charge_ratio` is not finite and positive,
/// no pixel is left, a pixel's mean arrivals
/// per trigger in a bin exceed [`MAX_ARRIVALS_PER_TRIGGER`], or [`live_fractions`] or
/// [`region_live`] refuses.
///
/// # References
/// K. Watanabe et al., Nucl. Instrum. Methods A 861 (2017) 55, Eqs. 1–5.
pub fn pool(
    sample: Run<'_>,
    open: Run<'_>,
    time_edges_us: &[f64],
    charge_ratio: f64,
    bad: ArrayView2<'_, bool>,
    region: ArrayView2<'_, bool>,
    chunks: Option<(String, String)>,
) -> Result<Pooled, PipelineError> {
    if !(charge_ratio.is_finite() && charge_ratio > 0.0) {
        return Err(PipelineError::InvalidParameter(format!(
            "the charge ratio must be finite and positive, got {charge_ratio}"
        )));
    }
    let (_, rows, columns) = sample.counts.dim();
    if region.dim() != (rows, columns) {
        return Err(PipelineError::ShapeMismatch(format!(
            "region is {} and the detector {}",
            shape(region.dim()),
            shape((rows, columns))
        )));
    }
    if open.counts.dim() != sample.counts.dim() {
        return Err(PipelineError::ShapeMismatch(
            "the sample and open-beam runs do not share time bins and pixels".into(),
        ));
    }
    if bad.dim() != (rows, columns) {
        return Err(PipelineError::ShapeMismatch(format!(
            "the bad pixels are {} and the detector {}",
            shape(bad.dim()),
            shape((rows, columns))
        )));
    }
    let kept: Vec<[usize; 2]> = region
        .indexed_iter()
        .filter(|&(at, &pooled)| pooled && !bad[at])
        .map(|((row, column), _)| [row, column])
        .collect();
    let bounds = |axis: usize| {
        let of = kept.iter().map(|cell| cell[axis]);
        of.clone().min().zip(of.max())
    };
    let (Some((top, bottom)), Some((left, right))) = (bounds(0), bounds(1)) else {
        return Err(PipelineError::InvalidParameter(
            "no pixel is left in the region".into(),
        ));
    };
    let cells: Vec<[usize; 2]> = kept
        .iter()
        .map(|&[row, column]| [row - top, column - left])
        .collect();
    let mut inside = Array2::from_elem((bottom - top + 1, right - left + 1), false);
    for &[row, column] in &cells {
        inside[[row, column]] = true;
    }
    let frame = (top..bottom + 1, left..right + 1);
    let (sample_counts, sample_live) =
        pooled(sample, time_edges_us, frame.clone(), &inside, &cells)?;
    let (open_counts, open_live) = pooled(open, time_edges_us, frame, &inside, &cells)?;
    Ok(Pooled {
        time_edges_us: time_edges_us.to_vec(),
        open_counts,
        sample_counts,
        charge_ratio,
        pixels: cells.len() as f64,
        open_live: Some(open_live),
        sample_live: Some(sample_live),
        chunks,
    })
}

#[cfg(test)]
mod tests {
    use ndarray::Array3;

    use super::*;

    /// Counts of pixels that record only their first arrival of a trigger, `rates[pixel]` mean arrivals a bin.
    fn first_hits(bins: usize, rates: &Array2<f64>, triggers: f64) -> Array3<f64> {
        Array3::from_shape_fn(
            (bins, rates.nrows(), rates.ncols()),
            |(bin, row, column)| {
                let rate = rates[[row, column]];
                triggers * (-rate * bin as f64).exp() * -(-rate).exp_m1()
            },
        )
    }

    fn edges(bins: usize) -> Vec<f64> {
        (0..=bins).map(|k| 100.0 + 10.0 * k as f64).collect()
    }

    fn run<'a>(counts: &'a Array3<f64>, shutters: &'a [Shutter]) -> Run<'a> {
        Run {
            counts: counts.view(),
            shutters,
        }
    }

    fn close(found: f64, expected: f64) -> bool {
        (found - expected).abs() <= 1e-12 * expected.abs()
    }

    #[test]
    fn a_region_s_live_fraction_is_its_counts_over_its_arrivals() {
        let (bins, triggers) = (8, 500.0);
        let mut rates = Array2::from_elem((4, 5), 0.5);
        let region = Array2::from_shape_fn((4, 5), |(row, column)| {
            (1..3).contains(&row) && (1..4).contains(&column)
        });
        let slow = [[0.002, 0.007, 0.012], [0.02, 0.03, 0.045]];
        for (row, values) in slow.iter().enumerate() {
            for (column, &rate) in values.iter().enumerate() {
                rates[[row + 1, column + 1]] = rate;
            }
        }
        let mut bad = Array2::from_elem((4, 5), false);
        bad[[1, 2]] = true;
        let total: f64 = slow.iter().flatten().sum::<f64>() - 0.007;
        let mut open = first_hits(bins, &rates, triggers);
        let mut sample = first_hits(bins, &rates.mapv(|rate| 0.6 * rate), triggers);
        // A bad pixel inside the region's box holds more counts than triggers and refuses nothing.
        for counts in [&mut open, &mut sample] {
            counts.slice_mut(s![.., 1, 2]).fill(2.0 * triggers);
        }
        // The last bin opens inside the shutter and ends after it closes.
        let shutters = [Shutter {
            start_us: 100.0,
            end_us: 175.0,
            triggers,
        }];
        let pooled = pool(
            run(&sample, &shutters),
            run(&open, &shutters),
            &edges(bins),
            0.9,
            bad.view(),
            region.view(),
            Some(("118".into(), "7".into())),
        )
        .unwrap();
        assert_eq!(pooled.pixels, 5.0);
        assert_eq!(pooled.charge_ratio, 0.9);
        assert_eq!(pooled.time_edges_us, edges(bins));
        assert_eq!(pooled.chunks, Some(("118".into(), "7".into())));
        // Each pixel receives triggers × rate arrivals in every bin, live or not.
        for (counts, live, scale) in [
            (&pooled.open_counts, pooled.open_live.as_ref().unwrap(), 1.0),
            (
                &pooled.sample_counts,
                pooled.sample_live.as_ref().unwrap(),
                0.6,
            ),
        ] {
            for (bin, (&count, &live)) in counts.iter().zip(live).enumerate() {
                assert!(close(count, triggers * scale * total * live), "bin {bin}");
                assert!(live > 0.0 && live < 1.0);
            }
        }
        let kept = [[1, 1], [1, 3], [2, 1], [2, 2], [2, 3]];
        for (bin, &count) in pooled.open_counts.iter().enumerate() {
            let sum = kept
                .iter()
                .fold(0.0, |sum, &[r, c]| sum + open[[bin, r, c]]);
            assert_eq!(count, sum, "bin {bin}");
        }
    }

    #[test]
    fn a_region_that_cannot_be_pooled_is_refused() {
        let (bins, triggers) = (6, 500.0);
        let shutters = [Shutter {
            start_us: 100.0,
            end_us: 160.0,
            triggers,
        }];
        let none = Array2::from_elem((4, 5), false);
        let all = Array2::from_elem((4, 5), true);
        let refusal = |counts: &Array3<f64>, bad: &Array2<bool>, region: &Array2<bool>| {
            let run = run(counts, &shutters);
            let error = pool(run, run, &edges(bins), 1.0, bad.view(), region.view(), None);
            match error.unwrap_err() {
                PipelineError::InvalidParameter(text) | PipelineError::ShapeMismatch(text) => text,
                other => other.to_string(),
            }
        };
        let mut rates = Array2::from_elem((4, 5), 0.001);
        rates[[0, 0]] = 2.0;
        let busy = first_hits(bins, &rates, triggers);
        // The pixel's arrivals are 2 in every bin, so rounding picks the bin named.
        let text = refusal(&busy, &none, &all);
        let (start, end) = (
            "pixel 0 of the region holds 2 mean arrivals per trigger in bin ",
            ", above the 0.05 that pooled first-hit counts represent; fit its pixels singly",
        );
        assert!(text.starts_with(start) && text.ends_with(end), "{text}");
        // Two shutters of one bin each give one pixel the same arrivals twice: the first bin is named.
        let twice = [
            Shutter {
                start_us: 100.0,
                end_us: 110.0,
                triggers: 100.0,
            },
            Shutter {
                start_us: 110.0,
                end_us: 120.0,
                triggers: 100.0,
            },
        ];
        let tied = Array3::from_elem((2, 1, 1), 10.0);
        let one_pixel = Array2::from_elem((1, 1), true);
        let error = pool(
            run(&tied, &twice),
            run(&tied, &twice),
            &edges(2),
            1.0,
            (!&one_pixel).view(),
            one_pixel.view(),
            None,
        );
        assert_eq!(
            error.unwrap_err().to_string(),
            "Invalid parameter: pixel 0 of the region holds 0.105 mean arrivals per trigger in bin 0, \
             above the 0.05 that pooled first-hit counts represent; fit its pixels singly"
        );
        // The busy pixel, left out as bad or outside the region, refuses nothing.
        let mut one = none.clone();
        one[[0, 0]] = true;
        let rest = &all ^ &one;
        for (bad, region) in [(&one, &all), (&none, &rest)] {
            let run = run(&busy, &shutters);
            let pooled = pool(run, run, &edges(bins), 1.0, bad.view(), region.view(), None);
            assert_eq!(pooled.unwrap().pixels, 19.0);
        }
        assert_eq!(refusal(&busy, &all, &all), "no pixel is left in the region");
        for ratio in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let run = run(&busy, &shutters);
            let refused = pool(run, run, &edges(bins), ratio, one.view(), all.view(), None);
            assert!(
                matches!(refused, Err(PipelineError::InvalidParameter(text)) if text.starts_with("the charge ratio"))
            );
        }
        assert_eq!(
            refusal(&busy, &none, &Array2::from_elem((4, 6), true)),
            "region is (4, 6) and the detector (4, 5)"
        );
        assert_eq!(
            refusal(&busy, &Array2::from_elem((3, 5), false), &all),
            "the bad pixels are (3, 5) and the detector (4, 5)"
        );
        let short = first_hits(bins - 1, &rates, triggers);
        let error = pool(
            run(&busy, &shutters),
            run(&short, &shutters),
            &edges(bins),
            1.0,
            none.view(),
            all.view(),
            None,
        );
        assert!(matches!(error, Err(PipelineError::ShapeMismatch(_))));
        // A count that reaches the shutter's triggers is the live fractions' refusal.
        let full = Array3::from_elem((bins, 4, 5), triggers / 2.0);
        assert!(refusal(&full, &none, &all).contains("live fraction"));
    }
}

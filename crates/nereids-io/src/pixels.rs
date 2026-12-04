//! Data-quality pixel masks and per-pixel spectrum extraction.
//!
//! The boolean masks exclude pixels whose data stream is broken, so they are
//! never fitted.  They are not a coverage or low-count filter: low-count
//! pixels are alive and the counts likelihood handles them.
//!
//! Deadness is per acquisition, so always union the sample and open-beam
//! masks; [`detect_bad_pixels`] does this.

use ndarray::{Array1, Array2, Array3, Axis, Zip};

use crate::error::IoError;

fn validate_counts<D: ndarray::Dimension>(
    counts: &ndarray::ArrayBase<impl ndarray::Data<Elem = f64>, D>,
    field: &str,
) -> Result<(), IoError> {
    nereids_core::validation::first_non_finite_or_negative(counts.iter().copied()).map_err(
        |(i, v)| {
            IoError::InvalidParameter(format!(
                "{field} counts at flat index {i} must be finite and >= 0, got {v}"
            ))
        },
    )
}

/// Extract a single spectrum (all TOF bins) from a pixel in the 3D array.
///
/// # Arguments
/// * `data` — 3D array with shape (n_tof, height, width).
/// * `y` — Pixel row.
/// * `x` — Pixel column.
///
/// # Returns
/// 1D array of length n_tof.
pub fn extract_spectrum(data: &Array3<f64>, y: usize, x: usize) -> Array1<f64> {
    data.slice(ndarray::s![.., y, x]).to_owned()
}

/// Average spectra over a rectangular region of interest.
///
/// # Arguments
/// * `data` — 3D array with shape (n_tof, height, width).
/// * `y_range` — Row range (start..end).
/// * `x_range` — Column range (start..end).
///
/// # Errors
/// Returns `IoError::InvalidParameter` if the ROI is empty or exceeds the
/// spatial dimensions of `data`.
///
/// # Returns
/// Averaged 1D spectrum of length n_tof.
pub fn average_roi(
    data: &Array3<f64>,
    y_range: std::ops::Range<usize>,
    x_range: std::ops::Range<usize>,
) -> Result<Array1<f64>, IoError> {
    if y_range.is_empty() || x_range.is_empty() {
        return Err(IoError::InvalidParameter(
            "ROI ranges must be non-empty for average_roi".into(),
        ));
    }
    if y_range.end > data.shape()[1] || x_range.end > data.shape()[2] {
        return Err(IoError::InvalidParameter(format!(
            "ROI range ({}..{}, {}..{}) exceeds data spatial dims ({}, {})",
            y_range.start,
            y_range.end,
            x_range.start,
            x_range.end,
            data.shape()[1],
            data.shape()[2],
        )));
    }
    let roi = data.slice(ndarray::s![.., y_range, x_range]);
    // Mean over spatial dimensions (axes 1 and 2).
    // unwrap is safe here: the ROI is guaranteed non-empty by the check above.
    Ok(roi.mean_axis(Axis(2)).unwrap().mean_axis(Axis(1)).unwrap())
}

/// Detect dead pixels (zero counts across all TOF bins of one stack).
///
/// Pipeline-integrity screen only — see the module-level "Pixel masks —
/// pipeline integrity only" section.  Prefer [`detect_bad_pixels`] as the
/// validating entry point; this function performs no input validation of its
/// own (backward compatibility: GUI, Python ABI, persisted masks).
///
/// Precondition: `data` is finite and non-negative.
/// Under that invariant the exact `== 0.0` test is
/// intentional:
///
/// - Counts are validated non-negative, and `0.0 × efficiency == 0.0` holds
///   exactly in IEEE 754, so a `<= 0.0` test would be dead code.
/// - A NaN bin makes a pixel appear *alive* (`NaN == 0.0` is `false`).  This
///   is deliberate: corrupt input must be rejected upstream, never silently
///   masked. [`detect_bad_pixels`] rejects such input up front.
/// - An empty TOF axis (`shape[0] == 0`) makes the all-zero test vacuously
///   true for *every* pixel — the whole detector would be reported dead.
///   This non-validating function keeps that behaviour for backward
///   compatibility; the validating entry points ([`detect_bad_pixels`],
///   [`detect_dead_pixels_chunked`], [`detect_hot_pixels`]) reject empty
///   stacks up front.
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

/// Default MAD multiplier for the global (stage-1) cut of
/// [`detect_hot_pixels`].
///
/// The one-sided Gaussian tail at 6 robust σ is P(Z > 6) ≈ 9.9e-10, i.e.
/// ~2.6e-4 expected false flags on a full 512×512 frame (262 144 pixels) —
/// on a *unimodal* image the screen essentially never rejects a
/// statistically plausible pixel, while a railed pixel sits tens of robust
/// σ above any plausible median.
///
/// On a **bimodal** image the global cut alone is not trustworthy: when the
/// darker population holds the median (a sample covering >50 % of the FOV,
/// or an aperture-limited open beam), the MAD reflects only the dark
/// population's internal spread, and *every* bright-region pixel lands
/// above `med + k·MAD`.  [`detect_hot_pixels`] therefore never flags on the
/// global cut alone — the local-neighborhood confirmation
/// ([`HOT_LOCAL_FACTOR`]) must also pass.
pub const HOT_PIXEL_K_MAD: f64 = 6.0;

/// Local-neighborhood confirmation factor (stage 2) of
/// [`detect_hot_pixels`].
///
/// A pixel that passes the global cut is flagged only if its total also
/// exceeds `HOT_LOCAL_FACTOR ×` the median total of its available live
/// 8-neighbors.  The factor separates detector *point defects* from scene
/// structure:
///
/// - A railed/runaway pixel is spatially isolated and typically ≥100× its
///   neighbors, so it clears 10× with a wide margin.
/// - Adjacent-pixel scene gradients (beam profile, sample absorption) are
///   ≤2–3×; even directly across a sharp sample edge only one ring of
///   neighbors is mixed, and the neighbor *median* stays on the pixel's
///   own side of the edge.
/// - A fully-railed 1-px row/column still leaves each railed pixel with
///   ≥5 normal neighbors of 8, so the neighbor median stays normal and the
///   line IS caught in a single pass.  Railed CLUSTERS ≥2 px wide are
///   caught by the stage-2 fixpoint erosion — see the
///   "Fixpoint erosion of railed clusters" section of
///   [`detect_hot_pixels`].
///
/// **Width-1 limitation (accepted trade-off)**: a 1-px-wide bright *scene*
/// line at ≥`HOT_LOCAL_FACTOR`× local contrast is spatially
/// indistinguishable from a railed line and IS masked.  Contiguous bright
/// regions ≥2 px wide are safe (their boundary pixels keep a same-side
/// neighbor median, so the erosion never seeds — see [`detect_hot_pixels`],
/// "Why bright scene regions never erode").  Real scene features on VENUS
/// are PSF-blurred over ≥2 px, so ≥10× single-pixel scene contrast is
/// physically rare; masking it is the accepted price for catching railed
/// rows/columns.
pub const HOT_LOCAL_FACTOR: f64 = 10.0;

/// Reject a stack with an empty TOF axis (`shape[0] == 0`).
///
/// Every-bin predicates are vacuously true over zero bins: an empty stack
/// would mark the whole detector dead (and gives the hot screen an all-zero
/// totals image) with no error.  Called up front by the validating detector
/// entry points; [`detect_dead_pixels`] stays non-validating
/// (see its rustdoc).
fn validate_n_tof(data: &Array3<f64>, field: &str) -> Result<(), IoError> {
    if data.shape()[0] == 0 {
        return Err(IoError::InvalidParameter(format!(
            "{field} has an empty TOF axis (shape[0] == 0) — dead/hot detection \
             over zero bins is vacuous and would mask every pixel"
        )));
    }
    Ok(())
}

/// Detect dead pixels across acquisition chunks (dead-in-any-chunk).
///
/// Catches *intermittent* deadness that [`detect_dead_pixels`] on the summed
/// stack cannot see: a pixel that was dead for one acquisition chunk but
/// alive in another has nonzero summed counts, yet its dead-chunk data
/// corrupts the combined spectrum.  A pixel is flagged iff it is all-zero
/// (exact `== 0.0` test, same rationale as [`detect_dead_pixels`]) in *any*
/// chunk.
///
/// False-positive control: a live pixel with expected total counts λ within
/// one chunk is all-zero in that chunk with probability P = e^(−λ) (Poisson);
/// over m chunks, P(misflag) ≤ m·e^(−λ).  Guidance: chunk the acquisition so
/// each live pixel has λ ≥ 20 expected counts per chunk — e^(−20) ≈ 2e-9,
/// i.e. ~5e-4·m expected false flags on a 512² detector.
///
/// There is **no** per-TOF-block zero-run variant.  Within one
/// TOF-summed stack, wall-clock-intermittent deadness is invisible — the
/// pixel just shows uniformly reduced counts across all TOF bins, with no
/// zeros to find.  And any within-stack zero-run cut is a statistical screen
/// on low-count pixels (a pixel at 0.01 counts/bin normally has ~100-bin
/// zero runs) — exactly the banned failure mode (see the module-level
/// "Pixel masks — pipeline integrity only" section).
///
/// Chunks may have differing TOF axis lengths (`n_tof`) — ragged event-mode
/// re-histogramming is fine; deadness is spatial, so only the spatial
/// dimensions must agree.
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
/// Returns `IoError::InvalidParameter` if `chunks` is empty, any chunk has
/// an empty TOF axis (`shape[0] == 0` — its all-zero test would vacuously
/// mark every pixel dead), or any chunk contains a non-finite or negative
/// value, and `IoError::ShapeMismatch` if the chunks' spatial dimensions
/// differ.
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
        // n_tof (s[0]) may differ between chunks; only spatial dims must agree.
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

/// Detect hot (railed / runaway) pixels via a two-stage criterion: a
/// robust one-sided log-space median + k·MAD screen on per-pixel total
/// counts (stage 1, global), confirmed by a local-neighborhood isolation
/// test (stage 2).
///
/// Pipeline-integrity screen only — see the module-level "Pixel masks —
/// pipeline integrity only" section.  The algorithm:
///
/// 1. `totals[y, x] = Σ_t data[t, y, x]`.
/// 2. The statistics sample is `ln(totals)` over `totals > 0` pixels *only* —
///    dead pixels are excluded *before* the median/MAD so `ln(0)` never
///    enters and a large dead population cannot drag the median down.  If no
///    live pixels exist, every pixel is unflagged (all-`false` mask).
/// 3. `med = median(ln totals)`, `mad = median(|ln totals − med|)`.
/// 4. `sigma = max(MAD_TO_SIGMA·mad, exp(−med/2))`.  The second term is the
///    delta-method Poisson floor of `ln N`: `Var[ln N] ≈ 1/N` evaluated at
///    `N = exp(med)` (medians commute with monotone maps, so `exp(med)` is
///    the median total), giving `σ_floor = 1/√exp(med) = exp(−med/2)`.  The
///    robust scale can never legitimately sit below counting noise; this
///    guards `mad == 0` on quantized low-count images *without* becoming a
///    low-count screen — it only ever raises the threshold.  Worked check:
///    an image where most totals are 1.0 and some are 2.0 has `mad = 0` and
///    floor `= 1`, so the threshold is `e^6 ≈ 403×` the median — the 2-count
///    pixels are NOT flagged, while a railed pixel still is.
/// 5. Stage 1 (global): a pixel is a *candidate* iff `totals > 0 &&
///    ln(total) > med + k_mad·sigma` — **upper tail only**.  A stuck-low
///    pixel is indistinguishable from a low-count-alive pixel and is
///    kept (masking it would be the banned low-count screen).
///    Railed/always-max pixels are subsumed by the upper tail: no fixed
///    saturation value exists after efficiency correction, so a
///    saturation-constant test would be wrong anyway.
/// 6. Stage 2 (local confirmation), iterated to a **fixpoint**: a candidate
///    is flagged iff its total also exceeds [`HOT_LOCAL_FACTOR`] × the
///    median of its 8-neighborhood reference sample, where each neighbor
///    contributes its total if live (`total > 0`) and not yet flagged,
///    contributes `0.0` if already flagged (a known defect cannot vouch
///    for its neighbors — see below), and is omitted if dead (a dead pixel
///    carries no scene information).  Edge pixels use whatever neighbors
///    exist.  A candidate whose reference sample is empty (every neighbor
///    dead — isolated live pixel in a dead field) keeps the global verdict;
///    a candidate whose neighbors are mostly flagged defects likewise stays
///    flagged (its reference median is 0).  After each full pass over the
///    stage-1 candidate list, which stays the same, newly confirmed flags
///    are applied and the pass repeats until a pass adds no new flag.
///
/// # Fixpoint erosion of railed clusters
///
/// A single stage-2 pass misses the INTERIOR of a railed cluster ≥2 px
/// wide: an interior pixel's 8-neighbors are railed too, so its neighbor
/// median is railed and the ratio test refutes the flag.  Iterating to a
/// fixpoint erodes such clusters from the boundary inward — once the
/// cluster's outermost pixels are flagged they stop vouching (each
/// contributes `0.0`, not its railed total), the reference median of
/// the next ring drops back to the background level, and the next pass
/// flags that ring.  Contributing `0.0`, not omitting the flagged
/// neighbor, is load-bearing: with omission, a 3-background + 3-railed
/// reference sample has an even-count [`nereids_core::stats::median`]
/// midpoint mid-gap (≈ railed/2), the ratio test reads ~2× and the erosion
/// stalls; with the zero contribution the median stays on the background
/// side and erosion completes.  Erosion fully consumes clusters up to 3 px
/// wide in their narrower dimension (point defects, 1-px lines, 2–3-px-wide
/// blobs/segments — the physical shapes of railed detector defects)
/// PROVIDED the cluster exposes at least one end cap or convex corner to
/// normal-scene neighbors — erosion must seed somewhere.  An EDGE-TO-EDGE
/// railed band ≥2 px wide (both ends off-detector — spanning the full
/// detector width or height) exposes neither: every interior band pixel
/// keeps ≥5 railed of 8 neighbors, and even the on-detector-border band
/// ends keep 3 railed of 5, so every neighbor median stays railed, no
/// pixel ever seeds, and the band is NOT caught
/// (`test_detect_hot_pixels_edge_to_edge_2px_band_not_flagged_by_design`).
/// This is deliberate, not an oversight: a slit-aperture open beam
/// produces a genuine full-width bright SCENE band that is
/// pixel-for-pixel indistinguishable from such a defect, so a full-span
/// row/column screen would mask it — re-introducing the exact bimodal
/// failure stage 2 exists to prevent.  Full-span detector pathologies of
/// width ≥2 belong in a declared/file mask.  (A full-span width-1 railed
/// line IS caught — each of its pixels keeps ≥4 normal neighbors,
/// `test_detect_hot_pixels_full_railed_column_caught`; and a ≥2-px band
/// with even one end cap inside the detector is fully consumed from that
/// cap, `test_detect_hot_pixels_2px_band_one_end_on_detector_fully_caught`.)
/// A hard-edged railed rectangle ≥4 px wide keeps its interior (only its
/// convex corners flag): it is pixel-for-pixel indistinguishable from a
/// hard-edged bright scene region, which must survive (below).
///
/// **Termination bound**: flags are only ever added, and every pass except
/// the last adds at least one, so at most `height·width` passes can do
/// work; the loop is additionally capped at `height·width` passes so the
/// bound is structural, not only reasoned.  In practice the pass count
/// is on the order of the defect-cluster radius (one pass for point
/// defects and 1-px lines).
///
/// # Why bright scene regions never erode
///
/// Erosion must *seed* at a bright-region boundary pixel.  A boundary
/// pixel of a contiguous bright scene region ≥2 px wide keeps ≥4 of its
/// 8 neighbors on its own (bright) side for any straight or diagonal
/// edge, so its reference median stays bright and its ratio is the scene
/// gradient (≤2–3× across real edges) — far below the ≥10×
/// [`HOT_LOCAL_FACTOR`].  Stage 1's global cut additionally gates which
/// pixels can seed at all.  With no seed, the fixpoint is reached with
/// zero flags in the region and it survives intact
/// (`test_detect_hot_pixels_large_psf_bright_region_not_eroded`).  Two
/// documented, test-pinned exceptions — both physically rare on VENUS,
/// where the detector PSF blurs real scene features over ≥2 px so ≥10×
/// single-pixel contrast steps do not occur in scene:
///
/// - a **width-1 bright line** at ≥10× local contrast is spatially
///   indistinguishable from a railed line and IS masked — the accepted
///   trade-off for catching railed rows/columns
///   (`test_detect_hot_pixels_1px_bright_line_flagged_by_design`);
/// - the single pixel at a **sharp convex (90°) corner** of a hard-edged
///   ≥10× region sees only 3 same-side neighbors, its reference median
///   falls on the dark side, and it is flagged (this predates the
///   fixpoint); erosion does NOT propagate past it — the adjacent edge
///   pixels keep ≥4 bright unflagged neighbors
///   (`test_detect_hot_pixels_hard_edged_bright_rectangle_corners_only`).
///
/// The two stages encode complementary definitions of "hot": stage 1 says
/// *statistically implausible for this image*, stage 2 says *spatially
/// isolated*, and a railed/hot pixel is a detector **point defect** — it
/// must be both.  Stage 2 exists because the global cut alone fails
/// catastrophically on **bimodal** images: with a dark majority holding the
/// median (a sample covering >50 % of the FOV, or an aperture-limited open
/// beam), the MAD reflects only the dark population's internal spread and
/// the ENTIRE bright minority exceeds `med + k·MAD`.  A contiguous bright
/// REGION is scene, not a defect — masking it would reject statistically
/// plausible pixels, the exact failure the module rules ban.  A true point
/// defect beats its neighbor median by ≥100× and is caught by both stages
/// even *inside* a bright region and even as part of a railed row/column
/// or a small railed cluster (see [`HOT_LOCAL_FACTOR`]).
///
/// # Raw counts required
///
/// `data` must be **raw detected counts** (unscaled).  The Poisson floor in
/// step 4 assumes `Var[N] = N`; any prior scaling silently breaks that
/// identity — down-scaling (proton-charge-normalized rates ≪ 1, per-pixel
/// gain division) inflates the floor and can suppress real flags, while
/// up-scaling (event weights > 1) deflates it below true counting noise.
/// Run the detectors on unscaled counts and normalize afterwards; the GUI
/// does exactly this (all three of its raw-counts paths — TIFF pair,
/// HDF5 with open beam, HDF5 without open beam — pass the raw
/// sample/open-beam stacks, before any normalization).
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
    // An empty TOF axis gives an all-false mask, not corrupt output; it is
    // rejected for uniformity with the other validating entry points.
    validate_n_tof(data, "data")?;
    // NaN bypasses `>`, so pair the order comparison with is_finite().
    if !(k_mad.is_finite() && k_mad > 0.0) {
        return Err(IoError::InvalidParameter(format!(
            "k_mad must be finite and > 0, got {k_mad}"
        )));
    }

    let totals = data.sum_axis(Axis(0));
    let mut mask = Array2::from_elem(totals.raw_dim(), false);

    // Statistics over live (totals > 0) pixels only: ln(0) never enters, and
    // a large dead population cannot drag the median down.
    let log_totals: Vec<f64> = totals
        .iter()
        .filter(|&&t| t > 0.0)
        .map(|&t| t.ln())
        .collect();
    let Some(med) = nereids_core::stats::median(&log_totals) else {
        // No live pixels at all: nothing to compare against — flag nothing.
        return Ok(mask);
    };
    // unwrap is safe here: median() returned Some, so log_totals is non-empty.
    let mad = nereids_core::stats::median_abs_deviation(&log_totals, med).unwrap();

    // Delta-method Poisson floor of ln N at the median total (see rustdoc
    // step 4): the robust scale can never sit below counting noise.
    let sigma = f64::max(nereids_core::stats::MAD_TO_SIGMA * mad, (-med / 2.0).exp());
    let threshold = med + k_mad * sigma;

    // Stage 1 (global robust cut), upper tail only; the candidate list stays
    // the same through the stage-2 fixpoint.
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

    // Stage 2: only an isolated excess is a point defect. Each pass tests against the previous
    // pass's mask (order-independent); at most height·width passes can add a flag.
    let max_passes = height * width;
    let mut neighbor_totals: Vec<f64> = Vec::with_capacity(8);
    for _pass in 0..max_passes {
        let mut newly_flagged: Vec<(usize, usize)> = Vec::new();
        for &(y, x) in &candidates {
            if mask[[y, x]] {
                continue;
            }
            let total = totals[[y, x]];
            // 8-neighborhood reference sample; edge pixels use what exists.
            neighbor_totals.clear();
            for ny in y.saturating_sub(1)..=(y + 1).min(height - 1) {
                for nx in x.saturating_sub(1)..=(x + 1).min(width - 1) {
                    if (ny, nx) == (y, x) {
                        continue;
                    }
                    if mask[[ny, nx]] {
                        // A flagged neighbor cannot vouch; zero keeps the
                        // median off the defect so erosion does not stall.
                        neighbor_totals.push(0.0);
                    } else {
                        // Live (total > 0) unflagged neighbors contribute
                        // their totals; dead neighbors carry no scene
                        // information and are omitted.
                        let t = totals[[ny, nx]];
                        if t > 0.0 {
                            neighbor_totals.push(t);
                        }
                    }
                }
            }
            let flagged = match nereids_core::stats::median(&neighbor_totals) {
                Some(local_med) => total > HOT_LOCAL_FACTOR * local_med,
                // Every neighbor dead: nothing local refutes the global verdict.
                // A mostly-flagged neighborhood is not empty; its zeros give median 0.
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

/// Detect all pipeline-corrupting pixels: dead ∪ hot over sample and
/// (optionally) open beam.
///
/// The validating entry point for the GUI and Python bindings.
/// Deadness/hotness is per-acquisition — a pixel dead only in
/// the open-beam run still corrupts every transmission ratio computed from
/// it — so the masks of both stacks are unioned:
///
/// `mask = dead(sample) ∪ hot(sample) [∪ dead(open_beam) ∪ hot(open_beam)]`
///
/// The stacks' TOF axis lengths may differ (deadness is spatial); only the
/// spatial dimensions must agree.
///
/// Both stacks must be **raw detected counts** (unscaled) — see the "Raw
/// counts required" section of [`detect_hot_pixels`]: scaling distorts the
/// Poisson floor of the hot screen.  The GUI satisfies this: all three of
/// its raw-counts paths (TIFF pair, HDF5 with open beam, HDF5 without
/// open beam) call this function on the raw sample/open-beam stacks,
/// before any normalization.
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
/// Returns `IoError::InvalidParameter` if either stack contains a
/// non-finite or negative value or has an empty TOF axis (`shape[0] == 0`
/// — the dead test over zero bins would vacuously mask every pixel) or
/// `hot_k_mad` is `Some` of a non-finite/non-positive value, and
/// `IoError::ShapeMismatch` if the spatial dimensions differ.
pub fn detect_bad_pixels(
    sample: &Array3<f64>,
    open_beam: Option<&Array3<f64>>,
    hot_k_mad: Option<f64>,
) -> Result<Array2<bool>, IoError> {
    // Validate everything before any detector runs; each detector below
    // re-validates at the cost of one O(n) sweep.
    validate_counts(sample, "sample")?;
    validate_n_tof(sample, "sample")?;
    if let Some(ob) = open_beam {
        validate_counts(ob, "open_beam")?;
        validate_n_tof(ob, "open_beam")?;
        let (ss, os) = (sample.shape(), ob.shape());
        // n_tof may differ (deadness is spatial); spatial dims must agree.
        if ss[1] != os[1] || ss[2] != os[2] {
            return Err(IoError::ShapeMismatch(format!(
                "sample spatial dims ({}, {}) != open_beam spatial dims ({}, {})",
                ss[1], ss[2], os[1], os[2],
            )));
        }
    }
    if let Some(k) = hot_k_mad {
        // NaN bypasses `>`, so pair the order comparison with is_finite().
        if !(k.is_finite() && k > 0.0) {
            return Err(IoError::InvalidParameter(format!(
                "hot_k_mad must be finite and > 0, got {k}"
            )));
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extract_spectrum_and_average_roi() {
        let mut data = Array3::<f64>::zeros((3, 2, 2));
        data[[0, 1, 0]] = 10.0;
        data[[1, 1, 0]] = 20.0;
        data[[2, 1, 0]] = 30.0;
        let spectrum = extract_spectrum(&data, 1, 0);
        assert_eq!(spectrum.to_vec(), vec![10.0, 20.0, 30.0]);

        // 2 TOF bins, 4×4 image; region [1..3, 1..3] = 100 then 200.
        let mut data = Array3::<f64>::zeros((2, 4, 4));
        for y in 1..3 {
            for x in 1..3 {
                data[[0, y, x]] = 100.0;
                data[[1, y, x]] = 200.0;
            }
        }
        let avg = average_roi(&data, 1..3, 1..3).unwrap();
        assert_eq!(avg.len(), 2);
        assert!((avg[0] - 100.0).abs() < 1e-10);
        assert!((avg[1] - 200.0).abs() < 1e-10);
    }

    #[test]
    fn test_detect_dead_pixels() {
        let mut data = Array3::<f64>::zeros((3, 2, 2));
        data[[1, 0, 1]] = 5.0;
        data[[0, 1, 0]] = 10.0;
        let mask = detect_dead_pixels(&data);
        assert_eq!(mask, ndarray::array![[true, false], [false, true]]);
    }

    #[test]
    fn test_detect_dead_pixels_chunked() {
        // Pixel (0, 1) is dead throughout chunk 0 but alive in chunk 1.
        let mut chunk0 = Array3::from_elem((3, 2, 2), 5.0);
        for t in 0..3 {
            chunk0[[t, 0, 1]] = 0.0;
        }
        let chunk1 = Array3::from_elem((3, 2, 2), 5.0);
        let mask = detect_dead_pixels_chunked(&[chunk0.clone(), chunk1.clone()]).unwrap();
        assert_eq!(
            mask,
            ndarray::array![[false, true], [false, false]],
            "intermittently dead pixel must be flagged"
        );
        // The summed stack has nonzero counts everywhere, so it cannot see this.
        let summed_mask = detect_dead_pixels(&(&chunk0 + &chunk1));
        assert!(!summed_mask[[0, 1]]);

        // One lone count per chunk is alive: masks are not a low-count screen.
        let mut chunk0 = Array3::from_elem((4, 2, 2), 5.0);
        let mut chunk1 = Array3::from_elem((4, 2, 2), 5.0);
        for t in 0..4 {
            chunk0[[t, 1, 1]] = 0.0;
            chunk1[[t, 1, 1]] = 0.0;
        }
        chunk0[[2, 1, 1]] = 1.0;
        chunk1[[0, 1, 1]] = 1.0;
        let mask = detect_dead_pixels_chunked(&[chunk0, chunk1]).unwrap();
        assert!(!mask[[1, 1]], "low-count-alive pixel must not be flagged");

        // n_tof may differ between chunks.
        let chunk0 = Array3::from_elem((3, 2, 2), 1.0);
        let chunk1 = Array3::from_elem((7, 2, 2), 1.0);
        let mask = detect_dead_pixels_chunked(&[chunk0, chunk1]).unwrap();
        assert!(mask.iter().all(|&m| !m), "ragged n_tof");
    }

    #[test]
    fn test_detect_dead_pixels_chunked_rejects() {
        let ok = Array3::from_elem((3, 2, 2), 1.0);
        let mut nan = Array3::from_elem((3, 2, 2), 1.0);
        nan[[0, 0, 0]] = f64::NAN;
        type Case<'a> = (&'a str, Vec<Array3<f64>>, &'a [&'a str]);
        let cases: [Case<'_>; 4] = [
            ("empty slice", vec![], &[]),
            (
                "zero-frame chunk",
                vec![ok.clone(), Array3::<f64>::zeros((0, 2, 2))],
                &["chunks[1]", "empty TOF axis"],
            ),
            (
                "spatial mismatch",
                vec![ok.clone(), Array3::from_elem((3, 2, 3), 1.0)],
                &[],
            ),
            ("NaN", vec![ok.clone(), nan], &["chunks[1]"]),
        ];
        for (label, chunks, messages) in cases {
            let err = detect_dead_pixels_chunked(&chunks).unwrap_err();
            if label == "spatial mismatch" {
                assert!(matches!(err, IoError::ShapeMismatch(_)), "{label}: {err:?}");
            } else {
                assert!(
                    matches!(err, IoError::InvalidParameter(_)),
                    "{label}: {err:?}"
                );
            }
            for message in messages {
                assert!(err.to_string().contains(message), "{label}: {err}");
            }
        }
    }

    /// Build the 8×8 single-TOF-bin two-moat fixture for the stage-1
    /// robust-scale tests ( P1-2): two 3×3 all-dead moats
    /// (rows 1–3 × cols 1–3 and rows 4–6 × cols 4–6) with a `probe` at
    /// (2,2) and a `control` at (5,5) in their centers, and the remaining
    /// 46 pixels filled row-major with `n_a` × `a` then (46 − n_a) × `b`.
    ///
    /// A dead moat makes a probe's stage-2 reference sample EMPTY (every
    /// neighbor dead → omitted), which keeps the global verdict — so a
    /// probe's flag outcome is decided purely by the stage-1 threshold
    /// under test, never vetoed by the local confirmation.  Dead pixels
    /// are excluded from the stage-1 statistics, so with `n_a = 24` the
    /// live sample is 24×`a`, 22×`b`, probe, control (n = 48, both
    /// probes above `b`): the two central order statistics are the 24th
    /// (= ln a) and 25th (= ln b), pinning `med = (ln a + ln b)/2`
    /// exactly; the deviation sample has 46 × |ln(b/a)|/2 below the two
    /// probe deviations, pinning `mad = |ln(b/a)|/2` exactly.
    fn stage1_two_moat_grid(a: f64, n_a: usize, b: f64, probe: f64, control: f64) -> Array3<f64> {
        let mut data = Array3::<f64>::zeros((1, 8, 8));
        data[[0, 2, 2]] = probe;
        data[[0, 5, 5]] = control;
        let mut filled = 0usize;
        for y in 0..8 {
            for x in 0..8 {
                let in_moat1 = (1..=3).contains(&y) && (1..=3).contains(&x);
                let in_moat2 = (4..=6).contains(&y) && (4..=6).contains(&x);
                if in_moat1 || in_moat2 {
                    // Moat cells stay 0.0 (dead); the probe/control
                    // assignments above are inside the moats and survive.
                    continue;
                }
                data[[0, y, x]] = if filled < n_a { a } else { b };
                filled += 1;
            }
        }
        assert_eq!(filled, 46, "8×8 minus two 3×3 moats is 46 background px");
        data
    }

    /// `(height, width)` image of `background` over `n_tof` bins with `cells` set to `value`.
    fn railed(
        n_tof: usize,
        size: (usize, usize),
        background: f64,
        cells: impl Iterator<Item = (usize, usize)>,
        value: f64,
    ) -> Array3<f64> {
        let mut data = Array3::from_elem((n_tof, size.0, size.1), background);
        for (y, x) in cells {
            for t in 0..n_tof {
                data[[t, y, x]] = value;
            }
        }
        data
    }

    fn rect(ys: std::ops::Range<usize>, xs: std::ops::Range<usize>) -> Vec<(usize, usize)> {
        ys.flat_map(|y| xs.clone().map(move |x| (y, x))).collect()
    }

    /// Each case lists exactly the pixels `detect_hot_pixels` must flag.
    #[test]
    fn test_detect_hot_pixels_cases() {
        let mut varying = Array3::<f64>::zeros((4, 3, 3));
        for t in 0..4 {
            for y in 0..3 {
                for x in 0..3 {
                    varying[[t, y, x]] = 95.0 + (y * 3 + x) as f64;
                }
            }
            varying[[t, 1, 1]] = 65535.0;
        }
        let mut low_count = Array3::from_elem((3, 3, 3), 100.0);
        for t in 0..3 {
            low_count[[t, 0, 2]] = 0.0;
        }
        low_count[[1, 0, 2]] = 1.0;
        let mut quantized = Array3::from_elem((1, 3, 3), 1.0);
        quantized[[0, 0, 0]] = 2.0;
        quantized[[0, 2, 2]] = 2.0;
        let mut majority_dead = Array3::<f64>::zeros((1, 4, 4));
        majority_dead[[0, 0, 0]] = 49.0;
        majority_dead[[0, 1, 1]] = 50.0;
        majority_dead[[0, 2, 2]] = 51.0;
        let bimodal = railed(1, (10, 10), 50.0, rect(0..10, 6..10).into_iter(), 5000.0);
        let mut railed_in_bright = bimodal.clone();
        railed_in_bright[[0, 5, 8]] = 1.0e6;
        let mut psf = Array3::from_elem((1, 50, 50), 100.0);
        for (lo, hi, v) in [(13, 37, 400.0), (14, 36, 2000.0), (15, 35, 10000.0)] {
            for (y, x) in rect(lo..hi, lo..hi) {
                psf[[0, y, x]] = v;
            }
        }
        let mut isolated = Array3::<f64>::zeros((1, 5, 5));
        for &(y, x) in &[(0, 0), (0, 2), (0, 4), (4, 0), (4, 2), (4, 4)] {
            isolated[[0, y, x]] = 50.0;
        }
        isolated[[0, 2, 2]] = 1.0e6;

        type Case<'a> = (&'a str, Array3<f64>, Vec<(usize, usize)>);
        let cases: Vec<Case<'_>> = vec![
            (
                "railed pixel amid a varying background",
                varying,
                vec![(1, 1)],
            ),
            ("1-count pixel is low-count alive", low_count, vec![]),
            (
                // MAD = 0: the Poisson floor exp(-med/2) is the active scale.
                "uniform background, Poisson floor path",
                railed(4, (3, 3), 100.0, [(2, 0)].into_iter(), 65535.0),
                vec![(2, 0)],
            ),
            (
                "quantized 1-2 count image: threshold e^6 x median",
                quantized,
                vec![],
            ),
            (
                // med = ln 1e4, sigma = MAD term 0.3308 > floor 0.01, threshold 11.195:
                // ln 40000 = 10.597 kept, ln 200000 = 12.206 flagged.
                "MAD scale decides the stage-1 threshold",
                stage1_two_moat_grid(8000.0, 24, 12500.0, 40_000.0, 200_000.0),
                vec![(5, 5)],
            ),
            (
                // MAD term 0.1141 just above floor 0.1: threshold 5.2898 > ln 190 = 5.2470.
                "MAD term just above the Poisson floor wins",
                stage1_two_moat_grid(100.0 / 1.08, 24, 108.0, 190.0, 10_000.0),
                vec![(5, 5)],
            ),
            (
                // MAD term 0.0864 just below floor 0.1: threshold 5.2052 > ln 175 = 5.1648.
                "Poisson floor just above the MAD term wins",
                stage1_two_moat_grid(100.0 / 1.06, 24, 106.0, 175.0, 10_000.0),
                vec![(5, 5)],
            ),
            ("live pixels amid a dead majority", majority_dead, vec![]),
            ("all dead", Array3::<f64>::zeros((3, 2, 2)), vec![]),
            (
                // Stage 2 vetoes: each bright pixel's neighbour median is 5000.
                "bimodal scene: bright 40 % region is not a defect",
                bimodal,
                vec![],
            ),
            (
                "railed pixel inside the bright region",
                railed_in_bright,
                vec![(5, 8)],
            ),
            (
                // Pass 1 flags corners, pass 2 edge centres, pass 3 the interior.
                "3x3 railed blob is eroded to the interior",
                railed(4, (9, 9), 100.0, rect(3..6, 3..6).into_iter(), 65535.0),
                rect(3..6, 3..6),
            ),
            (
                "2-row railed band with one end cap on the detector",
                railed(4, (9, 9), 100.0, rect(3..5, 0..7).into_iter(), 65535.0),
                rect(3..5, 0..7),
            ),
            (
                // Documented limitation: no end cap seeds the erosion.
                "edge-to-edge 2-row railed band is not flagged",
                railed(4, (9, 9), 100.0, rect(3..5, 0..9).into_iter(), 65535.0),
                vec![],
            ),
            ("PSF-blurred bright region is not eroded", psf, vec![]),
            (
                // Documented caveat: sharp convex corners flag; erosion stops there.
                "hard-edged bright rectangle flags only its corners",
                railed(
                    1,
                    (50, 50),
                    100.0,
                    rect(15..35, 15..35).into_iter(),
                    10000.0,
                ),
                vec![(15, 15), (15, 34), (34, 15), (34, 34)],
            ),
            (
                // Documented limitation: a 1-px line at >= 10x local contrast is masked.
                "1-px bright line is flagged",
                railed(1, (9, 9), 100.0, (0..9).map(|y| (y, 4)), 5000.0),
                (0..9).map(|y| (y, 4)).collect(),
            ),
            (
                "isolated live candidate in a dead field keeps the global verdict",
                isolated,
                vec![(2, 2)],
            ),
        ];
        for (label, data, expected) in cases {
            let mask = detect_hot_pixels(&data, HOT_PIXEL_K_MAD).unwrap();
            let mut flagged: Vec<(usize, usize)> = mask
                .indexed_iter()
                .filter(|(_, m)| **m)
                .map(|(ix, _)| ix)
                .collect();
            flagged.sort_unstable();
            let mut expected = expected;
            expected.sort_unstable();
            assert_eq!(flagged, expected, "{label}");
        }
    }

    #[test]
    fn test_detect_hot_pixels_rejects() {
        let mut nan = Array3::from_elem((2, 2, 2), 1.0);
        nan[[1, 1, 0]] = f64::NAN;
        let ok = Array3::from_elem((2, 2, 2), 1.0);
        let cases = [
            (
                "empty TOF axis",
                Array3::<f64>::zeros((0, 2, 2)),
                HOT_PIXEL_K_MAD,
                "empty TOF axis",
            ),
            ("NaN count", nan, HOT_PIXEL_K_MAD, ""),
            ("k_mad = 0", ok.clone(), 0.0, ""),
            ("k_mad = -1", ok.clone(), -1.0, ""),
            ("k_mad = NaN", ok.clone(), f64::NAN, ""),
            ("k_mad = Inf", ok.clone(), f64::INFINITY, ""),
        ];
        for (label, data, k_mad, message) in cases {
            let err = detect_hot_pixels(&data, k_mad).unwrap_err();
            assert!(
                matches!(err, IoError::InvalidParameter(_)),
                "{label}: {err:?}"
            );
            assert!(err.to_string().contains(message), "{label}: {err}");
        }
    }

    #[test]
    fn test_detect_bad_pixels() {
        // sample: (0,0) dead, (1,2) low-count-alive; open beam: (0,1) dead, (2,2) railed.
        let mut sample = Array3::from_elem((3, 3, 3), 100.0);
        for t in 0..3 {
            sample[[t, 0, 0]] = 0.0;
            sample[[t, 1, 2]] = 0.0;
        }
        sample[[0, 1, 2]] = 1.0;
        let mut ob = Array3::from_elem((3, 3, 3), 200.0);
        for t in 0..3 {
            ob[[t, 0, 1]] = 0.0;
            ob[[t, 2, 2]] = 65535.0;
        }
        let mask = detect_bad_pixels(&sample, Some(&ob), Some(HOT_PIXEL_K_MAD)).unwrap();
        assert!(mask[[0, 0]], "dead-in-sample-only must be flagged");
        assert!(mask[[0, 1]], "dead-in-OB-only must be flagged");
        assert!(mask[[2, 2]], "hot-in-OB-only must be flagged");
        assert!(!mask[[1, 2]], "low-count-alive must be kept");
        assert!(!mask[[1, 1]], "normal pixel must be kept");
        assert_eq!(mask.iter().filter(|&&m| m).count(), 3);

        // Deadness is spatial: sample and OB may have different TOF axes.
        let sample = Array3::from_elem((3, 2, 2), 1.0);
        let ob = Array3::from_elem((7, 2, 2), 1.0);
        let mask = detect_bad_pixels(&sample, Some(&ob), Some(HOT_PIXEL_K_MAD)).unwrap();
        assert!(mask.iter().all(|&m| !m), "ragged n_tof");

        let mut sample = Array3::from_elem((3, 3, 3), 100.0);
        for t in 0..3 {
            sample[[t, 1, 1]] = 65535.0;
            sample[[t, 0, 0]] = 0.0;
        }
        let dead_only = detect_bad_pixels(&sample, None, None).unwrap();
        assert!(dead_only[[0, 0]]);
        assert!(
            !dead_only[[1, 1]],
            "hot_k_mad = None must disable the hot screen"
        );
        let with_hot = detect_bad_pixels(&sample, None, Some(HOT_PIXEL_K_MAD)).unwrap();
        assert!(with_hot[[0, 0]]);
        assert!(with_hot[[1, 1]]);
    }

    #[test]
    fn test_detect_bad_pixels_rejects() {
        let ok = Array3::from_elem((2, 2, 2), 1.0);
        let empty = Array3::<f64>::zeros((0, 2, 2));
        let mut nan_sample = ok.clone();
        nan_sample[[0, 0, 1]] = f64::NAN;
        let mut inf_ob = ok.clone();
        inf_ob[[1, 0, 0]] = f64::NEG_INFINITY;
        let wide = Array3::from_elem((2, 2, 3), 1.0);
        type Case<'a> = (
            &'a str,
            &'a Array3<f64>,
            Option<&'a Array3<f64>>,
            Option<f64>,
            &'a str,
        );
        let cases: [Case<'_>; 9] = [
            ("spatial mismatch", &ok, Some(&wide), None, ""),
            ("hot_k_mad = 0", &ok, None, Some(0.0), ""),
            ("hot_k_mad = -1", &ok, None, Some(-1.0), ""),
            ("hot_k_mad = NaN", &ok, None, Some(f64::NAN), ""),
            ("hot_k_mad = Inf", &ok, None, Some(f64::INFINITY), ""),
            ("empty sample", &empty, None, None, "sample"),
            ("empty open beam", &ok, Some(&empty), None, "open_beam"),
            ("NaN in sample", &nan_sample, None, None, "sample"),
            ("-Inf in open beam", &ok, Some(&inf_ob), None, "open_beam"),
        ];
        for (label, sample, ob, k_mad, message) in cases {
            let err = detect_bad_pixels(sample, ob, k_mad).unwrap_err();
            match label {
                "spatial mismatch" => {
                    assert!(matches!(err, IoError::ShapeMismatch(_)), "{label}: {err:?}")
                }
                "NaN in sample" | "-Inf in open beam" => {}
                _ => assert!(
                    matches!(err, IoError::InvalidParameter(_)),
                    "{label}: {err:?}"
                ),
            }
            assert!(err.to_string().contains(message), "{label}: {err}");
        }
    }
}

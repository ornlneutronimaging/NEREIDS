//! Multi-frame TIFF stack loading for neutron imaging data.
//!
//! VENUS beamline data is typically stored as multi-frame TIFF files where each
//! frame corresponds to a time-of-flight (TOF) bin.  The result is a 3D array
//! with dimensions (n_tof, height, width).
//!
//! ## Supported formats
//! - Single multi-frame TIFF (all TOF bins in one file)
//! - Directory of single-frame TIFFs (one file per TOF bin, sorted by name)
//! - Chunked VENUS autoreduced folder: files named
//!   `<prefix>_<chunk>_<frame>.tif(f)` where the DAQ split one run into
//!   several chunks that each cover the full TOF frame range
//!
//! ## Chunked folders
//!
//! When *every* filename stem in the (extension- and pattern-filtered) folder
//! parses as `<prefix>_<chunk>_<frame>` with a single common prefix, the
//! folder is treated as chunked:
//! - one chunk → frames are ordered by *numeric* frame index (identical to
//!   lexicographic order for zero-padded names, and strictly better for
//!   unpadded ones where `_10` sorts before `_2` lexicographically);
//! - two or more chunks with identical frame-index sequences → chunks are
//!   summed element-wise by default (each chunk covers the same TOF bins, so
//!   the physical stack is the sum, not a concatenation).  Opt out with
//!   [`TiffFolderOptions::sum_chunks`]` = false` to get the legacy
//!   lexicographic concatenation (the flag only affects folders with two or
//!   more chunks — single-chunk folders always load in numeric frame
//!   order);
//! - ragged chunks (differing frame counts or frame sets) or duplicate
//!   (chunk, frame) pairs → dispatched on the summing flag.  On the default
//!   summing path ([`TiffFolderOptions::sum_chunks`]` = true`) they are a
//!   hard [`IoError::ChunkMismatch`] error, never a silent stack or partial
//!   sum (summing ragged chunks would corrupt counts).  With summing opted
//!   out ([`sum_chunks`](TiffFolderOptions::sum_chunks)` = false`) there is
//!   nothing to corrupt, so the documented legacy lexicographic
//!   concatenation loads even for inconsistent chunks, with the irregularity
//!   surfaced through [`TiffLoadInfo::chunk_inconsistent`].
//!
//! Folders with two or more distinct prefixes fall back to legacy
//! lexicographic stacking — summing across different prefixes would merge
//! different runs.  Use the `pattern` argument to select one run.
//!
//! *Mixed* folders — where at least one stem parses as
//! `<prefix>_<chunk>_<frame>` but others do not (a stray overview TIFF, a
//! misnamed frame) — also fall back to legacy lexicographic stacking, but
//! the fallback is counted: [`TiffLoadInfo::n_unrecognized_files`] reports
//! how many files disabled chunk detection and
//! [`TiffLoadInfo::unrecognized_examples`] names up to
//! [`MAX_UNRECOGNIZED_EXAMPLES`] of them, so consumers (the GUI provenance
//! log, the Python `UserWarning`) can surface that a chunked-looking run
//! folder was *not* chunk-loaded.  Remove the stray files or use `pattern`
//! to exclude them.
//!
//! ### One acquisition per folder
//!
//! The chunk heuristic assumes the folder holds **one acquisition** — the
//! VENUS autoreduce layout, where each run gets its own directory (verified
//! on VENUS output; the `<chunk>` field in real names is a
//! run-ish id, e.g. `..._ob_0_116_00000.tif`).  The heuristic cannot
//! distinguish same-prefix sibling *runs* co-located in one folder from DAQ
//! chunks of a single run: such siblings would be summed.  When a folder
//! may hold multiple runs, select one with `pattern` or pass
//! [`TiffFolderOptions::sum_chunks`]` = false`.
//!
//! ## Pixel-value policy
//!
//! Raw detector counts are non-negative by construction, so a negative or
//! non-finite pixel signals file corruption or a signed-type readout bug.
//! By default every loader rejects such values with
//! [`IoError::BadPixelValue`] ([`PixelValuePolicy::Reject`]).  Two escape
//! hatches exist:
//! - [`PixelValuePolicy::ClipToZero`] clamps negative values to `0.0`
//!   (counted in [`TiffLoadInfo::n_clipped_pixels`]); non-finite values
//!   still error, because clipping a NaN would invent data;
//! - [`PixelValuePolicy::Allow`] accepts all values unchanged — required for
//!   pre-normalized transmission stacks, where noise around zero can
//!   legitimately produce small negative values.
//!
//! For *corrupt readout pixels* in raw counts (e.g. a railed pixel stuck at
//! a signed sentinel), the right tool is a per-acquisition mask from
//! `nereids_io::pixels::detect_bad_pixels`, not a load-time clamp.
//!
//! ## Data types
//! - 16-bit unsigned integer (common for neutron detectors)
//! - 32-bit float (normalized data)

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use ndarray::{Array3, ArrayView2, s};
use tiff::decoder::Decoder;
use tiff::decoder::DecodingResult;

use crate::error::IoError;

/// Policy for negative or non-finite pixel values encountered during load.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PixelValuePolicy {
    /// Reject the load with [`IoError::BadPixelValue`] (default).  Raw
    /// detector counts are non-negative by construction, so a negative or
    /// non-finite pixel signals corruption that must be surfaced, not
    /// silently imported.
    #[default]
    Reject,
    /// Clamp negative values to `0.0`, counting them in
    /// [`TiffLoadInfo::n_clipped_pixels`].  Non-finite values still error —
    /// clipping a NaN would invent data.
    ClipToZero,
    /// Accept all values unchanged.  Needed for pre-normalized transmission
    /// stacks, where noise around zero legitimately produces small negative
    /// values.
    Allow,
}

/// Options controlling how a TIFF folder (or file) is loaded.
#[derive(Debug, Clone, Copy)]
pub struct TiffFolderOptions {
    /// Sum DAQ chunks element-wise when a chunked folder is detected
    /// (default `true`).  When `false`, a *multi-chunk* folder is loaded
    /// as the legacy lexicographic concatenation of all files.  The flag
    /// only affects folders with two or more chunks: single-chunk (and
    /// non-chunk-patterned) folders load identically either way —
    /// chunk-patterned names in numeric frame order, others
    /// lexicographically.
    ///
    /// The flag also decides how *inconsistent* chunks (ragged frame
    /// counts/sets or duplicate (chunk, frame) pairs) are handled.  With
    /// summing on (the default), inconsistency is a hard
    /// [`IoError::ChunkMismatch`] error — summing ragged chunks would
    /// silently corrupt counts.  With summing off, the legacy lexicographic
    /// concatenation loads even for inconsistent chunks (there is nothing to
    /// corrupt), and the irregularity is reported via
    /// [`TiffLoadInfo::chunk_inconsistent`], not raised — inspecting
    /// raw frames of a ragged folder is exactly when `sum_chunks = false` is
    /// reached for.
    pub sum_chunks: bool,
    /// Policy for negative / non-finite pixel values (default
    /// [`PixelValuePolicy::Reject`]).
    pub pixel_policy: PixelValuePolicy,
}

impl Default for TiffFolderOptions {
    fn default() -> Self {
        Self {
            sum_chunks: true,
            pixel_policy: PixelValuePolicy::default(),
        }
    }
}

/// Provenance metadata about a completed TIFF load.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TiffLoadInfo {
    /// Number of TIFF files read (1 for a single multi-frame file).
    pub n_files: usize,
    /// Number of DAQ chunks detected (0 when the folder does not follow the
    /// chunked `<prefix>_<chunk>_<frame>` naming convention).
    pub n_chunks: usize,
    /// Detected chunk identifiers, ascending (empty when `n_chunks == 0`).
    pub chunk_ids: Vec<u64>,
    /// Whether chunks were summed element-wise into a single stack.
    pub chunks_summed: bool,
    /// Number of negative pixels clamped to zero.  Only ever nonzero under
    /// [`PixelValuePolicy::ClipToZero`].
    pub n_clipped_pixels: usize,
    /// Number of files that did **not** parse as `<prefix>_<chunk>_<frame>`
    /// while at least one other file in the same folder did — a *mixed*
    /// folder, where the non-conforming files disabled chunk detection and
    /// forced the legacy lexicographic load.  `0` in every other path:
    /// single-file loads, fully chunk-patterned folders, folders where no
    /// file matches the convention (the normal `frame_0000.tif` world), and
    /// multi-prefix folders (every stem parses; a different, documented
    /// fallback).
    pub n_unrecognized_files: usize,
    /// Lexicographically-first filenames of the non-conforming files, capped
    /// at [`MAX_UNRECOGNIZED_EXAMPLES`] entries so the provenance stays
    /// message-sized.  Empty iff `n_unrecognized_files == 0`.
    pub unrecognized_examples: Vec<String>,
    /// Whether the folder's chunk-patterned files were internally
    /// inconsistent (ragged frame counts/sets or a duplicate (chunk, frame)
    /// pair) yet were still loaded, as the legacy lexicographic
    /// concatenation, because the caller opted out of summing
    /// ([`TiffFolderOptions::sum_chunks`]` = false`).  This is a distinct
    /// signal from [`n_unrecognized_files`](Self::n_unrecognized_files): the
    /// files *do* follow `<prefix>_<chunk>_<frame>`, they just do not agree
    /// on a common frame set.  Always `false` on the summing path — there the
    /// same inconsistency is a hard [`IoError::ChunkMismatch`] error, because
    /// summing ragged chunks would silently corrupt counts.
    pub chunk_inconsistent: bool,
}

/// Maximum number of offending filenames retained in
/// [`TiffLoadInfo::unrecognized_examples`] when a mixed folder disables
/// chunk detection (the count in [`TiffLoadInfo::n_unrecognized_files`] is
/// never capped).
pub const MAX_UNRECOGNIZED_EXAMPLES: usize = 3;

/// Apply the pixel-value policy to one decoded frame, in place.
///
/// Returns the number of pixels clamped to zero (only ever nonzero under
/// [`PixelValuePolicy::ClipToZero`]).  `frame` is the frame's position in
/// the stack being assembled, used only for error reporting.
fn enforce_pixel_policy(
    pixels: &mut [f64],
    policy: PixelValuePolicy,
    file: &Path,
    frame: usize,
) -> Result<usize, IoError> {
    match policy {
        PixelValuePolicy::Allow => Ok(0),
        PixelValuePolicy::Reject => {
            nereids_core::validation::first_non_finite_or_negative(pixels.iter().copied())
                .map_err(|(index, value)| IoError::BadPixelValue {
                    file: file.to_string_lossy().into_owned(),
                    frame,
                    index,
                    value,
                })?;
            Ok(0)
        }
        PixelValuePolicy::ClipToZero => {
            let mut clipped = 0usize;
            for (index, v) in pixels.iter_mut().enumerate() {
                // NaN bypasses `<`, so the finiteness check must come first
                // and cannot be folded into the comparison below.
                if !v.is_finite() {
                    return Err(IoError::BadPixelValue {
                        file: file.to_string_lossy().into_owned(),
                        frame,
                        index,
                        value: *v,
                    });
                }
                if *v < 0.0 {
                    *v = 0.0;
                    clipped += 1;
                }
            }
            Ok(clipped)
        }
    }
}

/// Load a multi-frame TIFF into a 3D array (n_frames, height, width).
///
/// Each TIFF frame becomes one slice along the first axis.
/// Data is converted to `f64` regardless of the source pixel type.
/// Negative or non-finite pixels are rejected (the default
/// [`PixelValuePolicy::Reject`]); use [`load_tiff_stack_with_options`] to
/// choose a different policy.
///
/// # Arguments
/// * `path` — Path to the multi-frame TIFF file.
///
/// # Returns
/// 3D array with shape (n_frames, height, width) and f64 values.
pub fn load_tiff_stack(path: &Path) -> Result<Array3<f64>, IoError> {
    load_tiff_stack_with_options(path, PixelValuePolicy::default()).map(|(arr, _)| arr)
}

/// Load a multi-frame TIFF with an explicit pixel-value policy, returning
/// provenance metadata.
///
/// Behaves like [`load_tiff_stack`], with the pixel-value policy applied to
/// every frame as it is decoded (see the [module docs](self)).
///
/// # Arguments
/// * `path`         — Path to the multi-frame TIFF file.
/// * `pixel_policy` — Policy for negative / non-finite pixel values.
///
/// # Returns
/// `(stack, info)` where `stack` has shape (n_frames, height, width).
pub fn load_tiff_stack_with_options(
    path: &Path,
    pixel_policy: PixelValuePolicy,
) -> Result<(Array3<f64>, TiffLoadInfo), IoError> {
    let file = std::fs::File::open(path)
        .map_err(|e| IoError::FileNotFound(path.to_string_lossy().into_owned(), e))?;
    let mut decoder = Decoder::new(file).map_err(|e| IoError::TiffDecode(format!("{}", e)))?;

    let mut frames: Vec<Vec<f64>> = Vec::new();
    let mut width = 0u32;
    let mut height = 0u32;
    let mut n_clipped_pixels = 0usize;

    loop {
        let (w, h) = decoder
            .dimensions()
            .map_err(|e| IoError::TiffDecode(format!("{}", e)))?;

        if frames.is_empty() {
            width = w;
            height = h;
        } else if w != width || h != height {
            return Err(IoError::DimensionMismatch {
                expected: (width, height),
                got: (w, h),
                frame: frames.len(),
            });
        }

        let data = decoder
            .read_image()
            .map_err(|e| IoError::TiffDecode(format!("{}", e)))?;

        let mut pixels = decode_to_f64(data)?;
        n_clipped_pixels += enforce_pixel_policy(&mut pixels, pixel_policy, path, frames.len())?;
        let expected_len = (width as usize) * (height as usize);
        if pixels.len() != expected_len {
            return Err(IoError::TiffDecode(format!(
                "Frame {} has {} pixels, expected {}",
                frames.len(),
                pixels.len(),
                expected_len
            )));
        }
        frames.push(pixels);

        if !decoder.more_images() {
            break;
        }
        decoder
            .next_image()
            .map_err(|e| IoError::TiffDecode(format!("{}", e)))?;
    }

    let n_frames = frames.len();
    if n_frames == 0 {
        return Err(IoError::TiffDecode("TIFF file contains no frames".into()));
    }

    // Flatten all frames into a single Vec and reshape to 3D
    let flat: Vec<f64> = frames.into_iter().flatten().collect();
    let arr = Array3::from_shape_vec((n_frames, height as usize, width as usize), flat)
        .map_err(|e| IoError::TiffDecode(format!("Shape error: {}", e)))?;
    Ok((
        arr,
        TiffLoadInfo {
            n_files: 1,
            n_chunks: 0,
            chunk_ids: Vec::new(),
            chunks_summed: false,
            n_clipped_pixels,
            n_unrecognized_files: 0,
            unrecognized_examples: Vec::new(),
            chunk_inconsistent: false,
        },
    ))
}

/// Load TIFF data from either a single multi-frame file or a directory.
///
/// Auto-detects based on whether `path` is a file or directory:
/// - File → [`load_tiff_stack`] (multi-frame TIFF)
/// - Directory → [`load_tiff_directory`] (one file per frame)
///
/// Directories are **not** loaded purely lexicographically: chunked VENUS
/// folders (`<prefix>_<chunk>_<frame>.tif`) are detected automatically,
/// ordered by numeric frame index, and chunks are summed element-wise
/// (the [`TiffFolderOptions`] defaults — see the [module docs](self)).
/// No provenance is returned; use [`load_tiff_auto_with_options`] to get
/// a [`TiffLoadInfo`] and to control chunk summing.
///
/// # Arguments
/// * `path` — Path to either a multi-frame TIFF file or a directory of TIFFs.
///
/// # Returns
/// 3D array with shape (n_frames, height, width) and f64 values.
pub fn load_tiff_auto(path: &Path) -> Result<Array3<f64>, IoError> {
    match std::fs::metadata(path) {
        Ok(meta) => {
            if meta.is_file() {
                load_tiff_stack(path)
            } else if meta.is_dir() {
                load_tiff_directory(path)
            } else {
                Err(IoError::FileNotFound(
                    path.to_string_lossy().into_owned(),
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        "path is neither a regular file nor a directory",
                    ),
                ))
            }
        }
        Err(e) => Err(IoError::FileNotFound(
            path.to_string_lossy().into_owned(),
            e,
        )),
    }
}

/// Load TIFF data from a file or directory, returning provenance metadata.
///
/// Auto-detects based on whether `path` is a file or directory, like
/// [`load_tiff_auto`], but additionally applies [`TiffFolderOptions`] (chunk
/// summing for directories) and reports what was done via [`TiffLoadInfo`].
///
/// # Arguments
/// * `path`    — Path to either a multi-frame TIFF file or a directory of TIFFs.
/// * `options` — Loading options (chunk summing).
///
/// # Returns
/// `(stack, info)` where `stack` has shape (n_frames, height, width).
pub fn load_tiff_auto_with_options(
    path: &Path,
    options: &TiffFolderOptions,
) -> Result<(Array3<f64>, TiffLoadInfo), IoError> {
    match std::fs::metadata(path) {
        Ok(meta) => {
            if meta.is_file() {
                load_tiff_stack_with_options(path, options.pixel_policy)
            } else if meta.is_dir() {
                load_tiff_folder_with_options(path, None, options)
            } else {
                Err(IoError::FileNotFound(
                    path.to_string_lossy().into_owned(),
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        "path is neither a regular file nor a directory",
                    ),
                ))
            }
        }
        Err(e) => Err(IoError::FileNotFound(
            path.to_string_lossy().into_owned(),
            e,
        )),
    }
}

/// Load a directory of single-frame TIFFs as a 3D stack.
///
/// Delegates to [`load_tiff_folder`] with default options: chunked VENUS
/// folders (`<prefix>_<chunk>_<frame>.tif`) are detected automatically,
/// ordered by numeric frame index, and chunks covering identical frame
/// ranges are **summed element-wise**.  Only folders *not* following the
/// chunk convention load in lexicographic filename order — name legacy
/// files with zero-padded indices (e.g., `frame_0001.tiff`,
/// `frame_0002.tiff`, ...).  No provenance is returned; use
/// [`load_tiff_folder_with_options`] to get a [`TiffLoadInfo`] and to
/// control chunk summing.
///
/// # Arguments
/// * `dir` — Path to the directory containing TIFF files.
///
/// # Returns
/// 3D array with shape (n_frames, height, width) and f64 values.
pub fn load_tiff_directory(dir: &Path) -> Result<Array3<f64>, IoError> {
    load_tiff_folder(dir, None).map_err(|e| match e {
        // Preserve the original error message for backward compatibility.
        IoError::NoMatchingFiles { .. } => {
            IoError::TiffDecode("No TIFF files found in directory".into())
        }
        other => other,
    })
}

/// Load a directory of TIFFs matching a glob pattern as a 3D stack.
///
/// Applies the default [`TiffFolderOptions`]: chunked VENUS folders
/// (`<prefix>_<chunk>_<frame>.tif`) are detected automatically, ordered by
/// numeric frame index, and chunks covering identical frame ranges are
/// **summed element-wise**.  Only folders *not* following the chunk
/// convention load in lexicographic filename order — name legacy files
/// with zero-padded indices (e.g., `frame_0001.tif`, `frame_0002.tif`,
/// ...).  No provenance is returned; use
/// [`load_tiff_folder_with_options`] to get a [`TiffLoadInfo`] and to
/// control chunk summing.
///
/// Only files with `.tif` or `.tiff` extensions (case-insensitive) are considered.
/// When `pattern` is `None`, all such files are loaded.  When `Some`, the pattern
/// is additionally matched against each filename (not the full path) and supports
/// `*` (matches any sequence of characters) and `?` (matches a single character).
/// Examples: `"*.tif"`, `"frame_*.tiff"`, `"scan_*"` (the extension guard still
/// applies, so non-TIFF files are never decoded).
///
/// # Arguments
/// * `dir`     — Path to the directory containing TIFF files.
/// * `pattern` — Optional glob pattern to filter filenames.
///
/// # Returns
/// 3D array with shape (n_files, height, width) and f64 values.
///
/// # Errors
/// * [`IoError::FileNotFound`] if `dir` does not exist.
/// * [`IoError::NotADirectory`] if `dir` exists but is not a directory.
/// * [`IoError::NoMatchingFiles`] if no files match the pattern.
/// * [`IoError::DimensionMismatch`] if frames have inconsistent dimensions.
/// * [`IoError::ChunkMismatch`] if a chunked folder is internally
///   inconsistent *and* chunk summing is enabled (the default); with
///   `sum_chunks = false` the inconsistency is reported via
///   [`TiffLoadInfo::chunk_inconsistent`], not raised.
pub fn load_tiff_folder(dir: &Path, pattern: Option<&str>) -> Result<Array3<f64>, IoError> {
    load_tiff_folder_with_options(dir, pattern, &TiffFolderOptions::default()).map(|(arr, _)| arr)
}

/// Load a directory of TIFFs matching a glob pattern, returning provenance
/// metadata.
///
/// Behaves like [`load_tiff_folder`] (same extension guard and glob pattern
/// semantics), with two additions:
/// - chunked-folder detection and element-wise chunk summing (see the
///   [module docs](self) and [`TiffFolderOptions::sum_chunks`]);
/// - a [`TiffLoadInfo`] report of what was loaded.
///
/// # Arguments
/// * `dir`     — Path to the directory containing TIFF files.
/// * `pattern` — Optional glob pattern to filter filenames.
/// * `options` — Loading options (chunk summing).
///
/// # Returns
/// `(stack, info)` where `stack` has shape (n_frames, height, width).
///
/// # Errors
/// * [`IoError::FileNotFound`] if `dir` does not exist.
/// * [`IoError::NotADirectory`] if `dir` exists but is not a directory.
/// * [`IoError::NoMatchingFiles`] if no files match the pattern.
/// * [`IoError::DimensionMismatch`] if frames have inconsistent dimensions.
/// * [`IoError::ChunkMismatch`] if a chunked folder is internally
///   inconsistent (ragged chunks or duplicate (chunk, frame) pairs) *and*
///   `options.sum_chunks` is `true`.  With `sum_chunks = false` the same
///   inconsistency is not raised: the files load as the legacy lexicographic
///   concatenation and [`TiffLoadInfo::chunk_inconsistent`] is set.
pub fn load_tiff_folder_with_options(
    dir: &Path,
    pattern: Option<&str>,
    options: &TiffFolderOptions,
) -> Result<(Array3<f64>, TiffLoadInfo), IoError> {
    // One `metadata` probe keeps the real io::Error kind: only a genuine NotFound
    // becomes Python FileNotFoundError; exists()/is_dir() would mislabel EACCES.
    match std::fs::metadata(dir) {
        Ok(meta) if meta.is_dir() => {}
        Ok(_) => return Err(IoError::NotADirectory(dir.to_string_lossy().into_owned())),
        Err(e) => return Err(IoError::FileNotFound(dir.to_string_lossy().into_owned(), e)),
    }

    // Per-entry read errors propagate; dropping them could give incomplete stacks.
    let entries: Vec<_> = std::fs::read_dir(dir)
        .map_err(|e| IoError::FileNotFound(dir.to_string_lossy().into_owned(), e))?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| IoError::FileNotFound(dir.to_string_lossy().into_owned(), e))?;

    let mut paths: Vec<_> = entries
        .iter()
        .filter_map(|entry| {
            // Compute path once to avoid repeated PathBuf allocations.
            let p = entry.path();
            // Use path().is_file() which follows symlinks, unlike file_type().is_file()
            if !p.is_file() {
                return None;
            }
            let is_tiff = p
                .extension()
                .and_then(|ext| ext.to_str())
                .map(|ext| matches!(ext.to_lowercase().as_str(), "tif" | "tiff"))
                .unwrap_or(false);
            if !is_tiff {
                return None;
            }
            if let Some(pat) = pattern {
                let matches = entry
                    .file_name()
                    .to_str()
                    .map(|name| glob_match(pat, name))
                    .unwrap_or(false);
                if !matches {
                    return None;
                }
            }
            Some(p)
        })
        .collect();

    if paths.is_empty() {
        return Err(IoError::NoMatchingFiles {
            directory: dir.to_string_lossy().into_owned(),
            pattern: pattern.unwrap_or("*.tif / *.tiff").to_string(),
        });
    }

    let n_files = paths.len();
    let mut n_clipped_pixels = 0usize;

    match detect_chunk_layout(dir, &paths, options.sum_chunks)? {
        ChunkLayout::Legacy {
            n_unrecognized_files,
            unrecognized_examples,
        } => {
            paths.sort();
            let arr = load_frames_from_paths(&paths, options.pixel_policy, &mut n_clipped_pixels)?;
            Ok((
                arr,
                TiffLoadInfo {
                    n_files,
                    n_chunks: 0,
                    chunk_ids: Vec::new(),
                    chunks_summed: false,
                    n_clipped_pixels,
                    n_unrecognized_files,
                    unrecognized_examples,
                    chunk_inconsistent: false,
                },
            ))
        }
        ChunkLayout::InconsistentChunks { chunk_ids } => {
            // Only with `sum_chunks == false`: load the lexicographic concatenation
            // of all files and report the chunk ids through `chunk_inconsistent`.
            let n_chunks = chunk_ids.len();
            paths.sort();
            let arr = load_frames_from_paths(&paths, options.pixel_policy, &mut n_clipped_pixels)?;
            Ok((
                arr,
                TiffLoadInfo {
                    n_files,
                    n_chunks,
                    chunk_ids,
                    chunks_summed: false,
                    n_clipped_pixels,
                    n_unrecognized_files: 0,
                    unrecognized_examples: Vec::new(),
                    chunk_inconsistent: true,
                },
            ))
        }
        ChunkLayout::Chunked(chunks) => {
            let chunk_ids: Vec<u64> = chunks.keys().copied().collect();
            let n_chunks = chunks.len();
            if n_chunks == 1 || options.sum_chunks {
                // Single chunk loads in ascending numeric frame order (a
                // strict improvement over lexicographic order for unpadded
                // frame numbers); multiple chunks additionally sum
                // element-wise across chunks.
                let arr =
                    load_chunked_sum(dir, &chunks, options.pixel_policy, &mut n_clipped_pixels)?;
                Ok((
                    arr,
                    TiffLoadInfo {
                        n_files,
                        n_chunks,
                        chunk_ids,
                        chunks_summed: n_chunks > 1,
                        n_clipped_pixels,
                        n_unrecognized_files: 0,
                        unrecognized_examples: Vec::new(),
                        chunk_inconsistent: false,
                    },
                ))
            } else {
                // Chunk summing opted out (only reachable with >= 2 chunks):
                // legacy lexicographic concatenation of every matching file
                // (chunk structure is still reported in the info).
                paths.sort();
                let arr =
                    load_frames_from_paths(&paths, options.pixel_policy, &mut n_clipped_pixels)?;
                Ok((
                    arr,
                    TiffLoadInfo {
                        n_files,
                        n_chunks,
                        chunk_ids,
                        chunks_summed: false,
                        n_clipped_pixels,
                        n_unrecognized_files: 0,
                        unrecognized_examples: Vec::new(),
                        chunk_inconsistent: false,
                    },
                ))
            }
        }
    }
}

/// Detected layout of a TIFF folder's (filtered) file list.
enum ChunkLayout {
    /// Not a chunked folder — load in lexicographic filename order.
    /// The fields are nonzero/non-empty only for *mixed* folders (some
    /// stems parsed as `<prefix>_<chunk>_<frame>` but others did not),
    /// where the non-conforming files disabled chunk detection; see
    /// [`TiffLoadInfo::n_unrecognized_files`].
    Legacy {
        n_unrecognized_files: usize,
        unrecognized_examples: Vec<String>,
    },
    /// Chunk-conforming filenames that are internally inconsistent — ragged
    /// frame counts/sets or a duplicate (chunk, frame) pair.  Produced *only*
    /// when `sum_chunks` is `false`: with summing requested the identical
    /// inconsistency is a hard [`IoError::ChunkMismatch`] (summing ragged
    /// chunks would silently corrupt counts).  The caller loads these files
    /// as the legacy lexicographic concatenation and records the irregularity
    /// in [`TiffLoadInfo::chunk_inconsistent`]; the detected chunk ids are
    /// carried so the provenance can still name them.
    InconsistentChunks { chunk_ids: Vec<u64> },
    /// Chunked folder: chunk id → frames as `(frame index, path)`, with
    /// chunk ids ascending (BTreeMap) and frames sorted ascending by index.
    /// Every chunk is validated to cover the identical frame-index sequence.
    Chunked(BTreeMap<u64, Vec<(u64, PathBuf)>>),
}

/// Parse a numeric filename field: non-empty, all ASCII digits, within `u64`
/// range.  Overflow (or any non-digit) yields `None` so the caller falls back
/// to legacy lexicographic loading.
fn parse_ascii_digits(s: &str) -> Option<u64> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    s.parse::<u64>().ok()
}

/// Parse a filename stem of the chunked form `<prefix>_<chunk>_<frame>`.
///
/// Splits from the right (the prefix itself may contain underscores), and
/// requires both numeric fields to be non-empty ASCII digit runs.  Returns
/// `None` when the stem does not follow the convention.
fn parse_chunked_stem(stem: &str) -> Option<(&str, u64, u64)> {
    let (rest, frame_str) = stem.rsplit_once('_')?;
    let (prefix, chunk_str) = rest.rsplit_once('_')?;
    let frame = parse_ascii_digits(frame_str)?;
    let chunk = parse_ascii_digits(chunk_str)?;
    Some((prefix, chunk, frame))
}

/// Classify a filtered file list as legacy or chunked.
///
/// Legacy fallbacks (no error): any stem that does not parse as
/// `<prefix>_<chunk>_<frame>` (including non-UTF-8 stems), or two or more
/// distinct prefixes (summing across prefixes would merge different runs;
/// use `pattern` to select one).  *Mixed* folders — at least one stem
/// parsed but others did not — still fall back (a hand-assembled folder is
/// legitimate) but are counted in the returned
/// [`ChunkLayout::Legacy`] fields so every consumer can surface that a
/// stray file disabled chunk detection; all-non-conforming folders (the
/// normal `frame_0000.tif` world) report a count of 0.
///
/// Internally *inconsistent* chunks — duplicate (chunk, frame) pairs (e.g.
/// the same stem with both `.tif` and `.tiff` extensions, or `_764_`
/// alongside `_0764_`) or ragged chunks (differing frame counts or frame
/// sets) — are dispatched on `sum_chunks`:
/// - `sum_chunks == true` (the default summing path): a hard
///   [`IoError::ChunkMismatch`] error, because summing ragged chunks would
///   silently corrupt counts in the missing frames.  This guard is airtight
///   — the only path that ever *sums* rejects inconsistency before a single
///   frame is added.
/// - `sum_chunks == false` (the opt-out): [`ChunkLayout::InconsistentChunks`]
///   (no error).  Nothing is summed, so nothing can be corrupted;
///   the caller loads the documented legacy lexicographic concatenation and
///   flags [`TiffLoadInfo::chunk_inconsistent`].
///
/// Chunk ids need *not* be consecutive — a dropped middle chunk is still the
/// same run.
fn detect_chunk_layout(
    dir: &Path,
    paths: &[PathBuf],
    sum_chunks: bool,
) -> Result<ChunkLayout, IoError> {
    let mut parsed: Vec<(&str, u64, u64, &PathBuf)> = Vec::with_capacity(paths.len());
    let mut unrecognized: Vec<String> = Vec::new();
    for path in paths {
        // Non-UTF-8 stems cannot follow the ASCII naming convention, so
        // they count as non-conforming like any other unparseable stem
        // (displayed lossily in the examples).
        match path
            .file_stem()
            .and_then(|s| s.to_str())
            .and_then(parse_chunked_stem)
        {
            Some((prefix, chunk, frame)) => parsed.push((prefix, chunk, frame, path)),
            None => unrecognized.push(
                path.file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| path.to_string_lossy().into_owned()),
            ),
        }
    }

    if parsed.is_empty() || !unrecognized.is_empty() {
        // Mixed folders must be loud: one stray overview TIFF would otherwise
        // bring back the doubled-stack load with n_chunks = 0.
        let (n_unrecognized_files, unrecognized_examples) = if parsed.is_empty() {
            (0, Vec::new())
        } else {
            let n = unrecognized.len();
            // Sort for deterministic examples (read_dir order is arbitrary).
            unrecognized.sort();
            unrecognized.truncate(MAX_UNRECOGNIZED_EXAMPLES);
            (n, unrecognized)
        };
        return Ok(ChunkLayout::Legacy {
            n_unrecognized_files,
            unrecognized_examples,
        });
    }

    let first_prefix = parsed[0].0;
    if parsed.iter().any(|(prefix, ..)| *prefix != first_prefix) {
        // Every stem parsed but prefixes differ — a multi-run folder, the
        // documented legacy fallback, not a stray-file situation: count 0.
        return Ok(ChunkLayout::Legacy {
            n_unrecognized_files: 0,
            unrecognized_examples: Vec::new(),
        });
    }

    let mut chunks: BTreeMap<u64, Vec<(u64, PathBuf)>> = BTreeMap::new();
    for (_, chunk, frame, path) in parsed {
        chunks.entry(chunk).or_default().push((frame, path.clone()));
    }

    // One consistency check; the caller decides whether a failure is fatal
    // (summing) or a soft fall-back (opt-out).
    match validate_chunk_consistency(&mut chunks) {
        Ok(()) => Ok(ChunkLayout::Chunked(chunks)),
        Err(details) if sum_chunks => Err(IoError::ChunkMismatch {
            directory: dir.to_string_lossy().into_owned(),
            details,
        }),
        Err(_) => Ok(ChunkLayout::InconsistentChunks {
            chunk_ids: chunks.keys().copied().collect(),
        }),
    }
}

/// Validate a parsed chunk map for internal consistency, sorting each
/// chunk's frames by numeric index in place (needed both here and by
/// [`load_chunked_sum`]).
///
/// Returns `Ok(())` when every chunk covers the identical frame-index
/// sequence with no duplicate (chunk, frame) pair, or `Err(details)`
/// describing the first inconsistency found (a duplicate frame within a
/// chunk, differing per-chunk frame counts, or differing frame sets).  The
/// caller maps `details` onto either a hard [`IoError::ChunkMismatch`] (the
/// summing path — summing ragged chunks would silently corrupt counts) or a
/// [`ChunkLayout::InconsistentChunks`] soft fall-back (`sum_chunks = false`,
/// nothing to corrupt).
fn validate_chunk_consistency(
    chunks: &mut BTreeMap<u64, Vec<(u64, PathBuf)>>,
) -> Result<(), String> {
    // Sort each chunk's frames by numeric index and reject duplicates.
    for (chunk_id, frames) in chunks.iter_mut() {
        frames.sort_by_key(|(frame, _)| *frame);
        if let Some(pair) = frames.windows(2).find(|pair| pair[0].0 == pair[1].0) {
            return Err(format!(
                "duplicate frame {} in chunk {}: '{}' and '{}'",
                pair[0].0,
                chunk_id,
                pair[0].1.display(),
                pair[1].1.display(),
            ));
        }
    }

    // Every chunk must cover the identical frame-index sequence.
    let mut iter = chunks.iter();
    let (first_id, first_frames) = iter.next().expect("chunks is non-empty");
    for (chunk_id, frames) in iter {
        if frames.len() != first_frames.len() {
            return Err(format!(
                "chunk {} has {} frames but chunk {} has {} frames",
                first_id,
                first_frames.len(),
                chunk_id,
                frames.len(),
            ));
        }
        if let Some((a, b)) = first_frames
            .iter()
            .zip(frames.iter())
            .find(|(a, b)| a.0 != b.0)
        {
            return Err(format!(
                "chunks {} and {} cover different frame indices: first difference {} vs {}",
                first_id, chunk_id, a.0, b.0,
            ));
        }
    }

    Ok(())
}

/// Load a validated chunked layout: first chunk becomes the stack, remaining
/// chunks are decoded frame-by-frame and added element-wise.
///
/// Peak memory is one full stack plus one frame's decode buffers: the first
/// chunk is decoded straight into its preallocated stack (see
/// [`load_frames_from_paths`]) and every later chunk is added one frame at
/// a time.  VENUS stacks run to several GB, so materialising every chunk
/// (or a transient second copy of one chunk's stack) is not an option.
fn load_chunked_sum(
    dir: &Path,
    chunks: &BTreeMap<u64, Vec<(u64, PathBuf)>>,
    pixel_policy: PixelValuePolicy,
    n_clipped_pixels: &mut usize,
) -> Result<Array3<f64>, IoError> {
    let mut iter = chunks.iter();
    let (&first_id, first) = iter.next().expect("detect_chunk_layout yields >= 1 chunk");
    let first_paths: Vec<PathBuf> = first.iter().map(|(_, path)| path.clone()).collect();
    let mut acc = load_frames_from_paths(&first_paths, pixel_policy, n_clipped_pixels)?;
    let (_, height, width) = acc.dim();

    // Every multi-chunk VENUS folder seen is a duplicate write of one exposure; an FNV-1a
    // hash of the f64 bits (O(1) memory) refuses a chunk equal to any earlier one.
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    let fnv_step = |h: u64, bits: u64| (h ^ bits).wrapping_mul(FNV_PRIME);

    // Single-chunk folders (the dominant real case) never enter the loop, so
    // skip the full hash pass over the multi-GB first chunk entirely.
    let multi_chunk = chunks.len() > 1;
    let mut seen_hashes: Vec<(u64, u64)> = Vec::new(); // (chunk_id, hash)
    if multi_chunk {
        let first_hash = acc
            .iter()
            .fold(FNV_OFFSET, |h, &v| fnv_step(h, v.to_bits()));
        seen_hashes.push((first_id, first_hash));
    }

    for (&chunk_id, frames) in iter {
        let mut chunk_hash = FNV_OFFSET;
        for (i, (_, path)) in frames.iter().enumerate() {
            let (pixels, w, h) = read_single_frame(path, i, pixel_policy, n_clipped_pixels)?;
            if w as usize != width || h as usize != height {
                return Err(IoError::DimensionMismatch {
                    expected: (width as u32, height as u32),
                    got: (w, h),
                    frame: i,
                });
            }
            // Fold in the SAME element order as `acc.iter()` (row-major
            // frame,y,x) so identical content yields identical hashes.
            for &p in &pixels {
                chunk_hash = fnv_step(chunk_hash, p.to_bits());
            }
            let mut slice = acc.slice_mut(s![i, .., ..]);
            for (dst, src) in slice.iter_mut().zip(pixels.iter()) {
                *dst += src;
            }
        }
        if let Some(&(dup_of, _)) = seen_hashes.iter().find(|&&(_, h)| h == chunk_hash) {
            return Err(IoError::ChunkMismatch {
                directory: dir.to_string_lossy().into_owned(),
                details: format!(
                    "DAQ chunk {chunk_id} has an identical content fingerprint to chunk \
                     {dup_of} (FNV-1a hash over all pixel bits) — almost certainly a \
                     duplicate write of the same exposure, not a distinct DAQ segment. \
                     Summing them (default sum_chunks=true) would double every count \
                     (and inflate proton-charge normalisation by the chunk multiplicity). \
                     Pass sum_chunks=false to load all frames without summing (issue #653)."
                ),
            });
        }
        seen_hashes.push((chunk_id, chunk_hash));
    }

    Ok(acc)
}

/// Shared helper: load a sorted slice of single-frame TIFF paths into a 3D array.
///
/// Each file must contain exactly one frame.  Dimensions are checked for
/// consistency across all files and pixel counts are validated against the
/// reported image dimensions.  The stack is preallocated once the first
/// frame reveals the dimensions and every frame is copied straight into
/// its slice, so peak memory is the full stack plus one frame's decode
/// buffers — never a transient second copy of the stack.
fn load_frames_from_paths(
    paths: &[std::path::PathBuf],
    pixel_policy: PixelValuePolicy,
    n_clipped_pixels: &mut usize,
) -> Result<Array3<f64>, IoError> {
    debug_assert!(
        !paths.is_empty(),
        "load_frames_from_paths called with empty paths"
    );
    let mut width = 0u32;
    let mut height = 0u32;
    // Placeholder until the first frame reveals the dimensions (returned
    // as-is only in the release-mode empty-input case the debug_assert
    // above rules out in tests).
    let mut arr = Array3::<f64>::zeros((0, 0, 0));

    for (i, path) in paths.iter().enumerate() {
        let (pixels, w, h) = read_single_frame(path, i, pixel_policy, n_clipped_pixels)?;

        if i == 0 {
            width = w;
            height = h;
            arr = Array3::zeros((paths.len(), h as usize, w as usize));
        } else if w != width || h != height {
            return Err(IoError::DimensionMismatch {
                expected: (width, height),
                got: (w, h),
                frame: i,
            });
        }

        // read_single_frame validated pixels.len() == w × h, so this shape
        // check cannot fail in practice; it is mapped, not unwrapped.
        let view = ArrayView2::from_shape((h as usize, w as usize), &pixels)
            .map_err(|e| IoError::TiffDecode(format!("Shape error: {}", e)))?;
        arr.slice_mut(s![i, .., ..]).assign(&view);
    }

    Ok(arr)
}

/// Decode one single-frame TIFF file to `(pixels, width, height)`.
///
/// Rejects files containing more than one frame — each file in a directory is
/// expected to contain exactly one frame; use [`load_tiff_stack`] for
/// multi-frame TIFFs.  The pixel count is validated against the reported
/// image dimensions and the pixel-value policy is enforced (clipped pixels
/// accumulate into `n_clipped_pixels`).  `frame_label` is the frame's
/// position in the stack being assembled, used only for error messages.
fn read_single_frame(
    path: &Path,
    frame_label: usize,
    pixel_policy: PixelValuePolicy,
    n_clipped_pixels: &mut usize,
) -> Result<(Vec<f64>, u32, u32), IoError> {
    let file = std::fs::File::open(path)
        .map_err(|e| IoError::FileNotFound(path.to_string_lossy().into_owned(), e))?;
    let mut decoder = Decoder::new(file).map_err(|e| IoError::TiffDecode(format!("{}", e)))?;

    let (w, h) = decoder
        .dimensions()
        .map_err(|e| IoError::TiffDecode(format!("{}", e)))?;

    let data = decoder
        .read_image()
        .map_err(|e| IoError::TiffDecode(format!("{}", e)))?;

    // Reject multi-frame TIFFs in folder loading mode — each file
    // in a directory is expected to contain exactly one frame.
    // Use load_tiff_stack() for multi-frame TIFFs.
    if decoder.more_images() {
        return Err(IoError::InvalidParameter(format!(
            "File '{}' contains multiple frames; use load_tiff_stack() for multi-frame TIFFs",
            path.display()
        )));
    }

    let mut pixels = decode_to_f64(data)?;
    *n_clipped_pixels += enforce_pixel_policy(&mut pixels, pixel_policy, path, frame_label)?;
    let expected_len = (w as usize) * (h as usize);
    if pixels.len() != expected_len {
        return Err(IoError::TiffDecode(format!(
            "Frame {} has {} pixels, expected {}",
            frame_label,
            pixels.len(),
            expected_len
        )));
    }
    Ok((pixels, w, h))
}

/// Simple glob pattern matching against a filename.
///
/// Supports `*` (matches zero or more characters) and `?` (matches exactly one
/// Unicode character).  The match is case-insensitive to handle mixed-case
/// extensions (`.TIF`, `.Tiff`, etc.).
///
/// Uses an iterative two-pointer algorithm (O(p*n) worst case) to avoid
/// exponential blowup on pathological patterns like `*a*a*a*b`.
fn glob_match(pattern: &str, name: &str) -> bool {
    let p: Vec<char> = pattern.to_lowercase().chars().collect();
    let n: Vec<char> = name.to_lowercase().chars().collect();

    let (mut pi, mut ni) = (0usize, 0usize);
    // Saved backtrack positions when we encounter a '*'.
    let (mut star_pi, mut star_ni) = (None::<usize>, 0usize);

    while ni < n.len() {
        if pi < p.len() && p[pi] == '*' {
            // Record the star position and current name index for backtracking.
            star_pi = Some(pi);
            star_ni = ni;
            pi += 1; // Try matching '*' with zero characters first.
        } else if pi < p.len() && (p[pi] == '?' || p[pi] == n[ni]) {
            pi += 1;
            ni += 1;
        } else if let Some(sp) = star_pi {
            // Mismatch — backtrack: let the last '*' consume one more character.
            star_ni += 1;
            ni = star_ni;
            pi = sp + 1;
        } else {
            return false;
        }
    }

    // Consume any trailing '*' characters in the pattern.
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }

    pi == p.len()
}

/// Convert TIFF decoded data to f64 values.
fn decode_to_f64(data: DecodingResult) -> Result<Vec<f64>, IoError> {
    match data {
        DecodingResult::U8(v) => Ok(v.into_iter().map(|x| x as f64).collect()),
        DecodingResult::U16(v) => Ok(v.into_iter().map(|x| x as f64).collect()),
        DecodingResult::U32(v) => Ok(v.into_iter().map(|x| x as f64).collect()),
        DecodingResult::U64(v) => Ok(v.into_iter().map(|x| x as f64).collect()),
        DecodingResult::F32(v) => Ok(v.into_iter().map(|x| x as f64).collect()),
        DecodingResult::F64(v) => Ok(v),
        DecodingResult::I8(v) => Ok(v.into_iter().map(|x| x as f64).collect()),
        DecodingResult::I16(v) => Ok(v.into_iter().map(|x| x as f64).collect()),
        DecodingResult::I32(v) => Ok(v.into_iter().map(|x| x as f64).collect()),
        DecodingResult::I64(v) => Ok(v.into_iter().map(|x| x as f64).collect()),
        DecodingResult::F16(v) => Ok(v.into_iter().map(f64::from).collect()),
    }
}

/// Metadata about a loaded TIFF stack.
#[derive(Debug, Clone)]
pub struct TiffStackInfo {
    /// Number of TOF frames.
    pub n_frames: usize,
    /// Image height in pixels.
    pub height: usize,
    /// Image width in pixels.
    pub width: usize,
}

impl TiffStackInfo {
    /// Extract info from a loaded 3D array.
    pub fn from_array(arr: &Array3<f64>) -> Self {
        let shape = arr.shape();
        Self {
            n_frames: shape[0],
            height: shape[1],
            width: shape[2],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tiff::encoder::TiffEncoder;

    /// Create a minimal multi-frame TIFF for testing.
    fn write_test_tiff(path: &Path, frames: &[Vec<u16>], width: u32, height: u32) {
        let file = std::fs::File::create(path).unwrap();
        let mut encoder = TiffEncoder::new(file).unwrap();
        for frame in frames {
            encoder
                .write_image::<tiff::encoder::colortype::Gray16>(width, height, frame)
                .unwrap();
        }
    }

    /// Write `frame_0000.tif` .. with 2x2 pixels valued `(i + 1) * 10 + pixel`.
    fn write_frames(dir: &Path, prefix: &str, ext: &str, n: u16) {
        for i in 0..n {
            let path = dir.join(format!("{prefix}_{i:04}.{ext}"));
            let data: Vec<u16> = (0..4).map(|j| (i + 1) * 10 + j).collect();
            write_test_tiff(&path, &[data], 2, 2);
        }
    }

    /// Write a chunked-run test folder: `<prefix>_<chunk>_<frame>.tif` files
    /// with 2x2 pixels valued `base + frame*10 + pixel` so per-element sums
    /// are easy to assert.
    fn write_chunk_files(dir: &Path, prefix: &str, chunk: u64, base: u16, frames: &[u64]) {
        for &f in frames {
            let path = dir.join(format!("{}_{}_{:04}.tif", prefix, chunk, f));
            let data: Vec<u16> = (0..4).map(|j| base + (f as u16) * 10 + j).collect();
            write_test_tiff(&path, &[data], 2, 2);
        }
    }

    /// Create a signed-16-bit TIFF (native GrayI16 encoding) for pixel-value
    /// policy tests — a railed/corrupt readout pixel shows up as a negative
    /// signed sentinel such as -32554.
    fn write_test_tiff_i16(path: &Path, frames: &[Vec<i16>], width: u32, height: u32) {
        let file = std::fs::File::create(path).unwrap();
        let mut encoder = TiffEncoder::new(file).unwrap();
        for frame in frames {
            encoder
                .write_image::<tiff::encoder::colortype::GrayI16>(width, height, frame)
                .unwrap();
        }
    }

    /// Create a 32-bit float TIFF (native Gray32Float encoding) so NaN and
    /// negative float pixels can be synthesized directly.
    fn write_test_tiff_f32(path: &Path, frames: &[Vec<f32>], width: u32, height: u32) {
        let file = std::fs::File::create(path).unwrap();
        let mut encoder = TiffEncoder::new(file).unwrap();
        for frame in frames {
            encoder
                .write_image::<tiff::encoder::colortype::Gray32Float>(width, height, frame)
                .unwrap();
        }
    }

    /// The corrupt-readout sentinel used across the pixel-policy tests.
    const BAD_I16: i16 = -32554;

    fn info(
        n_files: usize,
        n_chunks: usize,
        chunk_ids: &[u64],
        chunks_summed: bool,
        unrecognized_examples: &[&str],
        n_unrecognized_files: usize,
        chunk_inconsistent: bool,
    ) -> TiffLoadInfo {
        TiffLoadInfo {
            n_files,
            n_chunks,
            chunk_ids: chunk_ids.to_vec(),
            chunks_summed,
            n_clipped_pixels: 0,
            n_unrecognized_files,
            unrecognized_examples: unrecognized_examples
                .iter()
                .map(|s| s.to_string())
                .collect(),
            chunk_inconsistent,
        }
    }

    #[test]
    fn test_load_tiff_stack_row_major_frames() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.tiff");
        // 3x2 image, single frame, values 1-6
        write_test_tiff(&path, &[vec![1, 2, 3, 4, 5, 6]], 3, 2);
        let arr = load_tiff_stack(&path).unwrap();
        assert_eq!(arr.shape(), &[1, 2, 3]);
        assert_eq!(arr[[0, 0, 0]], 1.0);
        assert_eq!(arr[[0, 0, 2]], 3.0);
        assert_eq!(arr[[0, 1, 0]], 4.0);
        assert_eq!(arr[[0, 1, 2]], 6.0);

        let path = dir.path().join("multi.tiff");
        let frames = [
            vec![10, 20, 30, 40],
            vec![50, 60, 70, 80],
            vec![90, 100, 110, 120],
        ];
        write_test_tiff(&path, &frames, 2, 2);
        let arr = load_tiff_stack(&path).unwrap();
        assert_eq!(arr.shape(), &[3, 2, 2]);
        assert_eq!(arr[[0, 0, 0]], 10.0);
        assert_eq!(arr[[0, 1, 1]], 40.0);
        assert_eq!(arr[[2, 0, 0]], 90.0);
        assert_eq!(arr[[2, 1, 1]], 120.0);
    }

    #[test]
    fn test_load_tiff_directory() {
        let dir = tempfile::tempdir().unwrap();
        write_frames(dir.path(), "frame", "tiff", 3);
        let arr = load_tiff_directory(dir.path()).unwrap();
        assert_eq!(arr.shape(), &[3, 2, 2]);
        assert_eq!(arr[[0, 0, 0]], 10.0);
        assert_eq!(arr[[2, 0, 0]], 30.0);
        assert_eq!(arr[[2, 1, 1]], 33.0);
    }

    #[test]
    fn test_load_tiff_folder_selects_files() {
        type Setup = fn(&Path);
        type Case<'a> = (&'a str, Setup, Option<&'a str>, [usize; 3], f64);
        let cases: [Case<'_>; 4] = [
            (
                ".tif and .tiff without a pattern; .tif.bak ignored",
                |dir| {
                    write_frames(dir, "frame", "tif", 2);
                    write_test_tiff(&dir.join("frame_0002.tiff"), &[vec![30, 31, 32, 33]], 2, 2);
                    std::fs::write(dir.join("frame_0001.tif.bak"), b"not a tiff").unwrap();
                },
                None,
                [3, 2, 2],
                10.0,
            ),
            (
                "*.tif",
                |dir| write_frames(dir, "frame", "tif", 3),
                Some("*.tif"),
                [3, 2, 2],
                10.0,
            ),
            (
                "scan_*.tif skips other_0001.tif",
                |dir| {
                    write_frames(dir, "scan", "tif", 2);
                    write_test_tiff(&dir.join("other_0001.tif"), &[vec![99, 99, 99, 99]], 2, 2);
                },
                Some("scan_*.tif"),
                [2, 2, 2],
                10.0,
            ),
            (
                "*.tif matches .TIF",
                |dir| write_test_tiff(&dir.join("frame_0001.TIF"), &[vec![1, 2, 3, 4]], 2, 2),
                Some("*.tif"),
                [1, 2, 2],
                1.0,
            ),
        ];
        for (label, setup, pattern, shape, first) in cases {
            let dir = tempfile::tempdir().unwrap();
            setup(dir.path());
            let arr = load_tiff_folder(dir.path(), pattern).unwrap();
            assert_eq!(arr.shape(), &shape, "{label}");
            assert_eq!(arr[[0, 0, 0]], first, "{label}");
        }
    }

    #[test]
    fn test_glob_match_table() {
        let cases = [
            ("*.tif", "frame_0001.tif", true),
            ("*.tif", "a.tif", true),
            ("*.tif", "frame_0001.tiff", false),
            ("*.tif", "frame_0001.png", false),
            ("frame_?.tif", "frame_1.tif", true),
            ("frame_?.tif", "frame_12.tif", false),
            // '?' matches one Unicode character, not one byte.
            ("?.tif", "\u{00e9}.tif", true),
            ("*.tif", "FILE.TIF", true),
            ("*.TIF", "file.tif", true),
            ("abcdef.tif", "a.tif", false),
            ("", "", true),
            ("", "foo", false),
            ("*", "", true),
            // Exponential for a naive recursive matcher.
            ("*a*a*a*a*a*b", "aaaaaaaaaaaaaaaaaaaac", false),
        ];
        for (pattern, name, expected) in cases {
            assert_eq!(
                glob_match(pattern, name),
                expected,
                "{pattern:?} vs {name:?}"
            );
        }
    }

    #[test]
    fn test_load_tiff_auto() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("multi.tiff");
        write_test_tiff(&path, &[vec![10, 20, 30, 40], vec![50, 60, 70, 80]], 2, 2);
        let arr = load_tiff_auto(&path).unwrap();
        assert_eq!(arr.shape(), &[2, 2, 2]);
        assert_eq!(arr[[0, 0, 0]], 10.0);
        assert_eq!(arr[[1, 1, 1]], 80.0);

        let dir = tempfile::tempdir().unwrap();
        write_frames(dir.path(), "frame", "tif", 2);
        let arr = load_tiff_auto(dir.path()).unwrap();
        assert_eq!(arr.shape(), &[2, 2, 2]);
        assert_eq!(arr[[0, 0, 0]], 10.0);

        // A chunked directory sums by default.
        let dir = tempfile::tempdir().unwrap();
        write_chunk_files(dir.path(), "run", 764, 100, &[0, 1]);
        write_chunk_files(dir.path(), "run", 765, 200, &[0, 1]);
        let arr = load_tiff_auto(dir.path()).unwrap();
        assert_eq!(arr.shape(), &[2, 2, 2]);
        assert_eq!(arr[[0, 0, 0]], 300.0);
        let (arr2, info) =
            load_tiff_auto_with_options(dir.path(), &TiffFolderOptions::default()).unwrap();
        assert_eq!(arr2, arr);
        assert!(info.chunks_summed);
        assert_eq!(info.n_chunks, 2);
    }

    #[test]
    fn test_load_tiff_rejects() {
        type Setup = fn(&Path) -> std::path::PathBuf;
        type Load = fn(&Path) -> Result<Array3<f64>, IoError>;
        type Check = fn(&IoError) -> bool;
        let folder: Load = |p| load_tiff_folder(p, None);
        let folder_default: Load = |p| {
            load_tiff_folder_with_options(p, None, &TiffFolderOptions::default()).map(|(a, _)| a)
        };
        let chunk_mismatch: Check = |e| matches!(e, IoError::ChunkMismatch { .. });
        type Case<'a> = (&'a str, Setup, Load, Check, &'a [&'a str]);
        let cases: [Case<'_>; 12] = [
            (
                "pattern matches nothing",
                |dir| {
                    write_test_tiff(&dir.join("frame_0001.tiff"), &[vec![1, 2, 3, 4]], 2, 2);
                    dir.to_path_buf()
                },
                |p| load_tiff_folder(p, Some("*.png")),
                |e| matches!(e, IoError::NoMatchingFiles { .. }),
                &[],
            ),
            (
                "empty directory",
                |dir| dir.to_path_buf(),
                folder,
                |e| matches!(e, IoError::NoMatchingFiles { .. }),
                &[],
            ),
            (
                "path is a file",
                |dir| {
                    let file = dir.join("frame_0001.tif");
                    write_test_tiff(&file, &[vec![1, 2, 3, 4]], 2, 2);
                    file
                },
                folder,
                |e| matches!(e, IoError::NotADirectory(..)),
                &[],
            ),
            (
                // NotFound kind maps to Python FileNotFoundError.
                "missing folder",
                |dir| dir.join("no_such_dir"),
                folder_default,
                |e| {
                    matches!(e, IoError::FileNotFound(_, source)
                        if source.kind() == std::io::ErrorKind::NotFound)
                },
                &[],
            ),
            (
                "frame dimensions differ",
                |dir| {
                    write_test_tiff(&dir.join("frame_0000.tif"), &[vec![1, 2, 3, 4]], 2, 2);
                    write_test_tiff(&dir.join("frame_0001.tif"), &[vec![1, 2, 3, 4, 5, 6]], 3, 2);
                    dir.to_path_buf()
                },
                folder,
                |e| matches!(e, IoError::DimensionMismatch { .. }),
                &[],
            ),
            (
                "multi-frame file in a folder",
                |dir| {
                    let frames = [vec![1, 2, 3, 4], vec![5, 6, 7, 8]];
                    write_test_tiff(&dir.join("multi.tiff"), &frames, 2, 2);
                    dir.to_path_buf()
                },
                folder,
                |_| true,
                &["multiple frames"],
            ),
            (
                "ragged chunks",
                |dir| {
                    write_chunk_files(dir, "run", 764, 100, &[0, 1, 2]);
                    write_chunk_files(dir, "run", 765, 200, &[0, 1]);
                    dir.to_path_buf()
                },
                folder_default,
                chunk_mismatch,
                &["3 frames", "2 frames"],
            ),
            (
                "equal counts, differing frame sets",
                |dir| {
                    write_chunk_files(dir, "run", 764, 100, &[0, 1]);
                    write_chunk_files(dir, "run", 765, 200, &[0, 2]);
                    dir.to_path_buf()
                },
                folder_default,
                chunk_mismatch,
                &["1 vs 2"],
            ),
            (
                "duplicate (chunk, frame) via .tif + .tiff",
                |dir| {
                    write_chunk_files(dir, "run", 764, 100, &[0, 1]);
                    write_test_tiff(&dir.join("run_764_0001.tiff"), &[vec![9, 9, 9, 9]], 2, 2);
                    dir.to_path_buf()
                },
                folder_default,
                chunk_mismatch,
                &["duplicate frame 1"],
            ),
            (
                "dimensions differ across chunks",
                |dir| {
                    write_chunk_files(dir, "run", 764, 100, &[0, 1]);
                    for f in 0..2u64 {
                        let path = dir.join(format!("run_765_{:04}.tif", f));
                        write_test_tiff(&path, &[vec![1, 2, 3, 4, 5, 6]], 3, 2);
                    }
                    dir.to_path_buf()
                },
                folder_default,
                |e| matches!(e, IoError::DimensionMismatch { .. }),
                &[],
            ),
            (
                "missing stack file",
                |_| std::path::PathBuf::from("/nonexistent/file.tiff"),
                load_tiff_stack,
                |_| true,
                &[],
            ),
            (
                "missing auto path",
                |_| std::path::PathBuf::from("/nonexistent/path"),
                load_tiff_auto,
                |_| true,
                &[],
            ),
        ];
        for (label, setup, load, check, messages) in cases {
            let dir = tempfile::tempdir().unwrap();
            let path = setup(dir.path());
            let err = load(&path).unwrap_err();
            assert!(check(&err), "{label}: {err:?}");
            let msg = format!("{err}");
            for message in messages {
                assert!(msg.contains(message), "{label}: {msg}");
            }
        }
    }

    enum Frame {
        I16(Vec<i16>),
        F32(Vec<f32>),
    }

    #[test]
    fn test_pixel_policy() {
        type Expect = Result<(Vec<(usize, f64)>, usize), Vec<&'static str>>;
        let cases: [(&str, Frame, PixelValuePolicy, Expect); 6] = [
            (
                "Reject names file, frame, index, value and the escape hatch",
                Frame::I16(vec![10, BAD_I16, 30, 40]),
                PixelValuePolicy::Reject,
                Err(vec![
                    "frame_0000.tif",
                    "frame 0",
                    "index 1",
                    "-32554",
                    "detect_bad_pixels",
                ]),
            ),
            (
                "ClipToZero clamps and counts",
                Frame::I16(vec![10, BAD_I16, 30, 40]),
                PixelValuePolicy::ClipToZero,
                Ok((vec![(0, 10.0), (1, 0.0)], 1)),
            ),
            (
                "Allow passes a negative through",
                Frame::I16(vec![10, BAD_I16, 30, 40]),
                PixelValuePolicy::Allow,
                Ok((vec![(1, f64::from(BAD_I16))], 0)),
            ),
            (
                "Reject NaN",
                Frame::F32(vec![1.0, f32::NAN, 3.0, 4.0]),
                PixelValuePolicy::Reject,
                Err(vec![]),
            ),
            (
                // Clipping NaN would invent data.
                "ClipToZero still rejects NaN",
                Frame::F32(vec![1.0, f32::NAN, 3.0, 4.0]),
                PixelValuePolicy::ClipToZero,
                Err(vec![]),
            ),
            (
                "Allow passes NaN and negative floats through",
                Frame::F32(vec![1.0, f32::NAN, -5.0, 4.0]),
                PixelValuePolicy::Allow,
                Ok((vec![(1, f64::NAN), (2, -5.0)], 0)),
            ),
        ];
        for (label, frame, pixel_policy, expect) in cases {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("frame_0000.tif");
            match frame {
                Frame::I16(v) => write_test_tiff_i16(&path, &[v], 2, 2),
                Frame::F32(v) => write_test_tiff_f32(&path, &[v], 2, 2),
            }
            let options = TiffFolderOptions {
                pixel_policy,
                ..Default::default()
            };
            let result = load_tiff_folder_with_options(dir.path(), None, &options);
            match expect {
                Ok((pixels, n_clipped)) => {
                    let (arr, info) = result.unwrap_or_else(|e| panic!("{label}: {e}"));
                    for (i, want) in pixels {
                        let got = arr[[0, i / 2, i % 2]];
                        assert!(
                            got == want || (got.is_nan() && want.is_nan()),
                            "{label}: pixel {i} = {got}, expected {want}"
                        );
                    }
                    assert_eq!(info.n_clipped_pixels, n_clipped, "{label}");
                }
                Err(messages) => {
                    let err = result.unwrap_err();
                    assert!(
                        matches!(err, IoError::BadPixelValue { .. }),
                        "{label}: expected BadPixelValue, got {err:?}"
                    );
                    let msg = format!("{err}");
                    for message in messages {
                        assert!(msg.contains(message), "{label}: {msg}");
                    }
                }
            }
        }
    }

    /// Multi-frame `load_tiff_stack` rejects negatives by default and can clip instead.
    #[test]
    fn test_pixel_policy_multi_frame_stack() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("multi.tiff");
        let frame1: Vec<i16> = vec![1, 2, 3, 4];
        let frame2: Vec<i16> = vec![5, BAD_I16, 7, 8];
        write_test_tiff_i16(&path, &[frame1, frame2], 2, 2);

        let err = load_tiff_stack(&path).unwrap_err();
        assert!(
            matches!(err, IoError::BadPixelValue { frame: 1, .. }),
            "Expected BadPixelValue at frame 1, got: {:?}",
            err,
        );

        let (arr, info) =
            load_tiff_stack_with_options(&path, PixelValuePolicy::ClipToZero).unwrap();
        assert_eq!(arr.shape(), &[2, 2, 2]);
        assert_eq!(arr[[1, 0, 1]], 0.0);
        assert_eq!(info.n_clipped_pixels, 1);
    }

    /// Clipped-pixel counts accumulate across summed chunks.
    #[test]
    fn test_pixel_policy_clip_counts_accumulate_across_chunks() {
        let dir = tempfile::tempdir().unwrap();
        // Chunk 1: one negative pixel in frame 0; chunk 2: two in frame 1.
        let frames: [(&str, Vec<i16>); 4] = [
            ("run_1_0000.tif", vec![10, -1, 30, 40]),
            ("run_1_0001.tif", vec![11, 21, 31, 41]),
            ("run_2_0000.tif", vec![100, 200, 300, 400]),
            ("run_2_0001.tif", vec![-2, 201, -3, 401]),
        ];
        for (name, frame) in frames {
            write_test_tiff_i16(&dir.path().join(name), &[frame], 2, 2);
        }

        let options = TiffFolderOptions {
            pixel_policy: PixelValuePolicy::ClipToZero,
            ..Default::default()
        };
        let (arr, info) = load_tiff_folder_with_options(dir.path(), None, &options).unwrap();
        assert_eq!(info.n_clipped_pixels, 3);
        assert!(info.chunks_summed);
        // Clipping applies per frame before summing: frame 0 pixel 1 is
        // 0 + 200, frame 1 pixel 0 is 11 + 0.
        assert_eq!(arr[[0, 0, 1]], 200.0);
        assert_eq!(arr[[1, 0, 0]], 11.0);
        assert_eq!(arr[[1, 1, 0]], 31.0);
    }

    /// Chunks with identical frame sequences sum element-wise; ids need not be consecutive.
    #[test]
    fn test_chunked_sum() {
        let dir = tempfile::tempdir().unwrap();
        write_chunk_files(dir.path(), "run", 764, 100, &[0, 1, 2, 3]);
        write_chunk_files(dir.path(), "run", 765, 200, &[0, 1, 2, 3]);
        let (arr, info) =
            load_tiff_folder_with_options(dir.path(), None, &TiffFolderOptions::default()).unwrap();
        assert_eq!(arr.shape(), &[4, 2, 2]);
        for f in 0..4usize {
            for j in 0..4usize {
                let expected = (100 + f * 10 + j) as f64 + (200 + f * 10 + j) as f64;
                assert_eq!(arr[[f, j / 2, j % 2]], expected, "frame {f} pixel {j}");
            }
        }
        assert_eq!(info, info_of(8, 2, &[764, 765], true));

        let dir = tempfile::tempdir().unwrap();
        write_chunk_files(dir.path(), "run", 1, 100, &[0, 1]);
        write_chunk_files(dir.path(), "run", 2, 200, &[0, 1]);
        write_chunk_files(dir.path(), "run", 7, 400, &[0, 1]);
        let (arr, info) =
            load_tiff_folder_with_options(dir.path(), None, &TiffFolderOptions::default()).unwrap();
        assert_eq!(arr.shape(), &[2, 2, 2]);
        for f in 0..2usize {
            for j in 0..4usize {
                let expected = (700 + 3 * (f * 10 + j)) as f64;
                assert_eq!(arr[[f, j / 2, j % 2]], expected, "frame {f} pixel {j}");
            }
        }
        assert_eq!(info.n_chunks, 3);
        assert_eq!(info.chunk_ids, vec![1, 2, 7]);
        assert!(info.chunks_summed);
    }

    fn info_of(n_files: usize, n_chunks: usize, ids: &[u64], summed: bool) -> TiffLoadInfo {
        info(n_files, n_chunks, ids, summed, &[], 0, false)
    }

    /// Byte-identical chunks are a duplicate DAQ write: summing them would double every
    /// count, so the default path refuses them while `sum_chunks=false` loads every frame.
    #[test]
    fn test_chunked_duplicate_write_rejected_on_sum_path() {
        let dir = tempfile::tempdir().unwrap();
        // Same base ⇒ chunk 765 is byte-identical to chunk 764.
        write_chunk_files(dir.path(), "run", 764, 100, &[0, 1, 2, 3]);
        write_chunk_files(dir.path(), "run", 765, 100, &[0, 1, 2, 3]);

        let err = load_tiff_folder_with_options(dir.path(), None, &TiffFolderOptions::default())
            .expect_err("summing byte-identical duplicate chunks must be a hard error");
        match err {
            IoError::ChunkMismatch { details, .. } => {
                assert!(
                    details.contains("identical") && details.contains("765"),
                    "unexpected message: {details}"
                );
                assert!(
                    details.contains("sum_chunks=false"),
                    "must name the escape hatch"
                );
            }
            other => panic!("expected ChunkMismatch, got {other:?}"),
        }

        // The escape hatch loads all 8 frames (concatenation), no summing.
        let options = TiffFolderOptions {
            sum_chunks: false,
            ..TiffFolderOptions::default()
        };
        let (arr, info) = load_tiff_folder_with_options(dir.path(), None, &options).unwrap();
        assert_eq!(arr.shape(), &[8, 2, 2]);
        assert!(!info.chunks_summed);

        // [A, B, B]: the guard compares against every earlier chunk, not just the first.
        let dir3 = tempfile::tempdir().unwrap();
        write_chunk_files(dir3.path(), "run", 764, 100, &[0, 1, 2, 3]); // A
        write_chunk_files(dir3.path(), "run", 765, 200, &[0, 1, 2, 3]); // B
        write_chunk_files(dir3.path(), "run", 766, 200, &[0, 1, 2, 3]); // B' == B
        let err3 = load_tiff_folder_with_options(dir3.path(), None, &TiffFolderOptions::default())
            .expect_err("[A, B, B] must be rejected — 766 duplicates 765");
        match err3 {
            IoError::ChunkMismatch { details, .. } => assert!(
                details.contains("766") && details.contains("765"),
                "must name 766 as identical to 765, got: {details}"
            ),
            other => panic!("expected ChunkMismatch, got {other:?}"),
        }
    }

    /// Each layout loads to the expected stack and full `TiffLoadInfo` provenance.
    #[test]
    fn test_chunked_layouts() {
        type Setup = fn(&Path);
        type Check = fn(&Path, &Array3<f64>);
        let two_chunks: Setup = |dir| {
            write_chunk_files(dir, "run", 764, 100, &[0, 1]);
            write_chunk_files(dir, "run", 765, 200, &[0, 1]);
        };
        type Case<'a> = (&'a str, Setup, Option<&'a str>, bool, Check, TiffLoadInfo);
        let cases: [Case<'_>; 10] = [
            (
                "sum_chunks=false loads the lexicographic concatenation",
                |dir| {
                    write_chunk_files(dir, "run", 764, 100, &[0, 1, 2, 3]);
                    write_chunk_files(dir, "run", 765, 200, &[0, 1, 2, 3]);
                },
                None,
                false,
                |_, arr| {
                    assert_eq!(arr.shape(), &[8, 2, 2]);
                    assert_eq!(arr[[0, 0, 0]], 100.0);
                    assert_eq!(arr[[4, 0, 0]], 200.0);
                },
                info_of(8, 2, &[764, 765], false),
            ),
            (
                "a single chunk loads identically to the plain path load",
                |dir| write_chunk_files(dir, "run", 764, 100, &[0, 1, 2]),
                None,
                true,
                |dir, arr| {
                    let mut paths: Vec<_> = std::fs::read_dir(dir)
                        .unwrap()
                        .map(|e| e.unwrap().path())
                        .collect();
                    paths.sort();
                    let mut clipped = 0usize;
                    let legacy =
                        load_frames_from_paths(&paths, PixelValuePolicy::Reject, &mut clipped)
                            .unwrap();
                    assert_eq!(arr, &legacy);
                },
                info_of(3, 1, &[764], false),
            ),
            (
                "single `_<num>` names are not chunked",
                |dir| {
                    for i in 0..3u16 {
                        let path = dir.join(format!("frame_{:04}.tif", i));
                        write_test_tiff(&path, &[vec![i * 10, 1, 2, 3]], 2, 2);
                    }
                },
                None,
                true,
                |_, arr| assert_eq!(arr.shape(), &[3, 2, 2]),
                info_of(3, 0, &[], false),
            ),
            (
                "two prefixes never sum across runs",
                |dir| {
                    write_chunk_files(dir, "run_a", 764, 100, &[0, 1]);
                    write_chunk_files(dir, "run_b", 764, 200, &[0, 1]);
                },
                None,
                true,
                |_, arr| assert_eq!(arr.shape(), &[4, 2, 2]),
                info_of(4, 0, &[], false),
            ),
            (
                "unpadded frames order numerically (_2 before _10)",
                |dir| {
                    write_test_tiff(&dir.join("run_1_2.tif"), &[vec![20, 0, 0, 0]], 2, 2);
                    write_test_tiff(&dir.join("run_1_10.tif"), &[vec![100, 0, 0, 0]], 2, 2);
                },
                None,
                true,
                |_, arr| {
                    assert_eq!(arr.shape(), &[2, 2, 2]);
                    assert_eq!(arr[[0, 0, 0]], 20.0);
                    assert_eq!(arr[[1, 0, 0]], 100.0);
                },
                info_of(2, 1, &[1], false),
            ),
            (
                "a pattern selecting one chunk",
                two_chunks,
                Some("run_764_*"),
                true,
                |_, arr| {
                    assert_eq!(arr.shape(), &[2, 2, 2]);
                    assert_eq!(arr[[0, 0, 0]], 100.0);
                },
                info_of(2, 1, &[764], false),
            ),
            (
                "ragged chunks with sum_chunks=false concatenate and flag inconsistency",
                |dir| {
                    write_chunk_files(dir, "run", 764, 100, &[0, 1, 2]);
                    write_chunk_files(dir, "run", 765, 200, &[0, 1]);
                },
                None,
                false,
                |_, arr| {
                    assert_eq!(arr.shape(), &[5, 2, 2]);
                    assert_eq!(arr[[0, 0, 0]], 100.0);
                    assert_eq!(arr[[3, 0, 0]], 200.0);
                },
                info(5, 2, &[764, 765], false, &[], 0, true),
            ),
            (
                "duplicate frame with sum_chunks=false concatenates and flags inconsistency",
                |dir| {
                    write_chunk_files(dir, "run", 764, 100, &[0, 1]);
                    write_test_tiff(&dir.join("run_764_0001.tiff"), &[vec![9, 9, 9, 9]], 2, 2);
                },
                None,
                false,
                |_, arr| assert_eq!(arr.shape(), &[3, 2, 2]),
                info(3, 1, &[764], false, &[], 0, true),
            ),
            (
                // A stray file forces the legacy load; the fallback is reported.
                "chunk files plus one stray load lexicographically and count the stray",
                |dir| {
                    write_chunk_files(dir, "run", 764, 100, &[0, 1]);
                    write_chunk_files(dir, "run", 765, 200, &[0, 1]);
                    write_test_tiff(&dir.join("overview.tif"), &[vec![7, 7, 7, 7]], 2, 2);
                },
                None,
                true,
                |_, arr| {
                    assert_eq!(arr.shape(), &[5, 2, 2]);
                    assert_eq!(arr[[0, 0, 0]], 7.0);
                    assert_eq!(arr[[1, 0, 0]], 100.0);
                },
                info(5, 0, &[], false, &["overview.tif"], 1, false),
            ),
            (
                "unrecognized_examples keeps the first MAX_UNRECOGNIZED_EXAMPLES names",
                |dir| {
                    write_chunk_files(dir, "run", 764, 100, &[0]);
                    for name in ["stray_d.tif", "stray_c.tif", "stray_b.tif", "stray_a.tif"] {
                        write_test_tiff(&dir.join(name), &[vec![1, 1, 1, 1]], 2, 2);
                    }
                },
                None,
                true,
                |_, arr| assert_eq!(arr.shape(), &[5, 2, 2]),
                info(
                    5,
                    0,
                    &[],
                    false,
                    &["stray_a.tif", "stray_b.tif", "stray_c.tif"][..MAX_UNRECOGNIZED_EXAMPLES],
                    4,
                    false,
                ),
            ),
        ];
        for (label, setup, pattern, sum_chunks, check, expected) in cases {
            let dir = tempfile::tempdir().unwrap();
            setup(dir.path());
            let options = TiffFolderOptions {
                sum_chunks,
                ..Default::default()
            };
            let (arr, info) = load_tiff_folder_with_options(dir.path(), pattern, &options)
                .unwrap_or_else(|e| panic!("{label}: {e}"));
            check(dir.path(), &arr);
            assert_eq!(info, expected, "{label}");
        }
    }
}

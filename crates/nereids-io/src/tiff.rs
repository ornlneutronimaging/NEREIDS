use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use ndarray::{Array3, ArrayView2, s};
use tiff::decoder::Decoder;
use tiff::decoder::DecodingResult;

use crate::error::IoError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PixelValuePolicy {
    #[default]
    /// Reject negative and non-finite counts.
    Reject,
    /// Clamp negatives and reject non-finite counts.
    ClipToZero,
    /// Preserve all values for pre-normalized input.
    Allow,
}

#[derive(Debug, Clone, Copy)]
pub struct TiffOptions {
    /// Sum matching frame indices across acquisition chunks, or concatenate files in numeric acquisition order.
    pub sum_chunks: bool,
    /// Policy for negative and non-finite input.
    pub pixel_policy: PixelValuePolicy,
}

impl Default for TiffOptions {
    fn default() -> Self {
        Self {
            sum_chunks: true,
            pixel_policy: PixelValuePolicy::default(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TiffLoadInfo {
    /// Number of input files.
    pub n_files: usize,
    /// Number of acquisition chunks identified.
    pub n_chunks: usize,
    /// Chunk identifiers in numeric order.
    pub chunk_ids: Vec<u64>,
    /// Whether matching frames from multiple chunks were summed.
    pub chunks_summed: bool,
    /// Number of negative values clamped to zero.
    pub n_clipped_pixels: usize,
    /// Count of nonconforming filenames in a mixed folder.
    pub n_unrecognized_files: usize,
    /// Up to three nonconforming filenames in lexicographic order.
    pub unrecognized_examples: Vec<String>,
    /// Whether unsummed chunks contain missing or duplicate frame indices.
    pub chunk_inconsistent: bool,
}

fn enforce_pixel_policy(
    pixels: &mut [f64],
    policy: PixelValuePolicy,
    file: &Path,
    frame: usize,
) -> Result<usize, IoError> {
    match policy {
        PixelValuePolicy::Allow => Ok(0),
        PixelValuePolicy::Reject => {
            crate::reduce::first_non_finite_or_negative(pixels.iter().copied()).map_err(
                |(index, value)| IoError::BadPixelValue {
                    file: file.to_string_lossy().into_owned(),
                    frame,
                    index,
                    value,
                },
            )?;
            Ok(0)
        }
        PixelValuePolicy::ClipToZero => {
            let mut clipped = 0usize;
            for (index, v) in pixels.iter_mut().enumerate() {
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

fn read_pages(
    path: &Path,
    pixel_policy: PixelValuePolicy,
    progress: &dyn Fn(usize, usize) -> bool,
) -> Result<(Array3<f64>, TiffLoadInfo), IoError> {
    let file = std::fs::File::open(path)
        .map_err(|e| IoError::FileNotFound(path.to_string_lossy().into_owned(), e))?;
    let mut decoder = Decoder::new(file).map_err(|e| IoError::TiffDecode(format!("{}", e)))?;

    let mut frames: Vec<Vec<f64>> = Vec::new();
    let mut width = 0u32;
    let mut height = 0u32;
    let mut n_clipped_pixels = 0usize;

    loop {
        check_cancel(progress, frames.len(), 0)?;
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

/// Read TIFF pages or a folder of frames into a (frame, row, column) array.
///
/// A single file supplies its pages in order. Multiple files must have one grayscale frame each and share a prefix with numeric frame or chunk/frame indices. Matching chunks sum by default.
///
/// # Arguments
/// * `path` — File or folder to read.
/// * `pattern` — Optional case-insensitive folder filename glob. Folder scans skip dot-prefixed names.
/// * `options` — Pixel policy and acquisition chunk handling.
///
/// # Returns
/// Frame counts and metadata describing clipping, chunk summation and filename ordering.
///
/// # Errors
/// Returns an error for unreadable images, incompatible dimensions, or inconsistent chunks requested for summation.
pub fn load(
    path: &Path,
    pattern: Option<&str>,
    options: &TiffOptions,
) -> Result<(Array3<f64>, TiffLoadInfo), IoError> {
    load_with_progress(path, pattern, options, &|_, _| false)
}

/// Read the stack until the callback requests cancellation.
///
/// The callback receives completed frames and the total, or zero for an unknown page count.
pub fn load_with_progress(
    path: &Path,
    pattern: Option<&str>,
    options: &TiffOptions,
    progress: &dyn Fn(usize, usize) -> bool,
) -> Result<(Array3<f64>, TiffLoadInfo), IoError> {
    match std::fs::metadata(path) {
        Ok(meta) => {
            if meta.is_file() {
                read_pages(path, options.pixel_policy, progress)
            } else if meta.is_dir() {
                read_folder(path, pattern, options, progress)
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

fn check_cancel(
    progress: &dyn Fn(usize, usize) -> bool,
    done: usize,
    total: usize,
) -> Result<(), IoError> {
    if progress(done, total) {
        Err(IoError::InvalidParameter("Image loading cancelled.".into()))
    } else {
        Ok(())
    }
}

pub(crate) fn folder_paths(
    dir: &Path,
    pattern: Option<&str>,
) -> Result<Vec<std::path::PathBuf>, IoError> {
    let entries: Vec<_> = std::fs::read_dir(dir)
        .map_err(|e| IoError::FileNotFound(dir.to_string_lossy().into_owned(), e))?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| IoError::FileNotFound(dir.to_string_lossy().into_owned(), e))?;

    let paths: Vec<_> = entries
        .iter()
        .filter_map(|entry| {
            let name = entry.file_name();
            if name.as_encoded_bytes().starts_with(b".") {
                return None;
            }
            let p = entry.path();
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
                let matches = name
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

    Ok(paths)
}

fn read_folder(
    dir: &Path,
    pattern: Option<&str>,
    options: &TiffOptions,
    progress: &dyn Fn(usize, usize) -> bool,
) -> Result<(Array3<f64>, TiffLoadInfo), IoError> {
    let mut paths = folder_paths(dir, pattern)?;
    if paths.is_empty() {
        return Err(IoError::NoMatchingFiles {
            directory: dir.to_string_lossy().into_owned(),
            pattern: pattern.unwrap_or("*.tif / *.tiff").to_string(),
        });
    }

    let n_files = paths.len();
    if let [path] = paths.as_slice() {
        let (pages, mut info) = read_pages(path, options.pixel_policy, progress)?;
        if let Some((_, chunk, _)) = path
            .file_stem()
            .and_then(|s| s.to_str())
            .and_then(parse_chunked_stem)
        {
            info.n_chunks = 1;
            info.chunk_ids.push(chunk);
        }
        return Ok((pages, info));
    }
    let mut n_clipped_pixels = 0usize;

    let mut indexed = Vec::with_capacity(n_files);
    for path in paths.drain(..) {
        let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
        let (prefix, chunk, frame) = if let Some((prefix, chunk, frame)) = parse_chunked_stem(stem)
        {
            (prefix, Some(chunk), frame)
        } else {
            let prefix = stem.trim_end_matches(|c: char| c.is_ascii_digit());
            let frame = parse_ascii_digits(&stem[prefix.len()..]).ok_or_else(|| {
                IoError::InvalidParameter(format!(
                    "TIFF frame {} needs a numeric index",
                    path.display()
                ))
            })?;
            (prefix, None, frame)
        };
        indexed.push((chunk, frame, prefix.to_owned(), path));
    }
    let prefixes: BTreeSet<_> = indexed.iter().map(|i| i.2.as_str()).collect();
    if prefixes.len() > 1 {
        let prefixes = prefixes
            .into_iter()
            .map(|p| if p.is_empty() { "(no prefix)" } else { p })
            .collect::<Vec<_>>()
            .join(", ");
        return Err(IoError::InvalidParameter(format!(
            "Mixed TIFF frame prefixes: {prefixes}; select one frame series"
        )));
    }
    indexed.sort();
    let chunked = indexed.iter().all(|i| i.0.is_some());
    let mut chunks = BTreeMap::<u64, Vec<(u64, PathBuf)>>::new();
    let mut chunk_inconsistent = false;
    if chunked {
        for (chunk, frame, _, path) in indexed {
            chunks
                .entry(chunk.unwrap())
                .or_default()
                .push((frame, path.clone()));
            paths.push(path);
        }
        if let Err(details) = validate_chunk_consistency(&mut chunks) {
            if options.sum_chunks {
                return Err(IoError::ChunkMismatch {
                    directory: dir.display().to_string(),
                    details,
                });
            }
            chunk_inconsistent = true;
        }
    } else {
        if indexed.iter().any(|i| i.0.is_some()) || indexed.windows(2).any(|p| p[0].1 == p[1].1) {
            return Err(IoError::InvalidParameter(
                "Ambiguous TIFF acquisition indices; select one frame series".into(),
            ));
        }
        paths.extend(indexed.into_iter().map(|i| i.3));
    }
    let chunks_summed = chunks.len() > 1 && options.sum_chunks;
    let arr = if chunks_summed {
        load_chunked_sum(
            dir,
            &chunks,
            options.pixel_policy,
            &mut n_clipped_pixels,
            progress,
        )?
    } else {
        load_frames_from_paths(
            &paths,
            options.pixel_policy,
            &mut n_clipped_pixels,
            progress,
        )?
    };
    Ok((
        arr,
        TiffLoadInfo {
            n_files,
            n_chunks: chunks.len(),
            chunk_ids: chunks.into_keys().collect(),
            chunks_summed,
            n_clipped_pixels,
            n_unrecognized_files: 0,
            unrecognized_examples: Vec::new(),
            chunk_inconsistent,
        },
    ))
}

fn parse_ascii_digits(s: &str) -> Option<u64> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    s.parse::<u64>().ok()
}

fn parse_chunked_stem(stem: &str) -> Option<(&str, u64, u64)> {
    let (rest, frame_str) = stem.rsplit_once('_')?;
    let (prefix, chunk_str) = rest.rsplit_once('_')?;
    let frame = parse_ascii_digits(frame_str)?;
    let chunk = parse_ascii_digits(chunk_str)?;
    Some((prefix, chunk, frame))
}

fn validate_chunk_consistency(
    chunks: &mut BTreeMap<u64, Vec<(u64, PathBuf)>>,
) -> Result<(), String> {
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

fn load_chunked_sum(
    dir: &Path,
    chunks: &BTreeMap<u64, Vec<(u64, PathBuf)>>,
    pixel_policy: PixelValuePolicy,
    n_clipped_pixels: &mut usize,
    progress: &dyn Fn(usize, usize) -> bool,
) -> Result<Array3<f64>, IoError> {
    let mut iter = chunks.iter();
    let (&first_id, first) = iter.next().expect("detect_chunk_layout yields >= 1 chunk");
    let first_paths: Vec<PathBuf> = first.iter().map(|(_, path)| path.clone()).collect();
    let total = first.len() * chunks.len();
    let mut done = first.len();
    let mut acc = load_frames_from_paths(&first_paths, pixel_policy, n_clipped_pixels, &|n, _| {
        progress(n, total)
    })?;
    let (_, height, width) = acc.dim();

    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    let fnv_step = |h: u64, bits: u64| (h ^ bits).wrapping_mul(FNV_PRIME);

    let multi_chunk = chunks.len() > 1;
    let mut seen_hashes: Vec<(u64, u64)> = Vec::new();
    if multi_chunk {
        let first_hash = acc
            .iter()
            .fold(FNV_OFFSET, |h, &v| fnv_step(h, v.to_bits()));
        seen_hashes.push((first_id, first_hash));
    }

    for (&chunk_id, frames) in iter {
        let mut chunk_hash = FNV_OFFSET;
        for (i, (_, path)) in frames.iter().enumerate() {
            check_cancel(progress, done, total)?;
            done += 1;
            let (pixels, w, h) = read_single_frame(path, i, pixel_policy, n_clipped_pixels)?;
            if w as usize != width || h as usize != height {
                return Err(IoError::DimensionMismatch {
                    expected: (width as u32, height as u32),
                    got: (w, h),
                    frame: i,
                });
            }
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
                     Pass sum_chunks=false to load all frames without summing."
                ),
            });
        }
        seen_hashes.push((chunk_id, chunk_hash));
    }

    Ok(acc)
}

fn load_frames_from_paths(
    paths: &[std::path::PathBuf],
    pixel_policy: PixelValuePolicy,
    n_clipped_pixels: &mut usize,
    progress: &dyn Fn(usize, usize) -> bool,
) -> Result<Array3<f64>, IoError> {
    debug_assert!(
        !paths.is_empty(),
        "load_frames_from_paths called with empty paths"
    );
    let mut width = 0u32;
    let mut height = 0u32;
    let mut arr = Array3::<f64>::zeros((0, 0, 0));

    for (i, path) in paths.iter().enumerate() {
        check_cancel(progress, i, paths.len())?;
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

        let view = ArrayView2::from_shape((h as usize, w as usize), &pixels)
            .map_err(|e| IoError::TiffDecode(format!("Shape error: {}", e)))?;
        arr.slice_mut(s![i, .., ..]).assign(&view);
    }

    Ok(arr)
}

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

    if decoder.more_images() {
        return Err(IoError::InvalidParameter(format!(
            "File '{}' contains multiple frames; open the multi-page file directly",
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

fn glob_match(pattern: &str, name: &str) -> bool {
    let p: Vec<char> = pattern.to_lowercase().chars().collect();
    let n: Vec<char> = name.to_lowercase().chars().collect();

    let (mut pi, mut ni) = (0usize, 0usize);
    let (mut star_pi, mut star_ni) = (None::<usize>, 0usize);

    while ni < n.len() {
        if pi < p.len() && p[pi] == '*' {
            star_pi = Some(pi);
            star_ni = ni;
            pi += 1;
        } else if pi < p.len() && (p[pi] == '?' || p[pi] == n[ni]) {
            pi += 1;
            ni += 1;
        } else if let Some(sp) = star_pi {
            star_ni += 1;
            ni = star_ni;
            pi = sp + 1;
        } else {
            return false;
        }
    }

    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }

    pi == p.len()
}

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

#[cfg(test)]
mod tests;

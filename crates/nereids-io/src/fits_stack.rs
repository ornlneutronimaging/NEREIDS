//! Raw Timepix-1 frame-mode runs: FITS frames, frame times and shutters.
//!
//! A run folder holds `<prefix>_<chunk>_<frame>.fits`, one image of raw
//! counts per time bin, and per chunk the sidecars `_Spectra.txt` (frame
//! start times in s), `_ShutterTimes.txt` (index, gap before the shutter
//! and its length, in s) and `_ShutterCount.txt` (index, triggers).

use std::path::{Path, PathBuf};

use ndarray::{Array2, Array3};

use crate::error::IoError;
use crate::spectrum::{MICROSECONDS_PER_SECOND, read_tof_sidecar};

const BLOCK: usize = 2880;
const CARD: usize = 80;

/// One shutter of a frame-mode run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Shutter {
    /// Opening time after the trigger, in µs.
    pub start_us: f64,
    /// Closing time after the trigger, in µs.
    pub end_us: f64,
    /// Times the shutter opened.
    pub triggers: f64,
}

/// One chunk of a raw frame-mode run.
#[derive(Debug, Clone)]
pub struct FitsRun {
    /// Raw counts in (time bin, row, column), rows in file order.
    pub counts: Array3<f64>,
    /// Time-bin edges in µs, one more than the bins.
    pub edges_us: Vec<f64>,
    /// The run's shutters in time order.
    pub shutters: Vec<Shutter>,
    /// The chunk the counts were read from.
    pub chunk: String,
    /// The folder's other chunks whose frames and sidecars equal that chunk's byte for byte.
    pub duplicate_chunks: Vec<String>,
}

impl FitsRun {
    /// Sets each shutter's exposure to a known count of beam-carrying pulses.
    ///
    /// The camera triggers on every pulse, with or without protons, so a run
    /// paused with the beam off has more triggers than neutron pulses.
    ///
    /// # Errors
    /// [`IoError::InvalidParameter`] unless `pulses` is a whole number above 0
    /// and does not exceed any shutter's camera trigger count.
    pub fn limit_to_beam_pulses(&mut self, pulses: f64) -> Result<(), IoError> {
        if !(pulses > 0.0 && pulses.is_finite() && pulses.fract() == 0.0) {
            return Err(IoError::InvalidParameter(format!(
                "beam pulses must be a whole number above 0, got {pulses}"
            )));
        }
        if self.shutters.is_empty()
            || self
                .shutters
                .iter()
                .any(|s| !s.triggers.is_finite() || s.triggers < pulses)
        {
            return Err(IoError::InvalidParameter(
                "beam pulses exceed the selected acquisition's camera triggers".into(),
            ));
        }
        for shutter in &mut self.shutters {
            shutter.triggers = pulses;
        }
        Ok(())
    }

    /// Set exposure from a complete proton-charge log for this acquisition.
    /// Every camera trigger must have one finite, nonnegative charge entry.
    /// Positive entries count beam-carrying triggers; return their total charge.
    /// Count equality checks scope consistency, not the identity of input files
    /// or the assumption of constant arrival rates across beam triggers.
    pub fn apply_beam_charge(&mut self, charge: &[f64]) -> Result<f64, IoError> {
        let invalid = |message: &str| IoError::InvalidParameter(message.into());
        if charge.is_empty() || charge.iter().any(|q| !q.is_finite() || *q < 0.0) {
            return Err(invalid(
                "a beam log must contain finite nonnegative charge for every camera trigger",
            ));
        }
        if self.shutters.is_empty()
            || self
                .shutters
                .iter()
                .any(|s| s.triggers != charge.len() as f64)
        {
            return Err(invalid(
                "beam-log entry count must equal the selected acquisition's camera triggers; partial exposure is unsupported",
            ));
        }
        let total: f64 = charge.iter().sum();
        if !total.is_finite() || total <= 0.0 {
            return Err(invalid(
                "a beam log must have a positive finite total charge",
            ));
        }
        self.limit_to_beam_pulses(charge.iter().filter(|q| **q > 0.0).count() as f64)?;
        Ok(total)
    }
}

/// Read the primary image of a FITS file as counts in (row, column).
///
/// # Errors
/// [`IoError::FileNotFound`] if the file cannot be read;
/// [`IoError::InvalidParameter`] if the primary image is not 2-D with an
/// integer `BITPIX` of 8, 16 or 32, `BZERO` or `BSCALE` is not whole, the
/// file is short, or a count is not within 0 to 2^53.
pub fn read_fits_image(path: &Path) -> Result<Array2<f64>, IoError> {
    let name = path.to_string_lossy();
    let bytes =
        std::fs::read(path).map_err(|e| IoError::FileNotFound(name.clone().into_owned(), e))?;
    let bad = |what: String| IoError::InvalidParameter(format!("FITS file {name}: {what}"));

    let mut cards = bytes.as_chunks::<CARD>().0.iter();
    let mut keys: Vec<(String, String)> = Vec::new();
    let mut header = 0;
    loop {
        let card = cards.next().ok_or_else(|| bad("no END card".into()))?;
        header += CARD;
        let text = std::str::from_utf8(card.as_slice())
            .ok()
            .filter(|t| t.is_ascii())
            .ok_or_else(|| bad(format!("header card {} is not ASCII", header / CARD)))?;
        let key = text[..8].trim().to_string();
        if key == "END" {
            break;
        }
        if text.get(8..10) == Some("= ") {
            let value = text[10..]
                .split('/')
                .next()
                .unwrap_or("")
                .trim()
                .to_string();
            keys.push((key, value));
        }
    }
    let header = header.div_ceil(BLOCK) * BLOCK;
    let number = |key: &str| -> Result<Option<f64>, IoError> {
        keys.iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| {
                v.parse::<f64>()
                    .map_err(|_| bad(format!("{key} = {v} is not a number")))
            })
            .transpose()
    };
    let required = |key: &str| number(key)?.ok_or_else(|| bad(format!("no {key}")));

    if keys.first().map(|(k, v)| (k.as_str(), v.as_str())) != Some(("SIMPLE", "T")) {
        return Err(bad("first card is not SIMPLE = T".into()));
    }
    if required("NAXIS")? != 2.0 {
        return Err(bad("the primary image is not 2-D".into()));
    }
    let axis = |key: &str| -> Result<usize, IoError> {
        let v = required(key)?;
        if v >= 1.0 && v <= f64::from(u32::MAX) && v.fract() == 0.0 {
            Ok(v as usize)
        } else {
            Err(bad(format!("{key} = {v} is not a positive whole number")))
        }
    };
    let (width, height) = (axis("NAXIS1")?, axis("NAXIS2")?);
    let size = match required("BITPIX")? {
        8.0 => 1,
        16.0 => 2,
        32.0 => 4,
        b => return Err(bad(format!("BITPIX {b} is not raw integer counts"))),
    };
    // Counts are whole, so whole scaling gives them exactly.
    const EXACT: f64 = (1u64 << 53) as f64;
    // Read from the text, since a decimal near a whole number rounds to it in f64.
    let whole = |key: &str, default: i128| -> Result<i128, IoError> {
        let Some((_, text)) = keys.iter().find(|(k, _)| k == key) else {
            return Ok(default);
        };
        let (int, frac) = text.split_once('.').unwrap_or((text, ""));
        let digits = int.trim_start_matches(['+', '-']);
        let v = (!digits.is_empty()
            && digits.bytes().all(|b| b.is_ascii_digit())
            && frac.bytes().all(|b| b == b'0'))
        .then(|| int.parse::<i128>().ok())
        .flatten()
        .filter(|v| (-(EXACT as i128)..=EXACT as i128).contains(v));
        v.ok_or_else(|| bad(format!("{key} = {text} is not a whole number up to 2^53")))
    };
    let (zero, scale) = (whole("BZERO", 0)?, whole("BSCALE", 1)?);
    let data = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(size))
        .and_then(|n| bytes.get(header..header.checked_add(n)?))
        .ok_or_else(|| bad(format!("shorter than its {width} × {height} image")))?;

    let mut values = Vec::with_capacity(width * height);
    for (i, b) in data.chunks_exact(size).enumerate() {
        let raw = match size {
            1 => i128::from(b[0]),
            2 => i128::from(i16::from_be_bytes([b[0], b[1]])),
            _ => i128::from(i32::from_be_bytes([b[0], b[1], b[2], b[3]])),
        };
        let v = zero + scale * raw;
        if !(0..=EXACT as i128).contains(&v) {
            return Err(bad(format!(
                "count {v} at row {}, column {} is not within 0 to 2^53",
                i / width,
                i % width
            )));
        }
        values.push(v as f64);
    }
    let image = Array2::from_shape_vec((height, width), values).map_err(|e| bad(e.to_string()))?;
    Ok(image)
}

/// The `(prefix, chunk, frame)` of a file named `<prefix>_<chunk>_<frame>.fits`.
fn name_parts(path: &Path) -> Option<(String, String, usize)> {
    let stem = path.file_name()?.to_str()?.strip_suffix(".fits")?;
    let (rest, frame) = stem.rsplit_once('_')?;
    let (prefix, chunk) = rest.rsplit_once('_')?;
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    if !(digits(chunk) && digits(frame)) {
        return None;
    }
    Some((prefix.to_string(), chunk.to_string(), frame.parse().ok()?))
}

fn sidecar(dir: &Path, prefix: &str, chunk: &str, suffix: &str) -> Result<PathBuf, IoError> {
    let path = dir.join(format!("{prefix}_{chunk}_{suffix}"));
    if path.is_file() {
        Ok(path)
    } else {
        Err(IoError::InvalidParameter(format!(
            "no sidecar {}",
            path.display()
        )))
    }
}

fn rows(path: &Path, columns: usize) -> Result<Vec<Vec<f64>>, IoError> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| IoError::FileNotFound(path.to_string_lossy().into_owned(), e))?;
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let row: Option<Vec<f64>> = l
                .split_whitespace()
                .map(|v| v.parse().ok().filter(|v: &f64| v.is_finite()))
                .collect();
            if let Some(row) = row.filter(|r| r.len() == columns) {
                Ok(row)
            } else {
                Err(IoError::InvalidParameter(format!(
                    "{}: '{l}' is not {columns} numbers",
                    path.display()
                )))
            }
        })
        .collect()
}

/// The shutters the `_ShutterTimes.txt` and `_ShutterCount.txt` sidecars describe.
///
/// Rows are indexed 0 to n − 1; rows with no triggers and no length are
/// unused shutters. Shutter `i`
/// opens its gap after shutter `i − 1` closes; the first gap is from the
/// trigger.
fn read_shutters(times: &Path, count: &Path) -> Result<Vec<Shutter>, IoError> {
    let times = rows(times, 3)?;
    let count = rows(count, 2)?;
    let mut shutters = Vec::new();
    let mut closed = 0.0;
    for (i, (t, c)) in times.iter().zip(&count).enumerate() {
        let (gap, length, triggers) = (t[1], t[2], c[1]);
        if t[0] != i as f64 || c[0] != i as f64 {
            return Err(IoError::InvalidParameter(format!(
                "shutter row {i} has index {} and {}",
                t[0], c[0]
            )));
        }
        if length == 0.0 && triggers == 0.0 {
            continue;
        }
        if !(gap >= 0.0 && length > 0.0 && triggers > 0.0 && triggers.fract() == 0.0) {
            return Err(IoError::InvalidParameter(format!(
                "shutter row {i}: gap {gap} s, length {length} s and {triggers} triggers \
                 do not describe a used shutter"
            )));
        }
        let start = closed + gap;
        closed = start + length;
        let shutter = Shutter {
            start_us: start * MICROSECONDS_PER_SECOND,
            end_us: closed * MICROSECONDS_PER_SECOND,
            triggers,
        };
        if !shutter.end_us.is_finite() {
            return Err(IoError::InvalidParameter(format!(
                "shutter row {i} closes at {} µs",
                shutter.end_us
            )));
        }
        shutters.push(shutter);
    }
    if times.len() != count.len() || shutters.is_empty() {
        return Err(IoError::InvalidParameter(format!(
            "{} shutter times and {} shutter counts with {} used shutters",
            times.len(),
            count.len(),
            shutters.len()
        )));
    }
    Ok(shutters)
}

type Frame = (String, String, usize, PathBuf);

fn frames_in(dir: &Path) -> Result<Vec<Frame>, IoError> {
    let unread = |e| IoError::FileNotFound(dir.to_string_lossy().into_owned(), e);
    let mut frames = Vec::new();
    for entry in std::fs::read_dir(dir).map_err(unread)? {
        let path = entry.map_err(unread)?.path();
        if let Some((prefix, chunk, frame)) = name_parts(&path) {
            frames.push((prefix, chunk, frame, path));
        }
    }
    Ok(frames)
}

fn chunks_of(frames: &[Frame]) -> Vec<&str> {
    let mut chunks: Vec<&str> = frames.iter().map(|(_, c, _, _)| c.as_str()).collect();
    chunks.sort_unstable();
    chunks.dedup();
    chunks
}

/// The chunks of a raw frame-mode run folder, sorted as text.
///
/// # Errors
/// [`IoError::FileNotFound`] if the folder cannot be read.
pub fn fits_run_chunks(dir: &Path) -> Result<Vec<String>, IoError> {
    let frames = frames_in(dir)?;
    Ok(chunks_of(&frames).into_iter().map(String::from).collect())
}

/// The sidecars [`load_fits_run`] reads for each chunk.
const SIDECARS: [&str; 3] = ["Spectra.txt", "ShutterTimes.txt", "ShutterCount.txt"];

/// Whether chunk `other` holds the frames and sidecars of `chunk`, byte for byte.
///
/// Frames pair by number and each chunk's files are found under its own
/// prefix; a chunk whose frames have two prefixes equals none.
fn same_files(dir: &Path, frames: &[Frame], chunk: &str, other: &str) -> Result<bool, IoError> {
    let of = |c: &str| {
        let mut own: Vec<(usize, &str, &Path)> = frames
            .iter()
            .filter(|(_, chunk, _, _)| chunk == c)
            .map(|(prefix, _, frame, path)| (*frame, prefix.as_str(), path.as_path()))
            .collect();
        own.sort_unstable();
        own
    };
    let read = |path: &Path| {
        std::fs::read(path)
            .map_err(|e| IoError::FileNotFound(path.to_string_lossy().into_owned(), e))
    };
    let (a, b) = (of(chunk), of(other));
    let (Some(first), Some(second)) = (a.first(), b.first()) else {
        return Ok(false);
    };
    let (prefix, other_prefix) = (first.1, second.1);
    if a.len() != b.len()
        || a.iter().any(|f| f.1 != prefix)
        || b.iter().any(|f| f.1 != other_prefix)
    {
        return Ok(false);
    }
    for (x, y) in a.iter().zip(&b) {
        if x.0 != y.0 || read(x.2)? != read(y.2)? {
            return Ok(false);
        }
    }
    for suffix in SIDECARS {
        let own = dir.join(format!("{prefix}_{chunk}_{suffix}"));
        let theirs = dir.join(format!("{other_prefix}_{other}_{suffix}"));
        let same = match (own.is_file(), theirs.is_file()) {
            (true, true) => read(&own)? == read(&theirs)?,
            (false, false) => true,
            _ => false,
        };
        if !same {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Load one chunk of a single-shutter raw frame-mode run folder.
///
/// A last frame whose bin ends at the shutter's close is left out: in the
/// VENUS runs of this kind it holds several times its neighbours' counts.
///
/// # Arguments
/// * `dir` — The run folder.
/// * `chunk` — The chunk to load. `None` loads the folder's one chunk, or the
///   first of several, sorted as text, when all hold the same frames and
///   sidecars byte for byte.
///
/// # Errors
/// [`IoError::FileNotFound`] if the folder cannot be read;
/// [`IoError::NoMatchingFiles`] if no frames are found;
/// [`IoError::DimensionMismatch`] if frame sizes differ.
///
/// [`IoError::InvalidParameter`] if `chunk` is `None` and the folder holds
/// chunks that differ, or the run has more than one shutter.
///
/// [`IoError::InvalidParameter`] if the chunk's frames have two prefixes or
/// are not numbered 0 to n − 1, a sidecar is missing or disagrees with the
/// frames, or a frame is unreadable.
pub fn load_fits_run(dir: &Path, chunk: Option<&str>) -> Result<FitsRun, IoError> {
    let mut frames = frames_in(dir)?;
    let chunks = chunks_of(&frames);
    let mut duplicate_chunks = Vec::new();
    let chunk = match (chunk, chunks.as_slice()) {
        (Some(c), _) => c.to_string(),
        (None, [one]) => one.to_string(),
        (None, []) => {
            return Err(IoError::NoMatchingFiles {
                directory: dir.to_string_lossy().into_owned(),
                pattern: "<prefix>_<chunk>_<frame>.fits".into(),
            });
        }
        (None, many) => {
            for other in &many[1..] {
                if !same_files(dir, &frames, many[0], other)? {
                    return Err(IoError::InvalidParameter(format!(
                        "{} holds chunks {many:?}, and {other} differs from {}; name the one \
                         to load",
                        dir.display(),
                        many[0]
                    )));
                }
            }
            duplicate_chunks = many[1..].iter().map(|c| c.to_string()).collect();
            many[0].to_string()
        }
    };
    frames.retain(|(_, c, _, _)| *c == chunk);
    frames.sort_by_key(|(_, _, f, _)| *f);
    if frames.is_empty() {
        return Err(IoError::NoMatchingFiles {
            directory: dir.to_string_lossy().into_owned(),
            pattern: format!("<prefix>_{chunk}_<frame>.fits"),
        });
    }
    if let Some((i, (_, _, f, _))) = frames.iter().enumerate().find(|(i, (_, _, f, _))| f != i) {
        return Err(IoError::InvalidParameter(format!(
            "chunk {chunk} frame {f} is at position {i}; frames must be numbered 0 to n − 1"
        )));
    }
    let prefix = frames[0].0.clone();
    if let Some((other, _, f, _)) = frames.iter().find(|(p, _, _, _)| *p != prefix) {
        return Err(IoError::InvalidParameter(format!(
            "chunk {chunk} frame {f} is named {other}, not {prefix}"
        )));
    }

    let mut edges_us = read_tof_sidecar(
        &sidecar(dir, &prefix, &chunk, "Spectra.txt")?,
        Some(frames.len()),
    )?;
    let shutters = read_shutters(
        &sidecar(dir, &prefix, &chunk, "ShutterTimes.txt")?,
        &sidecar(dir, &prefix, &chunk, "ShutterCount.txt")?,
    )?;
    if let [_, _, ..] = shutters.as_slice() {
        return Err(IoError::InvalidParameter(format!(
            "{} shutters: the fit's contiguous bins cannot yet skip the closed time between \
             shutters",
            shutters.len()
        )));
    }
    // A last frame ending at the shutter's close holds several times its neighbours' counts.
    let bins = frames.len();
    let width = edges_us[bins] - edges_us[bins - 1];
    let kept = if bins > 1 && edges_us[bins] >= shutters[0].end_us - 1e-6 * width {
        edges_us.pop();
        bins - 1
    } else {
        bins
    };

    let first = read_fits_image(&frames[0].3)?;
    let (height, width) = first.dim();
    let mut counts = Array3::zeros((kept, height, width));
    counts.index_axis_mut(ndarray::Axis(0), 0).assign(&first);
    for (k, (_, _, _, path)) in frames.iter().enumerate().take(kept).skip(1) {
        let image = read_fits_image(path)?;
        if image.dim() != (height, width) {
            return Err(IoError::DimensionMismatch {
                expected: (width as u32, height as u32),
                got: (image.ncols() as u32, image.nrows() as u32),
                frame: k,
            });
        }
        counts.index_axis_mut(ndarray::Axis(0), k).assign(&image);
    }

    Ok(FitsRun {
        counts,
        edges_us,
        shutters,
        chunk,
        duplicate_chunks,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn card(text: &str) -> String {
        format!("{text:<80}")
    }

    /// A FITS file of 16-bit values `raw` stored with `BZERO = zero`.
    fn fits(width: usize, raw: &[i16], zero: f64) -> Vec<u8> {
        let mut header = [
            card("SIMPLE  =                    T"),
            card("BITPIX  =                   16"),
            card("NAXIS   =                    2"),
            card(&format!("NAXIS1  = {width:>20}")),
            card(&format!("NAXIS2  = {:>20}", raw.len() / width)),
            card(&format!("BZERO   = {zero:>20} / offset")),
            card("END"),
        ]
        .concat()
        .into_bytes();
        header.resize(BLOCK, b' ');
        header.extend(raw.iter().flat_map(|v| v.to_be_bytes()));
        header.resize(header.len().div_ceil(BLOCK) * BLOCK, 0);
        header
    }

    #[test]
    fn a_fits_image_reads_in_row_order_with_its_offset() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.fits");
        std::fs::write(&path, fits(3, &[0, 1, 2, -32768, 5, 7], 32768.0)).unwrap();
        let image = read_fits_image(&path).unwrap();
        assert_eq!(image.dim(), (2, 3));
        assert_eq!(image.row(0).to_vec(), vec![32768.0, 32769.0, 32770.0]);
        assert_eq!(image.row(1).to_vec(), vec![0.0, 32773.0, 32775.0]);

        std::fs::write(&path, fits(2, &[3, -1], 0.0)).unwrap();
        assert!(read_fits_image(&path).is_err());

        std::fs::write(&path, fits(1, &[1], 0.5)).unwrap();
        assert!(read_fits_image(&path).is_err());

        let mut scaled = fits(1, &[100], 0.0);
        scaled[5 * 80..6 * 80].copy_from_slice(card("BSCALE  =                 0.07").as_bytes());
        std::fs::write(&path, scaled).unwrap();
        assert!(read_fits_image(&path).is_err());

        let mut near = fits(1, &[-1], 1e15);
        near[6 * 80..8 * 80]
            .copy_from_slice((card("BSCALE  =   999999999999999.99") + &card("END")).as_bytes());
        std::fs::write(&path, near).unwrap();
        assert!(read_fits_image(&path).is_err());

        let mut least = fits(1, &[2], 0.0);
        least[6 * 80..8 * 80].copy_from_slice(
            (card("BSCALE  = -170141183460469231731687303715884105728") + &card("END")).as_bytes(),
        );
        std::fs::write(&path, least).unwrap();
        assert!(read_fits_image(&path).is_err());

        let mut cancel = fits(1, &[-1], 1e15);
        cancel[6 * 80..8 * 80]
            .copy_from_slice((card("BSCALE  =    999999999999999.5") + &card("END")).as_bytes());
        std::fs::write(&path, cancel).unwrap();
        assert!(read_fits_image(&path).is_err());

        let mut doubled = fits(1, &[3], 1.0);
        doubled[6 * 80..8 * 80]
            .copy_from_slice((card("BSCALE  =                    2") + &card("END")).as_bytes());
        std::fs::write(&path, doubled).unwrap();
        assert_eq!(read_fits_image(&path).unwrap()[[0, 0]], 7.0);

        let mut large = fits(1, &[1], 1e9);
        large[6 * 80..8 * 80]
            .copy_from_slice((card("BSCALE  =                  0.5") + &card("END")).as_bytes());
        std::fs::write(&path, large).unwrap();
        assert!(read_fits_image(&path).is_err());

        let mut half = fits(3, &[0, 1, 2, 3, 4, 5], 0.0);
        half[3 * 80 + 27..3 * 80 + 30].copy_from_slice(b"1.5");
        std::fs::write(&path, half).unwrap();
        assert!(read_fits_image(&path).is_err());
    }

    fn write_run(dir: &Path, chunk: &str, frames: &[[i16; 2]]) {
        for (k, f) in frames.iter().enumerate() {
            let name = format!("run_0_{chunk}_{k:05}.fits");
            std::fs::write(dir.join(name), fits(2, f, 0.0)).unwrap();
        }
        std::fs::write(
            dir.join(format!("run_0_{chunk}_SummedImg.fits")),
            fits(2, &[9, 9], 0.0),
        )
        .unwrap();
        let spectra = "1e-06\t5\r\n2e-06\t6\r\n3e-06\t7\r\n4.5e-06\t1\r\n";
        std::fs::write(dir.join(format!("run_0_{chunk}_Spectra.txt")), spectra).unwrap();
        let times = "0\t1e-06\t6e-06\r\n1\t0\t0\r\n";
        std::fs::write(dir.join(format!("run_0_{chunk}_ShutterTimes.txt")), times).unwrap();
        let count = "0\t100\r\n1\t0\r\n";
        std::fs::write(dir.join(format!("run_0_{chunk}_ShutterCount.txt")), count).unwrap();
    }

    #[test]
    fn a_run_loads_its_frames_edges_and_shutters() {
        let dir = tempfile::tempdir().unwrap();
        write_run(dir.path(), "114", &[[1, 2], [3, 4], [5, 6], [7, 8]]);
        let run = load_fits_run(dir.path(), None).unwrap();
        assert_eq!(run.counts.shape(), &[4, 1, 2]);
        assert_eq!(run.counts[[3, 0, 1]], 8.0);
        assert_eq!(run.edges_us.len(), 5);
        let close = |a: f64, b: f64| (a - b).abs() < 1e-9;
        for (&edge, expected) in run.edges_us.iter().zip([1.0, 2.0, 3.0, 4.5, 6.0]) {
            assert!(close(edge, expected));
        }
        let [s] = run.shutters[..] else {
            panic!("one shutter")
        };
        assert!(close(s.start_us, 1.0) && close(s.end_us, 7.0) && s.triggers == 100.0);

        let mut paused = run.clone();
        paused.limit_to_beam_pulses(95.0).unwrap();
        assert_eq!(paused.shutters[0].triggers, 95.0);
        assert!(paused.limit_to_beam_pulses(0.5).is_err());
        assert!(run.clone().limit_to_beam_pulses(101.0).is_err());
        let mut logged = run.clone();
        let mut charge = vec![1.0; 100];
        charge[..5].fill(0.0);
        assert_eq!(logged.apply_beam_charge(&charge).unwrap(), 95.0);
        assert_eq!(logged.shutters[0].triggers, 95.0);
        for charge in [
            vec![],
            vec![0.0; 100],
            vec![1.0; 99],
            vec![1.0; 101],
            vec![f64::NAN; 100],
            vec![f64::INFINITY; 100],
            vec![-1.0; 100],
            vec![f64::MAX; 100],
        ] {
            let mut copy = run.clone();
            assert!(copy.apply_beam_charge(&charge).is_err());
            assert_eq!(copy.shutters[0].triggers, 100.0);
        }
    }

    #[test]
    fn a_last_frame_ending_at_the_close_is_left_out_and_two_shutters_are_refused() {
        let dir = tempfile::tempdir().unwrap();
        write_run(dir.path(), "114", &[[1, 2], [3, 4], [5, 6], [7, 8]]);
        let times = dir.path().join("run_0_114_ShutterTimes.txt");
        std::fs::write(&times, "0\t1e-06\t5e-06\r\n1\t0\t0\r\n").unwrap();
        std::fs::write(
            dir.path().join("run_0_114_00003.fits"),
            fits(2, &[-1, 8], 0.0),
        )
        .unwrap();
        let run = load_fits_run(dir.path(), None).unwrap();
        assert_eq!(run.counts.shape(), &[3, 1, 2]);
        assert_eq!(run.edges_us.len(), 4);
        assert!((run.edges_us[3] - 4.5).abs() < 1e-9);

        std::fs::write(&times, "0\t1e-06\t2.5e-06\r\n1\t5e-07\t2e-06\r\n").unwrap();
        let count = dir.path().join("run_0_114_ShutterCount.txt");
        std::fs::write(&count, "0\t100\r\n1\t90\r\n").unwrap();
        assert!(load_fits_run(dir.path(), None).is_err());
    }

    #[test]
    fn a_folder_of_chunks_with_the_same_files_loads_the_first() {
        let dir = tempfile::tempdir().unwrap();
        let frames = [[1, 2], [3, 4], [5, 6], [7, 8]];
        write_run(dir.path(), "119", &frames);
        write_run(dir.path(), "118", &frames);
        assert_eq!(fits_run_chunks(dir.path()).unwrap(), ["118", "119"]);
        let run = load_fits_run(dir.path(), None).unwrap();
        assert_eq!(run.chunk, "118");
        assert_eq!(run.duplicate_chunks, ["119"]);
        assert_eq!(run.counts[[3, 0, 1]], 8.0);
        let named = load_fits_run(dir.path(), Some("119")).unwrap();
        assert_eq!(named.chunk, "119");
        assert!(named.duplicate_chunks.is_empty());

        let rename = |from: &str, to: &str| {
            for entry in std::fs::read_dir(dir.path()).unwrap() {
                let name = entry.unwrap().file_name().into_string().unwrap();
                if let Some(rest) = name.strip_prefix(from) {
                    let renamed = dir.path().join(format!("{to}{rest}"));
                    std::fs::rename(dir.path().join(&name), renamed).unwrap();
                }
            }
        };
        rename("run_0_119_", "other_119_");
        let run = load_fits_run(dir.path(), None).unwrap();
        assert_eq!(run.chunk, "118");
        assert_eq!(run.duplicate_chunks, ["119"]);
        rename("other_119_00002", "run_0_119_00002");
        let refusal = load_fits_run(dir.path(), None).unwrap_err().to_string();
        assert!(refusal.contains("119 differs from 118"), "{refusal}");

        let one = tempfile::tempdir().unwrap();
        write_run(one.path(), "114", &frames);
        let run = load_fits_run(one.path(), None).unwrap();
        assert_eq!(run.chunk, "114");
        assert!(run.duplicate_chunks.is_empty());
        assert!(fits_run_chunks(&one.path().join("absent")).is_err());
    }

    #[test]
    fn a_folder_of_chunks_that_differ_needs_the_chunk_named() {
        let frames = [[1, 2], [3, 4], [5, 6], [7, 8]];
        type Change = fn(&Path);
        let differing: [(&str, Change); 5] = [
            ("a count", |dir| {
                std::fs::write(dir.join("run_0_119_00002.fits"), fits(2, &[5, 7], 0.0)).unwrap()
            }),
            ("a frame missing", |dir| {
                std::fs::remove_file(dir.join("run_0_119_00003.fits")).unwrap()
            }),
            ("a bin edge", |dir| {
                let spectra = "1e-06\t5\r\n2e-06\t6\r\n3e-06\t7\r\n4.6e-06\t1\r\n";
                std::fs::write(dir.join("run_0_119_Spectra.txt"), spectra).unwrap()
            }),
            ("a trigger count", |dir| {
                std::fs::write(dir.join("run_0_119_ShutterCount.txt"), "0\t99\r\n1\t0\r\n").unwrap()
            }),
            ("a sidecar missing", |dir| {
                std::fs::remove_file(dir.join("run_0_119_ShutterTimes.txt")).unwrap()
            }),
        ];
        for (what, change) in differing {
            let dir = tempfile::tempdir().unwrap();
            write_run(dir.path(), "118", &frames);
            write_run(dir.path(), "119", &frames);
            change(dir.path());
            let refusal = load_fits_run(dir.path(), None).unwrap_err().to_string();
            assert!(
                refusal.contains("119 differs from 118"),
                "{what}: {refusal}"
            );
            assert_eq!(
                load_fits_run(dir.path(), Some("118"))
                    .unwrap()
                    .counts
                    .shape()[0],
                4,
                "{what}"
            );
        }

        let dir = tempfile::tempdir().unwrap();
        write_run(dir.path(), "118", &frames);
        write_run(dir.path(), "119", &frames);
        write_run(dir.path(), "120", &frames);
        std::fs::write(
            dir.path().join("run_0_120_00000.fits"),
            fits(2, &[2, 2], 0.0),
        )
        .unwrap();
        let refusal = load_fits_run(dir.path(), None).unwrap_err().to_string();
        assert!(refusal.contains("120 differs from 118"), "{refusal}");

        std::fs::remove_file(dir.path().join("run_0_118_00002.fits")).unwrap();
        assert!(load_fits_run(dir.path(), Some("118")).is_err());
        std::fs::write(
            dir.path().join("other_0_118_00002.fits"),
            fits(2, &[1, 1], 0.0),
        )
        .unwrap();
        assert!(load_fits_run(dir.path(), Some("118")).is_err());
    }

    #[test]
    fn shutter_rows_need_every_index_and_whole_triggers() {
        let dir = tempfile::tempdir().unwrap();
        write_run(dir.path(), "114", &[[1, 2], [3, 4], [5, 6], [7, 8]]);
        let count = dir.path().join("run_0_114_ShutterCount.txt");
        let times = dir.path().join("run_0_114_ShutterTimes.txt");
        std::fs::write(&count, "0\t100.5\r\n1\t0\r\n").unwrap();
        assert!(load_fits_run(dir.path(), None).is_err());
        std::fs::write(&count, "0\t100\r\n2\t90\r\n").unwrap();
        std::fs::write(&times, "0\t1e-06\t2.5e-06\r\n2\t5e-07\t2e-06\r\n").unwrap();
        assert!(load_fits_run(dir.path(), None).is_err());
    }
}

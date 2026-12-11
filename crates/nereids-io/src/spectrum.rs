use crate::error::IoError;
use std::path::Path;

/// Whether spectrum values represent TOF or energy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum SpectrumUnit {
    /// Values are TOF bin edges/centers in microseconds.
    TofMicroseconds,
    /// Values are energy bin edges/centers in eV.
    EnergyEv,
}

/// Whether values are bin edges (N+1 for N bins) or bin centers (N for N bins).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum SpectrumValueKind {
    /// N+1 values defining the boundaries of N bins.
    BinEdges,
    /// N values at the center of each bin.
    BinCenters,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SpectrumFormat {
    /// Values in microseconds or electronvolts.
    AxisValues,
    /// Left edges in seconds with an extrapolated final edge.
    FrameStartsSeconds,
}

/// Read the first numeric column of a time-of-flight or energy axis.
///
/// Blank lines, comments and one leading header are accepted. Values must increase strictly.
/// Frame starts convert from seconds to microseconds and the last frame repeats the preceding width.
///
/// # Arguments
/// * `path` — Comma-, tab- or whitespace-delimited spectrum file.
/// * `format` — Interpretation of the numeric column.
/// * `n_frames` — Optional frame count for checking the returned axis length.
///
/// # Errors
/// Rejects non-finite values, non-increasing axes, fewer than two rows and incompatible frame counts.
pub fn read(
    path: &Path,
    format: SpectrumFormat,
    n_frames: Option<usize>,
) -> Result<Vec<f64>, IoError> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| IoError::FileNotFound(path.display().to_string(), e))?;
    let mut values = parse_values(&text)?;
    let rows = values.len();
    if format == SpectrumFormat::FrameStartsSeconds {
        if values[0] < 0.0 {
            return Err(IoError::InvalidParameter(
                "Frame start times must be non-negative".into(),
            ));
        }
        for v in &mut values {
            *v *= 1e6;
        }
        let last = values[rows - 1];
        values.push(last + (last - values[rows - 2]));
    }
    validate_monotonic(&values)?;
    if let Some(n) = n_frames
        && !(rows == n || (format == SpectrumFormat::AxisValues && rows.checked_sub(1) == Some(n)))
    {
        return Err(IoError::ShapeMismatch(format!(
            "Spectrum has {rows} rows for {n} frames"
        )));
    }
    Ok(values)
}

pub(crate) fn validate_monotonic(values: &[f64]) -> Result<(), IoError> {
    for (i, &v) in values.iter().enumerate() {
        if !v.is_finite() || (i > 0 && v <= values[i - 1]) {
            return Err(IoError::InvalidParameter(format!(
                "Spectrum must be finite and strictly increasing at index {i}, got {v}"
            )));
        }
    }
    Ok(())
}

fn parse_values(text: &str) -> Result<Vec<f64>, IoError> {
    let mut values = Vec::new();
    let mut skipped_header = false;

    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let first_token = trimmed
            .split(|c: char| c == ',' || c == '\t' || c.is_ascii_whitespace())
            .next()
            .unwrap_or("")
            .trim();

        match first_token.parse::<f64>() {
            Ok(val) => {
                if !val.is_finite() {
                    return Err(IoError::InvalidParameter(format!(
                        "Non-finite value in spectrum file: {}",
                        val
                    )));
                }
                values.push(val);
            }
            Err(_) => {
                if !skipped_header && values.is_empty() {
                    skipped_header = true;
                    continue;
                }
                return Err(IoError::InvalidParameter(format!(
                    "Unparseable value in spectrum file: '{}'",
                    first_token
                )));
            }
        }
    }

    if values.len() < 2 {
        return Err(IoError::InvalidParameter(
            "Spectrum file must contain at least 2 values".into(),
        ));
    }

    Ok(values)
}

#[cfg(test)]
mod tests;

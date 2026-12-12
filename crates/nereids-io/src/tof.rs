//! Time-of-flight bin conversion for imaging data.

use ndarray::Array1;
use nereids_core::units::EnergyScale;

use crate::error::IoError;

/// Beamline parameters for TOF-to-energy conversion.
#[derive(Debug, Clone, Copy, Default)]
pub struct BeamlineParams {
    /// Total source-to-detector flight path in meters, or zero if unknown.
    pub flight_path_m: f64,
    /// Delay time in microseconds (electronic/moderator delay).
    pub delay_us: f64,
}

/// Return energies at the detector time midpoints.
///
/// # Arguments
/// * `tof_edges` — TOF bin edges in μs, ascending.
/// * `params` — Beamline parameters.
///
/// # Returns
/// Energy bin centers in eV, ascending order. Length = len(tof_edges) - 1.
pub fn tof_edges_to_energy_centers(
    tof_edges: &[f64],
    params: &BeamlineParams,
) -> Result<Array1<f64>, IoError> {
    use nereids_core::records::{Axis, SpectrumUnit, SpectrumValueKind};
    if params.flight_path_m <= 0. {
        return Err(IoError::InvalidParameter(
            "Supply a positive flight path.".into(),
        ));
    }
    let axis = Axis {
        values: tof_edges.to_vec(),
        unit: SpectrumUnit::TofMicroseconds,
        kind: SpectrumValueKind::BinEdges,
    };
    let scale = EnergyScale {
        t0_us: params.delay_us,
        flight_path_m: params.flight_path_m,
    };
    let mut energies = axis
        .energies(scale)
        .map_err(|e| IoError::InvalidParameter(e.to_string()))?;
    energies.reverse();
    Ok(Array1::from_vec(energies))
}

/// Generate linearly-spaced TOF bin edges.
///
/// # Arguments
/// * `tof_min` — Minimum TOF in μs.
/// * `tof_max` — Maximum TOF in μs.
/// * `n_bins` — Number of bins (returns n_bins + 1 edges).
///
/// # Errors
/// Returns `IoError::InvalidParameter` if:
/// - `n_bins` is zero
/// - `tof_min` or `tof_max` is non-finite (NaN or Inf)
/// - `tof_min` is negative
/// - `tof_max <= tof_min`
#[cfg(any(feature = "hdf5", test))]
pub(crate) fn linspace_tof_edges(
    tof_min: f64,
    tof_max: f64,
    n_bins: usize,
) -> Result<Vec<f64>, IoError> {
    if n_bins == 0 {
        return Err(IoError::InvalidParameter("n_bins must be positive".into()));
    }
    if !tof_min.is_finite() || !tof_max.is_finite() {
        return Err(IoError::InvalidParameter(
            "TOF bounds must be finite".into(),
        ));
    }
    if tof_min < 0.0 {
        return Err(IoError::InvalidParameter(format!(
            "tof_min ({}) must be non-negative",
            tof_min
        )));
    }
    if tof_max <= tof_min {
        return Err(IoError::InvalidParameter(format!(
            "tof_max ({}) must be greater than tof_min ({})",
            tof_max, tof_min
        )));
    }
    let dt = (tof_max - tof_min) / n_bins as f64;
    Ok((0..=n_bins).map(|i| tof_min + i as f64 * dt).collect())
}

#[cfg(test)]
mod tests;

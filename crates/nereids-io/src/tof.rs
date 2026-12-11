//! Time-of-flight bin conversion for imaging data.

use ndarray::Array1;
use nereids_core::units::EnergyScale;

use crate::error::IoError;

/// VENUS beamline parameters for TOF-to-energy conversion.
#[derive(Debug, Clone, Copy)]
pub struct BeamlineParams {
    /// Total flight path in meters (source to detector).
    pub flight_path_m: f64,
    /// Delay time in microseconds (electronic/moderator delay).
    pub delay_us: f64,
}

impl Default for BeamlineParams {
    fn default() -> Self {
        Self {
            flight_path_m: 25.0,
            delay_us: 0.0,
        }
    }
}

/// Convert ascending detector time edges in microseconds to ascending energy edges in eV.
///
/// # Arguments
/// * `tof_edges` — TOF bin edges in microseconds, ascending.
/// * `params` — Beamline parameters (flight path, delay).
///
/// # Returns
/// Energy bin edges in eV, ascending order.
pub(crate) fn tof_edges_to_energy(
    tof_edges: &[f64],
    params: &BeamlineParams,
) -> Result<Array1<f64>, IoError> {
    if tof_edges.len() < 2 {
        return Err(IoError::InvalidParameter(
            "Need at least 2 TOF bin edges".into(),
        ));
    }

    if !params.flight_path_m.is_finite() || params.flight_path_m <= 0.0 {
        return Err(IoError::InvalidParameter(
            "Flight path must be finite and positive".into(),
        ));
    }

    if !params.delay_us.is_finite() {
        return Err(IoError::InvalidParameter(
            "Delay time must be finite".into(),
        ));
    }

    let scale = EnergyScale {
        t0_us: params.delay_us,
        flight_path_m: params.flight_path_m,
    };
    let mut energies: Vec<f64> = Vec::with_capacity(tof_edges.len());
    for (i, &tof) in tof_edges.iter().enumerate() {
        if !tof.is_finite() {
            return Err(IoError::InvalidParameter(format!(
                "TOF edge is non-finite ({}) at index {}",
                tof, i
            )));
        }
        let corrected_tof = tof - params.delay_us;
        if !corrected_tof.is_finite() || corrected_tof <= 0.0 {
            return Err(IoError::InvalidParameter(format!(
                "TOF edge {:.6} us minus delay {:.6} us is non-positive or non-finite at index {}",
                tof, params.delay_us, i
            )));
        }
        energies.push(scale.energy_ev(tof));
    }

    energies.reverse();
    Ok(Array1::from_vec(energies))
}

/// Return the geometric means of adjacent energy edges.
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
    let edges = tof_edges_to_energy(tof_edges, params)?;
    let n = edges.len() - 1;
    let centers: Vec<f64> = (0..n).map(|i| (edges[i] * edges[i + 1]).sqrt()).collect();
    Ok(Array1::from_vec(centers))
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

//! Time-of-flight to energy conversion for imaging data.
//!
//! VENUS beamline data is recorded in time-of-flight bins. This module converts
//! TOF bin edges/centers to neutron energy using E = ½·m_n·(L/t)².
//!
//! The core conversion functions live in `nereids_core::constants`; this module
//! provides the imaging-specific wrappers for working with TOF bin arrays and
//! spectra aligned to energy grids.

use ndarray::Array1;
use nereids_core::constants;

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
            flight_path_m: 25.0, // VENUS nominal flight path
            delay_us: 0.0,
        }
    }
}

/// Convert an array of TOF bin edges (μs) to energy bin edges (eV).
///
/// Energies are returned in descending order (longer TOF = lower energy,
/// but the array is reversed so energies are ascending for physics routines).
///
/// # Arguments
/// * `tof_edges` — TOF bin edges in microseconds, ascending.
/// * `params` — Beamline parameters (flight path, delay).
///
/// # Returns
/// Energy bin edges in eV, ascending order.
pub fn tof_edges_to_energy(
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
        energies.push(constants::tof_to_energy(
            corrected_tof,
            params.flight_path_m,
        ));
    }

    // TOF ascending → energy descending. Reverse to get ascending energies.
    energies.reverse();
    Ok(Array1::from_vec(energies))
}

/// Convert TOF bin edges to energy bin centers.
///
/// Returns the geometric mean of adjacent energy bin edges, which is
/// more physically appropriate for log-spaced energy grids.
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
pub fn linspace_tof_edges(tof_min: f64, tof_max: f64, n_bins: usize) -> Result<Vec<f64>, IoError> {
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
mod tests {
    use super::*;

    #[test]
    fn test_tof_to_energy_roundtrip() {
        let params = BeamlineParams {
            flight_path_m: 25.0,
            delay_us: 0.0,
        };

        // Create TOF edges covering 1-100 eV energy range
        let e_low = 1.0;
        let e_high = 100.0;
        let tof_high = constants::energy_to_tof(e_low, params.flight_path_m);
        let tof_low = constants::energy_to_tof(e_high, params.flight_path_m);

        let tof_edges = linspace_tof_edges(tof_low, tof_high, 100).unwrap();
        let energy_edges = tof_edges_to_energy(&tof_edges, &params).unwrap();

        // After reversing: first energy ≈ e_low, last energy ≈ e_high (ascending)
        assert!(
            (energy_edges[0] - e_low).abs() / e_low < 0.01,
            "First energy {} != expected {}",
            energy_edges[0],
            e_low,
        );

        let last = energy_edges[energy_edges.len() - 1];
        assert!(
            (last - e_high).abs() / e_high < 0.01,
            "Last energy {} != expected {}",
            last,
            e_high,
        );

        // Edges are linspaced in TOF, so energies fall; the reverse makes them ascend.
        for i in 1..energy_edges.len() {
            assert!(
                energy_edges[i] >= energy_edges[i - 1],
                "Energies not ascending at index {}: {} < {}",
                i,
                energy_edges[i],
                energy_edges[i - 1],
            );
        }
    }

    #[test]
    fn test_tof_to_energy_with_delay() {
        let params_no_delay = BeamlineParams {
            flight_path_m: 25.0,
            delay_us: 0.0,
        };
        let params_with_delay = BeamlineParams {
            flight_path_m: 25.0,
            delay_us: 10.0,
        };

        let tof_edges = vec![100.0, 200.0, 300.0];

        let e_no_delay = tof_edges_to_energy(&tof_edges, &params_no_delay).unwrap();
        let e_with_delay = tof_edges_to_energy(&tof_edges, &params_with_delay).unwrap();

        // With delay subtracted, effective TOF is shorter → energies are higher
        for i in 0..e_no_delay.len() {
            assert!(
                e_with_delay[i] >= e_no_delay[i],
                "Delayed energy should be >= no-delay at index {}",
                i,
            );
        }
    }

    #[test]
    fn test_energy_centers_geometric_mean() {
        let params = BeamlineParams {
            flight_path_m: 25.0,
            delay_us: 0.0,
        };
        let tof_edges = vec![100.0, 200.0, 300.0, 400.0];
        let edges = tof_edges_to_energy(&tof_edges, &params).unwrap();
        let centers = tof_edges_to_energy_centers(&tof_edges, &params).unwrap();

        assert_eq!(centers.len(), edges.len() - 1);
        for i in 0..centers.len() {
            let expected = (edges[i] * edges[i + 1]).sqrt();
            assert!(
                (centers[i] - expected).abs() < 1e-10,
                "Center[{}] = {}, expected {}",
                i,
                centers[i],
                expected,
            );
        }
    }

    #[test]
    fn test_linspace_tof_edges() {
        let edges = linspace_tof_edges(100.0, 200.0, 5).unwrap();
        assert_eq!(edges.len(), 6);
        assert!((edges[0] - 100.0).abs() < 1e-10);
        assert!((edges[5] - 200.0).abs() < 1e-10);
        assert!((edges[1] - 120.0).abs() < 1e-10);
    }

    #[test]
    fn linspace_tof_edges_rejects_invalid_ranges() {
        let cases = [
            ("Inf tof_min", f64::INFINITY, 200.0, 10),
            ("Inf tof_max", 100.0, f64::INFINITY, 10),
            ("-Inf tof_min", f64::NEG_INFINITY, 200.0, 10),
            ("NaN tof_min", f64::NAN, 200.0, 10),
            ("NaN tof_max", 100.0, f64::NAN, 10),
            ("n_bins == 0", 100.0, 200.0, 0),
            ("tof_max < tof_min", 200.0, 100.0, 10),
            ("tof_max == tof_min", 100.0, 100.0, 10),
            ("negative tof_min", -10.0, 200.0, 10),
        ];
        for (label, tof_min, tof_max, n_bins) in cases {
            assert!(
                linspace_tof_edges(tof_min, tof_max, n_bins).is_err(),
                "should reject {label}"
            );
        }
    }

    #[test]
    fn tof_edges_to_energy_rejects_invalid_inputs() {
        let tof_edges = vec![100.0, 200.0, 300.0];
        let params = |flight_path_m, delay_us| BeamlineParams {
            flight_path_m,
            delay_us,
        };
        let cases: [(&str, Vec<f64>, BeamlineParams); 7] = [
            ("one edge", vec![100.0], BeamlineParams::default()),
            ("NaN flight path", tof_edges.clone(), params(f64::NAN, 0.0)),
            (
                "Inf flight path",
                tof_edges.clone(),
                params(f64::INFINITY, 0.0),
            ),
            ("NaN delay", tof_edges.clone(), params(25.0, f64::NAN)),
            ("NaN edge", vec![100.0, f64::NAN, 300.0], params(25.0, 0.0)),
            (
                "Inf edge",
                vec![100.0, f64::INFINITY, 300.0],
                params(25.0, 0.0),
            ),
            (
                "-Inf edge",
                vec![f64::NEG_INFINITY, 200.0, 300.0],
                params(25.0, 0.0),
            ),
        ];
        for (label, edges, params) in cases {
            assert!(
                tof_edges_to_energy(&edges, &params).is_err(),
                "should reject {label}"
            );
        }
    }
}

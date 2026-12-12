use crate::{AnalysisError, Geometry};
use nereids_core::units::EnergyScale;
use serde::{Deserialize, Serialize};
pub(crate) fn exclusion_mask(
    energies: &[f64],
    flagged: &[bool],
    window: Option<(f64, f64)>,
) -> Result<Vec<bool>, AnalysisError> {
    if !flagged.is_empty() && flagged.len() != energies.len() {
        return Err(AnalysisError::Input(
            "Supply one exclusion flag per measured bin.".into(),
        ));
    }
    if window.is_some_and(|(lo, hi)| !(lo.is_finite() && hi.is_finite() && lo > 0. && lo <= hi)) {
        return Err(AnalysisError::Input(
            "Enter a positive, ordered energy window.".into(),
        ));
    }
    Ok(energies
        .iter()
        .enumerate()
        .map(|(i, e)| {
            flagged.get(i) == Some(&true) || window.is_some_and(|(lo, hi)| !(lo..=hi).contains(e))
        })
        .collect())
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Spacing {
    Linear,
    Log,
}

pub fn energy_grid(
    low: f64,
    high: f64,
    n: usize,
    spacing: Spacing,
) -> Result<Vec<f64>, AnalysisError> {
    let range = crate::defaults::ENERGY_POINTS;
    if !range.contains(&n) {
        return Err(AnalysisError::Input(
            format!(
                "Choose between {} and {} energy points.",
                range.start(),
                range.end()
            )
            .into(),
        ));
    }
    grid(low, high, n, spacing)
}

pub fn frame_centers(low: f64, high: f64, frames: usize) -> Result<Vec<f64>, AnalysisError> {
    grid(low, high, frames, Spacing::Linear)
}

fn grid(low: f64, high: f64, n: usize, spacing: Spacing) -> Result<Vec<f64>, AnalysisError> {
    if !(low.is_finite() && high.is_finite() && low > 0. && high > low && n >= 2) {
        return Err(AnalysisError::Input(
            "Enter positive increasing energy limits and at least two points.".into(),
        ));
    }
    Ok(match spacing {
        Spacing::Linear => ndarray::Array1::linspace(low, high, n).to_vec(),
        Spacing::Log => ndarray::Array1::linspace(low.ln(), high.ln(), n)
            .mapv(f64::exp)
            .to_vec(),
    })
}

pub fn detector_time(energy_ev: f64, geometry: Geometry) -> Option<f64> {
    let t = energy_scale(geometry, true).ok()?.tof_us(energy_ev);
    t.is_finite().then_some(t)
}

pub fn energy_scale(geometry: Geometry, physical: bool) -> Result<EnergyScale, AnalysisError> {
    if !physical && (geometry.flight_path_m.is_none() || geometry.time_zero_us.is_none()) {
        return Ok(EnergyScale::nominal(1.));
    }
    match (geometry.time_zero_us, geometry.flight_path_m) {
        (Some(t), Some(l)) if t.is_finite() && l.is_finite() && l > 0. => Ok(EnergyScale {
            t0_us: t,
            flight_path_m: l,
        }),
        _ => Err(AnalysisError::Geometry(
            "Enter a time origin and a positive flight path.".into(),
        )),
    }
}

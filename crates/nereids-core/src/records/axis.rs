use super::RecordError;
use crate::units::EnergyScale;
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

use serde::{Deserialize, Serialize};
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Axis {
    pub values: Vec<f64>,
    pub unit: SpectrumUnit,
    pub kind: SpectrumValueKind,
}

impl Axis {
    /// The count likelihood needs detector bins in increasing time order.
    pub fn increasing_time_edges(&self) -> bool {
        self.kind == SpectrumValueKind::BinEdges
            && self.values.windows(2).all(|w| match self.unit {
                SpectrumUnit::EnergyEv => w[0] > w[1],
                SpectrumUnit::TofMicroseconds => w[0] < w[1],
            })
    }

    fn times(&self, scale: EnergyScale) -> Result<Vec<f64>, RecordError> {
        if self.values.len()
            < if self.kind == SpectrumValueKind::BinEdges {
                2
            } else {
                1
            }
        {
            return Err(RecordError::Input(
                "Supply a spectrum axis for every detector bin.".into(),
            ));
        }
        let limit = scale.t0_us + scale.light_time_us();
        if !limit.is_finite() || scale.flight_path_m <= 0. {
            return Err(RecordError::Geometry(format!(
                "Invalid flight path {} m or time zero {} µs. Supply a finite positive path and a finite detector threshold.",
                scale.flight_path_m, scale.t0_us
            )));
        }
        self.values
            .iter()
            .map(|&v| {
                let t = match self.unit {
                    SpectrumUnit::EnergyEv => scale.tof_us(v),
                    SpectrumUnit::TofMicroseconds => v,
                };
                if scale.energy_ev(t).is_finite() {
                    Ok(t)
                } else {
                    let input = match self.unit {
                        SpectrumUnit::EnergyEv => format!("Detector time {t} µs for {v} eV"),
                        SpectrumUnit::TofMicroseconds => format!("Detector time {t} µs"),
                    };
                    Err(RecordError::Geometry(format!(
                        "{input} is invalid. Detector times must be finite and exceed {limit} µs (time zero plus the light transit time L/c). Check the flight path and axis units."
                    )))
                }
            })
            .collect()
    }

    pub fn detector_times(&self, scale: EnergyScale) -> Result<Vec<f64>, RecordError> {
        let times = self.times(scale)?;
        Ok(match self.kind {
            SpectrumValueKind::BinEdges => times.windows(2).map(|w| w[0].midpoint(w[1])).collect(),
            SpectrumValueKind::BinCenters => times,
        })
    }

    pub fn bin_edges_us(&self, scale: EnergyScale) -> Result<Option<Vec<f64>>, RecordError> {
        (self.kind == SpectrumValueKind::BinEdges)
            .then(|| self.times(scale))
            .transpose()
    }

    pub fn energies(&self, scale: EnergyScale) -> Result<Vec<f64>, RecordError> {
        if self.unit == SpectrumUnit::EnergyEv
            && self.kind == SpectrumValueKind::BinCenters
            && self.values.iter().all(|v| v.is_finite() && *v > 0.)
            && !self.values.is_empty()
        {
            return Ok(self.values.clone());
        }
        self.detector_times(scale)?
            .into_iter()
            .map(|t| {
                let e = scale.energy_ev(t);
                if e.is_finite() && e > 0. {
                    Ok(e)
                } else {
                    Err(RecordError::Geometry(
                        "Enter a positive flight path and check the time origin.".into(),
                    ))
                }
            })
            .collect()
    }
}

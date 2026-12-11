use crate::records::AnalysisError;
use crate::spectrum::{SpectrumUnit, SpectrumValueKind};
use nereids_core::units::EnergyScale;
use serde::{Deserialize, Serialize};
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Axis {
    pub values: Vec<f64>,
    pub unit: SpectrumUnit,
    pub kind: SpectrumValueKind,
}

impl Axis {
    fn times(&self, scale: EnergyScale) -> Result<Vec<f64>, AnalysisError> {
        if self.values.len()
            < if self.kind == SpectrumValueKind::BinEdges {
                2
            } else {
                1
            }
        {
            return Err(AnalysisError::Input(
                "Supply a spectrum axis for every detector bin.".into(),
            ));
        }
        self.values
            .iter()
            .map(|&v| {
                let t = match self.unit {
                    SpectrumUnit::EnergyEv => scale.tof_us(v),
                    SpectrumUnit::TofMicroseconds => v,
                };
                if t.is_finite() && t > scale.t0_us {
                    Ok(t)
                } else {
                    Err(AnalysisError::Geometry(
                        "Check the flight path, axis units and time origin.".into(),
                    ))
                }
            })
            .collect()
    }

    pub fn detector_times(&self, scale: EnergyScale) -> Result<Vec<f64>, AnalysisError> {
        let times = self.times(scale)?;
        Ok(match self.kind {
            SpectrumValueKind::BinEdges => times.windows(2).map(|w| w[0].midpoint(w[1])).collect(),
            SpectrumValueKind::BinCenters => times,
        })
    }

    pub fn bin_edges_us(&self, scale: EnergyScale) -> Result<Option<Vec<f64>>, AnalysisError> {
        (self.kind == SpectrumValueKind::BinEdges)
            .then(|| self.times(scale))
            .transpose()
    }

    pub fn energies(&self, scale: EnergyScale) -> Result<Vec<f64>, AnalysisError> {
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
                    Err(AnalysisError::Geometry(
                        "Enter a positive flight path and check the time origin.".into(),
                    ))
                }
            })
            .collect()
    }
}

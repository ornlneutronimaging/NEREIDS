use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum FlightPathReason {
    MeasuredTime,
    Calibration,
    Broadening,
    EnergyScale,
}

impl FlightPathReason {
    pub const fn message(self) -> &'static str {
        match self {
            Self::MeasuredTime => {
                "A flight path is required to convert measured times to energy. Supply its value in metres."
            }
            Self::Calibration => {
                "A flight path is required to apply the reference calibration. Supply its value in metres."
            }
            Self::Broadening => {
                "A flight path is required for instrument broadening. Supply its value in metres."
            }
            Self::EnergyScale => {
                "A flight path is required to fit the energy scale. Supply its value in metres."
            }
        }
    }
    pub fn missing(self, geometry: Geometry) -> Option<&'static str> {
        if !geometry
            .flight_path_m
            .is_some_and(|v| v.is_finite() && v > 0.)
        {
            Some(self.message())
        } else if !geometry.time_zero_us.is_some_and(f64::is_finite) {
            Some("Enter the detector time origin in microseconds.")
        } else {
            None
        }
    }
}

pub fn flight_path_reason(
    unit: SpectrumUnit,
    calibrated: bool,
    resolution: bool,
    energy_scale: bool,
) -> Option<FlightPathReason> {
    if unit == SpectrumUnit::TofMicroseconds {
        Some(FlightPathReason::MeasuredTime)
    } else if calibrated {
        Some(FlightPathReason::Calibration)
    } else if resolution {
        Some(FlightPathReason::Broadening)
    } else if energy_scale {
        Some(FlightPathReason::EnergyScale)
    } else {
        None
    }
}

pub fn has_broadening(settings: &FitSettings) -> bool {
    !matches!(
        settings.instrument,
        None | Some(crate::TransmissionInstrument::NoBroadening)
    )
}

pub fn requires_flight_path(dataset: &Dataset, settings: &FitSettings) -> Option<FlightPathReason> {
    flight_path_reason(
        dataset.axis.unit,
        false,
        has_broadening(settings),
        matches!(settings.flight_path_m, Some(Param::Free { .. }))
            || matches!(settings.time_zero_us, Some(Param::Free { .. })),
    )
}

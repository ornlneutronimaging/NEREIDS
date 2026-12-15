use super::*;
use crate::records::{Geometry, SavedResolution, TransmissionInstrument};

#[derive(serde::Serialize, serde::Deserialize)]
struct Acquisition {
    geometry: Geometry,
    proton_charges: [f64; 2],
    exposure_override: Option<f64>,
    #[serde(default)]
    exposure_entered: Option<bool>,
    #[serde(default)]
    event_window_entered: bool,
    #[serde(default)]
    offset_subtracted: Option<bool>,
    #[serde(default)]
    supplied_units: [Option<SuppliedUnit>; 2],
}

pub(super) fn write_acquisition(g: &hdf5::Group, s: &ProjectSnapshot) -> Result<(), IoError> {
    fields::write(
        g,
        "acquisition",
        &Acquisition {
            geometry: Geometry {
                time_zero_us: s.delay_us.is_finite().then_some(s.delay_us),
                flight_path_m: (s.flight_path_m > 0.).then_some(s.flight_path_m),
            },
            proton_charges: [s.proton_charge_sample, s.proton_charge_ob],
            exposure_override: s.counts_charge_ratio_override,
            exposure_entered: s.exposure_entered,
            event_window_entered: s.event_window_entered,
            offset_subtracted: s.offset_subtracted,
            supplied_units: s.supplied_units.clone(),
        },
    )
}

pub(super) fn read_acquisition(g: &hdf5::Group, s: &mut ProjectSnapshot) -> Result<(), IoError> {
    let a: Acquisition = fields::read(g, "acquisition")?;
    s.flight_path_m = a.geometry.flight_path_m.unwrap_or_default();
    s.delay_us = a.geometry.time_zero_us.unwrap_or(f64::NAN);
    [s.proton_charge_sample, s.proton_charge_ob] = a.proton_charges;
    s.counts_charge_ratio_override = a.exposure_override;
    s.exposure_entered = a.exposure_entered;
    s.event_window_entered = a.event_window_entered;
    s.offset_subtracted = a.offset_subtracted;
    s.supplied_units = a.supplied_units;
    Ok(())
}

fn instrument_controls(s: &ProjectSnapshot) -> (bool, &str, Option<f64>, Option<f64>) {
    match &s.transmission.instrument {
        Some(TransmissionInstrument::Gaussian(p)) => {
            (true, "gaussian", Some(p[0].start()), Some(p[1].start()))
        }
        Some(TransmissionInstrument::Measured(SavedResolution::Gaussian { widths: p })) => {
            (true, "gaussian", Some(p[0]), Some(p[1]))
        }
        Some(
            TransmissionInstrument::Tabulated { .. }
            | TransmissionInstrument::Measured(SavedResolution::Tabulated { .. }),
        ) => (true, "tabulated", None, None),
        None | Some(TransmissionInstrument::NoBroadening) => (false, "none", None, None),
        Some(_) => (true, "moderator", None, None),
    }
}

pub(super) fn write_controls(g: &hdf5::Group, s: &ProjectSnapshot) -> Result<(), IoError> {
    let g = g.create_group("view").map_err(|e| hdf5_err("view", e))?;
    if s.transmission.time_zero_us.is_none()
        && s.transmission.flight_path_m.is_none()
        && s.fit_energy_scale == Some(true)
    {
        write_bool_attr(&g, "request_geometry_fit", true)?;
    }
    let (enabled, kind, time, length) = instrument_controls(s);
    if enabled != s.resolution_enabled {
        write_bool_attr(&g, "instrument_enabled", s.resolution_enabled)?;
    }
    if kind != s.resolution_kind {
        write_str_attr(&g, "instrument_choice", &s.resolution_kind)?;
    }
    for (attr, panel, edit) in [
        ("timing_width_us", time, s.delta_t_us),
        ("path_width_m", length, s.delta_l_m),
    ] {
        if panel != edit {
            write_f64_attr(&g, attr, edit.unwrap_or(f64::NAN))?;
        }
    }
    if let Some(path) = &s.tabulated_path {
        write_str_attr(&g, "instrument_file", path)?;
    }
    Ok(())
}

pub(super) fn read_controls(g: &hdf5::Group, s: &mut ProjectSnapshot) -> Result<(), IoError> {
    let g = g.group("view").map_err(|e| hdf5_err("view", e))?;
    let (enabled, kind, time, length) = instrument_controls(s);
    s.resolution_kind =
        optional_attr(&g, "instrument_choice", read_str_attr)?.unwrap_or_else(|| kind.to_string());
    s.resolution_enabled =
        optional_attr(&g, "instrument_enabled", read_bool_attr)?.unwrap_or(enabled);
    let width = |name, fallback| {
        Ok::<_, IoError>(
            optional_attr(&g, name, read_f64_attr)?
                .or(fallback)
                .filter(|v| v.is_finite()),
        )
    };
    s.delta_t_us = width("timing_width_us", time)?;
    s.delta_l_m = width("path_width_m", length)?;
    s.tabulated_path = optional_attr(&g, "instrument_file", read_str_attr)?;
    s.fit_energy_scale = Some(
        [s.transmission.time_zero_us, s.transmission.flight_path_m]
            .iter()
            .any(|p| matches!(p, Some(settings::FitParameter::Free { .. })))
            || optional_attr(&g, "request_geometry_fit", read_bool_attr)?.unwrap_or(false),
    );
    Ok(())
}

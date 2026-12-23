use super::*;
use fields::{data, strings};

fn enabled(g: &hdf5::Group, name: &str) -> Result<Vec<bool>, IoError> {
    Ok(data::<u8>(g, name)?.into_iter().map(|v| v != 0).collect())
}

pub(super) fn read_meta(file: &hdf5::File) -> Result<ProjectSnapshot, IoError> {
    let g = file.group("meta").map_err(|_| {
        IoError::Hdf5Error("Not a valid NEREIDS project file: missing schema version".to_string())
    })?;

    let schema_version = read_str_attr(&g, "version").map_err(|_| {
        IoError::Hdf5Error("Not a valid NEREIDS project file: missing schema version".to_string())
    })?;
    let created_utc = read_str_attr(&g, "created_utc")?;
    let software_version = read_str_attr(&g, "software_version")?;
    let fitting_type = read_str_attr(&g, "fitting_type")?;
    let data_type = read_str_attr(&g, "data_type")?;

    Ok(ProjectSnapshot {
        schema_version,
        created_utc,
        software_version,
        fitting_type,
        data_type,
        ..Default::default()
    })
}

pub(super) fn read_config(file: &hdf5::File, snap: &mut ProjectSnapshot) -> Result<(), IoError> {
    let config = file
        .group("config")
        .map_err(|e| hdf5_err("open /config", e))?;

    let native_acquisition = config.link_exists("acquisition");
    if native_acquisition {
        controls::read_acquisition(&config, snap)?;
    } else {
        let bl = config
            .group("beamline")
            .map_err(|e| hdf5_err("open /config/beamline", e))?;
        snap.flight_path_m = read_attr::<f64>(&bl, "flight_path_m")?;
        snap.delay_us = optional_attr(&bl, "delay_us", read_attr::<f64>)?.unwrap_or(f64::NAN);
        snap.proton_charge_sample = read_attr::<f64>(&bl, "proton_charge_sample")?;
        snap.proton_charge_ob = read_attr::<f64>(&bl, "proton_charge_ob")?;
    }
    let iso = config
        .group("isotopes")
        .map_err(|e| hdf5_err("open /config/isotopes", e))?;
    if !iso
        .member_names()
        .map_err(|e| hdf5_err("isotopes", e))?
        .is_empty()
    {
        snap.isotope_z = data(file, "/config/isotopes/z")?;
        snap.isotope_a = data(file, "/config/isotopes/a")?;
        snap.isotope_symbol = strings(file, "/config/isotopes/symbol")?;
        snap.isotope_density = data(file, "/config/isotopes/density")?;
        snap.isotope_enabled = enabled(file, "/config/isotopes/enabled")?;
    }

    let solver = config
        .group("analysis")
        .map_err(|e| hdf5_err("open fit controls", e))?;
    snap.fit_input = optional_attr(&solver, "fit_input", read_str_attr)?.unwrap_or_default();
    snap.fit_energy_scale = optional_attr(&solver, "fit_energy_scale", read_bool_attr)?;
    snap.unweighted = optional_attr(&solver, "unweighted", read_bool_attr)?.unwrap_or(false);
    snap.uncertainty_is_estimated =
        optional_attr(&solver, "uncertainty_is_estimated", read_bool_attr)?;
    snap.baseline_enabled = optional_attr(&solver, "baseline_enabled", read_bool_attr)?;
    if !native_acquisition {
        snap.counts_charge_ratio_override =
            optional_attr(&solver, "counts_charge_ratio_override", read_attr::<f64>)?;

        let res = config
            .group("resolution")
            .map_err(|e| hdf5_err("open /config/resolution", e))?;
        snap.resolution_enabled = read_bool_attr(&res, "enabled")?;
        snap.resolution_kind = read_str_attr(&res, "kind")?;
        snap.delta_t_us = optional_attr(&res, "delta_t_us", read_attr::<f64>)?;
        snap.delta_l_m = optional_attr(&res, "delta_l_m", read_attr::<f64>)?;
        snap.tabulated_path = optional_attr(&res, "tabulated_path", read_str_attr)?;
    }
    if config.link_exists("rois") {
        let roi_ds = config.dataset("rois").map_err(|e| hdf5_err("rois", e))?;
        let shape = roi_ds.shape();
        let flat: Vec<u64> = roi_ds.read_raw().map_err(|e| hdf5_err("/config/rois", e))?;
        if shape.len() == 2 && shape[1] == 4 {
            snap.rois = flat.chunks(4).map(|c| [c[0], c[1], c[2], c[3]]).collect();
        } else {
            return Err(hdf5_err(
                "project dataset",
                format!("unexpected shape {}", format_shape(&shape)),
            ));
        }
    }

    if config.link_exists("isotope_groups") {
        let ig = config
            .group("isotope_groups")
            .map_err(|e| hdf5_err("isotope_groups", e))?;
        if ig.link_exists("z") {
            snap.isotope_group_z = data(&ig, "z")?;
        }
        if ig.link_exists("names") {
            snap.isotope_group_names = strings(&ig, "names")?;
        }
        if ig.link_exists("members_json") {
            snap.isotope_group_members_json = strings(&ig, "members_json")?;
        }
        if ig.link_exists("density") {
            snap.isotope_group_density = data(&ig, "density")?;
        }
        if ig.link_exists("enabled") {
            snap.isotope_group_enabled = enabled(&ig, "enabled")?;
        }
    }

    snap.input_mode = optional_attr(&config, "input_mode", read_str_attr)?.unwrap_or_default();
    if config.link_exists("event_params") {
        let ep = config
            .group("event_params")
            .map_err(|e| hdf5_err("event_params", e))?;
        snap.event_n_bins = read_attr::<u32>(&ep, "n_bins")?;
        snap.event_tof_min_us = read_attr::<f64>(&ep, "tof_min_us")?;
        snap.event_tof_max_us = read_attr::<f64>(&ep, "tof_max_us")?;
        snap.event_height = read_attr::<u32>(&ep, "height")?;
        snap.event_width = read_attr::<u32>(&ep, "width")?;
    }

    snap.endf_library = read_str_attr(&config, "endf_library")?;

    Ok(())
}

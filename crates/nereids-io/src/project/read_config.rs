use super::*;
pub(super) fn read_meta(file: &hdf5::File) -> Result<ProjectSnapshot, IoError> {
    let g = file.group("meta").map_err(|_| {
        IoError::Hdf5Error("Not a valid NEREIDS project file: missing schema version".to_string())
    })?;

    let schema_version = read_str_attr(&g, "version").map_err(|_| {
        IoError::Hdf5Error("Not a valid NEREIDS project file: missing schema version".to_string())
    })?;
    check_version(&schema_version)?;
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
        snap.flight_path_m = read_f64_attr(&bl, "flight_path_m")?;
        snap.delay_us = if current_layout(&snap.schema_version) {
            optional_attr(&bl, "delay_us", read_f64_attr)?.unwrap_or(f64::NAN)
        } else {
            read_f64_attr(&bl, "delay_us")?
        };
        snap.proton_charge_sample = read_f64_attr(&bl, "proton_charge_sample")?;
        snap.proton_charge_ob = read_f64_attr(&bl, "proton_charge_ob")?;
    }
    let iso = config
        .group("isotopes")
        .map_err(|e| hdf5_err("open /config/isotopes", e))?;
    if !iso
        .member_names()
        .map_err(|e| hdf5_err("isotopes", e))?
        .is_empty()
    {
        let z_ds = iso
            .dataset("z")
            .map_err(|e| hdf5_err("/config/isotopes/z", e))?;
        snap.isotope_z = z_ds
            .read_raw()
            .map_err(|e| hdf5_err("/config/isotopes/z", e))?;

        let a_ds = iso
            .dataset("a")
            .map_err(|e| hdf5_err("/config/isotopes/a", e))?;
        snap.isotope_a = a_ds
            .read_raw()
            .map_err(|e| hdf5_err("/config/isotopes/a", e))?;

        let sym_ds = iso
            .dataset("symbol")
            .map_err(|e| hdf5_err("/config/isotopes/symbol", e))?;
        let symbols: Vec<VarLenUnicode> = sym_ds
            .read_raw()
            .map_err(|e| hdf5_err("/config/isotopes/symbol", e))?;
        snap.isotope_symbol = symbols.iter().map(|v| v.as_str().to_string()).collect();

        let d_ds = iso
            .dataset("density")
            .map_err(|e| hdf5_err("/config/isotopes/density", e))?;
        snap.isotope_density = d_ds
            .read_raw()
            .map_err(|e| hdf5_err("/config/isotopes/density", e))?;

        let en_ds = iso
            .dataset("enabled")
            .map_err(|e| hdf5_err("/config/isotopes/enabled", e))?;
        let en_raw: Vec<u8> = en_ds
            .read_raw()
            .map_err(|e| hdf5_err("/config/isotopes/enabled", e))?;
        snap.isotope_enabled = en_raw.iter().map(|&v| v != 0).collect();
    }

    let path = if snap.schema_version == "1.0" {
        "solver"
    } else {
        "analysis"
    };
    let solver = config
        .group(path)
        .map_err(|e| hdf5_err("open fit controls", e))?;
    snap.fit_input = optional_attr(&solver, "fit_input", read_str_attr)?.unwrap_or_default();
    snap.fit_energy_scale = optional_attr(&solver, "fit_energy_scale", read_bool_attr)?;
    snap.unweighted = optional_attr(&solver, "unweighted", read_bool_attr)?.unwrap_or(false);
    if !current_layout(&snap.schema_version) {
        snap.max_iter = read_u32_attr(&solver, "max_iter")?;
        snap.temperature_k = Some(read_f64_attr(&solver, "temperature_k")?);
        snap.fit_temperature = read_bool_attr(&solver, "fit_temperature")?;

        snap.fit_energy_range = match (
            optional_attr(&solver, "fit_energy_range_min_ev", read_f64_attr)?,
            optional_attr(&solver, "fit_energy_range_max_ev", read_f64_attr)?,
        ) {
            (Some(min), Some(max)) if min.is_finite() && max.is_finite() && min < max => {
                Some((min, max))
            }
            (None, None) => None,
            _ => return Err(hdf5_err("energy range", "invalid or incomplete bounds")),
        };
    }
    snap.uncertainty_is_estimated =
        optional_attr(&solver, "uncertainty_is_estimated", read_bool_attr)?;
    snap.baseline_enabled = optional_attr(&solver, "baseline_enabled", read_bool_attr)?;
    if !native_acquisition {
        snap.counts_charge_ratio_override =
            optional_attr(&solver, "counts_charge_ratio_override", read_f64_attr)?;

        let res = config
            .group("resolution")
            .map_err(|e| hdf5_err("open /config/resolution", e))?;
        snap.resolution_enabled = read_bool_attr(&res, "enabled")?;
        snap.resolution_kind = read_str_attr(&res, "kind")?;
        snap.delta_t_us = optional_attr(&res, "delta_t_us", read_f64_attr)?;
        snap.delta_l_m = optional_attr(&res, "delta_l_m", read_f64_attr)?;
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
            let z_ds = ig.dataset("z").map_err(|e| hdf5_err("z", e))?;
            snap.isotope_group_z = z_ds
                .read_raw()
                .map_err(|e| hdf5_err("/config/isotope_groups/z", e))?;
        }
        if ig.link_exists("names") {
            let names_ds = ig.dataset("names").map_err(|e| hdf5_err("names", e))?;
            let names_vlu: Vec<VarLenUnicode> = names_ds
                .read_raw()
                .map_err(|e| hdf5_err("/config/isotope_groups/names", e))?;
            snap.isotope_group_names = names_vlu.iter().map(|v| v.as_str().to_string()).collect();
        }
        if ig.link_exists("members_json") {
            let mj_ds = ig
                .dataset("members_json")
                .map_err(|e| hdf5_err("members_json", e))?;
            let mj_vlu: Vec<VarLenUnicode> = mj_ds
                .read_raw()
                .map_err(|e| hdf5_err("/config/isotope_groups/members_json", e))?;
            snap.isotope_group_members_json =
                mj_vlu.iter().map(|v| v.as_str().to_string()).collect();
        }
        if ig.link_exists("density") {
            let d_ds = ig.dataset("density").map_err(|e| hdf5_err("density", e))?;
            snap.isotope_group_density = d_ds
                .read_raw()
                .map_err(|e| hdf5_err("/config/isotope_groups/density", e))?;
        }
        if ig.link_exists("enabled") {
            let en_ds = ig.dataset("enabled").map_err(|e| hdf5_err("enabled", e))?;
            let en_raw: Vec<u8> = en_ds
                .read_raw()
                .map_err(|e| hdf5_err("/config/isotope_groups/enabled", e))?;
            snap.isotope_group_enabled = en_raw.iter().map(|&v| v != 0).collect();
        }
    }

    snap.input_mode = optional_attr(&config, "input_mode", read_str_attr)?.unwrap_or_default();
    if config.link_exists("event_params") {
        let ep = config
            .group("event_params")
            .map_err(|e| hdf5_err("event_params", e))?;
        snap.event_n_bins = read_u32_attr(&ep, "n_bins")?;
        snap.event_tof_min_us = read_f64_attr(&ep, "tof_min_us")?;
        snap.event_tof_max_us = read_f64_attr(&ep, "tof_max_us")?;
        snap.event_height = read_u32_attr(&ep, "height")?;
        snap.event_width = read_u32_attr(&ep, "width")?;
    }

    snap.endf_library = read_str_attr(&config, "endf_library")?;

    Ok(())
}

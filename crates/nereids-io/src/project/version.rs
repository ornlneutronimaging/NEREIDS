use super::*;

pub fn check_version(version: &str) -> Result<(), IoError> {
    if current_layout(version) || matches!(version, "1.0" | "2.0") {
        return Ok(());
    }
    let parse = |v: &str| {
        v.split_once('.')
            .and_then(|(a, b)| Some((a.parse::<u32>().ok()?, b.parse::<u32>().ok()?)))
    };
    let Some(found) = parse(version) else {
        return Err(hdf5_err("invalid schema version", version));
    };
    if parse(PROJECT_SCHEMA_VERSION).is_some_and(|latest| found > latest) {
        return Err(IoError::Schema(format!(
            "A newer NEREIDS wrote schema {version}. This build supports up to {PROJECT_SCHEMA_VERSION}. Open it with the NEREIDS version that wrote it or a later one."
        )));
    }
    Err(IoError::Schema(format!(
        "Unsupported schema {version}. Open it with the NEREIDS version that wrote it."
    )))
}

pub fn check_replacement(path: &Path, replacement: &Path) -> Result<(), IoError> {
    let error = |e| hdf5_err("check destination", e);
    match path.metadata() {
        Ok(meta) if meta.len() == 0 => return Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(hdf5_err("check destination", e)),
        _ => {}
    }
    let old = hdf5::File::open(path).map_err(error)?;
    let version = read_meta(&old)?.schema_version;
    check_records(&old, &version)?;
    if old.link_exists("config/unconfirmed_inputs") && settings::confirmations(&old).is_err() {
        return Err(IoError::Schema("Cannot read config/unconfirmed_inputs. Save under a new name to preserve the original confirmation record.".into()));
    }
    let new = hdf5::File::open(replacement).map_err(error)?;
    let mut missing = Vec::new();
    removed(&old, Some(&new), &mut missing, &version).map_err(error)?;
    let omitted = |root: &str| missing.iter().any(|key| key.starts_with(root));
    let config = omitted("/config/");
    let calibration = omitted("/calibration");
    let results = omitted("/results/");
    if config || results || calibration {
        let scratch =
            tempfile::NamedTempFile::new_in(replacement.parent().unwrap_or(Path::new(".")))
                .map_err(|e| hdf5_err("check settings", e))?;
        let canonical = hdf5::File::create(scratch.path()).map_err(error)?;
        if config || calibration {
            let snap = read_header(&old, FitSettings::empty, false).map_err(|e| {
                IoError::Schema(format!(
                "A newer or different version wrote settings this version cannot read. Save under a new name to keep both projects. {e}"
                ))
            })?;
            write_config(&canonical, &snap)?;
            canonical.create_group("data").map_err(error)?;
            settings::write_analysis(&canonical, &snap)?;
            if !canonical.link_exists("config/unconfirmed_inputs") {
                fields::write(
                    &canonical,
                    "config/unconfirmed_inputs",
                    &settings::UnconfirmedInputs::default(),
                )?;
            }
        }
        if results {
            canonical.create_group("results").map_err(error)?;
            reports::save(&canonical, &reports::load(&old, &mut None))?;
        }
        for name in ["config", "calibration", "results"] {
            if !canonical.link_exists(name) || !old.link_exists(name) {
                continue;
            }
            let root = format!("/{name}");
            let mut unknown = Vec::new();
            removed(
                &old.group(name).map_err(error)?,
                Some(&canonical.group(name).map_err(error)?),
                &mut unknown,
                &version,
            )
            .map_err(error)?;
            missing.retain(|key| !overlaps(&root, key) || unknown.iter().any(|u| overlaps(key, u)));
        }
    }
    if !missing.is_empty() {
        return Err(IoError::Schema(format!(
            "A newer or different version wrote this file. Saving would discard unknown keys {}. Save under a new name to keep both projects.",
            missing.join(", ")
        )));
    }
    Ok(())
}

fn overlaps(a: &str, b: &str) -> bool {
    a.strip_prefix(b)
        .or_else(|| b.strip_prefix(a))
        .is_some_and(|rest| rest.is_empty() || rest.starts_with(['/', '@']))
}

fn beam_setting(version: &str, path: &str) -> bool {
    version == "2.1"
        && path.rsplit_once('/').is_some_and(|(root, name)| {
            matches!(
                root,
                "/config/fit/0"
                    | "/config/fit/1"
                    | "/results/fit_report/provenance/settings"
                    | "/results/map_report/provenance/settings"
                    | "/results/calibration_report/provenance/settings"
            ) && matches!(name, "beam_shape" | "shared_beam_shape" | "interior_knots")
        })
}

fn legacy(version: &str, group: &str, attr: &str) -> bool {
    if beam_setting(version, group) {
        return attr == "kind" || (attr == "value" && !group.ends_with("/beam_shape"));
    }
    match (version, group) {
        ("1.0" | "2.0", "/config") => matches!(attr, "analysis_mode" | "spatial_binning_factor"),
        ("1.0" | "2.0", "/config/beamline") => matches!(
            attr,
            "flight_path_m" | "delay_us" | "proton_charge_ob" | "proton_charge_sample"
        ),
        ("1.0" | "2.0", "/config/resolution") => matches!(
            attr,
            "enabled" | "kind" | "delta_t_us" | "delta_l_m" | "tabulated_path"
        ),
        ("2.0", "/config/counts" | "/config/transmission" | "/calibration") => attr == "settings",
        ("1.0", "/config/solver")
            if matches!(
                attr,
                "method"
                    | "lm_background_enabled"
                    | "kl_background_enabled"
                    | "kl_c_ratio"
                    | "kl_polish_override"
            ) =>
        {
            true
        }
        ("1.0", "/config/solver") | ("2.0", "/config/analysis") => matches!(
            attr,
            "max_iter"
                | "temperature_k"
                | "fit_temperature"
                | "fit_energy_scale"
                | "fit_energy_range_min_ev"
                | "fit_energy_range_max_ev"
                | "uncertainty_is_estimated"
                | "baseline_enabled"
                | "counts_charge_ratio_override"
        ),
        _ => false,
    }
}

fn known_attr(group: &str, name: &str) -> bool {
    match group {
        "/data/links" => matches!(
            name,
            "sample_path" | "open_beam_path" | "spectrum_path" | "hdf5_path" | "hdf5_ob_path"
        ),
        "/intermediate/detected_dead_pixels" => name == "format_version",
        "/results" => matches!(
            name,
            "saved_metric"
                | "saved_map_metric"
                | "baseline_e_ref_ev"
                | "n_converged"
                | "n_total"
                | "n_failed"
        ),
        "/results/single_fit" => matches!(
            name,
            "chi_squared"
                | "temperature_k"
                | "temperature_k_unc"
                | "iterations"
                | "converged"
                | "pixel_y"
                | "pixel_x"
                | "anorm"
                | "baseline_e_ref_ev"
        ),
        _ => false,
    }
}

fn known_dataset(parent: &str, key: &str, rank: usize, version: &str) -> bool {
    if version == "2.1"
        && rank == 1
        && ((parent == "/results/map_report" && key == "shared_beam")
            || (beam_setting(version, parent)
                && parent.ends_with("/beam_shape")
                && key == "values"))
    {
        return true;
    }
    match (parent, key) {
        ("/data/embedded", "sample" | "open_beam")
        | ("/intermediate", "normalized" | "normalized_uncertainty") => rank == 3,
        ("/data/embedded", "spectrum")
        | ("/data", "bin_edges_us")
        | ("/intermediate", "energies")
        | ("/provenance", "messages" | "timestamps" | "kinds")
        | ("/results", "baseline_global" | "result_isotopes")
        | (
            "/results/single_fit",
            "densities" | "uncertainties" | "background" | "baseline" | "isotope_labels",
        ) => rank == 1,
        ("/intermediate", "dead_pixels" | "detected_dead_pixels")
        | (
            "/results",
            "chi_squared" | "converged" | "temperature" | "temperature_uncertainty" | "anorm",
        )
        | ("/results/background", "back_a" | "back_b" | "back_c")
        | ("/results/baseline", "b0" | "b1" | "b2")
        | ("/results/density" | "/results/uncertainty", _) => rank == 2,
        (path, "resonance_data") if path.starts_with("/endf_cache/") => rank == 0,
        _ => false,
    }
}

fn known_group(group: &hdf5::Group, version: &str) -> bool {
    let path = group.name();
    if beam_setting(version, &path) {
        return true;
    }
    match path.as_str() {
        "/data/embedded"
        | "/results/density"
        | "/results/uncertainty"
        | "/results/single_fit"
        | "/results/background"
        | "/results/baseline" => true,
        "/config/solver" => version == "1.0",
        "/config/beamline" | "/config/resolution" => matches!(version, "1.0" | "2.0"),
        "/config/counts" | "/config/transmission" | "/calibration" => version == "2.0",
        _ => {
            path.strip_prefix("/endf_cache/")
                .is_some_and(|s| !s.contains('/'))
                && group.link_exists("resonance_data")
        }
    }
}

fn removed(
    old: &hdf5::Group,
    new: Option<&hdf5::Group>,
    missing: &mut Vec<String>,
    version: &str,
) -> hdf5::Result<()> {
    attributes(old, new.map(|g| &**g), missing, version)?;
    let parent = old.name();
    for key in old.member_names()? {
        let kind = old.loc_type_by_name(&key)?;
        let same =
            new.filter(|g| g.link_exists(&key) && g.loc_type_by_name(&key).ok() == Some(kind));
        let path = format!("{}/{}", parent.trim_end_matches('/'), key);
        match kind {
            hdf5::LocationType::Group => {
                let group = old.group(&key)?;
                if same.is_none() && !known_group(&group, version) {
                    missing.push(path);
                } else {
                    let next = same.map(|g| g.group(&key)).transpose()?;
                    removed(&group, next.as_ref(), missing, version)?;
                }
            }
            hdf5::LocationType::Dataset => {
                let ds = old.dataset(&key)?;
                let next = same.map(|g| g.dataset(&key)).transpose()?;
                if next.is_none() && !known_dataset(&parent, &key, ds.ndim(), version) {
                    missing.push(path);
                } else {
                    attributes(&ds, next.as_ref().map(|d| &***d), missing, version)?;
                }
            }
            _ => missing.push(path),
        }
    }
    Ok(())
}

fn attributes(
    old: &hdf5::Location,
    new: Option<&hdf5::Location>,
    missing: &mut Vec<String>,
    version: &str,
) -> hdf5::Result<()> {
    let keys = new.map(|v| v.attr_names()).transpose()?.unwrap_or_default();
    let path = old.name();
    for key in old.attr_names()? {
        if !keys.contains(&key) && !known_attr(&path, &key) && !legacy(version, &path, &key) {
            missing.push(format!("{path}@{key}"));
        }
    }
    Ok(())
}

pub fn unknown_keys(
    path: &str,
    original: &serde_json::Value,
    saved: &serde_json::Value,
    keys: &mut Vec<String>,
) {
    use serde_json::Value;
    match original {
        Value::Object(map) => {
            for (name, value) in map {
                let key = format!("{path}/{name}");
                if let Some(field) = saved.get(name) {
                    unknown_keys(&key, value, field, keys);
                } else {
                    keys.push(key);
                }
            }
        }
        Value::Array(array) => {
            for (i, value) in array.iter().enumerate() {
                let key = format!("{path}/{i}");
                if let Some(field) = saved.get(i) {
                    unknown_keys(&key, value, field, keys);
                } else {
                    keys.push(key);
                }
            }
        }
        Value::String(_) if path.ends_with("/source") && original != saved => {
            keys.push(path.into())
        }
        _ => {}
    }
}

fn check_json<T: serde::de::DeserializeOwned + serde::Serialize>(
    name: &str,
    text: &str,
) -> Result<(), IoError> {
    let refuse = |field: &str| {
        IoError::Schema(format!(
            "Cannot preserve {field}. Save under a new name to keep the original project."
        ))
    };
    let original = serde_json::from_str(text).map_err(|_| refuse(name))?;
    let saved = serde_json::from_str::<T>(text)
        .and_then(serde_json::to_value)
        .map_err(|_| refuse(name))?;
    let mut missing = Vec::new();
    unknown_keys(name, &original, &saved, &mut missing);
    if !missing.is_empty() {
        return Err(refuse(&missing.join(", ")));
    }
    Ok(())
}

fn check_records(file: &hdf5::File, version: &str) -> Result<(), IoError> {
    let err = |e| {
        hdf5_err(
            "Read saved records before replacement. Save under a new name",
            e,
        )
    };
    let mask = "intermediate/detected_dead_pixels";
    if file.link_exists(mask)
        && read_u32_attr_ds_opt(&file.dataset(mask).map_err(err)?, "format_version")
            != Some(DETECTED_DEAD_PIXELS_FORMAT_VERSION)
    {
        return Err(IoError::Schema("Unsupported detected pixel mask format_version. Save under a new name to preserve the mask.".into()));
    }
    if file.link_exists("endf_cache") {
        let cache = file.group("endf_cache").map_err(err)?;
        for key in cache.member_names().map_err(err)? {
            let path = format!("endf_cache/{key}/resonance_data");
            if !file.link_exists(&path) {
                return Err(IoError::Schema(format!(
                    "A newer or different version wrote endf_cache/{key}. Save under a new name to preserve it."
                )));
            }
            let text: VarLenUnicode = file
                .dataset(&path)
                .and_then(|d| d.read_scalar())
                .map_err(err)?;
            check_json::<ResonanceData>(&path, text.as_str())?;
        }
    }
    let members = "config/isotope_groups/members_json";
    if file.link_exists(members) {
        for text in file
            .dataset(members)
            .and_then(|d| d.read_raw::<VarLenUnicode>())
            .map_err(err)?
        {
            check_json::<Vec<ProjectMember>>(members, text.as_str())?;
        }
    }
    if file.link_exists("provenance") {
        let group = file.group("provenance").map_err(err)?;
        if group
            .attr_names()
            .map_err(err)?
            .iter()
            .any(|a| a == "sources")
        {
            check_json::<sources::Sources>(
                "provenance/sources",
                &read_str_attr(&group, "sources")?,
            )?;
        }
    }
    if version == "2.0" {
        for path in ["config/transmission", "config/counts", "calibration"] {
            if !file.link_exists(path) {
                continue;
            }
            let group = file.group(path).map_err(err)?;
            if group
                .attr_names()
                .map_err(err)?
                .iter()
                .any(|a| a == "settings")
            {
                let text = read_str_attr(&group, "settings")?;
                match path {
                    "config/transmission" => {
                        check_json::<settings::TransmissionSettings>(path, &text)?
                    }
                    "config/counts" => check_json::<settings::CountsSettings>(path, &text)?,
                    _ => check_json::<settings::LegacyCalibration>(path, &text)?,
                }
            }
        }
    }
    Ok(())
}

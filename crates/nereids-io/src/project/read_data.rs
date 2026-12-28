use super::*;
pub(super) fn read_data_links(
    file: &hdf5::File,
    snap: &mut ProjectSnapshot,
) -> Result<(), IoError> {
    let data = file.group("data").map_err(|e| hdf5_err("open /data", e))?;
    snap.data_mode = read_str_attr(&data, "mode")?;
    snap.spectrum_unit = read_str_attr(&data, "spectrum_unit")?;
    snap.spectrum_kind = read_str_attr(&data, "spectrum_kind")?;
    snap.rebin_factor = read_attr::<u32>(&data, "rebin_factor")?;
    snap.rebin_applied = read_bool_attr(&data, "rebin_applied")?;

    let links = data
        .group("links")
        .map_err(|e| hdf5_err("open /data/links", e))?;
    snap.sample_path = optional_attr(&links, "sample_path", read_str_attr)?;
    snap.calibration_source = optional_attr(&links, "calibration_source", read_str_attr)?;
    snap.open_beam_path = optional_attr(&links, "open_beam_path", read_str_attr)?;
    snap.spectrum_path = optional_attr(&links, "spectrum_path", read_str_attr)?;
    snap.hdf5_path = optional_attr(&links, "hdf5_path", read_str_attr)?;
    snap.hdf5_ob_path = optional_attr(&links, "hdf5_ob_path", read_str_attr)?;

    if snap.data_mode == "embedded" {
        read_embedded_data(&data, snap)?;
    } else if data.link_exists("spectrum") {
        snap.spectrum_values = Some(fields::data(&data, "spectrum")?);
    }

    Ok(())
}

fn cube(group: &hdf5::Group, name: &str, embedded: bool) -> Result<Arc<Array3<f64>>, IoError> {
    let ds = group.dataset(name).map_err(|e| hdf5_err(name, e))?;
    let path = format!("{}/{name}", group.name());
    let shape = ds.shape();
    let [frames, rows, cols] = shape[..] else {
        return Err(if embedded {
            hdf5_err(&path, format!("expected 3D, got {}D", shape.len()))
        } else {
            hdf5_err(
                "project dataset",
                format!("unexpected shape {}", format_shape(&shape)),
            )
        });
    };
    let data = ds.read_raw().map_err(|e| hdf5_err(&path, e))?;
    Array3::from_shape_vec((frames, rows, cols), data)
        .map(Arc::new)
        .map_err(|e| hdf5_err(&format!("{path} reshape"), e))
}

fn read_embedded_data(data_group: &hdf5::Group, snap: &mut ProjectSnapshot) -> Result<(), IoError> {
    let embedded = data_group
        .group("embedded")
        .map_err(|e| hdf5_err("open /data/embedded (file claims embedded mode)", e))?;

    if embedded.link_exists("sample") {
        snap.sample_data = Some(cube(&embedded, "sample", true)?);
    }
    if embedded.link_exists("open_beam") {
        snap.open_beam_data = Some(cube(&embedded, "open_beam", true)?);
    }

    if embedded.link_exists("spectrum") {
        snap.spectrum_values = Some(fields::data(&embedded, "spectrum")?);
    }

    Ok(())
}

pub(super) fn read_intermediate(
    file: &hdf5::File,
    snap: &mut ProjectSnapshot,
) -> Result<(), IoError> {
    let inter = file
        .group("intermediate")
        .map_err(|e| hdf5_err("open /intermediate", e))?;

    if inter.link_exists("normalized") {
        snap.normalized = Some(cube(&inter, "normalized", false)?);
    }
    if inter.link_exists("normalized_uncertainty") {
        snap.normalized_uncertainty = Some(cube(&inter, "normalized_uncertainty", false)?);
    }

    if inter.link_exists("energies") {
        snap.energies = Some(fields::data(&inter, "energies")?);
    }
    snap.dead_pixels = mask(&inter, "dead_pixels", None)?;
    snap.sample_dead_pixels = mask(&inter, "sample_dead_pixels", None)?;
    snap.beam_dead_pixels = mask(&inter, "beam_dead_pixels", None)?;
    snap.detected_dead_pixels = mask(
        &inter,
        "detected_dead_pixels",
        Some(&mut snap.endf_cache_notices),
    )?;
    Ok(())
}

pub(super) fn mask(
    group: &hdf5::Group,
    name: &str,
    detected_notices: Option<&mut Vec<String>>,
) -> Result<Option<Array2<bool>>, IoError> {
    if !group.link_exists(name) {
        return Ok(None);
    }
    let ds = group.dataset(name).map_err(|e| hdf5_err(name, e))?;
    let shape = ds.shape();
    let [rows, cols] = shape[..] else {
        return Err(if detected_notices.is_some() {
            hdf5_err(name, "expected a 2-D mask")
        } else {
            hdf5_err(
                "project dataset",
                format!("unexpected shape {}", format_shape(&shape)),
            )
        });
    };
    if let Some(notices) = detected_notices
        && read_u32_attr_ds_opt(&ds, "format_version") != Some(DETECTED_DEAD_PIXELS_FORMAT_VERSION)
    {
        notices.push("Skipped detected pixel mask with an unsupported format version".into());
        return Ok(None);
    }
    let data = ds.read_raw::<u8>().map_err(|e| hdf5_err(&ds.name(), e))?;
    Array2::from_shape_vec((rows, cols), data.into_iter().map(|v| v != 0).collect())
        .map(Some)
        .map_err(|e| hdf5_err(&format!("{} reshape", ds.name()), e))
}

fn has_obsolete_rml(json: &str) -> bool {
    let Ok(value) = serde_json::from_str::<serde_json::Value>(json) else {
        return false;
    };
    value["ranges"].as_array().is_some_and(|ranges| {
        ranges.iter().any(|range| {
            let rml = &range["rml"];
            range["formalism"] == "RMatrixLimited"
                && rml["particle_pairs"].is_array()
                && rml["krm"].is_u64()
                && rml.get("reduced_widths").is_none()
        })
    })
}

fn missing_width_statistics(data: &ResonanceData) -> bool {
    data.ranges
        .iter()
        .filter_map(|r| r.urr.as_ref())
        .filter(|u| u.lrf == 2 && !u.self_shielding_only)
        .flat_map(|u| &u.l_groups)
        .flat_map(|l| &l.j_groups)
        .any(|g| g.amug.is_none() || g.amux.is_none())
}

pub(super) fn read_endf_cache_into(
    file: &hdf5::File,
    snap: &mut ProjectSnapshot,
) -> Result<(), IoError> {
    let cache = file
        .group("endf_cache")
        .map_err(|e| hdf5_err("open /endf_cache", e))?;

    let names = cache
        .member_names()
        .map_err(|e| hdf5_err("/endf_cache member_names", e))?;

    for name in &names {
        let iso_grp = cache
            .group(name)
            .map_err(|e| hdf5_err(&format!("/endf_cache/{name}"), e))?;
        let ds = iso_grp
            .dataset("resonance_data")
            .map_err(|e| hdf5_err(&format!("/endf_cache/{name}/resonance_data"), e))?;
        let json: VarLenUnicode = ds
            .read_scalar()
            .map_err(|e| hdf5_err(&format!("/endf_cache/{name}/resonance_data"), e))?;
        match serde_json::from_str(json.as_str()) {
            Ok(rd) if missing_width_statistics(&rd) => {
                snap.endf_cache_notices.push(format!(
                    "Dropped the cache for {name} because it lacks AMUG or AMUX. Reload its ENDF evaluation."
                ));
            }
            Ok(mut rd) => {
                rd.evaluation.embedded = true;
                snap.endf_cache.push((name.clone(), rd));
            }
            Err(_) if has_obsolete_rml(json.as_str()) => {
                snap.endf_cache_notices.push(format!(
                    "Dropped the obsolete LRF=7 cache for {name}. Its ENDF data will be fetched when needed."
                ));
            }
            Err(e) => return Err(hdf5_err(&format!("deserialize /endf_cache/{name}"), e)),
        }
    }

    Ok(())
}

pub(super) fn read_provenance_into(
    file: &hdf5::File,
    snap: &mut ProjectSnapshot,
) -> Result<(), IoError> {
    let prov = file
        .group("provenance")
        .map_err(|e| hdf5_err("open /provenance", e))?;

    if prov
        .member_names()
        .map_err(|e| hdf5_err("provenance", e))?
        .is_empty()
    {
        return Ok(());
    }
    let timestamps = fields::strings(file, "provenance/timestamps")?;
    let kinds = fields::strings(file, "/provenance/kinds")?;
    let messages = fields::strings(file, "/provenance/messages")?;
    if kinds.len() != timestamps.len() || messages.len() != timestamps.len() {
        return Err(hdf5_err("provenance", "inconsistent column lengths"));
    }
    snap.provenance = timestamps
        .into_iter()
        .zip(kinds)
        .zip(messages)
        .map(|((ts, k), m)| (ts, k, m))
        .collect();

    Ok(())
}

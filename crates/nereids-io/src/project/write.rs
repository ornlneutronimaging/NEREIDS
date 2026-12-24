use super::*;
use fields::{values, write_strings};

fn bits(flags: &[bool]) -> Vec<u8> {
    flags.iter().copied().map(u8::from).collect()
}

pub(super) fn write_meta(file: &hdf5::File, snap: &ProjectSnapshot) -> Result<(), IoError> {
    let g = file
        .create_group("meta")
        .map_err(|e| hdf5_err("create /meta", e))?;
    write_str_attr(&g, "version", PROJECT_SCHEMA_VERSION)?;
    write_str_attr(&g, "created_utc", &snap.created_utc)?;
    write_str_attr(&g, "software_version", &snap.software_version)?;
    write_str_attr(&g, "fitting_type", &snap.fitting_type)?;
    write_str_attr(&g, "data_type", &snap.data_type)?;
    Ok(())
}

pub(super) fn write_config(file: &hdf5::File, snap: &ProjectSnapshot) -> Result<(), IoError> {
    let config = file
        .create_group("config")
        .map_err(|e| hdf5_err("create /config", e))?;

    let iso = config
        .create_group("isotopes")
        .map_err(|e| hdf5_err("create /config/isotopes", e))?;
    if !snap.isotope_z.is_empty() {
        values(&iso, "z", &snap.isotope_z)?;
        values(&iso, "a", &snap.isotope_a)?;
        write_strings(
            &iso,
            "symbol",
            snap.isotope_symbol.iter(),
            "parse VarLenUnicode symbol",
        )?;
        values(&iso, "density", &snap.isotope_density)?;
        values(&iso, "enabled", &bits(&snap.isotope_enabled))?;
    }

    if !snap.isotope_group_z.is_empty() {
        let ig = config
            .create_group("isotope_groups")
            .map_err(|e| hdf5_err("create /config/isotope_groups", e))?;
        values(&ig, "z", &snap.isotope_group_z)?;
        write_strings(
            &ig,
            "names",
            snap.isotope_group_names.iter(),
            "parse VarLenUnicode group name",
        )?;
        write_strings(
            &ig,
            "members_json",
            snap.isotope_group_members_json.iter(),
            "parse VarLenUnicode group members_json",
        )?;
        values(&ig, "density", &snap.isotope_group_density)?;
        values(&ig, "enabled", &bits(&snap.isotope_group_enabled))?;
    }

    write_str_attr(&config, "input_mode", &snap.input_mode)?;
    if snap.event_n_bins > 0 {
        let ep = config
            .create_group("event_params")
            .map_err(|e| hdf5_err("create /config/event_params", e))?;
        write_attr::<u32>(&ep, "n_bins", snap.event_n_bins)?;
        write_attr::<f64>(&ep, "tof_min_us", snap.event_tof_min_us)?;
        write_attr::<f64>(&ep, "tof_max_us", snap.event_tof_max_us)?;
        write_attr::<u32>(&ep, "height", snap.event_height)?;
        write_attr::<u32>(&ep, "width", snap.event_width)?;
    }

    let solver = config
        .create_group("analysis")
        .map_err(|e| hdf5_err("create /config/analysis", e))?;
    write_str_attr(&solver, "fit_input", &snap.fit_input)?;
    write_bool_attr(&solver, "unweighted", snap.unweighted)?;
    if let Some(ue) = snap.uncertainty_is_estimated {
        write_bool_attr(&solver, "uncertainty_is_estimated", ue)?;
    }
    controls::write_controls(&config, snap)?;

    if !snap.rois.is_empty() {
        let n_rois = snap.rois.len();
        let flat: Vec<u64> = snap.rois.iter().flat_map(|r| r.iter().copied()).collect();
        config
            .new_dataset::<u64>()
            .shape([n_rois, 4])
            .create("rois")
            .and_then(|ds| ds.write_raw(&flat))
            .map_err(|e| hdf5_err("/config/rois", e))?;
    }

    write_str_attr(&config, "endf_library", &snap.endf_library)?;

    Ok(())
}

pub(super) fn write_data_links(
    file: &hdf5::File,
    snap: &ProjectSnapshot,
    embedded: Option<&EmbeddedData<'_>>,
) -> Result<(), IoError> {
    let data = file
        .create_group("data")
        .map_err(|e| hdf5_err("create /data", e))?;

    let mode = if embedded.is_some() {
        "embedded"
    } else {
        &snap.data_mode
    };
    write_str_attr(&data, "mode", mode)?;
    write_str_attr(&data, "spectrum_unit", &snap.spectrum_unit)?;
    write_str_attr(&data, "spectrum_kind", &snap.spectrum_kind)?;
    write_attr::<u32>(&data, "rebin_factor", snap.rebin_factor)?;
    write_bool_attr(&data, "rebin_applied", snap.rebin_applied)?;

    let links = data
        .create_group("links")
        .map_err(|e| hdf5_err("create /data/links", e))?;
    for (name, path) in [
        ("sample_path", &snap.sample_path),
        ("calibration_source", &snap.calibration_source),
        ("open_beam_path", &snap.open_beam_path),
        ("spectrum_path", &snap.spectrum_path),
        ("hdf5_path", &snap.hdf5_path),
        ("hdf5_ob_path", &snap.hdf5_ob_path),
    ] {
        if let Some(p) = path {
            write_str_attr(&links, name, p)?;
        }
    }

    if let Some(emb) = embedded {
        write_embedded_data(&data, emb)?;
    } else if let Some(axis) = &snap.spectrum_values {
        fields::values(&data, "spectrum", axis)?;
    }

    Ok(())
}

fn write_embedded_data(data_group: &hdf5::Group, emb: &EmbeddedData<'_>) -> Result<(), IoError> {
    let embedded = data_group
        .create_group("embedded")
        .map_err(|e| hdf5_err("create /data/embedded", e))?;

    if let Some(sample) = emb.sample {
        write_chunked_3d(&embedded, "sample", sample, "/data/embedded")?;
    }

    if let Some(ob) = emb.open_beam {
        write_chunked_3d(&embedded, "open_beam", ob, "/data/embedded")?;
    }

    if let Some(spectrum) = emb.spectrum {
        embedded
            .new_dataset::<f64>()
            .shape([spectrum.len()])
            .deflate(4)
            .create("spectrum")
            .and_then(|ds| ds.write_raw(spectrum))
            .map_err(|e| hdf5_err("/data/embedded/spectrum", e))?;
    }

    Ok(())
}

/// Write a nonempty three-dimensional array as a chunked, gzip-compressed dataset.
fn write_chunked_3d(
    group: &hdf5::Group,
    name: &str,
    arr: &Array3<f64>,
    path_prefix: &str,
) -> Result<(), IoError> {
    let shape = [arr.shape()[0], arr.shape()[1], arr.shape()[2]];
    if shape.contains(&0) {
        return Ok(());
    }
    let contiguous = arr.as_standard_layout();
    let slice = contiguous.as_slice().ok_or_else(|| {
        hdf5_err(
            &format!("{path_prefix}/{name}"),
            "array is not contiguous after as_standard_layout",
        )
    })?;
    group
        .new_dataset::<f64>()
        .shape(shape)
        .chunk(chunk_shape_3d(shape))
        .deflate(4)
        .create(name)
        .and_then(|ds| ds.write_raw(slice))
        .map_err(|e| hdf5_err(&format!("{path_prefix}/{name}"), e))?;
    Ok(())
}

pub(super) fn write_intermediate(file: &hdf5::File, snap: &ProjectSnapshot) -> Result<(), IoError> {
    let inter = file
        .create_group("intermediate")
        .map_err(|e| hdf5_err("create /intermediate", e))?;

    if let Some(ref norm) = snap.normalized {
        write_chunked_3d(&inter, "normalized", norm, "/intermediate")?;
    }

    if let Some(ref unc) = snap.normalized_uncertainty {
        write_chunked_3d(&inter, "normalized_uncertainty", unc, "/intermediate")?;
    }

    if let Some(ref energies) = snap.energies {
        values(&inter, "energies", energies)?;
    }

    for (key, mask) in [
        ("dead_pixels", &snap.dead_pixels),
        ("sample_dead_pixels", &snap.sample_dead_pixels),
        ("beam_dead_pixels", &snap.beam_dead_pixels),
        ("detected_dead_pixels", &snap.detected_dead_pixels),
    ] {
        let Some(mask) = mask.as_ref().filter(|m| !m.is_empty()) else {
            continue;
        };
        let data: Vec<_> = mask.iter().copied().map(u8::from).collect();
        let error = |e| hdf5_err(&format!("/intermediate/{key}"), e);
        let ds = inter
            .new_dataset::<u8>()
            .shape(mask.dim())
            .create(key)
            .map_err(error)?;
        ds.write_raw(&data).map_err(error)?;
        if key == "detected_dead_pixels" {
            write_attr(&ds, "format_version", DETECTED_DEAD_PIXELS_FORMAT_VERSION)?;
        }
    }

    Ok(())
}

pub(super) fn write_endf_cache(file: &hdf5::File, snap: &ProjectSnapshot) -> Result<(), IoError> {
    let cache = file
        .create_group("endf_cache")
        .map_err(|e| hdf5_err("create /endf_cache", e))?;

    let mut written = std::collections::HashSet::new();
    for (symbol, rd) in &snap.endf_cache {
        if !written.insert(symbol.clone()) {
            continue;
        }
        let iso_group = cache
            .create_group(symbol)
            .map_err(|e| hdf5_err(&format!("create /endf_cache/{symbol}"), e))?;

        let json = serde_json::to_string(rd)
            .map_err(|e| hdf5_err(&format!("serialize /endf_cache/{symbol}"), e))?;
        let vlu: VarLenUnicode = json.parse().map_err(|e| hdf5_err(symbol, e))?;
        iso_group
            .new_dataset::<VarLenUnicode>()
            .shape(())
            .create("resonance_data")
            .and_then(|ds| ds.write_scalar(&vlu))
            .map_err(|e| hdf5_err(&format!("/endf_cache/{symbol}/resonance_data"), e))?;
    }

    Ok(())
}

pub(super) fn write_provenance(file: &hdf5::File, snap: &ProjectSnapshot) -> Result<(), IoError> {
    let prov = file
        .create_group("provenance")
        .map_err(|e| hdf5_err("create /provenance", e))?;

    if snap.provenance.is_empty() {
        return Ok(());
    }

    let rows = &snap.provenance;
    write_strings(
        &prov,
        "timestamps",
        rows.iter().map(|r| &r.0),
        "parse VarLenUnicode timestamp",
    )?;
    write_strings(
        &prov,
        "kinds",
        rows.iter().map(|r| &r.1),
        "parse VarLenUnicode kind",
    )?;
    write_strings(
        &prov,
        "messages",
        rows.iter().map(|r| &r.2),
        "parse VarLenUnicode message",
    )
}

/// Pick a reasonable chunk shape for a 3D dataset.
fn chunk_shape_3d(shape: [usize; 3]) -> [usize; 3] {
    let frames = shape[0].clamp(1, 256);
    [frames, shape[1].max(1), shape[2].max(1)]
}

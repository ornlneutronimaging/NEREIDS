use super::*;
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

    let bl = config
        .create_group("beamline")
        .map_err(|e| hdf5_err("create /config/beamline", e))?;
    write_f64_attr(&bl, "flight_path_m", snap.flight_path_m)?;
    write_f64_attr(&bl, "delay_us", snap.delay_us)?;
    write_f64_attr(&bl, "proton_charge_sample", snap.proton_charge_sample)?;
    write_f64_attr(&bl, "proton_charge_ob", snap.proton_charge_ob)?;

    let iso = config
        .create_group("isotopes")
        .map_err(|e| hdf5_err("create /config/isotopes", e))?;
    let n = snap.isotope_z.len();
    if n > 0 {
        iso.new_dataset::<u32>()
            .shape([n])
            .create("z")
            .and_then(|ds| ds.write_raw(&snap.isotope_z))
            .map_err(|e| hdf5_err("/config/isotopes/z", e))?;

        iso.new_dataset::<u32>()
            .shape([n])
            .create("a")
            .and_then(|ds| ds.write_raw(&snap.isotope_a))
            .map_err(|e| hdf5_err("/config/isotopes/a", e))?;

        let symbols: Vec<VarLenUnicode> = snap
            .isotope_symbol
            .iter()
            .map(|s| {
                s.parse()
                    .map_err(|e| hdf5_err("parse VarLenUnicode symbol", e))
            })
            .collect::<Result<Vec<_>, _>>()?;
        iso.new_dataset::<VarLenUnicode>()
            .shape([n])
            .create("symbol")
            .and_then(|ds| ds.write_raw(&symbols))
            .map_err(|e| hdf5_err("/config/isotopes/symbol", e))?;

        iso.new_dataset::<f64>()
            .shape([n])
            .create("density")
            .and_then(|ds| ds.write_raw(&snap.isotope_density))
            .map_err(|e| hdf5_err("/config/isotopes/density", e))?;

        let enabled: Vec<u8> = snap.isotope_enabled.iter().map(|&b| u8::from(b)).collect();
        iso.new_dataset::<u8>()
            .shape([n])
            .create("enabled")
            .and_then(|ds| ds.write_raw(&enabled))
            .map_err(|e| hdf5_err("/config/isotopes/enabled", e))?;
    }

    if !snap.isotope_group_z.is_empty() {
        let ng = snap.isotope_group_z.len();
        if snap.isotope_group_names.len() != ng
            || snap.isotope_group_members_json.len() != ng
            || snap.isotope_group_density.len() != ng
            || snap.isotope_group_enabled.len() != ng
        {
            return Err(IoError::InvalidParameter(format!(
                "isotope_group arrays have mismatched lengths: z={ng}, names={}, members={}, density={}, enabled={}",
                snap.isotope_group_names.len(),
                snap.isotope_group_members_json.len(),
                snap.isotope_group_density.len(),
                snap.isotope_group_enabled.len(),
            )));
        }

        let ig = config
            .create_group("isotope_groups")
            .map_err(|e| hdf5_err("create /config/isotope_groups", e))?;

        ig.new_dataset::<u32>()
            .shape([ng])
            .create("z")
            .and_then(|ds| ds.write_raw(&snap.isotope_group_z))
            .map_err(|e| hdf5_err("/config/isotope_groups/z", e))?;

        let names: Vec<VarLenUnicode> = snap
            .isotope_group_names
            .iter()
            .map(|s| {
                s.parse()
                    .map_err(|e| hdf5_err("parse VarLenUnicode group name", e))
            })
            .collect::<Result<Vec<_>, _>>()?;
        ig.new_dataset::<VarLenUnicode>()
            .shape([ng])
            .create("names")
            .and_then(|ds| ds.write_raw(&names))
            .map_err(|e| hdf5_err("/config/isotope_groups/names", e))?;

        let members_json: Vec<VarLenUnicode> = snap
            .isotope_group_members_json
            .iter()
            .map(|s| {
                s.parse()
                    .map_err(|e| hdf5_err("parse VarLenUnicode group members_json", e))
            })
            .collect::<Result<Vec<_>, _>>()?;
        ig.new_dataset::<VarLenUnicode>()
            .shape([ng])
            .create("members_json")
            .and_then(|ds| ds.write_raw(&members_json))
            .map_err(|e| hdf5_err("/config/isotope_groups/members_json", e))?;

        ig.new_dataset::<f64>()
            .shape([ng])
            .create("density")
            .and_then(|ds| ds.write_raw(&snap.isotope_group_density))
            .map_err(|e| hdf5_err("/config/isotope_groups/density", e))?;

        let g_enabled: Vec<u8> = snap
            .isotope_group_enabled
            .iter()
            .map(|&b| u8::from(b))
            .collect();
        ig.new_dataset::<u8>()
            .shape([ng])
            .create("enabled")
            .and_then(|ds| ds.write_raw(&g_enabled))
            .map_err(|e| hdf5_err("/config/isotope_groups/enabled", e))?;
    }

    write_str_attr(&config, "input_mode", &snap.input_mode)?;
    write_str_attr(&config, "analysis_mode", &snap.analysis_mode)?;
    if let Some(factor) = snap.spatial_binning_factor {
        write_u32_attr(&config, "spatial_binning_factor", factor as u32)?;
    }

    if snap.event_n_bins > 0 {
        let ep = config
            .create_group("event_params")
            .map_err(|e| hdf5_err("create /config/event_params", e))?;
        write_u32_attr(&ep, "n_bins", snap.event_n_bins)?;
        write_f64_attr(&ep, "tof_min_us", snap.event_tof_min_us)?;
        write_f64_attr(&ep, "tof_max_us", snap.event_tof_max_us)?;
        write_u32_attr(&ep, "height", snap.event_height)?;
        write_u32_attr(&ep, "width", snap.event_width)?;
    }

    let solver = config
        .create_group("analysis")
        .map_err(|e| hdf5_err("create /config/analysis", e))?;
    write_str_attr(&solver, "fit_input", &snap.fit_input)?;
    write_u32_attr(&solver, "max_iter", snap.max_iter)?;
    write_f64_attr(&solver, "temperature_k", snap.temperature_k)?;
    write_bool_attr(&solver, "fit_temperature", snap.fit_temperature)?;
    if let Some(fes) = snap.fit_energy_scale {
        write_bool_attr(&solver, "fit_energy_scale", fes)?;
    }
    if let Some((fr_min, fr_max)) = snap.fit_energy_range {
        write_f64_attr(&solver, "fit_energy_range_min_ev", fr_min)?;
        write_f64_attr(&solver, "fit_energy_range_max_ev", fr_max)?;
    }
    if let Some(ue) = snap.uncertainty_is_estimated {
        write_bool_attr(&solver, "uncertainty_is_estimated", ue)?;
    }
    if let Some(bl) = snap.baseline_enabled {
        write_bool_attr(&solver, "baseline_enabled", bl)?;
    }
    if let Some(c) = snap.counts_charge_ratio_override {
        write_f64_attr(&solver, "counts_charge_ratio_override", c)?;
    }

    let res = config
        .create_group("resolution")
        .map_err(|e| hdf5_err("create /config/resolution", e))?;
    write_bool_attr(&res, "enabled", snap.resolution_enabled)?;
    write_str_attr(&res, "kind", &snap.resolution_kind)?;
    if let Some(dt) = snap.delta_t_us {
        write_f64_attr(&res, "delta_t_us", dt)?;
    }
    if let Some(dl) = snap.delta_l_m {
        write_f64_attr(&res, "delta_l_m", dl)?;
    }
    if let Some(ref tp) = snap.tabulated_path {
        write_str_attr(&res, "tabulated_path", tp)?;
    }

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
    write_u32_attr(&data, "rebin_factor", snap.rebin_factor)?;
    write_bool_attr(&data, "rebin_applied", snap.rebin_applied)?;

    let links = data
        .create_group("links")
        .map_err(|e| hdf5_err("create /data/links", e))?;
    if let Some(ref p) = snap.sample_path {
        write_str_attr(&links, "sample_path", p)?;
    }
    if let Some(ref p) = snap.open_beam_path {
        write_str_attr(&links, "open_beam_path", p)?;
    }
    if let Some(ref p) = snap.spectrum_path {
        write_str_attr(&links, "spectrum_path", p)?;
    }
    if let Some(ref p) = snap.hdf5_path {
        write_str_attr(&links, "hdf5_path", p)?;
    }
    if let Some(ref p) = snap.hdf5_ob_path {
        write_str_attr(&links, "hdf5_ob_path", p)?;
    }

    if let Some(emb) = embedded {
        write_embedded_data(&data, emb)?;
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
        inter
            .new_dataset::<f64>()
            .shape([energies.len()])
            .create("energies")
            .and_then(|ds| ds.write_raw(energies))
            .map_err(|e| hdf5_err("/intermediate/energies", e))?;
    }

    if let Some(ref dp) = snap.dead_pixels {
        let shape = [dp.shape()[0], dp.shape()[1]];
        if !shape.contains(&0) {
            let data: Vec<u8> = dp.iter().map(|&b| u8::from(b)).collect();
            inter
                .new_dataset::<u8>()
                .shape(shape)
                .create("dead_pixels")
                .and_then(|ds| ds.write_raw(&data))
                .map_err(|e| hdf5_err("/intermediate/dead_pixels", e))?;
        }
    }

    if let Some(ref det) = snap.detected_dead_pixels {
        let shape = [det.shape()[0], det.shape()[1]];
        if !shape.contains(&0) {
            let data: Vec<u8> = det.iter().map(|&b| u8::from(b)).collect();
            let ds = inter
                .new_dataset::<u8>()
                .shape(shape)
                .create("detected_dead_pixels")
                .map_err(|e| hdf5_err("/intermediate/detected_dead_pixels", e))?;
            ds.write_raw(&data)
                .map_err(|e| hdf5_err("/intermediate/detected_dead_pixels", e))?;
            write_u32_attr_ds(&ds, "format_version", DETECTED_DEAD_PIXELS_FORMAT_VERSION)?;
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

    let n = snap.provenance.len();
    let timestamps: Vec<VarLenUnicode> = snap
        .provenance
        .iter()
        .map(|(ts, _, _)| {
            ts.parse()
                .map_err(|e| hdf5_err("parse VarLenUnicode timestamp", e))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let kinds: Vec<VarLenUnicode> = snap
        .provenance
        .iter()
        .map(|(_, k, _)| {
            k.parse()
                .map_err(|e| hdf5_err("parse VarLenUnicode kind", e))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let messages: Vec<VarLenUnicode> = snap
        .provenance
        .iter()
        .map(|(_, _, m)| {
            m.parse()
                .map_err(|e| hdf5_err("parse VarLenUnicode message", e))
        })
        .collect::<Result<Vec<_>, _>>()?;

    prov.new_dataset::<VarLenUnicode>()
        .shape([n])
        .create("timestamps")
        .and_then(|ds| ds.write_raw(&timestamps))
        .map_err(|e| hdf5_err("/provenance/timestamps", e))?;

    prov.new_dataset::<VarLenUnicode>()
        .shape([n])
        .create("kinds")
        .and_then(|ds| ds.write_raw(&kinds))
        .map_err(|e| hdf5_err("/provenance/kinds", e))?;

    prov.new_dataset::<VarLenUnicode>()
        .shape([n])
        .create("messages")
        .and_then(|ds| ds.write_raw(&messages))
        .map_err(|e| hdf5_err("/provenance/messages", e))?;

    Ok(())
}

/// Pick a reasonable chunk shape for a 3D dataset.
fn chunk_shape_3d(shape: [usize; 3]) -> [usize; 3] {
    let frames = shape[0].clamp(1, 256);
    [frames, shape[1].max(1), shape[2].max(1)]
}

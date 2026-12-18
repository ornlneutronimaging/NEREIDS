use super::*;
pub(super) fn read_data_links(
    file: &hdf5::File,
    snap: &mut ProjectSnapshot,
) -> Result<(), IoError> {
    let data = file.group("data").map_err(|e| hdf5_err("open /data", e))?;
    snap.data_mode = read_str_attr(&data, "mode")?;
    snap.spectrum_unit = read_str_attr(&data, "spectrum_unit")?;
    snap.spectrum_kind = read_str_attr(&data, "spectrum_kind")?;
    snap.rebin_factor = read_u32_attr(&data, "rebin_factor")?;
    snap.rebin_applied = read_bool_attr(&data, "rebin_applied")?;

    let links = data
        .group("links")
        .map_err(|e| hdf5_err("open /data/links", e))?;
    snap.sample_path = optional_attr(&links, "sample_path", read_str_attr)?;
    snap.open_beam_path = optional_attr(&links, "open_beam_path", read_str_attr)?;
    snap.spectrum_path = optional_attr(&links, "spectrum_path", read_str_attr)?;
    snap.hdf5_path = optional_attr(&links, "hdf5_path", read_str_attr)?;
    snap.hdf5_ob_path = optional_attr(&links, "hdf5_ob_path", read_str_attr)?;

    if snap.data_mode == "embedded" {
        read_embedded_data(&data, snap)?;
    }

    Ok(())
}

fn read_embedded_data(data_group: &hdf5::Group, snap: &mut ProjectSnapshot) -> Result<(), IoError> {
    let embedded = data_group
        .group("embedded")
        .map_err(|e| hdf5_err("open /data/embedded (file claims embedded mode)", e))?;

    if embedded.link_exists("sample") {
        let ds = embedded
            .dataset("sample")
            .map_err(|e| hdf5_err("sample", e))?;
        let shape = ds.shape();
        if shape.len() != 3 {
            return Err(hdf5_err(
                "/data/embedded/sample",
                format!("expected 3D, got {}D", shape.len()),
            ));
        }
        let data: Vec<f64> = ds
            .read_raw()
            .map_err(|e| hdf5_err("/data/embedded/sample", e))?;
        snap.sample_data = Some(
            Array3::from_shape_vec((shape[0], shape[1], shape[2]), data)
                .map_err(|e| hdf5_err("/data/embedded/sample reshape", e))?,
        );
    }

    if embedded.link_exists("open_beam") {
        let ds = embedded
            .dataset("open_beam")
            .map_err(|e| hdf5_err("open_beam", e))?;
        let shape = ds.shape();
        if shape.len() != 3 {
            return Err(hdf5_err(
                "/data/embedded/open_beam",
                format!("expected 3D, got {}D", shape.len()),
            ));
        }
        let data: Vec<f64> = ds
            .read_raw()
            .map_err(|e| hdf5_err("/data/embedded/open_beam", e))?;
        snap.open_beam_data = Some(
            Array3::from_shape_vec((shape[0], shape[1], shape[2]), data)
                .map_err(|e| hdf5_err("/data/embedded/open_beam reshape", e))?,
        );
    }

    if embedded.link_exists("spectrum") {
        let ds = embedded
            .dataset("spectrum")
            .map_err(|e| hdf5_err("spectrum", e))?;
        let data: Vec<f64> = ds
            .read_raw()
            .map_err(|e| hdf5_err("/data/embedded/spectrum", e))?;
        snap.spectrum_values = Some(data);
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
        let norm_ds = inter
            .dataset("normalized")
            .map_err(|e| hdf5_err("normalized", e))?;
        let shape = norm_ds.shape();
        if shape.len() == 3 {
            let data: Vec<f64> = norm_ds
                .read_raw()
                .map_err(|e| hdf5_err("/intermediate/normalized", e))?;
            snap.normalized = Some(
                Array3::from_shape_vec((shape[0], shape[1], shape[2]), data)
                    .map_err(|e| hdf5_err("/intermediate/normalized reshape", e))?,
            );
        } else {
            return Err(hdf5_err(
                "project dataset",
                format!("unexpected shape {}", format_shape(&shape)),
            ));
        }
    }

    if inter.link_exists("normalized_uncertainty") {
        let unc_ds = inter
            .dataset("normalized_uncertainty")
            .map_err(|e| hdf5_err("normalized_uncertainty", e))?;
        let shape = unc_ds.shape();
        if shape.len() == 3 {
            let data: Vec<f64> = unc_ds
                .read_raw()
                .map_err(|e| hdf5_err("/intermediate/normalized_uncertainty", e))?;
            snap.normalized_uncertainty = Some(
                Array3::from_shape_vec((shape[0], shape[1], shape[2]), data)
                    .map_err(|e| hdf5_err("/intermediate/normalized_uncertainty reshape", e))?,
            );
        } else {
            return Err(hdf5_err(
                "project dataset",
                format!("unexpected shape {}", format_shape(&shape)),
            ));
        }
    }

    if inter.link_exists("energies") {
        let e_ds = inter
            .dataset("energies")
            .map_err(|e| hdf5_err("energies", e))?;
        let data: Vec<f64> = e_ds
            .read_raw()
            .map_err(|e| hdf5_err("/intermediate/energies", e))?;
        snap.energies = Some(data);
    }

    snap.detect_pixels = optional_attr(&inter, "detect_pixels", read_bool_attr)?;
    let mask = |name: &str| -> Result<Option<Array2<bool>>, IoError> {
        if !inter.link_exists(name) {
            return Ok(None);
        }
        let ds = inter.dataset(name).map_err(|e| hdf5_err(name, e))?;
        let shape = ds.shape();
        let [h, w] = shape.as_slice() else {
            return Err(IoError::PixelMask(format!(
                "Expected a 2-D pixel mask at /intermediate/{name}, got {}.",
                format_shape(&shape)
            )));
        };
        let data = ds.read_raw::<u8>().map_err(|e| hdf5_err(name, e))?;
        Array2::from_shape_vec((*h, *w), data.into_iter().map(|b| b != 0).collect())
            .map(Some)
            .map_err(|e| hdf5_err(name, e))
    };
    let declared = mask("dead_pixels")?;
    snap.beam_dead_pixels = mask("beam_dead_pixels")?;
    snap.dead_pixels = if snap.beam_dead_pixels.is_some() || inter.link_exists("sample_dead_pixels")
    {
        let sample = mask("sample_dead_pixels")?;
        if crate::reduce::combine_masks(sample.as_ref(), snap.beam_dead_pixels.as_ref())?
            != declared
        {
            return Err(IoError::PixelMask(
                "The combined pixel mask disagrees with the sample and beam masks.".into(),
            ));
        }
        sample
    } else {
        declared
    };

    if inter.link_exists("detected_dead_pixels") {
        let det_ds = inter
            .dataset("detected_dead_pixels")
            .map_err(|e| hdf5_err("detected_dead_pixels", e))?;
        let version = read_u32_attr_ds_opt(&det_ds, "format_version");
        let shape = det_ds.shape();
        if shape.len() != 2 {
            return Err(hdf5_err("detected_dead_pixels", "expected a 2-D mask"));
        }
        if version == Some(DETECTED_DEAD_PIXELS_FORMAT_VERSION) {
            let data: Vec<u8> = det_ds
                .read_raw()
                .map_err(|e| hdf5_err("/intermediate/detected_dead_pixels", e))?;
            let bools: Vec<bool> = data.iter().map(|&v| v != 0).collect();
            snap.detected_dead_pixels = Some(
                Array2::from_shape_vec((shape[0], shape[1]), bools)
                    .map_err(|e| hdf5_err("/intermediate/detected_dead_pixels reshape", e))?,
            );
        } else {
            snap.endf_cache_notices
                .push("Skipped detected pixel mask with an unsupported format version".into());
        }
    }

    Ok(())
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
    for_rewrite: bool,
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
            Ok(rd) if !for_rewrite && missing_width_statistics(&rd) => {
                snap.endf_cache_notices.push(format!(
                    "Dropped the cache for {name} because it lacks AMUG or AMUX. Reload its ENDF evaluation."
                ));
            }
            Ok(mut rd) => {
                if rd.evaluation.source == crate::records::EvaluationSource::Unknown {
                    #[derive(serde::Deserialize)]
                    struct Header {
                        evaluation: Identity,
                    }
                    #[derive(serde::Deserialize)]
                    struct Identity {
                        source: String,
                    }
                    if let Ok(header) = serde_json::from_str::<Header>(json.as_str()) {
                        super::reports::source_notice(
                            &mut snap.load_notice,
                            &header.evaluation.source,
                        );
                    }
                }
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

    let warning = match optional_attr(&prov, "sources", read_str_attr) {
        Err(e) => Some(format!("Could not read source fingerprints: {e}")),
        Ok(None) => {
            snap.sources = sources::Sources::with_baselines(snap);
            None
        }
        Ok(Some(text)) => match serde_json::from_str(&text) {
            Ok(sources) => {
                snap.sources = sources;
                snap.sources = sources::Sources::with_baselines(snap);
                snap.sources.warning(snap.data_mode == "linked")
            }
            Err(e) => Some(format!("Could not read source fingerprints: {e}")),
        },
    };
    if let Some(warning) = warning {
        let notice = snap.load_notice.get_or_insert_with(String::new);
        if !notice.is_empty() {
            notice.push('\n');
        }
        notice.push_str(&warning);
    }
    if prov
        .member_names()
        .map_err(|e| hdf5_err("provenance", e))?
        .is_empty()
    {
        return Ok(());
    }
    let ts_ds = prov
        .dataset("timestamps")
        .map_err(|e| hdf5_err("provenance/timestamps", e))?;
    let timestamps: Vec<VarLenUnicode> = ts_ds
        .read_raw()
        .map_err(|e| hdf5_err("/provenance/timestamps", e))?;
    let kinds: Vec<VarLenUnicode> = prov
        .dataset("kinds")
        .and_then(|ds| ds.read_raw())
        .map_err(|e| hdf5_err("/provenance/kinds", e))?;
    let messages: Vec<VarLenUnicode> = prov
        .dataset("messages")
        .and_then(|ds| ds.read_raw())
        .map_err(|e| hdf5_err("/provenance/messages", e))?;

    if kinds.len() != timestamps.len() || messages.len() != timestamps.len() {
        return Err(hdf5_err("provenance", "inconsistent column lengths"));
    }
    snap.provenance = timestamps
        .into_iter()
        .zip(kinds)
        .zip(messages)
        .map(|((ts, k), m)| (ts.as_str().into(), k.as_str().into(), m.as_str().into()))
        .collect();

    Ok(())
}

use super::*;

fn plane(group: &hdf5::Group, name: &str, map: &Array2<f64>) -> Result<(), IoError> {
    let shape = [map.nrows(), map.ncols()];
    let data = map.as_standard_layout();
    group
        .new_dataset::<f64>()
        .shape(shape)
        .chunk(shape)
        .deflate(4)
        .create(name)
        .and_then(|ds| ds.write_raw(data.as_slice().unwrap()))
        .map_err(|e| hdf5_err(&format!("{}/{name}", group.name()), e))
}

pub(super) fn write_results(file: &hdf5::File, snap: &ProjectSnapshot) -> Result<(), IoError> {
    let results = file
        .create_group("results")
        .map_err(|e| hdf5_err("create /results", e))?;

    for (key, maps) in [
        ("density", &snap.density_maps),
        ("uncertainty", &snap.uncertainty_maps),
    ] {
        let Some(maps) = maps else { continue };
        let group = results
            .create_group(key)
            .map_err(|e| hdf5_err(&format!("create /results/{key}"), e))?;
        let labels = snap.result_isotope_labels.as_deref().unwrap_or_default();
        for (i, map) in maps.iter().enumerate() {
            let name = labels
                .get(i)
                .cloned()
                .unwrap_or_else(|| format!("isotope_{i}"));
            if name.contains('/') {
                return Err(IoError::MapLabel(name));
            }
            plane(&group, &name, map)?;
        }
    }
    if let Some(map) = &snap.chi_squared_map {
        plane(&results, "chi_squared", map)?;
    }

    if let Some(ref conv) = snap.converged_map {
        let shape = [conv.shape()[0], conv.shape()[1]];
        let data: Vec<u8> = conv.iter().map(|&b| u8::from(b)).collect();
        results
            .new_dataset::<u8>()
            .shape(shape)
            .chunk(shape)
            .deflate(4)
            .create("converged")
            .and_then(|ds| ds.write_raw(&data))
            .map_err(|e| hdf5_err("/results/converged", e))?;
    }

    for (name, map) in [
        ("temperature", &snap.temperature_map),
        ("temperature_uncertainty", &snap.temperature_uncertainty_map),
        ("anorm", &snap.anorm_map),
    ] {
        if let Some(map) = map {
            plane(&results, name, map)?;
        }
    }
    let coefficients =
        |key: &str, labels: [&str; 3], maps: &[Array2<f64>]| -> Result<(), IoError> {
            let group = results
                .create_group(key)
                .map_err(|e| hdf5_err(&format!("create /results/{key}"), e))?;
            for (i, label) in labels.into_iter().enumerate() {
                plane(&group, label, &maps[i])?;
            }
            Ok(())
        };
    if let Some(maps) = &snap.background_maps {
        coefficients("background", ["back_a", "back_b", "back_c"], maps)?;
    }

    if let Some(bl) = snap.baseline_global {
        fields::values(&results, "baseline_global", &bl)?;
    }
    if let Some(e_ref) = snap.baseline_e_ref_ev {
        write_attr::<f64>(&results, "baseline_e_ref_ev", e_ref)?;
    }

    if let Some(maps) = &snap.baseline_maps {
        coefficients("baseline", ["b0", "b1", "b2"], maps)?;
    }

    if let Some(nc) = snap.n_converged {
        write_attr::<u64>(&results, "n_converged", nc as u64)?;
    }
    if let Some(nt) = snap.n_total {
        write_attr::<u64>(&results, "n_total", nt as u64)?;
    }
    if let Some(nf) = snap.n_failed {
        write_attr::<u64>(&results, "n_failed", nf as u64)?;
    }

    if let Some(ref labels) = snap.result_isotope_labels
        && !labels.is_empty()
    {
        fields::write_strings(
            &results,
            "result_isotopes",
            labels.iter(),
            "parse VarLenUnicode label",
        )?;
    }

    if let Some(ref densities) = snap.single_fit_densities {
        let sf = results
            .create_group("single_fit")
            .map_err(|e| hdf5_err("create /results/single_fit", e))?;
        fields::values(&sf, "densities", densities)?;
        if let Some(unc) = &snap.single_fit_uncertainties {
            fields::values(&sf, "uncertainties", unc)?;
        }
        for (name, value) in [
            ("chi_squared", snap.single_fit_chi_squared),
            ("temperature_k", snap.single_fit_temperature),
            ("temperature_k_unc", snap.single_fit_temperature_unc),
            ("anorm", snap.single_fit_anorm),
            ("baseline_e_ref_ev", snap.single_fit_baseline_e_ref_ev),
        ] {
            if let Some(value) = value {
                write_attr(&sf, name, value)?;
            }
        }
        if let Some(iterations) = snap.single_fit_iterations {
            write_attr::<u32>(&sf, "iterations", iterations as u32)?;
        }
        if let Some(conv) = snap.single_fit_converged {
            write_bool_attr(&sf, "converged", conv)?;
        }
        if let Some((py, px)) = snap.single_fit_pixel {
            write_attr::<u32>(&sf, "pixel_y", py as u32)?;
            write_attr::<u32>(&sf, "pixel_x", px as u32)?;
        }
        if let Some(ref labels) = snap.single_fit_labels {
            fields::write_strings(
                &sf,
                "isotope_labels",
                labels.iter(),
                "parse single_fit label",
            )?;
        }
        if let Some(bg) = snap.single_fit_background {
            fields::values(&sf, "background", &bg)?;
        }
        if let Some(bl) = snap.single_fit_baseline {
            fields::values(&sf, "baseline", &bl)?;
        }
    }

    Ok(())
}

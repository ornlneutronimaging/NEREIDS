use super::*;

fn plane(group: &hdf5::Group, name: &str, path: &str, open: &str) -> Result<Array2<f64>, IoError> {
    let ds = group.dataset(name).map_err(|e| hdf5_err(open, e))?;
    let shape = ds.shape();
    let [rows, columns] = shape[..] else {
        return Err(hdf5_err(
            "project dataset",
            format!("unexpected shape {}", format_shape(&shape)),
        ));
    };
    let data = ds.read_raw().map_err(|e| hdf5_err(path, e))?;
    Array2::from_shape_vec((rows, columns), data)
        .map_err(|e| hdf5_err(&format!("{path} reshape"), e))
}

pub(super) fn read_results(file: &hdf5::File, snap: &mut ProjectSnapshot) -> Result<(), IoError> {
    let results = file
        .group("results")
        .map_err(|e| hdf5_err("open /results", e))?;

    if results.link_exists("result_isotopes") {
        let labels_ds = results
            .dataset("result_isotopes")
            .map_err(|e| hdf5_err("result_isotopes", e))?;
        let labels_vlu: Vec<VarLenUnicode> = labels_ds
            .read_raw()
            .map_err(|e| hdf5_err("/results/result_isotopes", e))?;
        let labels: Vec<String> = labels_vlu.iter().map(|v| v.as_str().to_string()).collect();
        snap.result_isotope_labels = Some(labels);
    }

    for (key, slot) in [
        ("density", &mut snap.density_maps),
        ("uncertainty", &mut snap.uncertainty_maps),
    ] {
        if !results.link_exists(key) {
            continue;
        }
        let group = results.group(key).map_err(|e| hdf5_err(key, e))?;
        let mut names = group
            .member_names()
            .map_err(|e| hdf5_err(&format!("/results/{key} member_names"), e))?;
        let labels = snap.result_isotope_labels.as_deref().unwrap_or_default();
        let mut ordered: Vec<_> = labels
            .iter()
            .filter(|name| names.contains(name))
            .cloned()
            .collect();
        names.retain(|name| !labels.contains(name));
        names.sort();
        ordered.extend(names);
        let mut maps = Vec::with_capacity(ordered.len());
        for name in ordered {
            let path = format!("/results/{key}/{name}");
            maps.push(plane(&group, &name, &path, &path)?);
        }
        if !maps.is_empty() {
            *slot = Some(maps);
        }
    }
    let load = |name: &str| plane(&results, name, &format!("/results/{name}"), name);
    if results.link_exists("chi_squared") {
        snap.chi_squared_map = Some(load("chi_squared")?);
    }

    if results.link_exists("converged") {
        let conv_ds = results
            .dataset("converged")
            .map_err(|e| hdf5_err("converged", e))?;
        let shape = conv_ds.shape();
        if shape.len() == 2 {
            let data: Vec<u8> = conv_ds
                .read_raw()
                .map_err(|e| hdf5_err("/results/converged", e))?;
            snap.converged_map = Some(
                Array2::from_shape_vec(
                    (shape[0], shape[1]),
                    data.iter().map(|&v| v != 0).collect(),
                )
                .map_err(|e| hdf5_err("/results/converged reshape", e))?,
            );
        } else {
            return Err(hdf5_err(
                "project dataset",
                format!("unexpected shape {}", format_shape(&shape)),
            ));
        }
    }

    for (name, slot) in [
        ("temperature", &mut snap.temperature_map),
        (
            "temperature_uncertainty",
            &mut snap.temperature_uncertainty_map,
        ),
        ("anorm", &mut snap.anorm_map),
    ] {
        if results.link_exists(name) {
            *slot = Some(load(name)?);
        }
    }
    if results.link_exists("background") {
        let bg_grp = results
            .group("background")
            .map_err(|e| hdf5_err("background", e))?;
        let mut maps: [Option<Array2<f64>>; 3] = [None, None, None];
        for (i, &label) in ["back_a", "back_b", "back_c"].iter().enumerate() {
            let ds = bg_grp.dataset(label).map_err(|e| {
                hdf5_err(
                    &format!(
                        "/results/background exists but /results/background/{label} is missing \
                         (truncated or corrupted project file)"
                    ),
                    e,
                )
            })?;
            let shape = ds.shape();
            if shape.len() != 2 {
                return Err(IoError::Hdf5Error(format!(
                    "/results/background/{label}: expected a 2-D map, got {} dimension(s) \
                     (corrupted project file)",
                    shape.len()
                )));
            }
            let data: Vec<f64> = ds
                .read_raw()
                .map_err(|e| hdf5_err(&format!("/results/background/{label}"), e))?;
            maps[i] = Some(
                Array2::from_shape_vec((shape[0], shape[1]), data)
                    .map_err(|e| hdf5_err(&format!("/results/background/{label} reshape"), e))?,
            );
        }
        snap.background_maps = Some([
            maps[0].take().unwrap(),
            maps[1].take().unwrap(),
            maps[2].take().unwrap(),
        ]);
    }

    if results.link_exists("baseline_global") {
        let ds = results
            .dataset("baseline_global")
            .map_err(|e| hdf5_err("baseline_global", e))?;
        let data: Vec<f64> = ds
            .read_raw()
            .map_err(|e| hdf5_err("/results/baseline_global", e))?;
        if data.len() != 3 {
            return Err(IoError::Hdf5Error(format!(
                "/results/baseline_global: expected 3 coefficients, got {} \
                 (corrupted project file)",
                data.len()
            )));
        }
        snap.baseline_global = Some([data[0], data[1], data[2]]);
    }
    if results.link_exists("baseline") {
        let bl_grp = results
            .group("baseline")
            .map_err(|e| hdf5_err("baseline", e))?;
        let mut maps: [Option<Array2<f64>>; 3] = [None, None, None];
        for (i, &label) in ["b0", "b1", "b2"].iter().enumerate() {
            let ds = bl_grp.dataset(label).map_err(|e| {
                hdf5_err(
                    &format!(
                        "/results/baseline exists but /results/baseline/{label} is missing \
                         (truncated or corrupted project file)"
                    ),
                    e,
                )
            })?;
            let shape = ds.shape();
            if shape.len() != 2 {
                return Err(IoError::Hdf5Error(format!(
                    "/results/baseline/{label}: expected a 2-D map, got {} dimension(s) \
                     (corrupted project file)",
                    shape.len()
                )));
            }
            let data: Vec<f64> = ds
                .read_raw()
                .map_err(|e| hdf5_err(&format!("/results/baseline/{label}"), e))?;
            maps[i] = Some(
                Array2::from_shape_vec((shape[0], shape[1]), data)
                    .map_err(|e| hdf5_err(&format!("/results/baseline/{label} reshape"), e))?,
            );
        }
        snap.baseline_maps = Some([
            maps[0].take().unwrap(),
            maps[1].take().unwrap(),
            maps[2].take().unwrap(),
        ]);
    }
    snap.baseline_e_ref_ev = optional_attr(&results, "baseline_e_ref_ev", read_attr::<f64>)?;

    if (snap.baseline_global.is_some() || snap.baseline_maps.is_some())
        && snap.baseline_e_ref_ev.is_none()
    {
        return Err(IoError::Hdf5Error(
            "baseline coefficients are present but the baseline_e_ref_ev \
             attribute is missing — B(E) cannot be reconstructed (corrupted \
             project file)"
                .into(),
        ));
    }

    if let Some(nc) = optional_attr(&results, "n_converged", read_attr::<u64>)? {
        snap.n_converged = Some(nc as usize);
    }
    if let Some(nt) = optional_attr(&results, "n_total", read_attr::<u64>)? {
        snap.n_total = Some(nt as usize);
    }
    if let Some(nf) = optional_attr(&results, "n_failed", read_attr::<u64>)? {
        snap.n_failed = Some(nf as usize);
    }

    if results.link_exists("single_fit") {
        let sf = results
            .group("single_fit")
            .map_err(|e| hdf5_err("single_fit", e))?;
        if sf.link_exists("densities") {
            let ds = sf
                .dataset("densities")
                .map_err(|e| hdf5_err("densities", e))?;
            let data: Vec<f64> = ds
                .read_raw()
                .map_err(|e| hdf5_err("/results/single_fit/densities", e))?;
            snap.single_fit_densities = Some(data);
        }
        if sf.link_exists("uncertainties") {
            let ds = sf
                .dataset("uncertainties")
                .map_err(|e| hdf5_err("uncertainties", e))?;
            let data: Vec<f64> = ds
                .read_raw()
                .map_err(|e| hdf5_err("/results/single_fit/uncertainties", e))?;
            snap.single_fit_uncertainties = Some(data);
        }
        snap.single_fit_chi_squared = optional_attr(&sf, "chi_squared", read_attr::<f64>)?;
        snap.single_fit_temperature = optional_attr(&sf, "temperature_k", read_attr::<f64>)?;
        snap.single_fit_temperature_unc =
            optional_attr(&sf, "temperature_k_unc", read_attr::<f64>)?;
        snap.single_fit_converged = optional_attr(&sf, "converged", read_bool_attr)?;
        snap.single_fit_iterations =
            optional_attr(&sf, "iterations", read_attr::<u32>)?.map(|v| v as usize);
        if let (Ok(py), Ok(px)) = (
            read_attr::<u32>(&sf, "pixel_y"),
            read_attr::<u32>(&sf, "pixel_x"),
        ) {
            snap.single_fit_pixel = Some((py as usize, px as usize));
        }
        if sf.link_exists("isotope_labels") {
            let ds = sf
                .dataset("isotope_labels")
                .map_err(|e| hdf5_err("isotope_labels", e))?;
            let vlu: Vec<VarLenUnicode> = ds
                .read_raw()
                .map_err(|e| hdf5_err("/results/single_fit/isotope_labels", e))?;
            snap.single_fit_labels = Some(vlu.iter().map(|v| v.as_str().to_string()).collect());
        }
        snap.single_fit_anorm = optional_attr(&sf, "anorm", read_attr::<f64>)?;
        if sf.link_exists("background") {
            let ds = sf
                .dataset("background")
                .map_err(|e| hdf5_err("background", e))?;
            let data: Vec<f64> = ds
                .read_raw()
                .map_err(|e| hdf5_err("/results/single_fit/background", e))?;
            snap.single_fit_background =
                Some(data.try_into().map_err(|_| {
                    hdf5_err("single fit background", "expected three coefficients")
                })?);
        }
        if sf.link_exists("baseline") {
            let ds = sf
                .dataset("baseline")
                .map_err(|e| hdf5_err("baseline", e))?;
            let data: Vec<f64> = ds
                .read_raw()
                .map_err(|e| hdf5_err("/results/single_fit/baseline", e))?;
            if data.len() != 3 {
                return Err(IoError::Hdf5Error(format!(
                    "/results/single_fit/baseline: expected 3 coefficients, got {} \
                     (corrupted project file)",
                    data.len()
                )));
            }
            snap.single_fit_baseline = Some([data[0], data[1], data[2]]);
        }
        snap.single_fit_baseline_e_ref_ev =
            optional_attr(&sf, "baseline_e_ref_ev", read_attr::<f64>)?;
        if snap.single_fit_baseline.is_some() && snap.single_fit_baseline_e_ref_ev.is_none() {
            return Err(IoError::Hdf5Error(
                "/results/single_fit/baseline is present but its baseline_e_ref_ev \
                 attribute is missing — B(E) cannot be reconstructed (corrupted \
                 project file)"
                    .into(),
            ));
        }
    }

    Ok(())
}

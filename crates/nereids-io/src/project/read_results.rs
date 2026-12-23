use super::*;

fn triple(group: &hdf5::Group, name: &str) -> Result<[f64; 3], IoError> {
    fields::data(group, name)?
        .try_into()
        .map_err(|data: Vec<f64>| {
            if name == "background" {
                hdf5_err("single fit background", "expected three coefficients")
            } else {
                IoError::Hdf5Error(format!(
                    "{}/{name}: expected 3 coefficients, got {} (corrupted project file)",
                    group.name(),
                    data.len()
                ))
            }
        })
}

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
        snap.result_isotope_labels = Some(fields::strings(&results, "result_isotopes")?);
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

    snap.converged_map = read_data::mask(&results, "converged", None)?;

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
    for (key, labels, slot) in [
        (
            "background",
            ["back_a", "back_b", "back_c"],
            &mut snap.background_maps,
        ),
        ("baseline", ["b0", "b1", "b2"], &mut snap.baseline_maps),
    ] {
        if !results.link_exists(key) {
            continue;
        }
        let group = results.group(key).map_err(|e| hdf5_err(key, e))?;
        let load = |label: &str| {
            let path = format!("/results/{key}/{label}");
            let ds = group.dataset(label).map_err(|e| hdf5_err(&format!("/results/{key} exists but {path} is missing (truncated or corrupted project file)"), e))?;
            let shape = ds.shape();
            let [rows, cols] = shape[..] else {
                return Err(IoError::Hdf5Error(format!(
                    "{path}: expected a 2-D map, got {} dimension(s) (corrupted project file)",
                    shape.len()
                )));
            };
            let data = ds.read_raw().map_err(|e| hdf5_err(&path, e))?;
            Array2::from_shape_vec((rows, cols), data)
                .map_err(|e| hdf5_err(&format!("{path} reshape"), e))
        };
        let [a, b, c] = labels;
        *slot = Some([load(a)?, load(b)?, load(c)?]);
    }

    if results.link_exists("baseline_global") {
        snap.baseline_global = Some(triple(&results, "baseline_global")?);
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
            snap.single_fit_densities = Some(fields::data(&sf, "densities")?);
        }
        if sf.link_exists("uncertainties") {
            snap.single_fit_uncertainties = Some(fields::data(&sf, "uncertainties")?);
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
            snap.single_fit_labels = Some(fields::strings(&sf, "isotope_labels")?);
        }
        snap.single_fit_anorm = optional_attr(&sf, "anorm", read_attr::<f64>)?;
        if sf.link_exists("background") {
            snap.single_fit_background = Some(triple(&sf, "background")?);
        }
        if sf.link_exists("baseline") {
            snap.single_fit_baseline = Some(triple(&sf, "baseline")?);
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

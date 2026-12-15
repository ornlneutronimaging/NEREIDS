use crate::{AnalysisError, FitGroup, defaults};
use nereids_io::project::{ProjectSnapshot, read_project};

pub fn load_project(path: &std::path::Path) -> Result<ProjectSnapshot, AnalysisError> {
    let mut snap = read_project(path, |path| defaults::fit(vec![], path))?;
    if snap.schema_version != "1.0" {
        return Ok(snap);
    }
    if snap.fit_input.is_empty() {
        snap.fit_input = if snap.open_beam_path.is_some()
            || snap.hdf5_ob_path.is_some()
            || snap.open_beam_data.is_some()
        {
            "raw_counts"
        } else {
            "normalized_transmission"
        }
        .into();
    }
    let mut spectrum = snap.transmission.spectrum.clone();
    spectrum.temperature = snap
        .temperature_k
        .map(|t| defaults::temperature(t, snap.fit_temperature));
    if spectrum.temperature.is_none() && snap.fit_temperature {
        snap.temperature_bounds = [Some((Some(defaults::MIN_TEMPERATURE_K), None)); 2];
    }
    spectrum.normalization = defaults::normalization(true, snap.baseline_enabled.unwrap_or(false));
    spectrum.energy_range_ev = snap.fit_energy_range;
    for i in 0..snap.isotope_z.len() {
        if snap.isotope_enabled[i] {
            spectrum.groups.push(FitGroup {
                subset: None,
                name: snap.isotope_symbol[i].clone(),
                members: vec![(snap.isotope_z[i], snap.isotope_a[i], 1.)],
                density: defaults::density(snap.isotope_density[i]),
            });
        }
    }
    for (i, members) in snap.isotope_compositions()?.into_iter().enumerate() {
        if snap.isotope_group_enabled[i] {
            let total: f64 = members.iter().map(|m| m.ratio).sum();
            if (total - 1.).abs() > 1e-6 {
                return Err(AnalysisError::Input(
                    "Choose isotope fractions that sum to one in each group.".into(),
                ));
            }
            spectrum.groups.push(FitGroup {
                subset: None,
                name: snap.isotope_group_names[i].clone(),
                members: members
                    .into_iter()
                    .map(|m| (m.z.unwrap_or(snap.isotope_group_z[i]), m.a, m.ratio / total))
                    .collect(),
                density: defaults::density(snap.isotope_group_density[i]),
            });
        }
    }
    snap.transmission.spectrum = spectrum.clone();
    snap.counts.spectrum = spectrum;
    if snap.max_iter > 0 {
        snap.counts.max_iterations = snap.max_iter as usize;
    }
    if snap.fit_energy_scale == Some(true) {
        let (t, l) = defaults::calibration(snap.delay_us, snap.flight_path_m);
        snap.transmission.time_zero_us = Some(t);
        snap.transmission.flight_path_m = Some(l);
    }
    if snap.spectrum_kind == "bin_edges" && snap.spectrum_unit == "tof_us" {
        snap.measured_edges_us.clone_from(&snap.spectrum_values);
    }
    snap.transmission.validate()?;
    snap.counts.validate()?;
    Ok(snap)
}

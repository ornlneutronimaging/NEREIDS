use super::*;
use nereids_physics::resolution::ResolutionError::Cancelled;

pub(super) fn spectra(
    plans: &[GroupPlan<'_>],
    energies: &[f64],
    temp: f64,
    fixed: bool,
    quadratures: &[DetectorQuadrature],
    sources: Option<&Sources>,
    stop: &dyn Fn() -> bool,
) -> Result<Spectra, CountsError> {
    let project = |values: Vec<f64>| -> Result<Vec<f64>, CountsError> {
        if let [q] = quadratures {
            return Ok(q.interpolate(values)?);
        }
        let mut values = values.into_iter();
        let mut result = Vec::new();
        for q in quadratures {
            result.extend(q.interpolate(values.by_ref().take(q.source_nodes().len()).collect())?);
        }
        Ok(result)
    };
    let mut values = Vec::new();
    let mut slopes = Vec::new();
    for (k, group) in plans.iter().enumerate() {
        let mut value = vec![0.0; energies.len()];
        let mut slope = vec![0.0; energies.len()];
        for (i, (plan, fraction)) in group.iter().enumerate() {
            if let Some(sources) = sources {
                for (j, &e) in energies.iter().enumerate() {
                    if stop() {
                        return Err(Cancelled.into());
                    }
                    let [s, d] = sources[k][i].at(e)?;
                    value[j] += fraction * s;
                    slope[j] += fraction * d;
                }
                continue;
            }
            #[cfg(test)]
            SPECTRUM_BUILDS.set(SPECTRUM_BUILDS.get() + 1);
            if fixed && temp == 0. {
                for (v, &e) in value.iter_mut().zip(energies) {
                    if stop() {
                        return Err(Cancelled.into());
                    }
                    *v += fraction * plan.evaluate_one(e)?.total;
                }
                continue;
            }
            let xs = doppler::broaden_with_stop(plan, energies, temp, stop)?.ok_or(Cancelled)?;
            for j in 0..energies.len() {
                value[j] += fraction * xs.sigma[j].total;
                slope[j] += fraction * xs.dsigma_dt[j].total;
            }
        }
        values.push(project(value)?);
        slopes.push(project(slope)?);
    }
    Ok((values, slopes))
}

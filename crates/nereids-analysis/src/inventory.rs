use crate::{run::Inputs, *};
use nereids_physics::{doppler::broaden, xs::CrossSectionPlan};

pub(super) fn inventory(input: &Inputs<'_>, fit: &FitReport) -> FirstCollision {
    calculate(input, fit).unwrap_or_else(|why| FirstCollision {
        scope: format!("First collisions not assessed: {why}"),
        ..Default::default()
    })
}

fn calculate(input: &Inputs<'_>, fit: &FitReport) -> Result<FirstCollision, String> {
    let groups = &input.settings.spectrum.groups;
    let temperature = fit
        .estimates
        .get(groups.len())
        .ok_or("missing effective temperature")?
        .value;
    let scale = crate::residual::scale(input, fit);
    let mut bins = vec![];
    let mut energies = vec![];
    for (k, r) in fit.residuals.values.iter().enumerate() {
        if r.is_some() {
            bins.push(k);
            energies.push(ScatteringLimit::energy_at(scale, input.times[k]));
        }
    }
    if bins.is_empty() {
        return Err("no retained bins".into());
    }
    let mut total = vec![0.; bins.len()];
    let mut elastic = total.clone();
    for (group, e) in groups.iter().zip(&fit.estimates) {
        let density = e.value * group.density_scale();
        if !density.is_finite() || density < 0. {
            return Err(format!("invalid {} ({density} atoms/barn)", e.name));
        }
        for &(z, a, f) in &group.members {
            let n = member_density(density, f);
            if n == 0. {
                continue;
            }
            let isotope = input.member(z, a).map_err(|e| e.to_string())?;
            let plan = CrossSectionPlan::new(isotope).map_err(|e| e.to_string())?;
            let xs = if temperature == 0. {
                plan.evaluate(&energies)
            } else {
                broaden(&plan, &energies, temperature).map(|v| v.sigma)
            }
            .map_err(|err| format!("{}: {err}", isotope.isotope))?;
            for (i, s) in xs.iter().enumerate() {
                if !s.total.is_finite()
                    || !s.elastic.is_finite()
                    || s.elastic < 0.
                    || s.total < 0.
                    || s.elastic - s.total > 8. * f64::EPSILON * s.elastic
                {
                    return Err(format!(
                        "{} has inconsistent elastic and total cross sections at {} eV",
                        isotope.isotope, energies[i]
                    ));
                }
                if s.elastic == 0.
                    && s.total > 0.
                    && isotope
                        .smooth
                        .get(&2)
                        .is_none_or(|t| t.evaluate(energies[i]).is_err())
                {
                    return Err(format!(
                        "{} has no confirmed elastic contribution at {} eV",
                        isotope.isotope, energies[i]
                    ));
                }
                total[i] += n * s.total;
                elastic[i] += n * s.elastic.min(s.total);
            }
        }
    }
    let mut out = FirstCollision {
        scope: concat!(
            "Homogeneous sample, retained detector bin centres before response averaging. ",
            "Elastic first collisions only. The detector signal is unconstrained. ",
            "Other removals include reactions besides capture."
        )
        .into(),
        ..Default::default()
    };
    for (i, bin) in bins.into_iter().enumerate() {
        let tau = total[i];
        if !tau.is_finite() || tau < 0. || !elastic[i].is_finite() {
            return Err("invalid optical depth".into());
        }
        let direct = (-tau).exp();
        let removed = -(-tau).exp_m1();
        let share = (tau > 0.).then(|| elastic[i] / tau);
        let incident = removed * share.unwrap_or(0.);
        let relative = incident / direct;
        let ratio = relative.is_finite().then_some(relative);
        let energy_ev = energies[i];
        let update = |peak: &mut Option<CollisionPeak>, value: f64| {
            if peak.as_ref().is_none_or(|p| p.value < value) {
                *peak = Some(CollisionPeak {
                    value,
                    energy_ev,
                    bin,
                });
            }
        };
        if let Some(v) = share {
            update(&mut out.max_elastic_share, v);
        }
        if let Some(v) = ratio {
            update(&mut out.max_relative_to_direct, v);
        }
        update(&mut out.max_incident_fraction, incident);
        out.bins.push(bin);
        out.energy_ev.push(energy_ev);
        out.direct.push(direct);
        out.removed.push(removed);
        out.elastic_share.push(share);
        out.incident_fraction.push(incident);
        out.relative_to_direct.push(ratio);
    }
    if out.relative_to_direct.iter().any(Option::is_none) {
        out.scope
            .push_str(" Ratio maximum unavailable because transmission is too small.");
        out.max_relative_to_direct = None;
    }
    Ok(out)
}

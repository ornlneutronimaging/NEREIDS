use super::*;
use nereids_core::records::JointInputs;
use nereids_physics::resolution::{Resolution, ikeda_carpenter::EnergyLaw};
use serde_json::json;

fn fingerprint(bytes: impl IntoIterator<Item = u8>) -> String {
    let hash = bytes
        .into_iter()
        .fold(0x6c62272e07bb014262b821756295c58du128, |v, b| {
            (v ^ u128::from(b)).wrapping_mul(0x1000000000000000000013b)
        });
    format!("{hash:032x}")
}

fn response(cal: &Calibration) -> String {
    let law = |v: &EnergyLaw| match v {
        EnergyLaw::Const(x) => json!(["constant", x]),
        EnergyLaw::SqrtE { a0, a1 } => json!(["sqrt", a0, a1]),
        EnergyLaw::InverseLambda { a0, a1 } => json!(["inverse", a0, a1]),
        EnergyLaw::ExpMilliEv { kappa } => json!(["exp", kappa]),
    };
    let path = cal.resolution.flight_path_m();
    let key = match &cal.resolution {
        Resolution::Gaussian(g) => json!([
            "gaussian",
            path,
            g.delta_t_us(),
            g.delta_l_m(),
            g.delta_e_us()
        ]),
        Resolution::Tabulated(g) => json!([
            "table",
            path,
            fingerprint(json!([g.ref_energies(), g.kernels()]).to_string().bytes())
        ]),
        Resolution::IkedaCarpenter(g) => {
            let p = g.params();
            let grid = g.synthesis_grid();
            json!([
                "pulse",
                path,
                law(&p.alpha),
                p.beta,
                law(&p.r),
                p.burst_sigma_us,
                p.channel_fwhm_us,
                grid.e_min_ev,
                grid.e_max_ev,
                grid.n_energies,
                grid.n_tau
            ])
        }
    };
    key.to_string()
}

fn pixel(d: &CountsData) -> String {
    let counts = fingerprint(d.open.iter().chain(&d.sample).flat_map(|x| x.to_le_bytes()));
    let templates = d.background.each_ref().map(|v| {
        v.as_ref()
            .map(|a| fingerprint(a.iter().flat_map(|x| x.to_le_bytes())))
    });
    json!([counts, templates]).to_string()
}

fn evaluations(cfg: &CountsConfig) -> Result<Vec<Vec<(String, f64, String)>>, CountsError> {
    cfg.groups
        .iter()
        .map(|g| {
            g.members
                .iter()
                .map(|(n, w)| {
                    let bytes = serde_json::to_vec(n.as_ref())
                        .map_err(|_| CountsError::InvalidInput("Cannot identify nuclear data."))?;
                    Ok((n.isotope.to_string(), *w, fingerprint(bytes)))
                })
                .collect()
        })
        .collect()
}

fn settings(
    cfg: &CountsConfig,
    cal: &Calibration,
    d: &CountsData,
) -> Result<JointInputs, CountsError> {
    let mut parameters: Vec<_> = cfg.groups.iter().map(|g| g.density).collect();
    parameters.push(cfg.temperature);
    parameters.extend(cfg.normalization);
    parameters.extend(cfg.background);
    for (shape, &p) in d.background.iter().zip(&cfg.background_scales) {
        if shape.is_some() {
            parameters.push(p);
        }
    }
    if cfg
        .moderator
        .as_ref()
        .is_some_and(|m| m.shape.iter().any(|p| p.free()))
    {
        return Err(CountsError::FreeModeratorMap);
    }
    for p in &parameters {
        p.validate()?;
    }
    let resolved = crate::fit::initial_moderator(cfg, cal)?;
    let moderator = cfg.moderator.as_ref().map(|m| m.shape.map(|p| p.initial));
    Ok(JointInputs {
        mean_cache: None,
        configured_iterations: Some(cfg.max_iterations),
        settings: parameters
            .iter()
            .map(|p| {
                (
                    p.initial,
                    p.lower.is_finite().then_some(p.lower),
                    p.upper.is_finite().then_some(p.upper),
                )
            })
            .collect(),
        reference: cfg.reference_energy_ev,
        evaluations: evaluations(cfg)?,
        response: response(cal),
        moderator: moderator.map(|v| json!([v, response(resolved.as_ref().unwrap())]).to_string()),
        grid_tolerance: super::super::GRID_TOLERANCE,
        max_iterations: cfg.max_iterations,
        pixels: vec![],
    })
}

pub(super) fn inputs(
    r: &GridFit,
    pixels: &[Option<CountsData>],
    cfg: &CountsConfig,
    cal: &Calibration,
    control: &FitControl<'_>,
) -> Result<JointInputs, CountsError> {
    let mut inputs = settings(cfg, cal, pixels[r.roster.included[0]].as_ref().unwrap())?;
    inputs.mean_cache = Some(r.mean_cache.clone());
    inputs.max_iterations = control.max_iterations;
    inputs.grid_tolerance = r.tolerance;
    inputs.pixels = r
        .roster
        .included
        .iter()
        .zip(&r.per_pixel)
        .map(|(&i, &fallback)| (pixel(pixels[i].as_ref().unwrap()), fallback))
        .collect();
    Ok(inputs)
}

pub(super) fn matches_input(
    report: &JointReport,
    index: usize,
    d: &CountsData,
    cfg: &CountsConfig,
    cal: &Calibration,
) -> Result<bool, CountsError> {
    let Some(inputs) = &report.inputs else {
        return Ok(false);
    };
    let Ok(k) = report.pixels.binary_search_by_key(&index, |p| p.index) else {
        return Ok(false);
    };
    let own = settings(cfg, cal, d)?;
    Ok(own.grid_tolerance == inputs.grid_tolerance
        && own.max_iterations
            == inputs
                .configured_iterations
                .unwrap_or(inputs.max_iterations)
        && own.settings == inputs.settings
        && own.response == inputs.response
        && own.moderator == inputs.moderator
        && own.evaluations == inputs.evaluations
        && own.reference == inputs.reference
        && inputs.pixels[k].0 == pixel(d)
        && super::exclusions(d) == report.pixels[k].excluded_bins
        && cfg.nodes_per_bin == report.nodes_per_bin
        && cfg.pre_origin_limit == report.pre_origin_limit
        && cfg.uniform_flux == report.incident_flux.is_none()
        && cfg.incident_flux.as_deref()
            == if report.inferred_flux {
                None
            } else {
                report.incident_flux.as_deref()
            })
}

use crate::run::Inputs;
use crate::*;
use nereids_core::units::EnergyScale;
use nereids_physics::calibration::Calibration;
use nereids_physics::xs::CrossSectionPlan;

type Interval = [f64; 2];

fn merged(mut intervals: Vec<Interval>) -> Vec<Interval> {
    intervals.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let mut out: Vec<Interval> = vec![];
    for [lo, hi] in intervals {
        if let Some(last) = out.last_mut()
            && lo <= last[1]
        {
            last[1] = last[1].max(hi);
        } else {
            out.push([lo, hi]);
        }
    }
    out
}

pub(super) fn gap(e: &[f64], i: usize) -> bool {
    let step = |k: usize| (e[k] - e[k - 1]).abs();
    let wide = |a, b| step(a) > 3. * step(b);
    let left = i > 1 && wide(i, i - 1);
    let right = i + 1 < e.len() && wide(i, i + 1);
    (left
        && (right || i + 1 == e.len() || (i + 2 < e.len() && wide(i + 1, i + 2) && wide(i, i + 2))))
        || (right && (i == 1 || (i > 2 && wide(i - 1, i - 2) && wide(i, i - 2))))
}

pub(super) fn point_bounds(c: &Calibration, energies: &[f64]) -> Option<(Interval, Option<f64>)> {
    let a = energies[0];
    let b = *energies.last()?;
    let (lo, hi) = c.resolution.energy_bounds(a.min(b), a.max(b)).ok()?;
    if hi.is_finite() {
        return Some(([lo, hi], None));
    }
    let mut points = energies.to_vec();
    points.sort_unstable_by(f64::total_cmp);
    let grid = nereids_physics::resolution::working_grid(&points, &c.resolution, &[], 0).ok()?;
    let mut left = grid.energies.partition_point(|&e| e < a.max(b));
    let mut right = grid.energies.len() - 1;
    let mass = |index: usize| {
        let mut indicator = vec![0.; grid.energies.len()];
        indicator[..=index].fill(1.);
        Some(
            c.resolution
                .broaden(&grid, &indicator)
                .ok()?
                .into_iter()
                .fold(1., f64::min),
        )
    };
    while left < right {
        let mid = (left + right) / 2;
        if mass(mid)? >= 0.99 {
            right = mid;
        } else {
            left = mid + 1;
        }
    }
    Some(([grid.energies[0], grid.energies[right]], Some(mass(right)?)))
}

pub(super) fn support(
    input: &Inputs<'_>,
    c: &Calibration,
    keep: impl Fn(usize) -> bool,
) -> Option<EnergySupport> {
    let scale = c.energy_scale;
    let energy = |t| ScatteringLimit::energy_at(scale, t);
    let e: Vec<_> = input.times.iter().copied().map(energy).collect();
    let mut share = None;
    let mut plans = vec![];
    if input.edges.is_some() {
        for group in &input.settings.spectrum.groups {
            if matches!(group.density, Param::Fixed(0.)) {
                continue;
            }
            for &(z, a, f) in &group.members {
                if f > 0. {
                    plans.push(CrossSectionPlan::new(input.member(z, a).ok()?).ok()?);
                }
            }
        }
    }
    let end =
        nereids_physics::doppler::EvaluationEnd::common(plans.iter(), input.temperature.start())
            .ok()?;
    let mut measured = vec![];
    let mut response = vec![];
    let mut i = 0;
    while i < e.len() {
        if !keep(i) {
            i += 1;
            continue;
        }
        let start = i;
        i += 1;
        while i < e.len() && keep(i) && (input.edges.is_some() || !gap(&e, i)) {
            i += 1;
        }
        let (a, b, lo, hi) = if let Some(edges) = &input.edges {
            let mut times: Vec<_> = edges[start..=i].iter().map(|t| t - scale.t0_us).collect();
            if times[0] > times[1] {
                times.reverse();
            }
            let w = c
                .resolution
                .sample_window(&times, input.settings.pre_origin_limit, end)
                .ok()?;
            let nominal = EnergyScale::nominal(scale.flight_path_m);
            (
                energy(edges[start]),
                energy(edges[i]),
                nominal.energy_ev(w.bounds.1),
                nominal.energy_ev(w.bounds.0),
            )
        } else {
            let a = e[start];
            let b = e[i - 1];
            let ([lo, hi], mass) = point_bounds(c, &e[start..i])?;
            if let Some(m) = mass {
                share = Some(m.min(share.unwrap_or(1.)));
            }
            (a, b, lo, hi)
        };
        if ![a, b, lo, hi].iter().all(|x| x.is_finite() && *x > 0.) {
            return None;
        }
        measured.push([a.min(b), a.max(b)]);
        response.push([lo, hi]);
    }
    if measured.is_empty() {
        return None;
    }
    let intervals_ev = merged(measured);
    let gaps_ev = intervals_ev
        .windows(2)
        .map(|w| [w[0][1], w[1][0]])
        .collect();
    Some(EnergySupport {
        intervals_ev,
        gaps_ev,
        response_ev: merged(response),
        minimum_response_share: share,
    })
}

pub(super) fn reference(
    input: &Inputs<'_>,
    c: &Calibration,
    residuals: &[Option<f64>],
    unweighted: bool,
) -> Option<ReferenceSupport> {
    let window = support(input, c, |i| residuals[i].is_some())?;
    let mut poles = vec![];
    for g in &input.settings.spectrum.groups {
        if g.density.start() == 0. {
            continue;
        }
        for &(z, a, fraction) in &g.members {
            if fraction == 0. {
                continue;
            }
            let data = input.member(z, a).ok()?;
            let plan = CrossSectionPlan::new(data).ok()?;
            for (energy, _) in plan.features().ok()? {
                if energy > 0. {
                    poles.push((energy, z, a));
                }
            }
        }
    }
    poles.sort_by(|a, b| a.0.total_cmp(&b.0));
    poles.dedup();
    let mut lines = vec![];
    for &[lo, hi] in &window.intervals_ev {
        let points =
            &poles[poles.partition_point(|p| p.0 < lo)..poles.partition_point(|p| p.0 <= hi)];
        let mut bins = vec![vec![]; points.len()];
        if points.is_empty() {
            continue;
        }
        for (&t, &value) in input.times.iter().zip(residuals) {
            let e = ScatteringLimit::energy_at(c.energy_scale, t);
            if let Some(r) = value
                && (lo..=hi).contains(&e)
            {
                let idx = points.partition_point(|p| p.0 < e);
                let nearest = if idx == points.len()
                    || (idx > 0 && e - points[idx - 1].0 <= points[idx].0 - e)
                {
                    idx - 1
                } else {
                    idx
                };
                bins[nearest].push(r);
            }
        }
        for (&(energy_ev, z, a), samples) in points.iter().zip(bins) {
            let bins = samples.len();
            let r = crate::report::residuals(samples.into_iter().map(Some));
            lines.push(LineResidual {
                energy_ev,
                z,
                a,
                bins,
                mean: r.mean,
                rms: r.rms,
                max_abs: r.max_abs,
            });
        }
    }
    let weighting = match input.settings.path {
        FitPath::Transmission if unweighted => "unweighted transmission",
        FitPath::Transmission => "transmission / sigma",
        FitPath::Counts => "signed Poisson deviance residual",
    }
    .into();
    let width_reference_ev = match &input.settings.instrument {
        Some(TransmissionInstrument::Tabulated { reference_ev, .. }) => Some(*reference_ev),
        _ => None,
    };
    Some(ReferenceSupport {
        terms: vec![],
        window,
        lines,
        weighting,
        width_reference_ev,
    })
}

pub(super) fn coverage(input: &Inputs<'_>, keep: impl Fn(usize) -> bool) -> CalibrationCoverage {
    let Some(c) = input.calibration else {
        return CalibrationCoverage::Unused;
    };
    let Some(reference) = &c.reference_support else {
        return CalibrationCoverage::Unknown;
    };
    let Some(sample) = support(input, c, keep) else {
        return CalibrationCoverage::Unknown;
    };
    let outside = |used: &[Interval], known: &[Interval]| {
        used.iter()
            .any(|[a, b]| !known.iter().any(|[l, h]| l <= a && b <= h))
    };
    let extrapolated = outside(&sample.intervals_ev, &reference.window.intervals_ev)
        || outside(&sample.response_ev, &reference.window.response_ev);
    CalibrationCoverage::Compared {
        sample,
        extrapolated,
    }
}

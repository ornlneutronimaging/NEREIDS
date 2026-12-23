use super::*;
use nereids_endf::parser::parse_endf;
use nereids_endf::resonance::ResonanceData;
use nereids_physics::doppler;
use nereids_physics::resolution::{self, GaussianParams, Resolution};
use nereids_physics::xs::CrossSectionPlan;

use std::path::PathBuf;

fn samtry_data_dir() -> PathBuf {
    let mut dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    dir.pop();
    dir.pop();
    dir.push("tests");
    dir.push("data");
    dir.push("samtry");
    dir
}

type Deck = [&'static str; 4];

fn load_samtry_case(
    [test_id, inp_name, par_name, plt_name]: Deck,
) -> (SammyInpConfig, SammyParFile, Vec<SammyPltRecord>) {
    let dir = samtry_data_dir().join(test_id);

    read_files(
        &dir.join(inp_name),
        &dir.join(par_name),
        &dir.join("answers").join(plt_name),
    )
    .unwrap()
}

fn compare_listing(
    rows: &[SammyPltRecord],
    actual: &[f64],
    tail_density: Option<f64>,
    mean_limit: f64,
    max_limit: f64,
) {
    assert!(!rows.is_empty());
    assert_eq!(rows.len(), actual.len());
    if std::env::var_os("NEREIDS_COMPARISON_REPORT").is_some() {
        let relative = rows
            .iter()
            .zip(actual)
            .map(|(row, value)| ((value - row.theory_initial) / row.theory_initial).abs());
        let largest = relative.clone().fold(0.0_f64, f64::max);
        let mean = relative.sum::<f64>() / rows.len() as f64;
        println!("curve-relative {} {largest:e} {mean:e}", rows.len());
    }
    let mut sum_relative = 0.;
    for (i, (row, &value)) in rows.iter().zip(actual).enumerate() {
        let expected = row.theory_initial;
        let mut slope = 0.0_f64;
        for neighbor in &rows[i.saturating_sub(1)..=(i + 1).min(rows.len() - 1)] {
            let delta = (neighbor.energy_kev - row.energy_kev).abs();
            if delta > 0.0 {
                slope = slope.max((neighbor.theory_initial - expected).abs() / delta);
            }
        }
        // Seven significant figures in the listing, propagated through the local energy slope.
        let rounding = 5e-7 * (expected.abs() + row.energy_kev.abs() * slope);
        let residual = (value - expected).abs();
        let relative = residual / expected.abs();
        assert!(relative <= max_limit, "{relative} exceeds {max_limit}");
        sum_relative += relative;
        // ORNL/TM-9179/R8, III.C.1.c: exponential resolution is truncated at 6.25 decay lengths.
        let in_tail = tail_density.is_some_and(|n| {
            ((-n * value).exp() - (-n * expected).exp()).abs() <= (-6.25_f64).exp()
        });
        assert!(
            value.is_finite() && (residual <= rounding || in_tail),
            "{} eV: {value} vs {expected}, rounding {rounding}",
            row.energy_kev * 1000.
        );
    }
    assert!(sum_relative / (rows.len() as f64) < mean_limit);
}

fn instrument_resolution(inp: &SammyInpConfig) -> Option<Resolution> {
    let (flight_path, delta_t, delta_l, delta_e) = sammy_to_nereids_resolution(inp)?;
    let res_params = GaussianParams::new(
        flight_path,
        delta_t.max(0.0),
        delta_l.max(0.0),
        delta_e.max(0.0),
    )
    .expect("SAMMY resolution parameters should produce valid GaussianParams");
    Some(Resolution::Gaussian(res_params))
}

fn gaussian_doppler(
    material: &ResonanceData,
    energies: &[f64],
    temperature: f64,
    fission: bool,
) -> Vec<f64> {
    let plan = CrossSectionPlan::new(material).unwrap();
    let poles: Vec<_> = material
        .ranges
        .iter()
        .flat_map(|r| &r.l_groups)
        .flat_map(|g| &g.resonances)
        .collect();
    energies
        .iter()
        .map(|&energy| {
            let width = doppler::doppler_width(energy, material.awr, temperature).unwrap();
            let channel = |xs: nereids_physics::xs::CrossSections| {
                if fission { xs.fission } else { xs.total }
            };
            if width == 0.0 {
                return channel(plan.evaluate_one(energy).unwrap());
            }
            if energy <= 5.0 * width {
                return channel(
                    doppler::broaden(&plan, &[energy], temperature)
                        .unwrap()
                        .sigma[0],
                );
            }
            // ORNL/TM-9179/R8, Eq. III B3.1, with the five-width integration limits.
            let mut nodes: Vec<f64> = (-10..=10).map(|i| f64::from(i) * 0.5).collect();
            for pole in &poles {
                let center = (pole.energy - energy) / width;
                if center.abs() >= 5.0 {
                    continue;
                }
                nodes.push(center);
                let mut step =
                    0.5 * (pole.gn.abs() + pole.gg + pole.gfa.abs() + pole.gfb.abs()) / width;
                while step > 0.0 && step < 10.0 {
                    for t in [center - step, center + step] {
                        if t.abs() < 5.0 {
                            nodes.push(t);
                        }
                    }
                    step *= 2.0;
                }
            }
            nodes.sort_by(f64::total_cmp);
            nodes.dedup();
            let mut integral = 0.0;
            for pair in nodes.windows(2) {
                let half = 0.5 * (pair[1] - pair[0]);
                let mid = 0.5 * (pair[0] + pair[1]);
                for (x, w) in [
                    (0.3399810435848563, 0.6521451548625461),
                    (0.8611363115940526, 0.3478548451374538),
                ] {
                    for t in [mid - half * x, mid + half * x] {
                        integral += half
                            * w
                            * (-t * t).exp()
                            * channel(plan.evaluate_one(energy + width * t).unwrap());
                    }
                }
            }
            integral / std::f64::consts::PI.sqrt()
        })
        .collect()
}

fn resolution_grid(
    energies: &[f64],
    response: &Resolution,
    multi: &[(ResonanceData, f64)],
) -> resolution::WorkingGrid {
    let grid = resolution::working_grid(energies, response, &[], 0).unwrap();
    if grid.is_identity() || grid.energies.len() < 2 {
        return grid;
    }
    let base = &grid.energies;
    let max_gap = base
        .windows(2)
        .map(|pair| pair[1] - pair[0])
        .fold(0.0, f64::max);
    let poles = multi
        .iter()
        .flat_map(|(material, _)| &material.ranges)
        .filter(|range| range.resolved)
        .flat_map(|range| &range.l_groups)
        .flat_map(|group| &group.resonances);
    let mut extra = Vec::new();
    for pole in poles {
        let width = pole.gn.abs() + pole.gg.abs() + pole.gfa.abs() + pole.gfb.abs();
        if width <= 0.0
            || !width.is_finite()
            || !(base[0]..=base[base.len() - 1]).contains(&pole.energy)
        {
            continue;
        }
        for sign in [-1.0, 1.0] {
            let mut distance = 0.0;
            loop {
                let e = pole.energy + sign * distance;
                let step = (width + distance) / 16.0;
                if step == 0.0 || step >= max_gap || e < base[0] || e > base[base.len() - 1] {
                    break;
                }
                let j = base.partition_point(|&node| node < e);
                if j > 0
                    && j < base.len()
                    && base[j] - base[j - 1] > step
                    && (e - base[j - 1]).min(base[j] - e) > 0.1 * step
                {
                    extra.push(e);
                }
                distance += step;
            }
        }
    }
    if extra.is_empty() {
        return grid;
    }
    extra.extend_from_slice(base);
    extra.sort_unstable_by(f64::total_cmp);
    extra.dedup();
    let mut sampled = resolution::WorkingGrid::identity(&extra);
    sampled.data_indices = energies
        .iter()
        .map(|&e| extra.partition_point(|&node| node < e))
        .collect();
    sampled
}

fn warm_curve(
    inp: &SammyInpConfig,
    multi: &[(ResonanceData, f64)],
    energies: &[f64],
    output_transmission: bool,
) -> Vec<f64> {
    let instrument = instrument_resolution(inp);
    let grid = if let Some(inst) = &instrument {
        resolution_grid(energies, inst, multi)
    } else {
        resolution::WorkingGrid::identity(energies)
    };
    let fission = inp.observation_type == SammyObservationType::Fission;
    let mut totals = vec![0.0; grid.energies.len()];
    for (material, weight) in multi {
        if *weight == 0.0 {
            continue;
        }
        let values = if inp.high_energy_gaussian && !inp.no_broadening {
            gaussian_doppler(material, &grid.energies, inp.temperature_k, fission)
        } else {
            let plan = CrossSectionPlan::new(material).unwrap();
            let xs = if inp.no_broadening || inp.temperature_k == 0.0 {
                plan.evaluate(&grid.energies).unwrap()
            } else {
                doppler::broaden(&plan, &grid.energies, inp.temperature_k)
                    .unwrap()
                    .sigma
            };
            xs.into_iter()
                .map(|v| if fission { v.fission } else { v.total })
                .collect()
        };
        for (total, value) in totals.iter_mut().zip(values) {
            *total += weight * value;
        }
    }
    let nd = inp.thickness_atoms_barn;
    let attenuate = inp.observation_type == SammyObservationType::Transmission
        && nd > 0.0
        && (output_transmission || instrument.is_some());
    if attenuate {
        for v in &mut totals {
            *v = (-nd * *v).exp();
        }
    }
    if let Some(inst) = instrument {
        totals = inst.broaden(&grid, &totals).unwrap();
    }
    if attenuate && !output_transmission {
        for v in &mut totals {
            *v = -v.ln() / nd;
        }
    }
    totals
}

fn condition_band(inp: &SammyInpConfig, energy: f64) -> (bool, usize) {
    (
        energy < inp.low_energy_cutoff,
        inp.channel_widths
            .partition_point(|&(upper, _)| upper < energy),
    )
}

fn validate_curve(
    inp: &SammyInpConfig,
    par: &SammyParFile,
    reference: &[SammyPltRecord],
    transmission: bool,
    mean_limit: f64,
    max_limit: f64,
) {
    assert!(
        inp.unsupported_curve.is_none(),
        "unsupported comparison option: {:?}",
        inp.unsupported_curve
    );
    let multi = sammy_to_resonance_data_multi(inp, par).unwrap();
    let mut ordered = reference.to_vec();
    ordered.sort_by(|a, b| a.energy_kev.total_cmp(&b.energy_kev));
    let energies: Vec<_> = ordered.iter().map(|r| r.energy_kev * 1000.0).collect();
    let calibrated = if let Some((t0, scale)) = inp.time_calibration {
        nereids_core::units::EnergyScale::calibrate_grid(&energies, t0, scale, inp.flight_path_m)
            .unwrap()
    } else {
        energies.clone()
    };
    let mut sigma_total = Vec::with_capacity(energies.len());
    for block in calibrated.chunk_by(|a, b| condition_band(inp, *a) == condition_band(inp, *b)) {
        let (cold, band) = condition_band(inp, block[0]);
        let mut condition = inp.clone();
        condition.no_broadening |= cold;
        if let Some(&(_, width)) = inp.channel_widths.get(band) {
            // ORNL/TM-9179/R8, III.C.1.a: a rectangular time bin contributes variance width²/12.
            condition.delta_g_sammy = condition
                .delta_g_sammy
                .hypot(width * (2.0 * 2.0_f64.ln() / 3.0).sqrt());
        }
        sigma_total.extend(warm_curve(&condition, &multi, block, transmission));
    }

    if let Some([scale, a, b, c, d, f]) = inp.total_normalization {
        // Larson, ORNL/TM-9179/R8, III.E.3.a; the background energy is in eV.
        for (sigma, energy) in sigma_total.iter_mut().zip(&energies) {
            let root = energy.sqrt();
            *sigma = scale * *sigma + a + b / root + c * root + d * (-f / root).exp();
        }
    }
    let tail_density = (inp.observation_type == SammyObservationType::Transmission
        && !transmission
        && inp.thickness_atoms_barn > 0.0
        && inp.delta_e_sammy > 0.0
        && !inp.no_broadening)
        .then_some(inp.thickness_atoms_barn);
    compare_listing(&ordered, &sigma_total, tail_density, mean_limit, max_limit);
}

fn load_samtry_endf_case(
    [test_id, inp_name, endf_name, plt_name]: Deck,
) -> (SammyInpConfig, ResonanceData, Vec<SammyPltRecord>) {
    let dir = samtry_data_dir().join(test_id);

    let inp_content = std::fs::read_to_string(dir.join(inp_name))
        .unwrap_or_else(|e| panic!("failed to read {inp_name}: {e}"));
    let endf_content = std::fs::read_to_string(dir.join(endf_name))
        .unwrap_or_else(|e| panic!("failed to read {endf_name}: {e}"));
    let plt_content = std::fs::read_to_string(dir.join("answers").join(plt_name))
        .unwrap_or_else(|e| panic!("failed to read answers/{plt_name}: {e}"));

    let inp = parse_sammy_inp(&inp_content).unwrap();
    let rd = parse_endf_deck(&endf_content).unwrap();
    let plt = parse_sammy_plt(
        &plt_content,
        plot_energy_to_kev(&inp_content, inp.energy_max_ev),
    )
    .unwrap();
    (inp, rd, plt)
}

fn validate_endf(
    inp: &SammyInpConfig,
    rd: &ResonanceData,
    rows: &[SammyPltRecord],
    mean_limit: f64,
    max_limit: f64,
) {
    let energies: Vec<_> = rows.iter().map(|r| r.energy_kev * 1000.).collect();
    let xs = if inp.no_broadening {
        CrossSectionPlan::new(rd)
            .unwrap()
            .evaluate(&energies)
            .unwrap()
    } else {
        let mut thermal = rd.clone();
        // The File 2 parameter deck extends the lowest resolved group to zero for the thermal fold.
        if let Some(first) = thermal.ranges.first_mut().filter(|r| r.resolved) {
            first.energy_low = 0.0;
        }
        let plan = CrossSectionPlan::new(&thermal).unwrap();
        doppler::broaden(&plan, &energies, inp.temperature_k)
            .unwrap()
            .sigma
    };
    compare_listing(
        rows,
        &xs.into_iter().map(|x| x.total).collect::<Vec<_>>(),
        None,
        mean_limit,
        max_limit,
    );
}

macro_rules! deck {
    ($dir:literal, $stem:literal) => {
        [
            $dir,
            concat!($stem, ".inp"),
            concat!($stem, ".par"),
            "raa.plt",
        ]
    };
}

fn compare_case(deck: Deck, mean_limit: f64, max_limit: f64) {
    let (inp, par, plt) = load_samtry_case(deck);
    validate_curve(&inp, &par, &plt, false, mean_limit, max_limit);
}

mod cases_004_019;

mod cases_022_041;

mod cases_047_122;

mod cases_129_179;

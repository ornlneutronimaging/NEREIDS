use super::*;
use nereids_endf::parser::parse_endf;
use nereids_endf::resonance::ResonanceData;
use nereids_physics::auxiliary_grid;
use nereids_physics::doppler::{self, DopplerParams};
use nereids_physics::resolution::{self, ResolutionFunction, ResolutionParams};
use nereids_physics::transmission::{self, InstrumentParams};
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

fn load_samtry_case(
    test_id: &str,
    inp_name: &str,
    par_name: &str,
    plt_name: &str,
) -> (SammyInpConfig, SammyParFile, Vec<SammyPltRecord>) {
    let dir = samtry_data_dir().join(test_id);

    read_files(
        &dir.join(inp_name),
        &dir.join(par_name),
        &dir.join("answers").join(plt_name),
    )
    .unwrap()
}

#[derive(Debug)]
struct ValidationResult {
    max_rel_error: f64,
    mean_rel_error: f64,
    n_points: usize,
    n_above_threshold: usize,
    worst_energy_kev: f64,
}

fn validate_unbroadened_cross_sections(
    inp: &SammyInpConfig,
    par: &SammyParFile,
    reference: &[SammyPltRecord],
    tolerance_rel: f64,
) -> ValidationResult {
    let resonance_data = sammy_to_resonance_data(inp, par).unwrap();

    let mut max_rel_error = 0.0_f64;
    let mut sum_rel_error = 0.0;
    let mut n_above = 0;
    let mut worst_energy_kev = 0.0;

    let plan = CrossSectionPlan::new(&resonance_data).unwrap();
    for rec in reference {
        let energy_ev = rec.energy_kev * 1000.0;
        let xs = plan.evaluate_one(energy_ev).unwrap();
        let nereids_total = xs.total;
        let sammy_total = rec.theory_initial;

        let rel_error = if sammy_total.abs() > 1e-6 {
            (nereids_total - sammy_total).abs() / sammy_total.abs()
        } else {
            (nereids_total - sammy_total).abs()
        };

        sum_rel_error += rel_error;
        if rel_error > max_rel_error {
            max_rel_error = rel_error;
            worst_energy_kev = rec.energy_kev;
        }
        if rel_error > tolerance_rel {
            n_above += 1;
        }
    }

    ValidationResult {
        max_rel_error,
        mean_rel_error: sum_rel_error / reference.len() as f64,
        n_points: reference.len(),
        n_above_threshold: n_above,
        worst_energy_kev,
    }
}

fn build_instrument_params(inp: &SammyInpConfig) -> Option<InstrumentParams> {
    let (flight_path, delta_t, delta_l, delta_e) = sammy_to_nereids_resolution(inp)?;
    let res_params = ResolutionParams::new(
        flight_path,
        delta_t.max(0.0),
        delta_l.max(0.0),
        delta_e.max(0.0),
    )
    .expect("SAMMY resolution parameters should produce valid ResolutionParams");
    Some(InstrumentParams {
        resolution: ResolutionFunction::Gaussian(res_params),
    })
}

fn validate_broadened_cross_sections(
    inp: &SammyInpConfig,
    par: &SammyParFile,
    reference: &[SammyPltRecord],
    tolerance_rel: f64,
) -> ValidationResult {
    let resonance_data = sammy_to_resonance_data(inp, par).unwrap();

    let mut energies: Vec<f64> = reference.iter().map(|r| r.energy_kev * 1000.0).collect();
    let is_ascending = energies.windows(2).all(|w| w[0] <= w[1]);
    if !is_ascending {
        energies.sort_by(|a, b| a.total_cmp(b));
    }

    let instrument = build_instrument_params(inp);

    let temperature = if inp.no_broadening {
        0.0
    } else {
        inp.temperature_k
    };

    let nd = inp.thickness_atoms_barn;
    let use_transmission_path = instrument.is_some()
        && nd > 0.0
        && inp.observation_type == SammyObservationType::Transmission;

    let broadened = if use_transmission_path {
        let sample =
            transmission::SampleParams::new(temperature, vec![(resonance_data, nd)]).unwrap();
        let t = transmission::forward_model(&energies, &sample, instrument.as_ref()).unwrap();
        vec![t.iter().map(|&v| -v.clamp(1e-30, 1.0).ln() / nd).collect()]
    } else {
        let mut xs = transmission::broadened_cross_sections(
            &energies,
            &[resonance_data],
            temperature,
            instrument.as_ref(),
            None,
        )
        .unwrap();
        if let Some(ref inst) = instrument {
            xs = xs
                .into_iter()
                .map(|sigma| {
                    nereids_physics::resolution::apply_resolution(
                        &energies,
                        &sigma,
                        &inst.resolution,
                    )
                    .unwrap()
                })
                .collect();
        }
        xs
    };

    let xs_total = &broadened[0];

    let xs_map: std::collections::HashMap<u64, f64> = energies
        .iter()
        .zip(xs_total.iter())
        .map(|(&e, &xs)| (e.to_bits(), xs))
        .collect();

    let mut max_rel_error = 0.0_f64;
    let mut sum_rel_error = 0.0;
    let mut n_above = 0;
    let mut worst_energy_kev = 0.0;

    for rec in reference {
        let energy_ev = rec.energy_kev * 1000.0;
        let nereids_total = *xs_map.get(&energy_ev.to_bits()).unwrap_or_else(|| {
            panic!(
                "Missing broadened cross section for energy {} eV (energy grid mismatch)",
                energy_ev
            )
        });
        let sammy_total = rec.theory_initial;

        let rel_error = if sammy_total.abs() > 1e-6 {
            (nereids_total - sammy_total).abs() / sammy_total.abs()
        } else {
            (nereids_total - sammy_total).abs()
        };

        sum_rel_error += rel_error;
        if rel_error > max_rel_error {
            max_rel_error = rel_error;
            worst_energy_kev = rec.energy_kev;
        }
        if rel_error > tolerance_rel {
            n_above += 1;
        }
    }

    ValidationResult {
        max_rel_error,
        mean_rel_error: sum_rel_error / reference.len() as f64,
        n_points: reference.len(),
        n_above_threshold: n_above,
        worst_energy_kev,
    }
}

fn validate_transmission(
    inp: &SammyInpConfig,
    par: &SammyParFile,
    reference: &[SammyPltRecord],
    tolerance_rel: f64,
) -> ValidationResult {
    let resonance_data = sammy_to_resonance_data(inp, par).unwrap();

    let mut energies: Vec<f64> = reference.iter().map(|r| r.energy_kev * 1000.0).collect();
    let is_ascending = energies.windows(2).all(|w| w[0] <= w[1]);
    if !is_ascending {
        energies.sort_by(|a, b| a.total_cmp(b));
    }

    let instrument = build_instrument_params(inp);
    let nd = inp.thickness_atoms_barn;
    let sample =
        transmission::SampleParams::new(inp.temperature_k, vec![(resonance_data, nd)]).unwrap();
    let trans = transmission::forward_model(&energies, &sample, instrument.as_ref()).unwrap();

    let trans_map: std::collections::HashMap<u64, f64> = energies
        .iter()
        .zip(trans.iter())
        .map(|(&e, &t)| (e.to_bits(), t))
        .collect();

    let mut max_rel_error = 0.0_f64;
    let mut sum_rel_error = 0.0;
    let mut n_above = 0;
    let mut worst_energy_kev = 0.0;

    for rec in reference {
        let energy_ev = rec.energy_kev * 1000.0;
        let nereids_trans = *trans_map.get(&energy_ev.to_bits()).unwrap_or_else(|| {
            panic!(
                "Missing transmission value for energy {} eV (energy grid mismatch)",
                energy_ev
            )
        });
        let sammy_trans = rec.theory_initial;

        let rel_error = if sammy_trans.abs() > 1e-6 {
            (nereids_trans - sammy_trans).abs() / sammy_trans.abs()
        } else {
            (nereids_trans - sammy_trans).abs()
        };

        sum_rel_error += rel_error;
        if rel_error > max_rel_error {
            max_rel_error = rel_error;
            worst_energy_kev = rec.energy_kev;
        }
        if rel_error > tolerance_rel {
            n_above += 1;
        }
    }

    ValidationResult {
        max_rel_error,
        mean_rel_error: sum_rel_error / reference.len() as f64,
        n_points: reference.len(),
        n_above_threshold: n_above,
        worst_energy_kev,
    }
}

fn validate_cross_sections_multi(
    inp: &SammyInpConfig,
    par: &SammyParFile,
    reference: &[SammyPltRecord],
    tolerance_rel: f64,
) -> ValidationResult {
    if reference.is_empty() {
        return ValidationResult {
            max_rel_error: 0.0,
            mean_rel_error: 0.0,
            n_points: 0,
            n_above_threshold: 0,
            worst_energy_kev: 0.0,
        };
    }

    let multi = sammy_to_resonance_data_multi(inp, par).unwrap();

    let mut energies: Vec<f64> = reference.iter().map(|r| r.energy_kev * 1000.0).collect();
    let is_ascending = energies.windows(2).all(|w| w[0] <= w[1]);
    if !is_ascending {
        energies.sort_by(|a, b| a.total_cmp(b));
    }

    let instrument = build_instrument_params(inp);

    let resonance_data_vec: Vec<_> = multi.iter().map(|(rd, _)| rd.clone()).collect();
    let abundances: Vec<f64> = multi.iter().map(|(_, ab)| *ab).collect();

    let temperature = if inp.no_broadening {
        0.0
    } else {
        inp.temperature_k
    };
    let mut broadened = transmission::broadened_cross_sections(
        &energies,
        &resonance_data_vec,
        temperature,
        instrument.as_ref(),
        None,
    )
    .unwrap();
    if let Some(ref inst) = instrument {
        broadened = broadened
            .into_iter()
            .map(|sigma| {
                nereids_physics::resolution::apply_resolution(&energies, &sigma, &inst.resolution)
                    .unwrap()
            })
            .collect();
    }

    let n_points = energies.len();
    let mut sigma_total = vec![0.0_f64; n_points];
    for (i, xs_isotope) in broadened.iter().enumerate() {
        for (j, &xs) in xs_isotope.iter().enumerate() {
            sigma_total[j] += abundances[i] * xs;
        }
    }

    let xs_map: std::collections::HashMap<u64, f64> = energies
        .iter()
        .zip(sigma_total.iter())
        .map(|(&e, &xs)| (e.to_bits(), xs))
        .collect();

    let mut max_rel_error = 0.0_f64;
    let mut sum_rel_error = 0.0;
    let mut n_above = 0;
    let mut worst_energy_kev = 0.0;

    for rec in reference {
        let energy_ev = rec.energy_kev * 1000.0;
        let nereids_total = *xs_map.get(&energy_ev.to_bits()).unwrap_or_else(|| {
            panic!(
                "Missing cross section for energy {} eV (energy grid mismatch)",
                energy_ev
            )
        });
        let sammy_total = rec.theory_initial;

        let rel_error = if sammy_total.abs() > 1e-6 {
            (nereids_total - sammy_total).abs() / sammy_total.abs()
        } else {
            (nereids_total - sammy_total).abs()
        };

        sum_rel_error += rel_error;
        if rel_error > max_rel_error {
            max_rel_error = rel_error;
            worst_energy_kev = rec.energy_kev;
        }
        if rel_error > tolerance_rel {
            n_above += 1;
        }
    }

    ValidationResult {
        max_rel_error,
        mean_rel_error: sum_rel_error / reference.len() as f64,
        n_points: reference.len(),
        n_above_threshold: n_above,
        worst_energy_kev,
    }
}

fn validate_unbroadened_cross_sections_multi(
    inp: &SammyInpConfig,
    par: &SammyParFile,
    reference: &[SammyPltRecord],
    tolerance_rel: f64,
) -> ValidationResult {
    if reference.is_empty() {
        return ValidationResult {
            max_rel_error: 0.0,
            mean_rel_error: 0.0,
            n_points: 0,
            n_above_threshold: 0,
            worst_energy_kev: 0.0,
        };
    }

    let multi = sammy_to_resonance_data_multi(inp, par).unwrap();

    let mut max_rel_error = 0.0_f64;
    let mut sum_rel_error = 0.0;
    let mut n_above = 0;
    let mut worst_energy_kev = 0.0;

    let plans: Vec<_> = multi
        .iter()
        .map(|(rd, abundance)| (CrossSectionPlan::new(rd).unwrap(), *abundance))
        .collect();
    for rec in reference {
        let energy_ev = rec.energy_kev * 1000.0;

        let mut nereids_total = 0.0;
        for (plan, abundance) in &plans {
            let xs = plan.evaluate_one(energy_ev).unwrap();
            nereids_total += abundance * xs.total;
        }

        let sammy_total = rec.theory_initial;

        let rel_error = if sammy_total.abs() > 1e-6 {
            (nereids_total - sammy_total).abs() / sammy_total.abs()
        } else {
            (nereids_total - sammy_total).abs()
        };

        sum_rel_error += rel_error;
        if rel_error > max_rel_error {
            max_rel_error = rel_error;
            worst_energy_kev = rec.energy_kev;
        }
        if rel_error > tolerance_rel {
            n_above += 1;
        }
    }

    ValidationResult {
        max_rel_error,
        mean_rel_error: sum_rel_error / reference.len() as f64,
        n_points: reference.len(),
        n_above_threshold: n_above,
        worst_energy_kev,
    }
}

fn validate_broadened_fission(
    inp: &SammyInpConfig,
    par: &SammyParFile,
    reference: &[SammyPltRecord],
    tolerance_rel: f64,
) -> ValidationResult {
    let resonance_data = sammy_to_resonance_data(inp, par).unwrap();

    let mut energies: Vec<f64> = reference.iter().map(|r| r.energy_kev * 1000.0).collect();
    let is_ascending = energies.windows(2).all(|w| w[0] <= w[1]);
    if !is_ascending {
        energies.sort_by(|a, b| a.total_cmp(b));
    }

    let instrument = build_instrument_params(inp);

    let res_params = instrument.as_ref().and_then(|inst| {
        if let ResolutionFunction::Gaussian(ref p) = inst.resolution {
            Some(p)
        } else {
            None
        }
    });

    let resonances: Vec<(f64, f64)> = resonance_data
        .ranges
        .first()
        .expect("at least one resonance range")
        .l_groups
        .iter()
        .flat_map(|lg| {
            lg.resonances.iter().filter_map(|r| {
                if r.energy > 0.0 {
                    let total_width = r.gg + r.gn.abs() + r.gfa.abs() + r.gfb.abs();
                    Some((r.energy, total_width))
                } else {
                    None
                }
            })
        })
        .collect();

    let (ext_energies, data_indices) =
        auxiliary_grid::build_extended_grid(&energies, res_params, &resonances);

    let unbroadened: Vec<f64> = CrossSectionPlan::new(&resonance_data)
        .unwrap()
        .evaluate(&ext_energies)
        .unwrap()
        .into_iter()
        .map(|xs| xs.fission)
        .collect();

    let after_doppler = if inp.temperature_k > 0.0 {
        let params = DopplerParams::new(inp.temperature_k, resonance_data.awr).unwrap();
        doppler::doppler_broaden(&ext_energies, &unbroadened, &params).unwrap()
    } else {
        unbroadened
    };

    let broadened = if let Some(ref inst) = instrument {
        resolution::apply_resolution(&ext_energies, &after_doppler, &inst.resolution).unwrap()
    } else {
        after_doppler
    };

    let xs_at_data: Vec<f64> = data_indices.iter().map(|&i| broadened[i]).collect();

    let xs_map: std::collections::HashMap<u64, f64> = energies
        .iter()
        .zip(xs_at_data.iter())
        .map(|(&e, &xs)| (e.to_bits(), xs))
        .collect();

    let mut max_rel_error = 0.0_f64;
    let mut sum_rel_error = 0.0;
    let mut n_above = 0;
    let mut worst_energy_kev = 0.0;

    for rec in reference {
        let energy_ev = rec.energy_kev * 1000.0;
        let nereids_fission = *xs_map
            .get(&energy_ev.to_bits())
            .unwrap_or_else(|| panic!("Missing broadened fission XS for energy {} eV", energy_ev));
        let sammy_fission = rec.theory_initial;

        let rel_error = if sammy_fission.abs() > 1e-6 {
            (nereids_fission - sammy_fission).abs() / sammy_fission.abs()
        } else {
            (nereids_fission - sammy_fission).abs()
        };

        sum_rel_error += rel_error;
        if rel_error > max_rel_error {
            max_rel_error = rel_error;
            worst_energy_kev = rec.energy_kev;
        }
        if rel_error > tolerance_rel {
            n_above += 1;
        }
    }

    ValidationResult {
        max_rel_error,
        mean_rel_error: sum_rel_error / reference.len() as f64,
        n_points: reference.len(),
        n_above_threshold: n_above,
        worst_energy_kev,
    }
}

fn load_samtry_endf_case(
    test_id: &str,
    inp_name: &str,
    endf_name: &str,
    plt_name: &str,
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

fn validate_unbroadened_with_resonance_data(
    rd: &ResonanceData,
    reference: &[SammyPltRecord],
    tolerance_rel: f64,
) -> ValidationResult {
    let mut max_rel_error = 0.0_f64;
    let mut sum_rel_error = 0.0;
    let mut n_above = 0;
    let mut worst_energy_kev = 0.0;

    let plan = CrossSectionPlan::new(rd).unwrap();
    for rec in reference {
        let energy_ev = rec.energy_kev * 1000.0;
        let xs = plan.evaluate_one(energy_ev).unwrap();
        let nereids_total = xs.total;
        let sammy_total = rec.theory_initial;

        let rel_error = if sammy_total.abs() > 1e-6 {
            (nereids_total - sammy_total).abs() / sammy_total.abs()
        } else {
            (nereids_total - sammy_total).abs()
        };

        sum_rel_error += rel_error;
        if rel_error > max_rel_error {
            max_rel_error = rel_error;
            worst_energy_kev = rec.energy_kev;
        }
        if rel_error > tolerance_rel {
            n_above += 1;
        }
    }

    if reference.is_empty() {
        return ValidationResult {
            max_rel_error: 0.0,
            mean_rel_error: 0.0,
            n_points: 0,
            n_above_threshold: 0,
            worst_energy_kev: 0.0,
        };
    }

    ValidationResult {
        max_rel_error,
        mean_rel_error: sum_rel_error / reference.len() as f64,
        n_points: reference.len(),
        n_above_threshold: n_above,
        worst_energy_kev,
    }
}

mod cases_004_019;

mod cases_022_041;

mod cases_047_122;

mod cases_129_179;

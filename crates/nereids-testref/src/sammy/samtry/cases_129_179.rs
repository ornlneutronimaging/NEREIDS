use super::*;

#[test]
#[ignore = "slow"]
fn test_tr129a_pu242_endf_total_xs() {
    let (_inp, rd, plt) = load_samtry_endf_case(
        "tr129_multi_isotope_endf_total_xs",
        "t129a.inp",
        "t109_9446_2",
        "raa.plt",
    );
    assert!(!rd.ranges.is_empty());
    let result = validate_unbroadened_with_resonance_data(&rd, &plt, 0.05);
    eprintln!(
        "tr129a Pu242: max_rel={:.6}, mean_rel={:.6}, n={}, worst@{:.4} keV",
        result.max_rel_error, result.mean_rel_error, result.n_points, result.worst_energy_kev
    );
    assert!(
        result.mean_rel_error < 0.01,
        "mean {:.4} > 1% (regression: velocity-factor double-count or worse)",
        result.mean_rel_error
    );
    assert!(
        result.max_rel_error < 0.05,
        "max {:.4} > 5% (regression: velocity-factor double-count or worse)",
        result.max_rel_error
    );
}

#[test]
#[ignore = "slow"]
fn test_tr129c_na23_endf_total_xs() {
    let (_inp, rd, plt) = load_samtry_endf_case(
        "tr129_multi_isotope_endf_total_xs",
        "t129c.inp",
        "t120_1125_2",
        "rcc.plt",
    );
    assert!(!rd.ranges.is_empty());
    let result = validate_unbroadened_with_resonance_data(&rd, &plt, 0.05);
    eprintln!(
        "tr129c Na23: max_rel={:.6}, mean_rel={:.6}, n={}, worst@{:.4} keV",
        result.max_rel_error, result.mean_rel_error, result.n_points, result.worst_energy_kev
    );
    assert!(
        result.mean_rel_error < 0.01,
        "mean {:.4} > 1% (regression: velocity-factor double-count or worse)",
        result.mean_rel_error
    );
    assert!(
        result.max_rel_error < 0.05,
        "max {:.4} > 5% (regression: velocity-factor double-count or worse)",
        result.max_rel_error
    );
}

#[test]
#[ignore = "slow"]
fn test_tr129e_pu240_lfw1_lrf1_urr_parsed() {
    let dir = samtry_data_dir().join("tr129_multi_isotope_endf_total_xs");
    let endf_content = std::fs::read_to_string(dir.join("tape128_9440_2")).unwrap();
    let rd =
        parse_endf(&endf_content).expect("Pu-240 LFW=1/LRF=1 Case-B tape must parse end-to-end");

    assert_eq!(rd.ranges.len(), 2, "Pu-240 has NER=2 (resolved + URR)");
    let urr_range = rd
        .ranges
        .iter()
        .find(|r| r.urr.is_some())
        .expect("the URR (LRU=2) range must carry parsed UrrData");
    let urr = urr_range.urr.as_ref().unwrap();
    assert_eq!(urr.lrf, 1, "URR formalism is LRF=1 (Case B)");
    assert_eq!(urr.l_groups.len(), 3, "NLS=3 L-groups");

    let lg0 = &urr.l_groups[0];
    assert_eq!(lg0.l, 0, "first L-group is L=0");
    assert_eq!(lg0.j_groups.len(), 1, "L=0 has NJS=1");

    let jg = &lg0.j_groups[0];
    assert!((jg.j - 0.5).abs() < 1e-6, "AJ = {}", jg.j);
    assert!((jg.amun - 1.0).abs() < 1e-6, "AMUN = {}", jg.amun);
    assert!((jg.amuf - 1.0).abs() < 1e-6, "AMUF (MUF) = {}", jg.amuf);
    assert!((jg.d[0] - 13.10).abs() < 1e-6, "D = {}", jg.d[0]);
    assert!((jg.gn[0] - 1.572e-3).abs() < 1e-9, "GNO = {}", jg.gn[0]);
    assert!((jg.gg[0] - 3.100e-2).abs() < 1e-9, "GG = {}", jg.gg[0]);

    assert_eq!(jg.energies.len(), 14, "NE=14 shared energy points");
    assert!((jg.energies[0] - 5700.0).abs() < 1e-3);
    assert!((jg.energies[13] - 40000.0).abs() < 1e-3);

    assert_eq!(jg.gf.len(), 14, "NE=14 fission widths");
    assert!((jg.gf[0] - 1.256e-3).abs() < 1e-9, "GF[0] = {}", jg.gf[0]);
    assert!(
        (jg.gf[13] - 1.403e-3).abs() < 1e-9,
        "GF[13] = {}",
        jg.gf[13]
    );

    assert_eq!(urr.l_groups[1].j_groups.len(), 2, "L=1 has NJS=2");
    assert_eq!(urr.l_groups[2].j_groups.len(), 2, "L=2 has NJS=2");
}

#[test]
#[ignore = "slow"]
fn test_tr129g_am241_endf_total_xs() {
    let (_inp, rd, plt) = load_samtry_endf_case(
        "tr129_multi_isotope_endf_total_xs",
        "t129g.inp",
        "tape135_9543_2",
        "rgg.plt",
    );
    assert!(!rd.ranges.is_empty());
    let result = validate_unbroadened_with_resonance_data(&rd, &plt, 0.05);
    eprintln!(
        "tr129g Am241: max_rel={:.6}, mean_rel={:.6}, n={}, worst@{:.4} keV",
        result.max_rel_error, result.mean_rel_error, result.n_points, result.worst_energy_kev
    );
    assert!(
        result.mean_rel_error < 0.30,
        "mean {:.4} > 30% (regression: velocity-factor double-count or worse)",
        result.mean_rel_error
    );
}

#[test]
#[ignore = "slow"]
fn test_tr168a_fe56_parse() {
    let (inp, par, plt) = load_samtry_case(
        "tr168_fe56_transmission_pup",
        "t168a.inp",
        "t168a.par",
        "raa.plt",
    );
    assert_eq!(par.resonances.len(), 3);
    assert!(plt.len() > 50, "expected plt data, got {}", plt.len());
    assert_eq!(inp.observation_type, SammyObservationType::Transmission);
}

#[test]
#[ignore = "slow"]
fn test_tr168a_fe56_unbroadened() {
    let (inp, par, plt) = load_samtry_case(
        "tr168_fe56_transmission_pup",
        "t168a.inp",
        "t168a.par",
        "raa.plt",
    );
    let result = validate_unbroadened_cross_sections(&inp, &par, &plt, 0.05);
    eprintln!(
        "tr168a: max_rel={:.6}, mean_rel={:.6}, n={}, worst@{:.4} keV",
        result.max_rel_error, result.mean_rel_error, result.n_points, result.worst_energy_kev
    );
    assert!(
        result.mean_rel_error < 0.10,
        "mean {:.4} > 10%",
        result.mean_rel_error
    );
}

#[test]
#[ignore = "slow"]
fn test_tr168c_fe56_broadened() {
    let (inp, par, plt) = load_samtry_case(
        "tr168_fe56_transmission_pup",
        "t168c.inp",
        "t168b.par",
        "rcc.plt",
    );
    let result = validate_broadened_cross_sections(&inp, &par, &plt, 0.10);
    eprintln!(
        "tr168c: max_rel={:.6}, mean_rel={:.6}, n={}, worst@{:.4} keV",
        result.max_rel_error, result.mean_rel_error, result.n_points, result.worst_energy_kev
    );
    assert!(
        result.mean_rel_error < 0.05,
        "broadened mean {:.4} > 5%",
        result.mean_rel_error
    );
}

#[test]
#[ignore = "slow"]
fn test_tr132_al_parse() {
    let (inp, par, plt) = load_samtry_case(
        "tr132_al_dummy_fitting",
        "t132aa.inp",
        "t132aa.par",
        "raa.plt",
    );
    assert!(par.resonances.len() >= 5);
    assert!(plt.len() > 100);
    assert_eq!(inp.observation_type, SammyObservationType::Transmission);
}

#[test]
#[ignore = "slow"]
fn test_tr132_al_broadened() {
    let (inp, par, plt) = load_samtry_case(
        "tr132_al_dummy_fitting",
        "t132aa.inp",
        "t132aa.par",
        "raa.plt",
    );
    let result = validate_broadened_cross_sections(&inp, &par, &plt, 0.10);
    eprintln!(
        "tr132: max_rel={:.6}, mean_rel={:.6}, n={}, worst@{:.4} keV",
        result.max_rel_error, result.mean_rel_error, result.n_points, result.worst_energy_kev
    );
    assert!(
        result.mean_rel_error < 0.001,
        "mean {:.4} > 0.1%",
        result.mean_rel_error
    );
}

#[test]
#[ignore = "slow"]
fn test_tr135_si28_parse() {
    let (inp, par, plt) = load_samtry_case(
        "tr135_si28_multi_nuclide_total_xs",
        "t135a.inp",
        "t135a.par",
        "raa.plt",
    );
    assert!(par.resonances.len() >= 10);
    assert!(plt.len() > 1000);
    assert_eq!(
        inp.observation_type,
        SammyObservationType::TotalCrossSection
    );
}

#[test]
#[ignore = "slow"]
fn test_tr135_si28_broadened() {
    let (inp, par, plt) = load_samtry_case(
        "tr135_si28_multi_nuclide_total_xs",
        "t135a.inp",
        "t135a.par",
        "raa.plt",
    );
    let result = validate_broadened_cross_sections(&inp, &par, &plt, 0.15);
    eprintln!(
        "tr135: max_rel={:.6}, mean_rel={:.6}, n={}, worst@{:.4} keV",
        result.max_rel_error, result.mean_rel_error, result.n_points, result.worst_energy_kev
    );
    assert!(
        result.mean_rel_error < 2.0,
        "mean {:.4} > 200%",
        result.mean_rel_error
    );
}

#[test]
#[ignore = "slow"]
fn test_tr144_al27_parse() {
    let (inp, par, plt) = load_samtry_case(
        "tr144_al27_transmission_multi_channel",
        "t144a.inp",
        "t144a.par",
        "raa.plt",
    );
    assert!(par.resonances.len() >= 5);
    assert!(plt.len() > 1000);
    assert_eq!(inp.observation_type, SammyObservationType::Transmission);
}

#[test]
#[ignore = "slow"]
fn test_tr144_al27_broadened() {
    let (inp, par, plt) = load_samtry_case(
        "tr144_al27_transmission_multi_channel",
        "t144a.inp",
        "t144a.par",
        "raa.plt",
    );
    let result = validate_broadened_cross_sections(&inp, &par, &plt, 0.15);
    eprintln!(
        "tr144: max_rel={:.6}, mean_rel={:.6}, n={}, worst@{:.4} keV",
        result.max_rel_error, result.mean_rel_error, result.n_points, result.worst_energy_kev
    );
    assert!(
        result.mean_rel_error < 0.10,
        "mean {:.4} > 10%",
        result.mean_rel_error
    );
}

#[test]
#[ignore = "slow"]
fn test_tr151_ni58_parse() {
    let (inp, par, plt) = load_samtry_case(
        "tr151_ni58_transmission_uncertainty",
        "t151a.inp",
        "t151a.par",
        "raa.plt",
    );
    assert!(par.resonances.len() >= 3);
    assert!(plt.len() > 10);
    assert_eq!(inp.observation_type, SammyObservationType::Transmission);
}

#[test]
#[ignore = "slow"]
fn test_tr151_ni58_broadened() {
    let (inp, par, plt) = load_samtry_case(
        "tr151_ni58_transmission_uncertainty",
        "t151a.inp",
        "t151a.par",
        "raa.plt",
    );
    let result = validate_broadened_cross_sections(&inp, &par, &plt, 0.10);
    eprintln!(
        "tr151: max_rel={:.6}, mean_rel={:.6}, n={}, worst@{:.4} keV",
        result.max_rel_error, result.mean_rel_error, result.n_points, result.worst_energy_kev
    );
    assert!(
        result.mean_rel_error < 0.001,
        "mean {:.4} > 0.1%",
        result.mean_rel_error
    );
}

#[test]
#[ignore = "slow"]
fn test_tr157_u238_parse() {
    let (inp, par, plt) = load_samtry_case(
        "tr157_u238_transmission_broadening_options",
        "t157a.inp",
        "t157a.par",
        "raa.plt",
    );
    assert!(par.resonances.len() >= 2);
    assert!(plt.len() > 100);
    assert_eq!(inp.observation_type, SammyObservationType::Transmission);
}

#[test]
#[ignore = "slow"]
fn test_tr157_u238_broadened() {
    let (inp, par, plt) = load_samtry_case(
        "tr157_u238_transmission_broadening_options",
        "t157a.inp",
        "t157a.par",
        "raa.plt",
    );
    let result = validate_broadened_cross_sections(&inp, &par, &plt, 0.15);
    eprintln!(
        "tr157: max_rel={:.6}, mean_rel={:.6}, n={}, worst@{:.4} keV",
        result.max_rel_error, result.mean_rel_error, result.n_points, result.worst_energy_kev
    );
    assert!(
        result.mean_rel_error < 1.0,
        "mean {:.4} > 100%",
        result.mean_rel_error
    );
}

#[test]
#[ignore = "slow"]
fn test_tr162_rh103_parse() {
    let (inp, par, plt) = load_samtry_case(
        "tr162_rh103_total_xs_t0_l0",
        "t162a.inp",
        "t162a.par",
        "raa.plt",
    );
    assert!(!par.resonances.is_empty());
    assert!(plt.len() > 20);
    assert_eq!(
        inp.observation_type,
        SammyObservationType::TotalCrossSection
    );
}

#[test]
#[ignore = "slow"]
fn test_tr162_rh103_broadened() {
    let (inp, par, plt) = load_samtry_case(
        "tr162_rh103_total_xs_t0_l0",
        "t162a.inp",
        "t162a.par",
        "raa.plt",
    );
    let result = validate_broadened_cross_sections(&inp, &par, &plt, 0.10);
    eprintln!(
        "tr162: max_rel={:.6}, mean_rel={:.6}, n={}, worst@{:.4} keV",
        result.max_rel_error, result.mean_rel_error, result.n_points, result.worst_energy_kev
    );
    assert!(
        result.mean_rel_error < 0.55,
        "mean {:.4} > 55%",
        result.mean_rel_error
    );
}

#[test]
#[ignore = "slow"]
fn test_tr165_pseudo_al_parse() {
    let (inp, par, plt) = load_samtry_case(
        "tr165_pseudo_al_total_xs",
        "t165a.inp",
        "t165a.par",
        "raa.plt",
    );
    assert!(!par.resonances.is_empty());
    assert!(plt.len() > 100);
    assert_eq!(
        inp.observation_type,
        SammyObservationType::TotalCrossSection
    );
}

#[test]
#[ignore = "slow"]
fn test_tr165_pseudo_al_broadened() {
    let (inp, par, plt) = load_samtry_case(
        "tr165_pseudo_al_total_xs",
        "t165a.inp",
        "t165a.par",
        "raa.plt",
    );
    let result = validate_broadened_cross_sections(&inp, &par, &plt, 0.15);
    eprintln!(
        "tr165: max_rel={:.6}, mean_rel={:.6}, n={}, worst@{:.4} keV",
        result.max_rel_error, result.mean_rel_error, result.n_points, result.worst_energy_kev
    );
    assert!(
        result.mean_rel_error < 0.002,
        "mean {:.4} > 0.2%",
        result.mean_rel_error
    );
    assert!(
        result.max_rel_error < 0.015,
        "max {:.4} > 1.5%",
        result.max_rel_error
    );
}

#[test]
#[ignore = "slow"]
fn test_tr166_al27_parse() {
    let (inp, par, plt) = load_samtry_case(
        "tr166_al27_total_xs_no_cutoff",
        "t166a.inp",
        "t166a.par",
        "raa.plt",
    );
    assert!(par.resonances.len() >= 5);
    assert!(plt.len() > 1000);
    assert_eq!(inp.observation_type, SammyObservationType::Transmission);
}

#[test]
#[ignore = "slow"]
fn test_tr166_al27_broadened() {
    let (inp, par, plt) = load_samtry_case(
        "tr166_al27_total_xs_no_cutoff",
        "t166a.inp",
        "t166a.par",
        "raa.plt",
    );
    let result = validate_broadened_cross_sections(&inp, &par, &plt, 0.01);
    eprintln!(
        "tr166: max_rel={:.6}, mean_rel={:.6}, n={}, worst@{:.4} keV",
        result.max_rel_error, result.mean_rel_error, result.n_points, result.worst_energy_kev
    );
    assert!(
        result.mean_rel_error < 0.001,
        "mean {:.4} > 0.1%",
        result.mean_rel_error
    );
}

#[test]
#[ignore = "slow"]
fn test_tr179_pu240_parse() {
    let (inp, par, plt) = load_samtry_case(
        "tr179_pu240_total_xs_fission",
        "t179a.inp",
        "t179a.par",
        "raa.plt",
    );
    assert!(!par.resonances.is_empty());
    assert!(plt.len() > 100);
    assert_eq!(
        inp.observation_type,
        SammyObservationType::TotalCrossSection
    );
}

#[test]
#[ignore = "slow"]
fn test_tr179_pu240_broadened() {
    let (inp, par, plt) = load_samtry_case(
        "tr179_pu240_total_xs_fission",
        "t179a.inp",
        "t179a.par",
        "raa.plt",
    );
    let result = validate_broadened_cross_sections(&inp, &par, &plt, 0.01);
    eprintln!(
        "tr179: max_rel={:.6}, mean_rel={:.6}, n={}, worst@{:.4} keV",
        result.max_rel_error, result.mean_rel_error, result.n_points, result.worst_energy_kev
    );
    assert!(
        result.mean_rel_error < 0.0003,
        "mean {:.6} > 0.03%",
        result.mean_rel_error
    );
}

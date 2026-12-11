use super::*;

#[test]
#[ignore = "slow"]
fn test_tr029_ni58_parse() {
    let (inp, par, plt) = load_samtry_case(
        "tr029_ni58_transmission_abundance_var",
        "t029a.inp",
        "t029a.par",
        "raa.plt",
    );
    assert!(par.resonances.len() >= 100, "expected many resonances");
    assert!(!plt.is_empty());
    assert_eq!(inp.isotope_symbol, "58NI");
    assert!(!inp.no_broadening);
}

#[test]
#[ignore = "slow"]
fn test_tr029_ni58_broadened() {
    let (inp, par, plt) = load_samtry_case(
        "tr029_ni58_transmission_abundance_var",
        "t029a.inp",
        "t029a.par",
        "raa.plt",
    );
    let result = validate_broadened_cross_sections(&inp, &par, &plt, 0.01);
    eprintln!(
        "tr029 broadened: max_rel={:.6}, mean_rel={:.6}, n={}, above_1%={}, worst@{:.4} keV",
        result.max_rel_error,
        result.mean_rel_error,
        result.n_points,
        result.n_above_threshold,
        result.worst_energy_kev
    );
    assert!(
        result.mean_rel_error < 0.01,
        "broadened mean error {:.4} > 1%",
        result.mean_rel_error
    );
}

#[test]
#[ignore = "slow"]
fn test_tr030_ni58_parse() {
    let (inp, par, plt) = load_samtry_case(
        "tr030_ni58_transmission_spin_removal",
        "t030a.inp",
        "t030a.par",
        "raa.plt",
    );
    assert!(!par.resonances.is_empty(), "expected resonances");
    assert!(!plt.is_empty());
    assert_eq!(inp.isotope_symbol, "58NI");
    assert!(!inp.no_broadening);
}

#[test]
#[ignore = "slow"]
fn test_tr030_ni58_broadened() {
    let (inp, par, plt) = load_samtry_case(
        "tr030_ni58_transmission_spin_removal",
        "t030a.inp",
        "t030a.par",
        "raa.plt",
    );
    let result = validate_broadened_cross_sections(&inp, &par, &plt, 0.01);
    eprintln!(
        "tr030 broadened: max_rel={:.6}, mean_rel={:.6}, n={}, above_1%={}, worst@{:.4} keV",
        result.max_rel_error,
        result.mean_rel_error,
        result.n_points,
        result.n_above_threshold,
        result.worst_energy_kev
    );
    assert!(
        result.mean_rel_error < 0.04,
        "broadened mean error {:.4} > 4%",
        result.mean_rel_error
    );
}

#[test]
#[ignore = "slow"]
fn test_tr028_pu241_parse() {
    let (inp, par, plt) = load_samtry_case(
        "tr028_pu241_total_xs_no_broadening",
        "t028a.inp",
        "t028a.par",
        "raa.plt",
    );
    assert!(!par.resonances.is_empty(), "expected resonances");
    assert!(!plt.is_empty());
    assert_eq!(inp.isotope_symbol, "PU241");
    assert!(inp.no_broadening, "should detect no-broadening keyword");
}

#[test]
#[ignore = "slow"]
fn test_tr028_pu241_unbroadened() {
    let (inp, par, plt) = load_samtry_case(
        "tr028_pu241_total_xs_no_broadening",
        "t028a.inp",
        "t028a.par",
        "raa.plt",
    );
    let result = validate_unbroadened_cross_sections(&inp, &par, &plt, 0.002);
    eprintln!(
        "tr028 unbroadened: max_rel={:.6}, mean_rel={:.6}, n={}, above_0.2%={}, worst@{:.4} keV",
        result.max_rel_error,
        result.mean_rel_error,
        result.n_points,
        result.n_above_threshold,
        result.worst_energy_kev
    );
    assert_eq!(
        result.n_above_threshold, 0,
        "no points above 0.2% threshold"
    );
    assert!(
        result.mean_rel_error < 0.0005,
        "unbroadened mean error {:.6} >= 0.05%",
        result.mean_rel_error
    );
}

#[test]
#[ignore = "slow"]
fn test_tr034_cu_parse() {
    let (inp, par, plt) = load_samtry_case(
        "tr034_cu_transmission_dual_isotope",
        "t034c.inp",
        "t034c.par",
        "rcc.plt",
    );

    assert_eq!(inp.spin_groups.len(), 4);
    assert_eq!(par.resonances.len(), 6);
    assert!(!plt.is_empty());
    assert!(inp.no_broadening, "should detect broadening-is-not-wanted");

    assert!(
        (inp.scattering_radius_fm - 6.7).abs() < 1e-6,
        "scattering_radius={}, expected 6.7",
        inp.scattering_radius_fm
    );
    assert!(
        (inp.thickness_atoms_barn - 0.028).abs() < 1e-6,
        "thickness={}, expected 0.028",
        inp.thickness_atoms_barn
    );

    for sg in &inp.spin_groups {
        assert!(
            (sg.target_spin - 1.5).abs() < 1e-6,
            "SG{} target_spin={}, expected 1.5",
            sg.index,
            sg.target_spin
        );
    }

    assert_eq!(
        inp.spin_groups[0].isotope_label.as_deref(),
        Some("Cu65"),
        "SG1 label"
    );
    assert_eq!(
        inp.spin_groups[1].isotope_label.as_deref(),
        Some("Cu65"),
        "SG2 label"
    );
    assert_eq!(
        inp.spin_groups[2].isotope_label.as_deref(),
        Some("Cu63"),
        "SG3 label"
    );
    assert_eq!(
        inp.spin_groups[3].isotope_label.as_deref(),
        Some("Cu63"),
        "SG4 label"
    );

    assert!(
        (inp.spin_groups[0].abundance - 0.3083).abs() < 1e-4,
        "SG1 abundance"
    );
    assert!(
        (inp.spin_groups[2].abundance - 0.6917).abs() < 1e-4,
        "SG3 abundance"
    );

    let multi = sammy_to_resonance_data_multi(&inp, &par).unwrap();
    assert_eq!(multi.len(), 2, "expected 2 isotope groups (Cu65 + Cu63)");

    assert_eq!(multi[0].0.za, 29065);
    assert!((multi[0].1 - 0.3083).abs() < 1e-4, "Cu65 abundance");

    assert_eq!(multi[1].0.za, 29063);
    assert!((multi[1].1 - 0.6917).abs() < 1e-4, "Cu63 abundance");
}

#[test]
#[ignore = "slow"]
fn test_tr034_cu_unbroadened() {
    let (inp, par, plt) = load_samtry_case(
        "tr034_cu_transmission_dual_isotope",
        "t034c.inp",
        "t034c.par",
        "rcc.plt",
    );

    let result = validate_unbroadened_cross_sections_multi(&inp, &par, &plt, 0.01);
    eprintln!(
        "tr034 unbroadened multi: max_rel={:.6}, mean_rel={:.6}, n={}, above_1%={}, worst@{:.4} keV",
        result.max_rel_error,
        result.mean_rel_error,
        result.n_points,
        result.n_above_threshold,
        result.worst_energy_kev
    );
    assert!(
        result.mean_rel_error < 0.0002,
        "unbroadened multi mean error {:.6} > 0.02%",
        result.mean_rel_error
    );
}

#[test]
#[ignore = "slow"]
fn test_tr024_natfe_parse() {
    let (inp, par, _) = load_samtry_case(
        "tr024_natfe_transmission_multi_isotope",
        "t024a.inp",
        "t024a.par",
        "raa.plt",
    );

    assert_eq!(inp.spin_groups.len(), 11);
    assert!(!inp.no_broadening);
    assert_eq!(inp.isotope_symbol, "NatFE");

    assert!(
        (inp.temperature_k - 300.0).abs() < 1.0,
        "temperature={}, expected 300",
        inp.temperature_k
    );
    assert!(
        (inp.flight_path_m - 201.563).abs() < 0.01,
        "flight_path={}, expected 201.563",
        inp.flight_path_m
    );

    assert_eq!(par.resonances.len(), 45);

    let multi = sammy_to_resonance_data_multi(&inp, &par).unwrap();
    assert_eq!(
        multi.len(),
        3,
        "expected 3 isotope groups (Fe-56, Fe-57, Fe-54)"
    );

    assert!((multi[0].1 - 0.918).abs() < 1e-3, "Fe-56 abundance");

    assert!((multi[1].1 - 0.058).abs() < 1e-3, "Fe-57 abundance");

    assert!((multi[2].1 - 0.021).abs() < 1e-3, "Fe-54 abundance");
}

#[test]
#[ignore = "slow"]
fn test_tr024_natfe_broadened() {
    let (inp, par, plt) = load_samtry_case(
        "tr024_natfe_transmission_multi_isotope",
        "t024a.inp",
        "t024a.par",
        "raa.plt",
    );

    let result = validate_cross_sections_multi(&inp, &par, &plt, 0.10);
    eprintln!(
        "tr024 broadened multi: max_rel={:.6}, mean_rel={:.6}, n={}, above_10%={}, worst@{:.4} keV",
        result.max_rel_error,
        result.mean_rel_error,
        result.n_points,
        result.n_above_threshold,
        result.worst_energy_kev
    );
    assert!(
        result.mean_rel_error < 0.0001,
        "broadened multi mean error {:.6} > 0.01%",
        result.mean_rel_error
    );
}

#[test]
#[ignore = "slow"]
fn test_tr022_fe56_parse() {
    let (inp, par, plt) = load_samtry_case(
        "tr022_fe56_transmission_exp_tail",
        "t022a.inp",
        "t022a.par",
        "raa.plt",
    );
    assert!(par.resonances.len() >= 3, "expected >=3 resonances");
    assert!(!plt.is_empty());
    assert_eq!(inp.isotope_symbol, "FE56");
    assert!(!inp.no_broadening);
    assert_eq!(inp.spin_groups.len(), 2);
}

#[test]
#[ignore = "slow"]
fn test_tr022_fe56_broadened() {
    let (inp, par, plt) = load_samtry_case(
        "tr022_fe56_transmission_exp_tail",
        "t022a.inp",
        "t022a.par",
        "raa.plt",
    );
    let result = validate_broadened_cross_sections(&inp, &par, &plt, 0.12);
    eprintln!(
        "tr022 broadened: max_rel={:.6}, mean_rel={:.6}, n={}, above_12%={}, worst@{:.4} keV",
        result.max_rel_error,
        result.mean_rel_error,
        result.n_points,
        result.n_above_threshold,
        result.worst_energy_kev
    );
    assert!(
        result.mean_rel_error < 0.02,
        "broadened mean error {:.4} >= 2%",
        result.mean_rel_error
    );
}

#[test]
#[ignore = "slow"]
fn test_tr025_fe56_parse() {
    let (inp, par, plt) = load_samtry_case(
        "tr025_fe56_transmission_mlbw_compare",
        "t025ctd.inp",
        "t025a.par",
        "rctd.plt",
    );
    assert!(par.resonances.len() >= 3, "expected >=3 resonances");
    assert!(!plt.is_empty());
    assert_eq!(inp.isotope_symbol, "FE56");
    assert!(!inp.no_broadening);
    assert_eq!(inp.spin_groups.len(), 2);
}

#[test]
#[ignore = "slow"]
fn test_tr025_fe56_broadened() {
    let (inp, par, plt) = load_samtry_case(
        "tr025_fe56_transmission_mlbw_compare",
        "t025ctd.inp",
        "t025a.par",
        "rctd.plt",
    );
    let result = validate_broadened_cross_sections(&inp, &par, &plt, 0.10);
    eprintln!(
        "tr025 broadened: max_rel={:.6}, mean_rel={:.6}, n={}, above_10%={}, worst@{:.4} keV",
        result.max_rel_error,
        result.mean_rel_error,
        result.n_points,
        result.n_above_threshold,
        result.worst_energy_kev
    );
    assert!(
        result.mean_rel_error < 0.02,
        "broadened mean error {:.4} >= 2%",
        result.mean_rel_error
    );
}

#[test]
#[ignore = "slow"]
fn test_tr037_ni60_parse() {
    let (inp, par, plt) = load_samtry_case(
        "tr037_ni60_transmission_reconstruct",
        "t037x06.inp",
        "t006a.par",
        "r06.plt",
    );
    assert!(par.resonances.len() >= 200, "expected >=200 resonances");
    assert!(!plt.is_empty());
    assert_eq!(inp.isotope_symbol, "60NI");
    assert!(inp.no_broadening, "should detect broadening-is-not-wanted");
}

#[test]
#[ignore = "slow"]
fn test_tr037_ni60_unbroadened() {
    let (inp, par, plt) = load_samtry_case(
        "tr037_ni60_transmission_reconstruct",
        "t037x06.inp",
        "t006a.par",
        "r06.plt",
    );
    let resonance_data = sammy_to_resonance_data(&inp, &par).unwrap();

    let mut max_rel_error = 0.0_f64;
    let mut sum_rel_error = 0.0;
    let mut n_above = 0;
    let mut worst_energy_kev = 0.0;

    let plan = CrossSectionPlan::new(&resonance_data).unwrap();
    for rec in &plt {
        let energy_ev = rec.energy_kev * 1000.0;
        let xs = plan.evaluate_one(energy_ev).unwrap();
        let nereids_total = xs.total;
        let sammy_total = rec.data;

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
        if rel_error > 0.005 {
            n_above += 1;
        }
    }
    let mean_rel_error = sum_rel_error / plt.len() as f64;

    eprintln!(
        "tr037 unbroadened: max_rel={:.6}, mean_rel={:.6}, n={}, above_0.5%={}, worst@{:.4} keV",
        max_rel_error,
        mean_rel_error,
        plt.len(),
        n_above,
        worst_energy_kev
    );
    assert!(
        mean_rel_error < 0.0005,
        "unbroadened mean error {:.6} >= 0.05%",
        mean_rel_error
    );
}

#[test]
#[ignore = "slow"]
fn test_tr040_fe54_parse() {
    let (inp, par, plt) = load_samtry_case(
        "tr040_fe54_transmission_gaussian",
        "t040a.inp",
        "t040a.par",
        "raa.plt",
    );
    assert!(par.resonances.len() >= 200, "expected >=200 resonances");
    assert!(!plt.is_empty());
    assert_eq!(inp.isotope_symbol, "54FE");
    assert!(!inp.no_broadening);
    assert_eq!(inp.spin_groups.len(), 10);
    let multi = sammy_to_resonance_data_multi(&inp, &par).unwrap();
    assert_eq!(
        multi.len(),
        2,
        "expected 2 isotope groups (major + minor), got {}",
        multi.len()
    );
}

#[test]
#[ignore = "slow"]
fn test_tr040_fe54_broadened() {
    let (inp, par, plt) = load_samtry_case(
        "tr040_fe54_transmission_gaussian",
        "t040a.inp",
        "t040a.par",
        "raa.plt",
    );
    let result = validate_cross_sections_multi(&inp, &par, &plt, 0.10);
    eprintln!(
        "tr040 broadened multi: max_rel={:.6}, mean_rel={:.6}, n={}, above_10%={}, worst@{:.4} keV",
        result.max_rel_error,
        result.mean_rel_error,
        result.n_points,
        result.n_above_threshold,
        result.worst_energy_kev
    );
    assert!(
        result.mean_rel_error < 0.02,
        "broadened multi mean error {:.4} >= 2%",
        result.mean_rel_error
    );
}

#[test]
#[ignore = "slow"]
fn test_tr041_ni58_parse() {
    let (inp, par, plt) = load_samtry_case(
        "tr041_ni58_transmission_ipq",
        "t041a.inp",
        "t041a.par",
        "raa.plt",
    );
    assert!(par.resonances.len() >= 10, "expected >=10 resonances");
    assert!(!plt.is_empty());
    assert_eq!(inp.isotope_symbol, "58NI");
    assert!(!inp.no_broadening);
    assert_eq!(inp.spin_groups.len(), 6);
}

#[test]
#[ignore = "slow"]
fn test_tr041_ni58_broadened() {
    let (inp, par, plt) = load_samtry_case(
        "tr041_ni58_transmission_ipq",
        "t041a.inp",
        "t041a.par",
        "raa.plt",
    );
    let result = validate_broadened_cross_sections(&inp, &par, &plt, 0.10);
    eprintln!(
        "tr041 broadened: max_rel={:.6}, mean_rel={:.6}, n={}, above_10%={}, worst@{:.4} keV",
        result.max_rel_error,
        result.mean_rel_error,
        result.n_points,
        result.n_above_threshold,
        result.worst_energy_kev
    );
    assert!(
        result.mean_rel_error < 0.001,
        "broadened mean error {:.4} >= 0.1%",
        result.mean_rel_error
    );
}

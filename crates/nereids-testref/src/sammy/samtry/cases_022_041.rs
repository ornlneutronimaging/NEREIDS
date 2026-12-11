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
#[ignore = "open: 18 u water component cannot be represented as a nuclide"]
fn test_tr029_ni58_broadened() {
    let (inp, par, plt) = load_samtry_case(
        "tr029_ni58_transmission_abundance_var",
        "t029a.inp",
        "t029a.par",
        "raa.plt",
    );
    validate_curve(&inp, &par, &plt, false, 0.01, f64::INFINITY);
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
#[ignore = "open: transmission exceeds the exponential-tail budget"]
fn test_tr030_ni58_broadened() {
    let (inp, par, plt) = load_samtry_case(
        "tr030_ni58_transmission_spin_removal",
        "t030a.inp",
        "t030a.par",
        "raa.plt",
    );
    validate_curve(&inp, &par, &plt, false, 0.04, f64::INFINITY);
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
    assert_eq!(inp.low_energy_cutoff, 0.05);
}

#[test]
#[ignore = "open: above-cutoff broadened curve exceeds listing precision"]
fn test_tr028_pu241_broadened() {
    let (inp, par, plt) = load_samtry_case(
        "tr028_pu241_total_xs_no_broadening",
        "t028a.inp",
        "t028a.par",
        "raa.plt",
    );
    validate_curve(&inp, &par, &plt, false, 0.0005, 0.002);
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
        (inp.thickness_atoms_barn - 0.010550).abs() < 1e-6,
        "thickness={}, expected 0.010550",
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

    validate_curve(&inp, &par, &plt, false, 0.0002, f64::INFINITY);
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
#[ignore = "open: natural Fe transmission exceeds listing precision"]
fn test_tr024_natfe_broadened() {
    let (inp, par, plt) = load_samtry_case(
        "tr024_natfe_transmission_multi_isotope",
        "t024a.inp",
        "t024a.par",
        "raa.plt",
    );

    validate_curve(&inp, &par, &plt, false, 0.0001, f64::INFINITY);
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
    validate_curve(&inp, &par, &plt, false, 0.02, f64::INFINITY);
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
    validate_curve(&inp, &par, &plt, false, 0.02, f64::INFINITY);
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
    let mut reconstructed = plt;
    for row in &mut reconstructed {
        row.theory_initial = row.data;
    }
    validate_curve(&inp, &par, &reconstructed, false, 0.0005, f64::INFINITY);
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
#[ignore = "open: Fe-group mixture differs beyond listing precision"]
fn test_tr040_fe54_broadened() {
    let (inp, par, plt) = load_samtry_case(
        "tr040_fe54_transmission_gaussian",
        "t040a.inp",
        "t040a.par",
        "raa.plt",
    );
    validate_curve(&inp, &par, &plt, false, 0.02, f64::INFINITY);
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
#[ignore = "open: broadened transmission exceeds listing precision"]
fn test_tr041_ni58_broadened() {
    let (inp, par, plt) = load_samtry_case(
        "tr041_ni58_transmission_ipq",
        "t041a.inp",
        "t041a.par",
        "raa.plt",
    );
    validate_curve(&inp, &par, &plt, false, 0.001, f64::INFINITY);
}

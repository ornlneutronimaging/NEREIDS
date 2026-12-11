use super::*;

#[test]
fn test_tr007_fe56_parse() {
    let dir = samtry_data_dir().join("tr007_fe56_transmission_doppler_resolution");
    let case = read_case(&dir).unwrap();
    assert_eq!(
        case.resonance_data
            .iter()
            .map(|(m, w)| (m.total_resonance_count(), *w))
            .collect::<Vec<_>>(),
        [(2, 0.9999), (1, 0.9172)]
    );
    let inp = case.conditions;
    assert_eq!(inp.spin_groups.len(), 2);
    assert_eq!(case.reference_curve.len(), 99);
    assert_eq!(case.reference_curve[0].energy_kev, 1.1330168);

    assert_eq!(inp.isotope_symbol, "FE56");
    assert!((inp.awr - 55.9 / crate::NEUTRON_MASS_U).abs() < 0.1);
    assert!((inp.temperature_k - 329.0).abs() < 1.0);
}

#[test]
#[ignore = "slow"]
fn test_tr007_fe56_broadened() {
    let (inp, par, plt) = load_samtry_case(
        "tr007_fe56_transmission_doppler_resolution",
        "t007a.inp",
        "t007a.par",
        "raa.plt",
    );

    validate_curve(&inp, &par, &plt, false, 0.04, f64::INFINITY);
}

#[test]
#[ignore = "slow"]
fn test_tr008_ni58_parse() {
    let (inp, par, plt) = load_samtry_case(
        "tr008_ni58_transmission_hega",
        "t008a.inp",
        "t008a.par",
        "raa.plt",
    );

    assert!(par.resonances.len() > 50, "expected many resonances");
    assert!(inp.spin_groups.len() >= 4, "expected >= 4 spin groups");
    assert!(!plt.is_empty());
    assert_eq!(inp.isotope_symbol, "58NI");
}

#[test]
#[ignore = "slow"]
fn test_tr008_ni58_broadened() {
    let (inp, par, plt) = load_samtry_case(
        "tr008_ni58_transmission_hega",
        "t008a.inp",
        "t008a.par",
        "raa.plt",
    );

    validate_curve(&inp, &par, &plt, false, 0.03, f64::INFINITY);
}

#[test]
#[ignore = "slow"]
fn test_tr006_ni60_parse() {
    let (inp, par, plt) = load_samtry_case(
        "tr006_ni60_transmission_gaussian_print",
        "t006a.inp",
        "t006a.par",
        "raa.plt",
    );

    assert!(par.resonances.len() > 100, "expected many resonances");
    assert_eq!(inp.spin_groups.len(), 5);
    assert!(!plt.is_empty());
    assert_eq!(inp.isotope_symbol, "60NI");
}

#[test]
#[ignore = "open: HEGA transmission differs beyond listing precision"]
fn test_tr006_ni60_broadened() {
    let (inp, par, plt) = load_samtry_case(
        "tr006_ni60_transmission_gaussian_print",
        "t006a.inp",
        "t006a.par",
        "raa.plt",
    );

    validate_curve(&inp, &par, &plt, false, 0.006, f64::INFINITY);
}

#[test]
#[ignore = "slow"]
fn test_tr004_ni60_parse() {
    let (inp, par, plt) = load_samtry_case(
        "tr004_ni60_transmission_gaussian",
        "t004a.inp",
        "t004a.par",
        "raa.plt",
    );

    assert!(par.resonances.len() > 100, "expected many resonances");
    assert_eq!(inp.spin_groups.len(), 5);
    assert!(!plt.is_empty());
    assert_eq!(inp.isotope_symbol, "60NI");
}

#[test]
#[ignore = "open: Gaussian resolution differs beyond listing precision"]
fn test_tr004_ni60_broadened() {
    let (inp, par, plt) = load_samtry_case(
        "tr004_ni60_transmission_gaussian",
        "t004a.inp",
        "t004a.par",
        "raa.plt",
    );

    validate_curve(&inp, &par, &plt, false, 0.04, f64::INFINITY);
}

#[test]
#[ignore = "open: Gaussian resolution differs beyond listing precision"]
fn test_tr004_ni60_transmission() {
    let (inp, par, _) = load_samtry_case(
        "tr004_ni60_transmission_gaussian",
        "t004a.inp",
        "t004a.par",
        "raa.plt",
    );

    let plt2_path = samtry_data_dir()
        .join("tr004_ni60_transmission_gaussian")
        .join("answers")
        .join("raa2.plt");
    let plt2_content = std::fs::read_to_string(&plt2_path).unwrap();
    let plt2 = parse_sammy_plt(&plt2_content, 1.0).unwrap();

    validate_curve(&inp, &par, &plt2, true, 0.002, f64::INFINITY);
}

#[test]
#[ignore = "slow"]
fn test_tr015_ni58_parse() {
    let (inp, par, plt) = load_samtry_case(
        "tr015_ni58_transmission_energy_unc",
        "t015a.inp",
        "t015a.par",
        "raa.plt",
    );
    assert!(par.resonances.len() >= 15, "expected >=15 resonances");
    assert!(!plt.is_empty());
    assert_eq!(inp.isotope_symbol, "58NI");
    assert!((inp.temperature_k - 300.0).abs() < 1.0);
    assert!(!inp.no_broadening);
}

#[test]
#[ignore = "open: transmission with constant background exceeds listing precision"]
fn test_tr015_ni58_broadened() {
    let (inp, par, plt) = load_samtry_case(
        "tr015_ni58_transmission_energy_unc",
        "t015a.inp",
        "t015a.par",
        "raa.plt",
    );
    validate_curve(&inp, &par, &plt, false, 0.001, f64::INFINITY);
}

#[test]
#[ignore = "slow"]
fn test_tr016_ni58_parse() {
    let (inp, par, plt) = load_samtry_case(
        "tr016_ni58_transmission_partial_deriv",
        "t016a.inp",
        "t016a.par",
        "raa.plt",
    );
    assert!(par.resonances.len() >= 10, "expected >=10 resonances");
    assert!(!plt.is_empty());
    assert_eq!(inp.isotope_symbol, "58NI");
    assert!(!inp.no_broadening);
}

#[test]
#[ignore = "open: transmission differs beyond listing precision"]
fn test_tr016_ni58_broadened() {
    let (inp, par, plt) = load_samtry_case(
        "tr016_ni58_transmission_partial_deriv",
        "t016a.inp",
        "t016a.par",
        "raa.plt",
    );
    validate_curve(&inp, &par, &plt, false, 0.001, f64::INFINITY);
}

#[test]
#[ignore = "slow"]
fn test_tr019_u235_parse() {
    let (inp, par, plt) = load_samtry_case(
        "tr019_u235_transmission_fission",
        "t019a.inp",
        "t019a.par",
        "raa.plt",
    );
    assert_eq!(inp.isotope_symbol, "U235");
    assert_eq!(inp.spin_groups.len(), 2);
    assert!((inp.spin_groups[0].j - 3.0).abs() < 1e-6, "SG1 J=3.0");
    assert!((inp.spin_groups[1].j - 4.0).abs() < 1e-6, "SG2 J=4.0");
    assert!(
        (inp.spin_groups[0].target_spin - 3.5).abs() < 1e-6,
        "target_spin=3.5 for U-235"
    );
    assert!(
        par.resonances.len() >= 270,
        "expected ~276 resonances, got {}",
        par.resonances.len()
    );
    let n_fission = par
        .resonances
        .iter()
        .filter(|r| r.gamma_f1_ev.abs() > 1e-10 && r.gamma_f2_ev.abs() > 1e-10)
        .count();
    assert!(
        n_fission > 100,
        "expected >100 resonances with both fission widths, got {}",
        n_fission
    );
    assert!(!plt.is_empty());
}

#[test]
#[ignore = "slow"]
fn test_tr019_u235_broadened() {
    let (inp, par, plt) = load_samtry_case(
        "tr019_u235_transmission_fission",
        "t019a.inp",
        "t019a.par",
        "raa.plt",
    );

    validate_curve(&inp, &par, &plt, false, 0.02, f64::INFINITY);
}

#[test]
#[ignore = "slow"]
fn test_tr012_ni58_parse() {
    let (inp, par, plt) = load_samtry_case(
        "tr012_ni58_transmission_hega",
        "t012a.inp",
        "t012a.par",
        "raa.plt",
    );
    assert!(par.resonances.len() >= 10, "expected >=10 resonances");
    assert!(!plt.is_empty());
    assert_eq!(inp.isotope_symbol, "58NI");
    assert!((inp.temperature_k - 300.0).abs() < 1.0);
    assert!(!inp.no_broadening);
    assert_eq!(inp.spin_groups.len(), 6);
}

#[test]
#[ignore = "open: HEGA broadened curve exceeds listing precision"]
fn test_tr012_ni58_broadened() {
    let (inp, par, plt) = load_samtry_case(
        "tr012_ni58_transmission_hega",
        "t012a.inp",
        "t012a.par",
        "raa.plt",
    );
    validate_curve(&inp, &par, &plt, false, 0.0012, f64::INFINITY);
}

#[test]
#[ignore = "slow"]
fn test_tr018_u235_parse() {
    let (inp, par, plt) = load_samtry_case(
        "tr018_u235_transmission_no_broadening",
        "t018tra.inp",
        "t018a.par",
        "rtra.plt",
    );
    assert!(!par.resonances.is_empty(), "expected resonances");
    assert!(!plt.is_empty());
    assert_eq!(inp.isotope_symbol, "U235");
    assert!(
        inp.no_broadening,
        "should detect abbreviated BROADENING IS NOT"
    );
    assert_eq!(inp.spin_groups.len(), 2);
    assert!(
        (inp.spin_groups[0].target_spin - 3.5).abs() < 1e-6,
        "target_spin={}, expected 3.5",
        inp.spin_groups[0].target_spin
    );
}

#[test]
#[ignore = "slow"]
fn test_tr018_u235_unbroadened() {
    let (inp, par, plt) = load_samtry_case(
        "tr018_u235_transmission_no_broadening",
        "t018tra.inp",
        "t018a.par",
        "rtra.plt",
    );
    validate_curve(&inp, &par, &plt, false, 0.0001, f64::INFINITY);
}

#[test]
#[ignore = "slow"]
fn test_tr010_zr_parse() {
    let (inp, par, plt) = load_samtry_case(
        "tr010_zr_multi_isotope_transmission",
        "t010a.inp",
        "t010a.par",
        "raa.plt",
    );
    assert!(par.resonances.len() >= 200, "expected >=200 resonances");
    assert!(!plt.is_empty());
    assert_eq!(inp.isotope_symbol, "ZIRCONIUM");
    assert!(!inp.no_broadening);
    assert_eq!(inp.spin_groups.len(), 13);
    assert!(inp.spin_groups[0].isotope_label.is_some());
}

#[test]
#[ignore = "slow"]
fn test_tr010_zr_broadened() {
    let (inp, par, plt) = load_samtry_case(
        "tr010_zr_multi_isotope_transmission",
        "t010a.inp",
        "t010a.par",
        "raa.plt",
    );
    validate_curve(&inp, &par, &plt, false, 0.008, f64::INFINITY);
}

#[test]
#[ignore = "slow"]
fn test_tr009_pu239_parse() {
    let (inp, par, plt) = load_samtry_case(
        "tr009_pu239_fission_hega",
        "t009a.inp",
        "t009a.par",
        "raa.plt",
    );
    assert_eq!(inp.isotope_symbol, "PU239");
    assert!((inp.awr - 239.0 / crate::NEUTRON_MASS_U).abs() < 1.0);
    assert!((inp.temperature_k - 300.0).abs() < 1.0);
    assert!((inp.scattering_radius_fm - 9.011).abs() < 0.01);
    assert_eq!(inp.spin_groups.len(), 2);
    assert!(
        (inp.spin_groups[0].j - 0.0).abs() < 1e-6,
        "SG1 J=0, got {}",
        inp.spin_groups[0].j
    );
    assert!(
        (inp.spin_groups[1].j - 1.0).abs() < 1e-6,
        "SG2 J=1, got {}",
        inp.spin_groups[1].j
    );
    assert!(
        (inp.spin_groups[0].target_spin - 0.5).abs() < 1e-6,
        "target_spin=0.5"
    );
    assert!(
        par.resonances.len() >= 120,
        "expected ~124 resonances, got {}",
        par.resonances.len()
    );
    assert_eq!(plt.len(), 177);
    assert_eq!(inp.observation_type, SammyObservationType::Fission);
}

#[test]
#[ignore = "open: HEGA fission differs beyond listing precision"]
fn test_tr009_pu239_fission_broadened() {
    let (inp, par, plt) = load_samtry_case(
        "tr009_pu239_fission_hega",
        "t009a.inp",
        "t009a.par",
        "raa.plt",
    );

    validate_curve(&inp, &par, &plt, false, 0.003, f64::INFINITY);
}

#[test]
#[ignore = "slow"]
fn test_tr005_am241_parse() {
    let (inp, par, plt) = load_samtry_case(
        "tr005_am241_fission_hega",
        "t005a.inp",
        "t005a.par",
        "raa.plt",
    );
    assert_eq!(inp.isotope_symbol, "AMERICIUM");
    assert!((inp.awr - 241.0 / crate::NEUTRON_MASS_U).abs() < 1.0);
    assert!((inp.temperature_k - 300.0).abs() < 1.0);
    assert_eq!(inp.spin_groups.len(), 2);
    assert!(
        (inp.spin_groups[0].j - 2.0).abs() < 1e-6,
        "SG1 J=2, got {}",
        inp.spin_groups[0].j
    );
    assert!(
        (inp.spin_groups[1].j - 3.0).abs() < 1e-6,
        "SG2 J=3, got {}",
        inp.spin_groups[1].j
    );
    assert!(
        (inp.spin_groups[0].target_spin - 2.5).abs() < 1e-6,
        "target_spin=2.5"
    );
    assert!(
        par.resonances.len() >= 130,
        "expected ~140 resonances, got {}",
        par.resonances.len()
    );
    assert_eq!(plt.len(), 864);
    assert_eq!(inp.observation_type, SammyObservationType::Fission);
}

#[test]
#[ignore = "open: HEGA fission differs beyond listing precision"]
fn test_tr005_am241_fission_broadened() {
    let (inp, par, plt) = load_samtry_case(
        "tr005_am241_fission_hega",
        "t005a.inp",
        "t005a.par",
        "raa.plt",
    );

    validate_curve(&inp, &par, &plt, false, 0.03, f64::INFINITY);
}

#[test]
#[ignore = "slow"]
fn test_tr011_fe54_parse() {
    let (inp, par, plt) = load_samtry_case(
        "tr011_fe54_transmission_long_run",
        "t011a.inp",
        "t011a.par",
        "raa.plt",
    );
    assert!(par.resonances.len() >= 5, "expected many spin groups");
    assert!(plt.len() > 100);
    assert_eq!(inp.observation_type, SammyObservationType::Transmission);
}

#[test]
#[ignore = "open: Fe-group mixture differs beyond listing precision"]
fn test_tr011_fe54_broadened() {
    let (inp, par, plt) = load_samtry_case(
        "tr011_fe54_transmission_long_run",
        "t011a.inp",
        "t011a.par",
        "raa.plt",
    );
    validate_curve(&inp, &par, &plt, false, 0.5, f64::INFINITY);
}

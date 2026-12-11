use super::*;

#[test]
#[ignore = "slow"]
fn test_tr047_fe56_parse() {
    let (inp, par, plt) = load_samtry_case(
        "tr047_fe56_transmission_cooled",
        "t047a.inp",
        "t047a.par",
        "raa.plt",
    );
    assert!(!par.resonances.is_empty(), "expected resonances");
    assert!(!plt.is_empty());
    assert_eq!(inp.isotope_symbol, "FE56");
    assert!((inp.temperature_k - 181.0).abs() < 1.0);
    assert!(!inp.no_broadening);
}

#[test]
#[ignore = "slow"]
fn test_tr047_fe56_broadened() {
    let (inp, par, plt) = load_samtry_case(
        "tr047_fe56_transmission_cooled",
        "t047a.inp",
        "t047a.par",
        "raa.plt",
    );
    let result = validate_broadened_cross_sections(&inp, &par, &plt, 0.01);
    eprintln!(
        "tr047 broadened: max_rel={:.6}, mean_rel={:.6}, n={}, above_1%={}, worst@{:.4} keV",
        result.max_rel_error,
        result.mean_rel_error,
        result.n_points,
        result.n_above_threshold,
        result.worst_energy_kev
    );
    assert!(
        result.mean_rel_error < 0.03,
        "broadened mean error {:.4} > 3%",
        result.mean_rel_error
    );
}

#[test]
#[ignore = "slow"]
fn test_tr055_natfe_parse() {
    let (inp, par, _) = load_samtry_case(
        "tr055_natfe_total_xs_multi_isotope",
        "t055a.inp",
        "t055a.par",
        "raa.plt",
    );

    assert_eq!(inp.spin_groups.len(), 15);
    assert!(inp.no_broadening);
    assert_eq!(inp.isotope_symbol, "nat Fe");

    assert_eq!(
        inp.spin_groups[0].isotope_label.as_deref(),
        Some("Fe56"),
        "SG1 label"
    );
    assert_eq!(
        inp.spin_groups[3].isotope_label.as_deref(),
        Some("Fe54"),
        "SG4 label"
    );
    assert_eq!(
        inp.spin_groups[6].isotope_label.as_deref(),
        Some("Fe57"),
        "SG7 label"
    );
    assert_eq!(
        inp.spin_groups[12].isotope_label.as_deref(),
        Some("Fe58"),
        "SG13 label"
    );

    assert!(
        (inp.spin_groups[0].abundance - 0.9172).abs() < 1e-4,
        "Fe-56 abundance"
    );
    assert!(
        (inp.spin_groups[3].abundance - 0.0717).abs() < 1e-4,
        "Fe-54 abundance"
    );

    assert_eq!(par.resonances.len(), 17);

    assert_eq!(
        par.isotopic_masses.len(),
        4,
        "expected 4 isotopic mass entries"
    );
    assert!(
        (par.isotopic_masses[0].awr - 55.454 / crate::NEUTRON_MASS_U).abs() < 1e-3,
        "Fe-56 AWR"
    );
    assert!(
        (par.isotopic_masses[1].awr - 54.0 / crate::NEUTRON_MASS_U).abs() < 1e-3,
        "Fe-54 AWR"
    );
    assert!(
        (par.isotopic_masses[1].abundance - 0.0485).abs() < 1e-4,
        "Fe-54 par abundance"
    );
    assert_eq!(
        par.isotopic_masses[2].spin_groups,
        vec![7, 8, 9, 10, 11, 12]
    );

    let multi = sammy_to_resonance_data_multi(&inp, &par).unwrap();
    assert_eq!(
        multi.len(),
        4,
        "expected 4 isotope groups (Fe56, Fe54, Fe57, Fe58)"
    );
    assert!(
        (multi[1].1 - 0.0485).abs() < 1e-4,
        "Fe-54 multi abundance should use par file value (0.0485), got {}",
        multi[1].1
    );
    assert!(
        (multi[1].0.awr - 54.0 / crate::NEUTRON_MASS_U).abs() < 1e-3,
        "Fe-54 AWR should be 54.0 from ISOTOPIC MASSES, got {}",
        multi[1].0.awr
    );
}

#[test]
#[ignore = "slow"]
fn test_tr055_natfe_unbroadened() {
    let (inp, par, plt) = load_samtry_case(
        "tr055_natfe_total_xs_multi_isotope",
        "t055a.inp",
        "t055a.par",
        "raa.plt",
    );

    let multi = sammy_to_resonance_data_multi(&inp, &par).unwrap();

    let mut max_rel_error = 0.0_f64;
    let mut sum_rel_error = 0.0;
    let mut n_above = 0;
    let mut worst_energy_kev = 0.0;

    let plans: Vec<_> = multi
        .iter()
        .map(|(rd, abundance)| (CrossSectionPlan::new(rd).unwrap(), *abundance))
        .collect();
    for rec in &plt {
        let energy_ev = rec.energy_kev * 1000.0;

        let mut nereids_total = 0.0;
        for (plan, ab) in &plans {
            let xs = plan.evaluate_one(energy_ev).unwrap();
            nereids_total += ab * xs.total;
        }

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
        "tr055 unbroadened multi: max_rel={:.6}, mean_rel={:.6}, n={}, above_0.5%={}, worst@{:.4} keV",
        max_rel_error,
        mean_rel_error,
        plt.len(),
        n_above,
        worst_energy_kev
    );
    assert!(
        mean_rel_error < 0.0004,
        "unbroadened multi mean error {:.6} > 0.04%",
        mean_rel_error
    );
}

#[test]
#[ignore = "slow"]
fn test_tr101_al27_parse() {
    let (inp, par, _) = load_samtry_case(
        "tr101_al27_total_xs_new_format",
        "t101a.inp",
        "t101a.par",
        "raa.plt",
    );

    assert_eq!(inp.spin_groups.len(), 18);
    assert!(inp.no_broadening);
    assert_eq!(inp.isotope_symbol, "Al");

    assert!(
        (inp.spin_groups[0].target_spin - 2.5).abs() < 1e-6,
        "target_spin={}, expected 2.5",
        inp.spin_groups[0].target_spin
    );

    assert_eq!(inp.spin_groups[0].l, 0, "SG1 L=0 (s-wave)");
    assert_eq!(inp.spin_groups[2].l, 1, "SG3 L=1 (p-wave)");
    assert_eq!(inp.spin_groups[8].l, 2, "SG9 L=2 (d-wave)");

    assert_eq!(par.resonances.len(), 2);

    assert!(
        !par.radius_overrides.is_empty(),
        "should parse RADIUS PARAMETERS"
    );

    assert_eq!(
        inp.spin_groups[0].isotope_label.as_deref(),
        Some("Al   s2+"),
        "SG1 label"
    );
}

#[test]
#[ignore = "slow"]
fn test_tr101_al27_unbroadened() {
    let (inp, par, plt) = load_samtry_case(
        "tr101_al27_total_xs_new_format",
        "t101a.inp",
        "t101a.par",
        "raa.plt",
    );

    let result = validate_unbroadened_cross_sections(&inp, &par, &plt, 0.05);
    eprintln!(
        "tr101 unbroadened: max_rel={:.6}, mean_rel={:.6}, n={}, above_5%={}, worst@{:.4} keV",
        result.max_rel_error,
        result.mean_rel_error,
        result.n_points,
        result.n_above_threshold,
        result.worst_energy_kev
    );
    assert!(
        result.mean_rel_error < 0.0003,
        "unbroadened mean error {:.6} > 0.03%",
        result.mean_rel_error
    );
}

#[test]
#[ignore = "slow"]
fn test_tr122_fe56_parse() {
    let (inp, par, plt) = load_samtry_case(
        "tr122_fe56_transmission_new_spingroup",
        "t122a.inp",
        "t122a.par",
        "raa.plt",
    );
    assert_eq!(inp.isotope_symbol, "FE56");
    assert!((inp.awr - 55.9 / crate::NEUTRON_MASS_U).abs() < 0.1);
    assert!((inp.temperature_k - 181.0).abs() < 1.0);
    assert_eq!(inp.spin_groups.len(), 2);
    assert!(
        (inp.spin_groups[0].j - 0.5).abs() < 1e-6,
        "SG1 J=0.5, got {}",
        inp.spin_groups[0].j
    );
    assert!(
        (inp.spin_groups[1].j - (-0.5)).abs() < 1e-6,
        "SG2 J=-0.5, got {}",
        inp.spin_groups[1].j
    );
    assert_eq!(par.resonances.len(), 3);
    assert_eq!(plt.len(), 129);
    assert_eq!(inp.observation_type, SammyObservationType::Transmission);
}

#[test]
#[ignore = "slow"]
fn test_tr122_fe56_broadened() {
    let (inp, par, plt) = load_samtry_case(
        "tr122_fe56_transmission_new_spingroup",
        "t122a.inp",
        "t122a.par",
        "raa.plt",
    );

    let result = validate_broadened_cross_sections(&inp, &par, &plt, 0.05);
    eprintln!(
        "tr122 broadened: max_rel={:.6}, mean_rel={:.6}, n={}, above_5%={}, worst@{:.4} keV",
        result.max_rel_error,
        result.mean_rel_error,
        result.n_points,
        result.n_above_threshold,
        result.worst_energy_kev
    );
    assert!(
        result.mean_rel_error < 0.05,
        "broadened mean error {:.4} > 5%",
        result.mean_rel_error
    );
}

#[test]
#[ignore = "slow"]
fn test_tr050_co59_endf_parse() {
    let (_inp, rd, plt) = load_samtry_endf_case(
        "tr050_co59_transmission_endf",
        "t050a.inp",
        "t050a.end",
        "raa.plt",
    );
    assert!(
        !rd.ranges.is_empty(),
        "expected at least one resonance range"
    );
    assert!(
        rd.ranges[0]
            .l_groups
            .iter()
            .map(|lg| lg.resonances.len())
            .sum::<usize>()
            >= 50,
        "expected many resonances for Co-59"
    );
    assert!(
        plt.len() > 100,
        "expected many plt points, got {}",
        plt.len()
    );
}

#[test]
#[ignore = "slow"]
fn test_tr050_co59_endf_transmission() {
    let (_inp, rd, plt) = load_samtry_endf_case(
        "tr050_co59_transmission_endf",
        "t050a.inp",
        "t050a.end",
        "raa.plt",
    );
    let result = validate_unbroadened_with_resonance_data(&rd, &plt, 0.05);
    eprintln!(
        "tr050 ENDF: max_rel={:.6}, mean_rel={:.6}, n={}, above_5%={}, worst@{:.4} keV",
        result.max_rel_error,
        result.mean_rel_error,
        result.n_points,
        result.n_above_threshold,
        result.worst_energy_kev
    );
    assert!(
        result.mean_rel_error < 0.0001,
        "ENDF mean error {:.6} > 0.01%",
        result.mean_rel_error
    );
}

#[test]
#[ignore = "slow"]
fn test_tr067_ni60_parse() {
    let (inp, par, plt) = load_samtry_case(
        "tr067_ni60_total_xs_new_spingroup",
        "t067a.inp",
        "t006a.par",
        "raa.plt",
    );
    assert!(par.resonances.len() >= 3);
    assert!(plt.len() > 50);
    assert_eq!(inp.observation_type, SammyObservationType::Transmission);
}

#[test]
#[ignore = "slow"]
fn test_tr067_ni60_broadened() {
    let (inp, par, plt) = load_samtry_case(
        "tr067_ni60_total_xs_new_spingroup",
        "t067a.inp",
        "t006a.par",
        "raa.plt",
    );
    let result = validate_broadened_cross_sections(&inp, &par, &plt, 0.10);
    eprintln!(
        "tr067: max_rel={:.6}, mean_rel={:.6}, n={}, worst@{:.4} keV",
        result.max_rel_error, result.mean_rel_error, result.n_points, result.worst_energy_kev
    );
    assert!(
        result.mean_rel_error < 0.005,
        "mean {:.4} > 0.5%",
        result.mean_rel_error
    );
}

#[test]
#[ignore = "slow"]
fn test_tr098_u238_parse() {
    let (inp, par, plt) = load_samtry_case(
        "tr098_u238_transmission_clm",
        "t098a.inp",
        "t098a.par",
        "raa.plt",
    );
    assert!(par.resonances.len() >= 2);
    assert!(plt.len() > 100);
    assert_eq!(inp.observation_type, SammyObservationType::Transmission);
}

#[test]
#[ignore = "slow"]
fn test_tr098_u238_broadened() {
    let (inp, par, plt) = load_samtry_case(
        "tr098_u238_transmission_clm",
        "t098a.inp",
        "t098a.par",
        "raa.plt",
    );
    let result = validate_broadened_cross_sections(&inp, &par, &plt, 0.15);
    eprintln!(
        "tr098: max_rel={:.6}, mean_rel={:.6}, n={}, worst@{:.4} keV",
        result.max_rel_error, result.mean_rel_error, result.n_points, result.worst_energy_kev
    );
    assert!(
        result.mean_rel_error < 1.50,
        "mean {:.4} > 150%",
        result.mean_rel_error
    );
}

#[test]
#[ignore = "slow"]
fn test_tr117_ni58_parse() {
    let (inp, par, plt) = load_samtry_case(
        "tr117_ni58_transmission_orr_pup",
        "t117a.inp",
        "t117a.par",
        "raa.plt",
    );
    assert!(par.resonances.len() >= 3);
    assert!(plt.len() > 20);
    assert_eq!(inp.observation_type, SammyObservationType::Transmission);
}

#[test]
#[ignore = "slow"]
fn test_tr117_ni58_broadened() {
    let (inp, par, plt) = load_samtry_case(
        "tr117_ni58_transmission_orr_pup",
        "t117a.inp",
        "t117a.par",
        "raa.plt",
    );
    let result = validate_broadened_cross_sections(&inp, &par, &plt, 0.10);
    eprintln!(
        "tr117: max_rel={:.6}, mean_rel={:.6}, n={}, worst@{:.4} keV",
        result.max_rel_error, result.mean_rel_error, result.n_points, result.worst_energy_kev
    );
    assert!(
        result.mean_rel_error < 0.08,
        "mean {:.4} > 8%",
        result.mean_rel_error
    );
}

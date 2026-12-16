use super::CrossSectionPlan;
use nereids_endf::parser::parse_endf;
use nereids_endf::resonance::{ResonanceFormalism, Tab1};
use nereids_testref::fixtures::synthetic_swave_slbw;
use std::f64::consts::PI;

#[test]
fn empty_spin_channels_scatter() {
    let mut data = synthetic_swave_slbw(4.0, 4.0, 0.12, 0.08, 5.0);
    let k = 0.000_351_489_230_253_588_25_f64;
    for formalism in [
        ResonanceFormalism::SLBW,
        ResonanceFormalism::MLBW,
        ResonanceFormalism::ReichMoore,
    ] {
        data.ranges[0].formalism = formalism;
        data.ranges[0].l_groups[0].resonances.clear();
        let xs = CrossSectionPlan::new(&data)
            .unwrap()
            .evaluate_one(4.0)
            .unwrap();
        let expected = 4.0 * PI * (5.0 * k).sin().powi(2) / (100.0 * k * k);
        assert!(
            (xs.elastic - expected).abs() < 1e-10,
            "{formalism:?}: {} vs {expected}",
            xs.elastic
        );
        assert_eq!(xs.total, xs.elastic);
    }
}

#[test]
fn file_three_background_in_its_energy_interval() {
    file_two_table_limits();
    let mut data = synthetic_swave_slbw(4.0, 4.0, 0.12, 0.08, 5.0);
    data.ranges.clear();
    for (mt, y) in [(1, 11.0), (2, 4.0), (102, 7.0)] {
        data.smooth.insert(
            mt,
            Tab1 {
                boundaries: vec![2],
                interp_codes: vec![2],
                points: vec![(2.0, y), (4.0, 3.0 * y)],
            },
        );
    }
    let xs = CrossSectionPlan::new(&data)
        .unwrap()
        .evaluate_one(3.0)
        .unwrap();
    assert_eq!(
        [xs.total, xs.elastic, xs.capture, xs.reaction],
        [22.0, 8.0, 14.0, 14.0]
    );
    assert_eq!(
        CrossSectionPlan::new(&data)
            .unwrap()
            .evaluate_one(1.0)
            .unwrap()
            .total,
        0.0
    );
    assert_eq!(
        CrossSectionPlan::new(&data)
            .unwrap()
            .evaluate_one(5.0)
            .unwrap()
            .total,
        0.0
    );
}

mod coverage;

fn file_two_table_limits() {
    let rml = include_str!("../../../../tests/data/rml/Fe-56-lrf7.endf");
    let flags = "          7          0          12631";
    for naps in 0..=2 {
        let file = rml.replacen(flags, &format!("          7          1{naps:>11}2631"), 1);
        assert!(
            parse_endf(&file)
                .unwrap_err()
                .to_string()
                .contains("LRF=7 requires NRO=0")
        );
        if naps < 2 {
            let file = rml.replacen(flags, &format!("          7          0{naps:>11}2631"), 1);
            let data = parse_endf(&file).unwrap();
            CrossSectionPlan::new(&data)
                .unwrap()
                .evaluate_one(10.)
                .unwrap();
        }
    }
    for lrf in 1..=3 {
        let mut file = String::new();
        for fields in [
            "72178 176.4151 0 0 1 0".to_string(),
            "72178 1 0 0 1 0".into(),
            format!("1 1000 1 {lrf} 1 2"),
            "0 0 0 0 1 2".into(),
            "2 2".into(),
            "25 0.6 1000 0.5".into(),
            "0 0.78 0 0 1 1".into(),
            "176.4151 0 0 0 6 1".into(),
            if lrf == 3 {
                "100 0.5 0.15 0.8 0 0"
            } else {
                "100 0.5 0.95 0.15 0.8 0"
            }
            .into(),
        ] {
            let row: String = fields
                .split_whitespace()
                .map(|v| format!("{v:>11}"))
                .collect();
            file.push_str(&format!("{row:<66}7228 2151\n"));
        }
        for (nro, naps) in [(1, -1), (1, 3), (0, 2), (2, 0)] {
            let invalid = file.replacen(
                &format!("{lrf:>11}{:>11}{:>11}7228", 1, 2),
                &format!("{lrf:>11}{nro:>11}{naps:>11}7228"),
                1,
            );
            let error = parse_endf(&invalid).unwrap_err().to_string();
            assert!(
                error.contains(&format!("NRO={nro}, NAPS={naps}")),
                "{error}"
            );
        }
        let mut data = parse_endf(&file).unwrap();
        for naps in [3, 2] {
            let mut decoded = data.clone();
            decoded.ranges[0].naps = naps;
            if naps == 2 {
                decoded.ranges[0].ap_table = None;
            }
            let error = CrossSectionPlan::new(&decoded)
                .err()
                .expect("decoded NAPS")
                .to_string();
            assert!(error.contains(&format!("NAPS={naps}")), "{error}");
        }
        let mut limited = data.clone();
        limited.ranges[0].formalism = ResonanceFormalism::RMatrixLimited;
        assert!(
            CrossSectionPlan::new(&limited)
                .err()
                .unwrap()
                .to_string()
                .contains("LRF=7 requires NRO=0")
        );
        let plan = CrossSectionPlan::new(&data).unwrap();
        for e in [25., 1000.] {
            plan.evaluate_one(e).unwrap();
        }
        // ENDF-102 D.2, D.4, D.10–D.14.
        let k = (2. * 939.565_420_52e6_f64 * 50.).sqrt() * (176.4151 / 177.4151)
            / (6.582_119_569e-16 * 299_792_458. * 1e15);
        let n = 0.15 * (50.0_f64 / 100.).sqrt();
        let phi = k * (6. - 25. / 975.);
        let scale = PI / (100. * k * k);
        let line = scale * n / (2500. + ((n + 0.8) / 2.).powi(2));
        let elastic = 4. * scale * phi.sin().powi(2)
            + line * (n - 2. * (n + 0.8) * phi.sin().powi(2) - 100. * (2. * phi).sin());
        let xs = plan.evaluate_one(50.).unwrap();
        assert!(
            (xs.capture / (0.8 * line) - 1.).abs() < 1e-11,
            "{lrf}: {xs:?}"
        );
        assert!((xs.elastic / elastic - 1.).abs() < 1e-11);
        if lrf == 1 {
            coverage::endpoints(data.clone());
            coverage::radii(&file, data.clone());
        }
        let prefix = "Hf-178 File 2 range [1, 1000] eV: AP(E) does not cover";
        let direct = format!("{prefix} 1 eV (table [25, 1000] eV)");
        assert_eq!(plan.evaluate_one(1.).unwrap_err().to_string(), direct);
        let failure = |e, t| {
            crate::doppler::broaden(&plan, &[e], t)
                .err()
                .unwrap()
                .to_string()
        };
        assert_eq!(
            failure(26., 300.),
            format!(
                "{prefix} 24.769308141738183 eV (table [25, 1000] eV) (broadening node for 26 eV at 300 K)"
            )
        );
        for t in [0., 300.] {
            assert_eq!(failure(1., t), direct);
            let source = crate::doppler::SourceSpectrum::new(
                CrossSectionPlan::new(&data).unwrap().into(),
                t,
                0,
                [t, t],
            )
            .unwrap();
            assert_eq!(source.at(1.).unwrap_err().to_string(), direct);
        }
        if lrf == 3 {
            for (record, name) in [(6, "AP radius"), (5, "AP(E)"), (7, "APL")] {
                let mut rows: Vec<_> = file.lines().map(String::from).collect();
                rows[record].replace_range(11..22, "       -0.1");
                let error = parse_endf(&rows.join("\n")).unwrap_err().to_string();
                assert!(
                    error.contains(name) && error.contains("[1, 1000]"),
                    "{error}"
                );
                let mut decoded = data.clone();
                let r = &mut decoded.ranges[0];
                match name {
                    "AP radius" => r.scattering_radius = -1.,
                    "AP(E)" => r.ap_table.as_mut().unwrap().points[0].1 = -1.,
                    _ => {
                        r.naps = 1;
                        r.l_groups[0].apl = -1.;
                    }
                }
                let error = CrossSectionPlan::new(&decoded).err().unwrap().to_string();
                assert!(
                    error.contains(name) && error.contains("[1, 1000]"),
                    "{error}"
                );
            }
        }
        data.ranges[0].l_groups[0].l = 1;
        data.ranges[0].scattering_radius = 0.;
        let error = CrossSectionPlan::new(&data).err().unwrap().to_string();
        assert!(error.contains("channel radius"), "{error}");
        for naps in [0, 1] {
            data.ranges[0].naps = naps;
            let plan = CrossSectionPlan::new(&data).unwrap();
            assert!(plan.evaluate_one(50.).unwrap().capture > 0.);
        }
        data.ranges[0].ap_table.as_mut().unwrap().points[0].1 = 0.;
        let error = CrossSectionPlan::new(&data).err().unwrap().to_string();
        assert!(error.contains("channel radius AP(E)"), "{error}");
        data = parse_endf(&file).unwrap();
        if lrf == 3 {
            data.ranges[0].l_groups[0].l = 1;
            let p = |rho: f64| rho.powi(3) / (1. + rho * rho);
            let n = 0.15 * p(7.8 * k) / p(7.8 * k * 2.0_f64.sqrt());
            let capture = scale * n * 0.8 / (2500. + ((n + 0.8) / 2.).powi(2));
            let xs = CrossSectionPlan::new(&data)
                .unwrap()
                .evaluate_one(50.)
                .unwrap();
            assert!((xs.capture / capture - 1.).abs() < 1e-11);
            data.ranges[0].l_groups[0].apl = 9.;
            let xs = CrossSectionPlan::new(&data)
                .unwrap()
                .evaluate_one(50.)
                .unwrap();
            let rho = 9. * k;
            let phi = rho - rho.atan();
            let elastic = 12. * scale * phi.sin().powi(2)
                + capture / 0.8
                    * (n - 2. * (n + 0.8) * phi.sin().powi(2) - 100. * (2. * phi).sin());
            assert!((xs.capture / capture - 1.).abs() < 1e-11);
            assert!(
                (xs.elastic / elastic - 1.).abs() < 1e-9,
                "{xs:?} vs {elastic}"
            );
            let n = 0.15 * p(9. * k) / p(9. * k * 2.0_f64.sqrt());
            let capture = scale * n * 0.8 / (2500. + ((n + 0.8) / 2.).powi(2));
            let elastic = 12. * scale * phi.sin().powi(2)
                + capture / 0.8
                    * (n - 2. * (n + 0.8) * phi.sin().powi(2) - 100. * (2. * phi).sin());
            for naps in [0, 1] {
                data.ranges[0].naps = naps;
                let xs = CrossSectionPlan::new(&data)
                    .unwrap()
                    .evaluate_one(50.)
                    .unwrap();
                assert!((xs.capture / capture - 1.).abs() < 1e-11);
                assert!((xs.elastic / elastic - 1.).abs() < 1e-9);
            }
            data.ranges[0].l_groups[0].apl = 0.;
        }
        for pole in [-10.0_f64, 1500.] {
            data.ranges[0].l_groups[0].resonances[0].energy = pole;
            for naps in [2, 0, 1] {
                data.ranges[0].naps = naps;
                let result = CrossSectionPlan::new(&data);
                if naps == 1 {
                    let error = result.err().unwrap().to_string();
                    assert!(error.contains(&format!("AP(E) does not cover {} eV", pole.abs())));
                } else {
                    result.unwrap().evaluate_one(50.).unwrap();
                }
            }
        }
    }

    let file = include_str!("../../../../tests/data/synthetic/lrf2_urr_int3_roundtrip.endf");
    let error = parse_endf(&file.replace(" 9.428000-1", "-9.428000-1"))
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("unresolved AP") && error.contains("[1000, 100000]"),
        "{error}"
    );
    let mut data = parse_endf(file).unwrap();
    let mut decoded = data.clone();
    decoded.ranges[0].urr.as_mut().unwrap().ap = -1.;
    let error = CrossSectionPlan::new(&decoded).err().unwrap().to_string();
    assert!(
        error.contains("unresolved AP") && error.contains("[1000, 100000]"),
        "{error}"
    );
    data.ranges[0].urr.as_mut().unwrap().l_groups[0].j_groups[0].energies[0] = 1500.0;
    let error = CrossSectionPlan::new(&data).err().unwrap();
    assert!(error.to_string().contains("D does not cover 1000 eV"));

    let mut data = parse_endf(include_str!(
        "../../../../tests/data/synthetic/lfw1_urr_gracefully_skipped.endf"
    ))
    .unwrap();
    let group = &mut data.ranges[0].urr.as_mut().unwrap().l_groups[0].j_groups[0];
    group.energies.truncate(1);
    group.gf.truncate(1);
    let error = CrossSectionPlan::new(&data).err().unwrap();
    assert!(error.to_string().contains("GF does not cover"));
}

#[test]
fn thermal_capture_hafnium_and_tantalum() {
    for (name, text, value, uncertainty) in [
        (
            "Hf-177",
            include_str!("../../../../tests/data/endf/Hf-177.endf"),
            375.0,
            10.0,
        ),
        (
            "Ta-181",
            include_str!("../../../../tests/data/endf/Ta-181.endf"),
            21.1,
            0.05,
        ),
    ] {
        let data = parse_endf(text).unwrap();
        let capture = CrossSectionPlan::new(&data)
            .unwrap()
            .evaluate_one(0.025_298_86)
            .unwrap()
            .capture;
        eprintln!("{name}: {capture} barns");
        assert!(
            (capture - value).abs() <= uncertainty,
            "{name}: {capture} vs {value}"
        );
    }
}

#[test]
fn unresolved_file_three_ownership() {
    use nereids_endf::resonance::{UrrData, UrrJGroup, UrrLGroup};
    europium_competitive_width();
    unresolved_interpolation();
    file_three_competition();
    let mut data = synthetic_swave_slbw(4.0, 4.0, 0.12, 0.08, 5.0);
    let r = &mut data.ranges[0];
    r.energy_low = 4.0;
    r.energy_high = 10.0;
    r.resolved = false;
    r.formalism = ResonanceFormalism::Unresolved;
    r.l_groups.clear();
    r.urr = Some(Box::new(UrrData {
        lrf: 1,
        spi: 0.0,
        ap: 5.0,
        e_low: r.energy_low,
        e_high: r.energy_high,
        self_shielding_only: false,
        l_groups: vec![UrrLGroup {
            l: 0,
            awri: 4.0,
            j_groups: vec![UrrJGroup {
                j: 0.5,
                amun: 1.0,
                amug: Some(0.0),
                amuf: 0.0,
                amux: Some(0.0),
                energies: vec![],
                d: vec![10.0],
                gn: vec![0.5],
                gg: vec![1.0],
                gf: vec![0.0],
                gx: vec![0.0],
                int_code: 2,
            }],
        }],
    }));
    for (mt, y) in [(1, 11.0), (2, 4.0), (102, 7.0)] {
        data.smooth.insert(
            mt,
            Tab1 {
                boundaries: vec![2],
                interp_codes: vec![2],
                points: vec![(1.0, y), (10.0, y)],
            },
        );
    }
    let k = 0.000_351_489_230_253_588_25_f64;
    let scale = PI / (100.0 * k * k);
    let sin2 = (5.0 * k).sin().powi(2);
    let at_four = |sample: &nereids_endf::resonance::ResonanceData| {
        let plan = CrossSectionPlan::new(sample).unwrap();
        plan.evaluate_one(4.0).unwrap()
    };
    let mut potential = data.clone();
    potential.ranges[0].urr.as_mut().unwrap().l_groups[0].j_groups[0].gn[0] = 0.0;
    let xs = at_four(&potential);
    assert!((xs.total - (11.0 + 4.0 * scale * sin2)).abs() < 1e-12);
    assert!((xs.elastic - (4.0 + 4.0 * scale * sin2)).abs() < 1e-12);
    assert_eq!(xs.capture, 7.0);
    // ENDF-102 D.86–D.90, D.99.
    let nn = (PI / 2.0).sqrt() * 0.5_f64.exp() * libm::erfc(std::f64::consts::FRAC_1_SQRT_2);
    let elastic = scale * (4.0 * sin2 + 2.0 * PI / 10.0 * (nn - 2.0 * sin2));
    let capture = scale * 2.0 * PI / 10.0 * (1.0 - nn);
    for lrf in [1, 2] {
        for shielded in [false, true] {
            let urr = data.ranges[0].urr.as_mut().unwrap();
            urr.lrf = lrf;
            if lrf == 2 {
                let g = &mut urr.l_groups[0].j_groups[0];
                g.energies = vec![4., 10.];
                for values in [&mut g.d, &mut g.gn, &mut g.gg, &mut g.gf, &mut g.gx] {
                    values.resize(2, values[0]);
                }
            }
            urr.self_shielding_only = shielded;
            let xs = at_four(&data);
            let add = if shielded { 0.0 } else { 1.0 };
            assert!((xs.total - (11.0 + add * (elastic + capture))).abs() < 1e-8);
            assert!((xs.elastic - (4.0 + add * elastic)).abs() < 1e-8);
            assert!((xs.capture - (7.0 + add * capture)).abs() < 1e-8);
        }
    }
    data.smooth.clear();
    assert!(matches!(
        CrossSectionPlan::new(&data).unwrap().evaluate_one(4.0),
        Err(super::CrossSectionError::UnsupportedRange { range_index: 0, .. })
    ));

    let r = &mut data.ranges[0];
    r.scattering_radius = 1.0 / k;
    r.target_spin = 0.5;
    let urr = r.urr.as_mut().unwrap();
    urr.spi = 0.5;
    urr.self_shielding_only = false;
    urr.l_groups[0].l = 1;
    let g = &mut urr.l_groups[0].j_groups[0];
    g.j = 1.0;
    g.amun = 2.0;
    g.gn[0] = 1.0;
    g.gg[0] = 0.0;
    g.gf[0] = 1.0;
    g.amuf = 1.0;
    let xs = at_four(&data);
    let factor = scale * 0.75 * 2.0 * PI / 10.0;
    let phase = (1.0 - PI / 4.0).sin().powi(2);
    let elastic = 12.0 * scale * phase + factor * (8.0 / 5.0 - 4.0 * phase);
    assert!((xs.elastic - elastic).abs() < 1e-8);
    assert!((xs.fission - factor * 2.0 / 5.0).abs() < 1e-8);

    let g = &mut data.ranges[0].urr.as_mut().unwrap().l_groups[0].j_groups[0];
    g.gf[0] = 0.0;
    g.gx[0] = 1.0135;
    g.amux = Some(1.0135);
    let xs = at_four(&data);
    assert_eq!(xs.total, xs.elastic);
    let nn = (xs.elastic - 12.0 * scale * phase) / factor + 4.0 * phase;
    assert!((nn / (8.0 / 5.0135) - 1.0).abs() < 3e-8);

    let g = &mut data.ranges[0].urr.as_mut().unwrap().l_groups[0].j_groups[0];
    g.gx[0] = 1.0;
    g.amux = Some(1.0);
    let xs = at_four(&data);
    assert!((xs.elastic - elastic).abs() < 1e-8);
    assert_eq!(xs.total, xs.elastic);
}

fn europium_competitive_width() {
    let mut data = parse_endf(include_str!("../../../../tests/data/endf/Eu-151-urr.endf")).unwrap();
    let plan = CrossSectionPlan::new(&data).unwrap();
    let capture = plan.evaluate_one(90_000.0).unwrap().capture;
    assert!(
        (capture / 0.933_915_484_202 - 1.0).abs() < 3e-8,
        "{capture}"
    );
    for radiation in [true, false] {
        let mut bad = data.clone();
        let g = &mut bad.ranges[0].urr.as_mut().unwrap().l_groups[0].j_groups[0];
        if radiation {
            g.amug = None;
        } else {
            g.amux = None;
        }
        let error = CrossSectionPlan::new(&bad)
            .err()
            .expect("missing statistic");
        assert_eq!(error.to_string(), "missing LRF=2 AMUG or AMUX");
    }
    let group = &mut data.ranges[0].urr.as_mut().unwrap().l_groups[0].j_groups[0];
    assert_eq!(group.amux, Some(1.0135));
    group.amux = Some(2.5);
    let error = CrossSectionPlan::new(&data).err().unwrap();
    assert_eq!(error.to_string(), "invalid AMUX=2.5 for l=0, J=3");
}

fn unresolved_interpolation() {
    let ge = parse_endf(include_str!("../../../../tests/data/endf/Ge-76-urr.endf")).unwrap();
    let plan = CrossSectionPlan::new(&ge).unwrap();
    for (energy, exact) in [
        (90_000.0, 0.013_798_510_796),
        (100_000.0, 0.013_041_221_310),
    ] {
        let capture = plan.evaluate_one(energy).unwrap().capture;
        assert!((capture / exact - 1.0).abs() < 0.0025, "{capture}");
    }

    let text = include_str!("../../../../tests/data/synthetic/lrf2_urr_int3_roundtrip.endf");
    let mut data = parse_endf(text).unwrap();
    let plan = CrossSectionPlan::new(&data).unwrap();
    for (jump, boundaries, interp_codes, points) in [
        (
            20_000.5_f64,
            vec![3],
            vec![1],
            vec![(1000., 9.), (20_000.5, 9.6), (100_000., 9.6)],
        ),
        (
            10_000.,
            vec![4],
            vec![2],
            vec![(1000., 9.), (10_000., 9.), (10_000., 9.6), (100_000., 9.6)],
        ),
        (
            10_000.,
            vec![2, 4],
            vec![2, 1],
            vec![(1000., 8.5), (5000., 9.), (10_000., 9.6), (100_000., 9.6)],
        ),
    ] {
        let mut stepped = data.clone();
        stepped.ranges[0].ap_table = Some(Tab1 {
            boundaries,
            interp_codes,
            points,
        });
        let step = CrossSectionPlan::new(&stepped).unwrap();
        let grid = step.integration_breaks();
        assert!(
            !grid.iter().any(|&e| jump - 1e-6 < e && e < jump),
            "spurious refinement at {jump}"
        );
        let before = step.evaluate_one(jump.next_down()).unwrap();
        let after = step.evaluate_one(jump).unwrap();
        // ENDF-102 D.86, D.99. Only the potential and interference terms jump.
        let k = 0.000_219_680_768_908_492_65 * (236.006 / 237.006) * jump.sqrt();
        let t = (jump / 1000.).ln() / 100_f64.ln();
        let gn = 0.001 * (1. + t) * jump.sqrt();
        let delta = 4. * PI / (100. * k * k)
            * (1. - PI * gn / (20. + 2. * t))
            * ((9.6 * k).sin().powi(2) - (9. * k).sin().powi(2));
        assert!((after.elastic - before.elastic - delta).abs() < 1e-10);
        assert!((after.capture - before.capture).abs() < 1e-12);
    }
    let breaks = plan.integration_breaks();
    for i in 0..=20 {
        let seed = 1000.0 * 10.0_f64.powf(f64::from(i) / 10.0);
        assert!(breaks.iter().any(|&e| (e / seed - 1.0).abs() < 1e-13));
    }
    let left = breaks[0];
    let right = breaks[1];
    let capture = |e| plan.evaluate_one(e).unwrap().capture;
    let expected = 0.5 * (capture(left) + capture(right));
    assert!((capture((left * right).sqrt()) / expected - 1.0).abs() < 1e-13);

    let r = &mut data.ranges[0];
    r.energy_high = 3000.0;
    let urr = r.urr.as_mut().unwrap();
    urr.e_high = 3000.0;
    let group = &mut urr.l_groups[0].j_groups[0];
    group.energies[1] = 3000.0;
    group.int_code = 5;
    let plan = CrossSectionPlan::new(&data).unwrap();
    let grid = plan.integration_breaks();
    let (left, right) = (grid[0], grid[1]);
    let capture = |e| plan.evaluate_one(e).unwrap().capture;
    let expected = (capture(left) * capture(right)).sqrt();
    assert!((capture((left * right).sqrt()) / expected - 1.0).abs() < 1e-13);

    let urr = data.ranges[0].urr.as_mut().unwrap();
    urr.lrf = 1;
    let group = &mut urr.l_groups[0].j_groups[0];
    group.d.truncate(1);
    group.gn.truncate(1);
    group.gg.truncate(1);
    group.gx.truncate(1);
    group.gf.truncate(1);
    for (knots, count) in [
        (vec![], 6),
        (vec![1000.0, 3000.0], 2),
        (vec![1000.0, 1500.0, 3000.0], 3),
    ] {
        let urr = data.ranges[0].urr.as_mut().unwrap();
        let group = &mut urr.l_groups[0].j_groups[0];
        group.energies = knots.clone();
        group.gf.resize(knots.len().max(1), 0.0);
        let grid = CrossSectionPlan::new(&data).unwrap().integration_breaks();
        assert!(grid.len() >= count);
        assert!(knots.iter().all(|e| grid.contains(e)));
    }

    for text in [
        include_str!("../../../../tests/data/synthetic/lrf1_urr_roundtrip.endf"),
        include_str!("../../../../tests/data/synthetic/lfw1_urr_gracefully_skipped.endf"),
    ] {
        let data = parse_endf(text).unwrap();
        let plan = CrossSectionPlan::new(&data).unwrap();
        let grid: Vec<_> = plan
            .integration_breaks()
            .into_iter()
            .filter(|&e| e >= 600.0)
            .collect();
        assert!(grid.len() >= 18);
        let capture = |e| plan.evaluate_one(e).unwrap().capture;
        let expected = 0.5 * (capture(grid[0]) + capture(grid[1]));
        assert!((capture((grid[0] + grid[1]) / 2.0) / expected - 1.0).abs() < 1e-13);
    }
}

fn file_three_competition() {
    let mut data = parse_endf(include_str!(
        "../../../../tests/data/synthetic/lrf2_urr_int3_roundtrip.endf"
    ))
    .unwrap();
    let energy = 1000.0;
    let without = CrossSectionPlan::new(&data)
        .unwrap()
        .evaluate_one(energy)
        .unwrap();
    let urr = data.ranges[0].urr.as_mut().unwrap();
    urr.l_groups[0].j_groups[0].gx.fill(0.023);
    for (mt, value) in [(1, 9.0), (2, 2.0), (102, 3.0), (51, 4.0)] {
        data.smooth.insert(
            mt,
            Tab1 {
                boundaries: vec![2],
                interp_codes: vec![2],
                points: vec![(energy, value), (2.0 * energy, value)],
            },
        );
    }
    for mt3 in [false, true] {
        if mt3 {
            let mut table = data.smooth[&1].clone();
            for (_, y) in &mut table.points {
                *y = 7.0;
            }
            data.smooth.insert(3, table);
        }
        let xs = CrossSectionPlan::new(&data)
            .unwrap()
            .evaluate_one(energy)
            .unwrap();
        assert!(xs.capture > 3.0 && xs.capture < 3.0 + without.capture);
        assert!((xs.other_reactions - 4.0).abs() < 1e-12, "{xs:?}");
        assert!((xs.reaction - xs.capture - 4.0).abs() < 1e-12);
        assert!((xs.total - xs.elastic - xs.capture - 4.0).abs() < 1e-12);
    }
}

#[test]
fn neutral_channel_functions_at_unit_radius() {
    use super::penetrability::{penetrability, phase_shift, shift_factor};
    for (l, p, s, phi) in [
        (0, 1.0, 0.0, 1.0),
        (1, 0.5, -0.5, 1.0 - 1.0_f64.atan()),
        (2, 1.0 / 13.0, -21.0 / 13.0, 1.0 - 1.5_f64.atan()),
        (
            3,
            1.0 / 277.0,
            -771.0 / 277.0,
            1.0 - (14.0_f64 / 9.0).atan(),
        ),
    ] {
        assert!((penetrability(l, 1.0) - p).abs() < 1e-14);
        assert!((shift_factor(l, 1.0) - s).abs() < 1e-14);
        assert!((phase_shift(l, 1.0) - phi).abs() < 1e-14);
    }
}

#[test]
fn file_three_owns_the_upper_resonance_limit() {
    let mut data = parse_endf(include_str!(
        "../../../../tests/data/synthetic/lrf1_urr_roundtrip.endf"
    ))
    .unwrap();
    let end = 30000_f64;
    let plan = CrossSectionPlan::new(&data).unwrap();
    let left = plan.evaluate_one(end.next_down()).unwrap().total;
    assert!(left > 0.);
    assert!((plan.evaluate_one(end).unwrap().total - left).abs() < 1e-10);
    data.smooth.insert(
        1,
        Tab1 {
            boundaries: vec![4],
            interp_codes: vec![2],
            points: vec![(1e-5, 0.), (end, 0.), (end, 7.), (2e7, 7.)],
        },
    );
    let plan = CrossSectionPlan::new(&data).unwrap();
    assert_eq!(plan.evaluate_one(end.next_down()).unwrap().total, left);
    assert_eq!(plan.evaluate_one(end).unwrap().total, 7.);

    for (file, energy, total) in [
        (
            include_str!("../../../../tests/data/endf/Ta-181.endf"),
            5000.0,
            21.32,
        ),
        (
            include_str!("../../../../tests/data/endf/Hf-177.endf"),
            50000.0,
            9.728018,
        ),
    ] {
        let data = parse_endf(file).unwrap();
        let plan = CrossSectionPlan::new(&data).unwrap();
        let value = plan.evaluate_one(energy).unwrap().total;
        assert_eq!(value, total, "{energy} eV");
    }
}

#[test]
fn two_levels_interfere_in_one_spin_group() {
    let energy = 5.0_f64;
    let gn = 0.12;
    let gg = 0.08;
    let mut data = synthetic_swave_slbw(4.0, 1.0, gn / energy.sqrt(), gg, 0.0);
    let range = &mut data.ranges[0];
    range.formalism = ResonanceFormalism::MLBW;
    range.naps = 0;
    let levels = &mut range.l_groups[0].resonances;
    let mut upper = levels[0].clone();
    upper.energy = 9.0;
    upper.gn = gn * (upper.energy / energy).sqrt();
    levels.push(upper);

    let k_squared = 0.000_351_489_230_253_588_25_f64.powi(2) * energy / 4.0;
    let gamma = gn + gg;
    let denominator = 4.0_f64.powi(2) + (gamma / 2.0).powi(2);
    let expected = PI / (100.0 * k_squared) * (gn * gamma / denominator).powi(2);
    let xs = CrossSectionPlan::new(&data)
        .unwrap()
        .evaluate_one(energy)
        .unwrap();
    assert!((xs.elastic - expected).abs() < 1.0e-11 * expected);
}

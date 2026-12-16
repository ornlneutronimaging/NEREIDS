use super::*;
use crate::doppler::broaden;
use nereids_endf::resonance::ResonanceData;

pub(super) fn endpoints(mut data: ResonanceData) {
    data.ranges[0].ap_table.as_mut().unwrap().points[1].0 = 900.;
    let plan = std::sync::Arc::new(CrossSectionPlan::new(&data).unwrap());
    let cold = crate::doppler::SourceSpectrum::new(plan.clone(), 0., 0, [0., 0.]).unwrap();
    let prefix = "Hf-178 File 2 range [1, 1000] eV: AP(E) does not cover";
    let failure = |e, t| broaden(&plan, &[e], t).err().unwrap().to_string();
    for (e, sample, total) in [
        (25., 14.0625, 4.14075276540101),
        (900., 949.341649025257, 3.1950031233261016),
    ] {
        let direct = plan.evaluate_one(e).unwrap().total;
        assert!((direct - total).abs() < 1e-12);
        assert_eq!(cold.at(e).unwrap(), [direct, 0.]);
        let cause = format!("{prefix} {sample} eV (table [25, 900] eV)");
        for t in [0., 0.001] {
            let text = format!("derivative sample at {sample} eV for {e} eV at {t} K: {cause}");
            assert_eq!(failure(e, t), text);
        }
    }
    for e in [25_f64.next_up(), 25. + 1e-12, 25.0005, 25.001, 25.0015] {
        assert!(broaden(&plan, &[e], 0.001).is_err(), "{e}");
    }
    let node = format!("{prefix} 24.999673900782714 eV (table [25, 900] eV)");
    assert_eq!(
        failure(25.002, 0.001),
        format!("{node} (broadening node for 25.002 eV at 0.001 K)")
    );
    let warm = broaden(&plan, &[25.003], 0.001).unwrap();
    assert!(warm.sigma[0].total.is_finite());
    let node = format!("{prefix} 900.0005577625143 eV (table [25, 900] eV)");
    assert_eq!(
        failure(899., 300.),
        format!("{node} (broadening node for 899 eV at 300 K)")
    );
    data.ranges[0].ap_table.as_mut().unwrap().points[1].0 = 1000.;
    let plan = CrossSectionPlan::new(&data).unwrap();
    let err = broaden(&plan, &[1000.], 0.).err().unwrap();
    assert_eq!(
        err.to_string(),
        "derivative sample at 1000.007629409083 eV for 1000 eV at 0 K: unresolved narrow-kernel derivative"
    );
    let table = data.ranges[0].ap_table.as_mut().unwrap();
    table.points.truncate(1);
    table.boundaries[0] = 1;
    let plan = CrossSectionPlan::new(&data).unwrap();
    let error = broaden(&plan, &[25.], 0.).err().unwrap().to_string();
    let cause = format!("{prefix} 14.0625 eV (table [25, 25] eV)");
    assert_eq!(
        error,
        format!("derivative sample at 14.0625 eV for 25 eV at 0 K: {cause}")
    );
}

pub(super) fn radii(file: &str, mut data: ResonanceData) {
    for (record, name) in [(6, "AP"), (5, "AP(E)")] {
        let mut rows: Vec<_> = file.lines().take(7).map(String::from).collect();
        rows[2].replace_range(22..44, "          0          0");
        rows[6].replace_range(44..66, "          0          0");
        rows[record].replace_range(11..22, "       -0.1");
        let error = parse_endf(&rows.join("\n")).unwrap_err().to_string();
        assert!(
            error.contains(&format!(
                "negative {name} in MF=2 MT=151 radius-only record"
            )),
            "{error}"
        );
    }
    data.ranges[0].scattering_radius = f64::INFINITY;
    let error = CrossSectionPlan::new(&data).err().unwrap().to_string();
    assert!(error.contains("invalid AP radius inf fm"), "{error}");
    let file = include_str!("../../../../../tests/data/synthetic/lrf1_urr_roundtrip.endf");
    for lrf in [1, 2] {
        let mut decoded = parse_endf(file).unwrap();
        let urr = decoded.ranges[1].urr.as_mut().unwrap();
        urr.lrf = lrf;
        urr.l_groups[0].l = 1;
        for naps in [-1, 2, 3] {
            decoded.ranges[1].naps = naps;
            let error = CrossSectionPlan::new(&decoded)
                .err()
                .expect("invalid unresolved NAPS");
            assert_eq!(
                error.to_string(),
                format!("U-233 File 2 range [600, 30000] eV: unsupported NRO=0, NAPS={naps}")
            );
        }
        decoded.ranges[1].naps = 1;
        let urr = decoded.ranges[1].urr.as_mut().unwrap();
        urr.self_shielding_only = lrf == 2;
        urr.lrf = 3;
        let error = CrossSectionPlan::new(&decoded)
            .err()
            .expect("invalid unresolved LRF");
        assert_eq!(
            error.to_string(),
            "U-233 File 2 range [600, 30000] eV: unsupported unresolved LRF=3"
        );
    }
    for zero in [" 0.000000+0", "-0.000000+0"] {
        let parsed = parse_endf(&file.replace(" 9.693100-1", zero)).unwrap();
        let mut decoded = parse_endf(file).unwrap();
        decoded.ranges[1].scattering_radius = -0.;
        for mut data in [parsed, decoded] {
            let plan = CrossSectionPlan::new(&data).unwrap();
            let xs = plan.evaluate_one(4242.640687).unwrap();
            assert!((xs.capture / 16.61564 - 1.).abs() < 0.003);
            data.ranges[1].naps = 1;
            let s = CrossSectionPlan::new(&data).expect("s wave with zero radius");
            assert_eq!(s.evaluate_one(4242.640687).unwrap().capture, xs.capture);
            data.ranges[1].urr.as_mut().unwrap().l_groups[0].l = 1;
            let data = &data;
            let error = CrossSectionPlan::new(data).err().unwrap();
            assert_eq!(
                error.to_string(),
                "U-233 File 2 range [600, 30000] eV: unresolved channel radius AP at 600 eV gives zero neutron width"
            );
        }
    }
    let mut data = parse_endf(file).unwrap();
    data.ranges[1].urr.as_mut().unwrap().l_groups[0].l = 1;
    data.ranges[1].scattering_radius = 0.;
    data.ranges[1].naps = 1;
    let mut check = |points: Vec<(f64, f64)>, energy| {
        data.ranges[1].ap_table = Some(Tab1 {
            boundaries: vec![points.len()],
            interp_codes: vec![2],
            points,
        });
        let plan = CrossSectionPlan::new(&data)?;
        plan.evaluate_one(energy)
    };
    let control = check(vec![(600., 9.), (30000., 9.)], 4242.640687)
        .unwrap()
        .total;
    for (low, high, missing) in [(1000., 30000., 600.), (600., 20000., 30000.)] {
        let points = vec![(low, 9.), (high, 9.)];
        let xs = check(points.clone(), 4242.640687).unwrap();
        assert!((xs.total - control).abs() < 1e-12);
        let error = check(points, missing).unwrap_err().to_string();
        assert_eq!(
            error,
            format!(
                "U-233 File 2 range [600, 30000] eV: AP(E) does not cover {missing} eV (table [{low}, {high}] eV)"
            )
        );
    }
    let step = check(vec![(1000., 0.), (1000., 9.), (30000., 9.)], 4242.640687).unwrap();
    assert!((step.total - control).abs() < 1e-12);
    assert!(check(vec![(4242., 9.)], 4242.).is_ok());
    for e in [600., 30000.] {
        let xs = check(vec![(e, 9.)], e).unwrap();
        assert!(xs.capture > 0.);
        let error = check(vec![(e, 0.)], e).unwrap_err();
        assert!(
            error
                .to_string()
                .contains(&format!("radius AP(E) at {e} eV"))
        );
    }
    let outside = check(vec![(1., 0.), (2., 0.)], 1500.).unwrap_err();
    assert!(outside.to_string().contains("AP(E) does not cover 1500 eV"));
    let interior = check(vec![(1000., 9.), (5000., -0.), (20000., 9.)], 4242.64).unwrap_err();
    assert!(interior.to_string().contains("radius AP(E) at 5000 eV"));
    for points in [
        vec![(100., 0.), (600., 9.), (30000., 9.)],
        vec![(600., 9.), (30000., 9.), (40000., 0.)],
        vec![(100., 0.), (600., 9.), (30000., 9.), (40000., 0.)],
        vec![(600., 0.), (600., 9.), (30000., 9.)],
        vec![(1e-5, 0.), (1., 9.), (30000., 9.)],
    ] {
        assert!((check(points, 4242.640687).unwrap().total - control).abs() < 1e-6);
    }
    for e in [600., 5000., 30000.] {
        let mut points = vec![(600., 9.), (5000., 9.), (30000., 9.)];
        points.iter_mut().find(|p| p.0 == e).unwrap().1 = -0.;
        let error = check(points, 4242.640687).unwrap_err().to_string();
        assert!(
            error.contains(&format!("radius AP(E) at {e} eV gives zero neutron width")),
            "{error}"
        );
    }
    let mut data = parse_endf(file).unwrap();
    data.ranges[1].naps = 1;
    data.ranges[1].urr.as_mut().unwrap().l_groups[0].l = 1;
    let mut tiny = data.clone();
    let spins = &mut tiny.ranges[1].urr.as_mut().unwrap().l_groups[0].j_groups;
    spins[1].gn[0] = f64::from_bits(1);
    let error = CrossSectionPlan::new(&tiny).err().unwrap().to_string();
    assert_eq!(
        error,
        "U-233 File 2 range [600, 30000] eV: GN0 5e-324 for l=1 at 600 eV gives zero neutron width"
    );
    for radius in [f64::from_bits(1), 1e-321] {
        data.ranges[1].scattering_radius = radius;
        let error = CrossSectionPlan::new(&data).err().unwrap().to_string();
        assert!(error.contains("zero neutron width"), "{error}");
    }
    data.ranges[1].scattering_radius = 0.;
    for case in ["empty", "LSSF", "GN0", "D"] {
        let mut control = data.clone();
        let urr = control.ranges[1].urr.as_mut().unwrap();
        let groups = &mut urr.l_groups[0].j_groups;
        match case {
            "empty" => groups.clear(),
            "LSSF" => urr.self_shielding_only = true,
            "GN0" => groups.iter_mut().for_each(|g| g.gn.fill(0.)),
            _ => groups.iter_mut().for_each(|g| g.d.fill(0.)),
        }
        assert!(CrossSectionPlan::new(&control).is_ok(), "{case}");
    }
    let lrf2 = include_str!("../../../../../tests/data/synthetic/lrf2_urr_int3_roundtrip.endf");
    for (source, energy, expected) in [(file, 4242.640687, 0.614507), (lrf2, 10000., 0.0740994)] {
        let mut sample = parse_endf(source).unwrap();
        sample.smooth.clear();
        let r = sample.ranges.last_mut().unwrap();
        r.urr.as_mut().unwrap().l_groups[0].l = 1;
        let ap = r.scattering_radius;
        let mut capture = |naps, value, phase: Option<f64>| {
            let r = sample.ranges.last_mut().unwrap();
            r.naps = naps;
            r.scattering_radius = value;
            r.urr.as_mut().unwrap().ap = value;
            r.ap_table = phase.map(|a| Tab1 {
                boundaries: vec![2],
                interp_codes: vec![2],
                points: vec![(600., a), (100000., a)],
            });
            CrossSectionPlan::new(&sample)?
                .evaluate_one(energy)
                .map(|xs| xs.capture)
        };
        for (naps, a, phase) in [(2, ap, ap), (2, ap, 0.), (1, 0., ap)] {
            let xs = capture(naps, a, Some(phase)).unwrap();
            assert!((xs / expected - 1.).abs() < 0.003);
        }
        let calculated = capture(0, 0., None).unwrap();
        assert!(calculated > 0. && calculated != expected);
        assert!((capture(0, ap, None).unwrap() / calculated - 1.).abs() < 0.003);
        for result in [capture(1, 0., None), capture(2, -0., Some(ap))] {
            let error = result.unwrap_err().to_string();
            assert!(error.contains("unresolved channel radius AP at"), "{error}");
        }
    }
}

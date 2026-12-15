use super::{CrossSectionPlan, charged};
use nereids_endf::{parser::parse_endf, rml::ReactionChannel};

const TUNGSTEN: &str = include_str!("../../../../tests/data/rml/W-182-lrf7.endf");

fn rows<const N: usize>(text: &str) -> impl Iterator<Item = [f64; N]> + '_ {
    text.lines().map(|line| {
        let values: Vec<_> = line.split(',').map(|v| v.parse().unwrap()).collect();
        values.try_into().unwrap()
    })
}

fn close(actual: f64, reference: f64, rel: f64) {
    assert!(
        (actual - reference).abs() <= rel * reference.abs(),
        "{actual:.16e} vs {reference:.16e}"
    );
}

#[test]
fn radial_functions() {
    for [l, eta, rho, p, s] in rows(include_str!("../../../../tests/data/rml/coulomb.csv")) {
        let (penetration, shift) = charged::open(l as u32, eta, rho).unwrap();
        close(penetration, p, 2e-12);
        close(shift, s, 2e-12);
    }
    for [l, beta, rho, s] in rows(include_str!("../../../../tests/data/rml/whittaker.csv")) {
        close(charged::closed(l as u32, rho, beta).unwrap(), s, 2e-12);
    }
}

#[test]
fn equivalent_material_sections() {
    for (a, b, table) in [
        (
            include_str!("../../../../tests/data/rml/Fe-56-lrf3.endf"),
            include_str!("../../../../tests/data/rml/Fe-56-lrf7.endf"),
            include_str!("../../../../tests/data/rml/Fe-56.csv"),
        ),
        (
            include_str!("../../../../tests/data/rml/W-182-lrf3.endf"),
            TUNGSTEN,
            include_str!("../../../../tests/data/rml/W-182.csv"),
        ),
    ] {
        for text in [a, b] {
            let data = parse_endf(text).unwrap();
            let plan = CrossSectionPlan::new(&data).unwrap();
            for [e, t, s, c] in rows(table) {
                let xs = plan.evaluate_one(e).unwrap();
                for (v, expected) in [
                    (xs.total, t),
                    (xs.elastic, s),
                    (xs.capture, c),
                    (xs.reaction, c),
                ] {
                    close(v, expected, 4e-11);
                }
                assert_eq!(xs.fission, 0.0);
            }
        }
    }
}

#[test]
fn single_level_and_closed_exit() {
    let mut data = parse_endf(TUNGSTEN).unwrap();
    let rml = data.ranges[0].rml.as_mut().unwrap();
    let awr = rml.awr;
    rml.reduced_widths = true;
    let group = &mut rml.spin_groups[0];
    group.channels[0].calculate_penetrability = false;
    group.channels[0].effective_radius = 0.0;
    let exit = ReactionChannel {
        mt: 103,
        q: -8.0,
        calculate_shift: true,
        calculate_penetrability: false,
        true_radius: 5.0,
        effective_radius: 0.0,
        reduced_mass: 0.8,
        ..group.channels[0].clone()
    };
    group.channels.push(exit);
    group.resonances.truncate(1);
    let pole = &mut group.resonances[0];
    pole.energy = 10.0;
    pole.widths = vec![0.5, 0.75];
    pole.gamma_gamma = 0.125;
    let plan = CrossSectionPlan::new(&data).unwrap();
    for energy in [5.0, 10.0] {
        let cm = energy * awr / (1.0 + awr);
        let hc = 6.582_119_569e-16 * 299_792_458.0 * 1e15;
        let mass = 939_565_420.52;
        let k2 = 2.0 * mass * cm * awr / (1.0 + awr) / (hc * hc);
        let scale = std::f64::consts::PI / (100.0 * k2);
        let closed = cm < 8.0;
        let shift = if closed {
            -5.0 * (2.0 * mass * 0.8 * (8.0 - cm)).sqrt() / hc
        } else {
            0.0
        };
        let delta = 10.0 - energy - 0.75_f64.powi(2) * shift;
        let gn = 0.5;
        let gx = if closed { 0.0 } else { 1.125 };
        let gg = 0.125;
        let half: f64 = (gn + gx + gg) / 2.0;
        let factor = scale * gn / (delta * delta + half * half);
        let xs = plan.evaluate_one(energy).unwrap();
        close(xs.elastic, factor * gn, 3e-14);
        close(xs.capture, factor * gg, 3e-14);
        close(xs.reaction, factor * (gg + gx), 3e-14);
        close(xs.other_reactions, factor * gx, 3e-14);
        close(xs.total, factor * (gn + gg + gx), 3e-14);
    }
}

#[test]
fn empty_group_phase() {
    use super::limited::background;
    use nereids_endf::rml::LogarithmicBackground;

    let b = LogarithmicBackground {
        ed: 1.0,
        eu: 6.0,
        r0: 2.0,
        r1: 3.0,
        r2: 4.0,
        s0: 5.0,
        s1: 6.0,
    };
    close(
        background(&b, 2.0).unwrap(),
        -6.0 - 34.0 * std::f64::consts::LN_2,
        1e-14,
    );
    close(background(&b, 3.5).unwrap(), 31.5, 1e-14);
    assert!(background(&b, 1.0).is_err());
    assert!(background(&b, 6.0).is_err());

    let mut data = parse_endf(TUNGSTEN).unwrap();
    let range = data.ranges[0].rml.as_mut().unwrap();
    range.spin_groups[0].resonances.clear();
    let mass = range.awr;
    let e = 100.0;
    let k = (2.0 * 939_565_420.52_f64 * e).sqrt() * mass
        / (mass + 1.0)
        / (6.582_119_569e-16 * 299_792_458.0 * 1e15);
    let expected = 4.0 * std::f64::consts::PI * (k * 7.64).sin().powi(2) / (100.0 * k * k);
    let xs = CrossSectionPlan::new(&data)
        .unwrap()
        .evaluate_one(e)
        .unwrap();
    close(xs.elastic, expected, 2e-14);
    assert_eq!(xs.total, xs.elastic);
    assert_eq!(xs.reaction, 0.0);

    sr88_background();
}

fn sr88_background() {
    use num_complex::Complex64;
    let data = parse_endf(include_str!("../../../../tests/data/rml/Sr-88-s-wave.endf")).unwrap();
    let plan = CrossSectionPlan::new(&data).unwrap();
    for field in 0..10 {
        let mut invalid = data.clone();
        let b = invalid.ranges[0].rml.as_mut().unwrap().spin_groups[0].channels[0]
            .background
            .as_mut()
            .unwrap();
        match field {
            0 => b.ed = 100.0,
            1 => b.eu = data.ranges[0].energy_high,
            2 => b.ed = f64::NEG_INFINITY,
            3 => b.eu = f64::INFINITY,
            4 => b.r0 = f64::NAN,
            5 => b.r1 = f64::NAN,
            6 => b.r2 = f64::NAN,
            7 => b.s0 = f64::NAN,
            8 => b.s1 = f64::NAN,
            _ => b.ed = data.ranges[0].energy_low,
        }
        assert!(CrossSectionPlan::new(&invalid).is_err(), "case {field}");
    }
    let thermal = plan.evaluate_one(0.0253).unwrap();
    assert!((thermal.elastic - 7.70983).abs() < 0.001);

    // ENDF-102 D.37, D.40–D.45, D.76–D.77.
    let wave = |e: f64| {
        (2.0 * 939_565_420.52 * e).sqrt() * (87.15046 / 88.15046)
            / (6.582_119_569e-16 * 299_792_458.0 * 1e15)
    };
    let levels = &data.ranges[0].rml.as_ref().unwrap().spin_groups[0].resonances;
    for e in [0.0253, 1000.0, 500_000.0] {
        let k = wave(e);
        let poles: Complex64 = levels
            .iter()
            .map(|level| {
                let width = level.widths[0] / (2.0 * 7.1 * wave(level.energy));
                width / Complex64::new(level.energy - e, -level.gamma_gamma / 2.0)
            })
            .sum();
        let ext = -0.043 + 2.8e-8 * e - 0.01 * ((955_000.0 - e) / e).ln();
        let ipr = Complex64::i() * k * 7.1 * (poles + ext);
        let u = Complex64::from_polar(1.0, -2.0 * k * 6.8) * (1.0 + ipr) / (1.0 - ipr);
        let elastic = std::f64::consts::PI * (1.0 - u).norm_sqr() / (100.0 * k * k);
        close(plan.evaluate_one(e).unwrap().elastic, elastic, 2e-12);
    }
    let mut shifted = data.clone();
    let group = &mut shifted.ranges[0].rml.as_mut().unwrap().spin_groups[0];
    group.resonances.clear();
    group.parity = -1;
    let c = &mut group.channels[0];
    c.l = 1;
    c.calculate_shift = true;
    let e = 500_000.0;
    let k = wave(e);
    let rho = k * 7.1;
    let phi = k * 6.8 - (k * 6.8).atan();
    let r = -0.043 + 2.8e-8 * e - 0.01 * ((955_000.0 - e) / e).ln();
    let shift = -1.0 / (1.0 + rho * rho);
    let penetration = rho.powi(3) / (1.0 + rho * rho);
    let delta = (penetration * r / (1.0 - shift * r)).atan() - phi;
    let elastic = 4.0 * std::f64::consts::PI * delta.sin().powi(2) / (100.0 * k * k);
    close(
        CrossSectionPlan::new(&shifted)
            .unwrap()
            .evaluate_one(e)
            .unwrap()
            .elastic,
        elastic,
        2e-12,
    );
}

#[test]
#[ignore = "open: needs the SAMMY-generated tr091h File 2 section"]
fn sammy_oxygen_alpha() {
    let file = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/data/rml/tr091/tr091h-file2.endf");
    let data = parse_endf(&std::fs::read_to_string(file).unwrap()).unwrap();
    assert_eq!(data.total_resonance_count(), 52);
    let plan = CrossSectionPlan::new(&data).unwrap();
    for [energy, alpha] in rows(include_str!("../../../../tests/data/rml/tr091/alpha.csv")) {
        let xs = plan.evaluate_one(energy).unwrap();
        close(xs.other_reactions, alpha, 5e-5);
    }
}

#[test]
fn coincident_elastic_levels() {
    let mut data = parse_endf(TUNGSTEN).unwrap();
    let range = data.ranges[0].rml.as_mut().unwrap();
    range.reduced_widths = true;
    let group = &mut range.spin_groups[0];
    group.channels[0].effective_radius = 0.0;
    for (pole, amplitude) in group.resonances.iter_mut().zip([2.514358, 1.673798]) {
        pole.energy = 10.0;
        pole.gamma_gamma = 0.0;
        pole.widths[0] = amplitude;
    }
    let a = range.awr;
    let k = (2.0 * 939_565_420.52_f64 * 10.0).sqrt() * a
        / (1.0 + a)
        / (6.582_119_569e-16 * 299_792_458.0 * 1e15);
    let expected = 4.0 * std::f64::consts::PI / (100.0 * k * k);
    for channel_count in [1, 2] {
        if channel_count == 2 {
            let group = &mut data.ranges[0].rml.as_mut().unwrap().spin_groups[0];
            group.channels.push(ReactionChannel {
                mt: 51,
                q: 1.0,
                ..group.channels[0].clone()
            });
            let extra = group.resonances[0].clone();
            group.resonances.push(extra);
            for (pole, other) in group.resonances.iter_mut().zip([0.125, -0.75, 1.25]) {
                pole.widths.push(other);
            }
        }
        let cross = CrossSectionPlan::new(&data)
            .unwrap()
            .evaluate_one(10.0)
            .unwrap();
        close(cross.elastic, expected, 3e-14);
        assert!(cross.reaction <= expected * (16.0 * f64::EPSILON).powi(2));
    }
}

fn charged_material() -> nereids_endf::resonance::ResonanceData {
    let mut data = parse_endf(TUNGSTEN).unwrap();
    let range = &mut data.ranges[0];
    range.energy_high = 1e6;
    let rml = range.rml.as_mut().unwrap();
    rml.reduced_widths = true;
    let group = &mut rml.spin_groups[0];
    group.channels.push(ReactionChannel {
        mt: 107,
        l: 1,
        q: -200_000.0,
        reduced_mass: 3.0,
        charge_product: 12.0,
        calculate_shift: true,
        true_radius: 6.0,
        effective_radius: 6.0,
        ..group.channels[0].clone()
    });
    group.resonances.truncate(1);
    let pole = &mut group.resonances[0];
    pole.energy = 900_000.0;
    pole.gamma_gamma = 0.125;
    pole.widths = vec![100.0, 20.0];
    data
}

#[test]
fn charged_exit_across_threshold() {
    let mut data = charged_material();
    let observed = rows::<2>(include_str!(
        "../../../../tests/data/rml/charged-widths.csv"
    ))
    .next()
    .unwrap();
    for (reduced, widths) in [(true, [100.0, 20.0]), (false, observed)] {
        let rml = data.ranges[0].rml.as_mut().unwrap();
        rml.reduced_widths = reduced;
        rml.spin_groups[0].resonances[0].widths = widths.to_vec();
        let plan = CrossSectionPlan::new(&data).unwrap();
        for [energy, elastic, capture, alpha] in
            rows(include_str!("../../../../tests/data/rml/charged-level.csv"))
        {
            let xs = plan.evaluate_one(energy).unwrap();
            close(xs.elastic, elastic, 2e-12);
            close(xs.capture, capture, 2e-12);
            close(xs.other_reactions, alpha, 2e-12);
        }
    }
}

#[test]
fn broadened_weak_charged_exit() {
    let data = charged_material();
    let plan = CrossSectionPlan::new(&data).unwrap();
    for [energy, temperature, value, slope] in rows(include_str!(
        "../../../../tests/data/rml/charged-doppler.csv"
    )) {
        let result = crate::doppler::broaden(&plan, &[energy], temperature).unwrap();
        close(result.sigma[0].other_reactions, value, 1e-8);
        close(result.dsigma_dt[0].other_reactions, slope, 1e-6);
    }
}

#[test]
fn broadened_neutral_exit_threshold() {
    let mut data = parse_endf(TUNGSTEN).unwrap();
    let rml = data.ranges[0].rml.as_mut().unwrap();
    rml.reduced_widths = true;
    let group = &mut rml.spin_groups[0];
    group.channels.push(ReactionChannel {
        mt: 51,
        q: -8.0,
        ..group.channels[0].clone()
    });
    group.resonances.truncate(1);
    let pole = &mut group.resonances[0];
    pole.energy = 12.0;
    pole.gamma_gamma = 0.125;
    pole.widths = vec![0.5, 0.00625];
    let threshold = 8. * (rml.awr + 1.) / rml.awr;
    crate::doppler::tests::compare_oracle(
        &data,
        &[threshold - 0.01, threshold, threshold + 0.01, 12.],
    );
    let plan = CrossSectionPlan::new(&data).unwrap();
    for [energy, temperature, value, slope] in rows(include_str!(
        "../../../../tests/data/rml/neutral-threshold.csv"
    )) {
        let result = crate::doppler::broaden(&plan, &[energy], temperature).unwrap();
        close(result.sigma[0].other_reactions, value, 1e-5);
        close(result.dsigma_dt[0].other_reactions, slope, 1e-5);
    }
}

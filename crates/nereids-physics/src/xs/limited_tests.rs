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
}

#[test]
#[ignore = "slow"]
fn sammy_oxygen_alpha() {
    let generator = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../scripts/sammy_rml_reference.py");
    let output = std::process::Command::new("python3")
        .arg(generator)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let data = parse_endf(std::str::from_utf8(&output.stdout).unwrap()).unwrap();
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
    let plan = CrossSectionPlan::new(&data).unwrap();
    for [energy, temperature, value, slope] in rows(include_str!(
        "../../../../tests/data/rml/neutral-threshold.csv"
    )) {
        let result = crate::doppler::broaden(&plan, &[energy], temperature).unwrap();
        close(result.sigma[0].other_reactions, value, 1e-5);
        close(result.dsigma_dt[0].other_reactions, slope, 1e-5);
    }
}

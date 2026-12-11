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
    use nereids_endf::resonance::UrrData;
    let mut data = synthetic_swave_slbw(4.0, 4.0, 0.12, 0.08, 5.0);
    let r = &mut data.ranges[0];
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
        l_groups: vec![],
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
    for shielded in [false, true] {
        data.ranges[0].urr.as_mut().unwrap().self_shielding_only = shielded;
        let xs = CrossSectionPlan::new(&data)
            .unwrap()
            .evaluate_one(4.0)
            .unwrap();
        let scattering = if shielded {
            0.0
        } else {
            4.0 * PI * 25.0 / 100.0
        };
        assert_eq!(xs.total, 11.0 + scattering);
        assert_eq!(xs.elastic, 4.0 + scattering);
        assert_eq!(xs.capture, 7.0);
    }
    data.smooth.clear();
    assert!(matches!(
        CrossSectionPlan::new(&data).unwrap().evaluate_one(4.0),
        Err(super::CrossSectionError::UnsupportedRange { range_index: 0, .. })
    ));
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

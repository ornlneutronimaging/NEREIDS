use super::*;
use nereids_endf::resonance::Tab1;
use nereids_testref::fixtures::{
    ex001_hydrogen_single_resonance, synthetic_swave_slbw, u238_single_resonance,
};

#[test]
fn free_gas_moments() {
    let mut data = u238_single_resonance();
    data.ranges.clear();
    for (mt, law, points) in [
        (2, 2, vec![(1e-24, -2.0), (1e12, -2.0)]),
        (102, 5, vec![(1e-24, 1e12), (1e12, 1e-6)]),
    ] {
        data.smooth.insert(
            mt,
            Tab1 {
                boundaries: vec![2],
                interp_codes: vec![law],
                points,
            },
        );
    }
    let plan = CrossSectionPlan::new(&data).unwrap();
    let t = 3000.0;
    let thermal = BOLTZMANN_EV_PER_K * t / data.awr;
    for (z, ratio, slope) in [
        (0.01_f64, 112.84167793582948, 56.41707777924808),
        (0.5, 2.4402822123745844, 1.040999755626093),
        (1.5, 1.2204386087665895, 0.21469003255006905),
        (5.0, 1.019999999999999, 0.01999999999996925),
        (100.0, 1.00005, 5e-5),
    ] {
        let e = z * z * thermal;
        let b = broaden(&plan, &[e], t).unwrap();
        let xs = b.sigma[0];
        let dt = b.dsigma_dt[0];
        let inv_v = 1.0 / e.sqrt();
        eprintln!(
            "z={z} constant={} inverse_speed={} slope={}",
            xs.elastic / -2.0,
            xs.capture,
            dt.elastic * t / -2.0
        );
        assert!((xs.elastic + 2.0 * ratio).abs() < 1e-10 * ratio);
        assert!((dt.elastic * t + 2.0 * slope).abs() < 1e-10 * ratio);
        assert!((xs.capture - inv_v).abs() < 1e-10 * inv_v);
        assert!(dt.capture.abs() * t < 1e-10 * inv_v);
        assert!((xs.total - (inv_v - 2.0 * ratio)).abs() < 1e-10 * (inv_v + 2.0 * ratio));
    }
}

#[test]
fn isolated_capture_voigt() {
    let er = 100000.;
    let data = synthetic_swave_slbw(236.006, er, 0.01, 0.03, 5.0);
    let plan = CrossSectionPlan::new(&data).unwrap();
    let temp = 0.02_f64.powi(2) * data.awr / (4.0 * er * BOLTZMANN_EV_PER_K);
    assert!((doppler_width(er, data.awr, temp).unwrap() - 0.02).abs() < 1e-15);
    for (de, reference, slope) in [
        (-0.04, 1.2238979063184845, 0.22633780018773472),
        (-0.01, 3.414374851028828, -0.45429712737787403),
        (0.0, 3.7316044338898737, -0.6736152123298679),
        (0.02, 2.659561524235352, -0.04032308359045881),
        (0.06, 0.5700408550183008, 0.0921855214812681),
    ] {
        let b = broaden(&plan, &[er + de], temp).unwrap();
        eprintln!(
            "offset={de} capture={} T*derivative={}",
            b.sigma[0].capture,
            b.dsigma_dt[0].capture * temp
        );
        assert!((b.sigma[0].capture - reference).abs() < 1e-6 * reference);
        assert!((b.dsigma_dt[0].capture * temp - slope).abs() < 1e-6 * reference);
    }
}

#[test]
#[ignore = "capture exceeds the printed energy and cross-section precision"]
fn sammy_ex001_capture() {
    let data = ex001_hydrogen_single_resonance();
    let plan = CrossSectionPlan::new(&data).unwrap();
    for (energy, reference) in [
        (9.3594, 5.4125807788),
        (9.8572, 238.1729827317),
        (9.9869, 285.6111456228),
        (10.0092, 285.2175881633),
        (10.1282, 241.3304410052),
        (10.3430, 91.4783098707),
        (10.5382, 18.3744223751),
    ] {
        let xs = broaden(&plan, &[energy], 300.0).unwrap().sigma[0].capture;
        let edge = |e| broaden(&plan, &[e], 300.0).unwrap().sigma[0].capture;
        let rounding = (edge(energy - 0.00005) - xs)
            .abs()
            .max((edge(energy + 0.00005) - xs).abs())
            + 0.00000000005;
        assert!(
            (xs - reference).abs() <= rounding,
            "{energy} eV: {xs} vs {reference}, rounding {rounding}"
        );
    }
}

#[test]
fn resolution_rejects_unsorted_energies() {
    use crate::resolution::{GaussianParams, Resolution, ResolutionError};
    use crate::transmission::{
        InstrumentParams, TransmissionError, broadened_with_derivative_on_working_grid,
    };
    let instrument = InstrumentParams {
        resolution: Resolution::Gaussian(GaussianParams::new(25.0, 0.5, 0.005, 0.0).unwrap()),
    };
    let result = broadened_with_derivative_on_working_grid(
        &[2.0, 1.0],
        &[u238_single_resonance()],
        300.0,
        Some(&instrument),
        None,
    );
    assert!(matches!(
        result,
        Err(TransmissionError::Resolution(
            ResolutionError::UnsortedEnergies
        ))
    ));
}

#[test]
fn narrow_free_gas_moments() {
    let mut data = u238_single_resonance();
    data.ranges.clear();
    data.smooth.insert(
        2,
        Tab1 {
            boundaries: vec![2],
            interp_codes: vec![2],
            points: vec![(0.1, 1.0), (10.0, 1.0)],
        },
    );
    let plan = CrossSectionPlan::new(&data).unwrap();
    let expected = BOLTZMANN_EV_PER_K / (2.0 * data.awr);
    for t in [0.0, 1e-20, 1e-12, 1e-9, 1e-6] {
        let b = broaden(&plan, &[1.0], t).unwrap();
        assert!((b.dsigma_dt[0].total / expected - 1.0).abs() < 1e-8);
        assert_eq!(b.sigma[0].total, 1.0 + t * expected);
    }
}

#[test]
fn unsupported_interval_inside_kernel() {
    let mut data = u238_single_resonance();
    let range = &mut data.ranges[0];
    range.energy_low = 6.70;
    range.energy_high = 6.71;
    range.resolved = false;
    let plan = CrossSectionPlan::new(&data).unwrap();
    assert_eq!(plan.evaluate_one(6.674).unwrap().total, 0.0);
    assert!(matches!(
        broaden(&plan, &[6.674], 300.0),
        Err(CrossSectionError::UnsupportedRange { range_index: 0, energy_ev }) if (6.70..=6.71).contains(&energy_ev)
    ));
}

#[test]
fn cold_resonance_capture_slope() {
    let data = u238_single_resonance();
    let plan = CrossSectionPlan::new(&data).unwrap();
    for (energy, capture, slope) in [
        (0.0253, 1.241074587752997, 2.0602652777929535e-7),
        (1.001151955538169, 0.2710059034399454, 7.079977030062392e-8),
        (6.674, 22522.461500180554, -731.9104749593944),
        (100.0, 0.00010019074672355013, 1.3441630628943056e-12),
        (1000.0, 2.7967221469580347e-7, 3.1255443533011434e-16),
        (9999.0, 8.74020169629658e-10, 9.59413254822318e-20),
    ] {
        let result = broaden(&plan, &[energy], 0.0).unwrap();
        assert!((result.sigma[0].capture / capture - 1.0).abs() < 1e-8);
        assert!((result.dsigma_dt[0].capture / slope - 1.0).abs() < 1e-6);
        assert_eq!(result.dsigma_dt[0].reaction, result.dsigma_dt[0].capture);
    }
}

#[test]
fn cold_multichannel_capture_slope() {
    for (first, second) in [(0.02, 0.0), (0.008, 0.012)] {
        let mut data = u238_single_resonance();
        let level = &mut data.ranges[0].l_groups[0].resonances[0];
        level.gfa = first;
        level.gfb = second;
        let plan = CrossSectionPlan::new(&data).unwrap();
        for (energy, capture, slope) in [
            (6.674, 6825.216609166179, -67.21391162697088),
            (1000.0, 2.7967221455046697e-7, 3.125544346417129e-16),
            (9900.0, 8.960467950127716e-10, 9.934477308122882e-20),
        ] {
            let result = broaden(&plan, &[energy], 0.0).unwrap();
            assert!((result.sigma[0].capture / capture - 1.0).abs() < 1e-8);
            assert!((result.dsigma_dt[0].capture / slope - 1.0).abs() < 1e-6);
        }
    }
}

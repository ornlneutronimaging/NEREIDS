use super::*;
use crate::model::CountsModel;
use nereids_core::{types::Isotope, units::EnergyScale};
use nereids_endf::resonance::{ResonanceData, Tab1};
use nereids_physics::resolution::{GaussianParams, Resolution};
use std::sync::Arc;

fn group(sigma: f64) -> CountsGroup {
    let mut s = ResonanceData {
        isotope: Isotope::new(26, 56).unwrap(),
        za: 26056,
        awr: 55.0,
        ranges: vec![],
        smooth: Default::default(),
    };
    s.smooth.insert(
        1,
        Tab1 {
            boundaries: vec![2],
            interp_codes: vec![2],
            points: vec![(1e-6, sigma), (1e8, sigma)],
        },
    );
    CountsGroup::new(vec![(Arc::new(s), 1.0)], 0.1)
}
fn calibration() -> Calibration {
    Calibration {
        energy_scale: EnergyScale::nominal(10.0),
        resolution: Resolution::Gaussian(GaussianParams::new(10.0, 0.0, 0.0, 0.0).unwrap()),
        covariance: vec![],
    }
}
fn data(n: usize) -> CountsData {
    CountsData {
        bin_edges_us: (0..=n).map(|k| 100.0 + k as f64).collect(),
        open: vec![100; n],
        sample: vec![80; n],
        exposure_ratio: 2.0,
        ..CountsData::default()
    }
}
fn config() -> CountsConfig {
    CountsConfig {
        groups: vec![group(2.0)],
        temperature: Parameter::fixed(0.0),
        beam: Beam::FixedShape(vec![0.0; 4]),
        ..CountsConfig::default()
    }
}
fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() < tol, "{a} vs {b}");
}

#[test]
fn density_gain_and_log_transmission_variance() {
    let f = fit_counts(&data(1), &calibration(), &config()).unwrap();
    close(f.densities[0], -(0.4_f64).ln() / 2.0, 1e-8);
    close(
        f.covariance[0][0].unwrap() * 4.0,
        1.0 / 80.0 + 1.0 / 100.0,
        1e-9,
    );
    close(f.beam_coefficients[0], 100.0_f64.ln(), 1e-8);
    assert_eq!(f.degrees_of_freedom, 0);
    let mut free = config();
    free.beam = Beam::Free;
    let f = fit_counts(&data(5), &calibration(), &free).unwrap();
    close(f.densities[0], -(0.4_f64).ln() / 2.0, 2e-8);
    for c in f.beam_coefficients {
        close(c, 100.0_f64.ln(), 2e-8);
    }
}

#[test]
fn sample_normalization_and_group_density() {
    let d = data(1);
    let c = calibration();
    let mut cfg = config();
    cfg.groups[0].members[0].1 = 0.25;
    cfg.groups[0]
        .members
        .push((group(6.0).members.remove(0).0, 0.75));
    let f = fit_counts(&d, &c, &cfg).unwrap();
    close(f.densities[0], -(0.4_f64).ln() / 5.0, 1e-8);
    cfg.groups[0].density = Parameter::fixed((2.0_f64).ln() / 5.0);
    cfg.normalization[0] = Parameter {
        initial: 1.0,
        lower: 0.01,
        upper: 3.0,
    };
    let f = fit_counts(&d, &c, &cfg).unwrap();
    close(f.normalization[0], 0.8, 1e-8);
    let m = CountsModel::new(&d, &c, &cfg).unwrap();
    let mut p: Vec<_> = m.parameters.iter().map(|p| p.initial).collect();
    let (o, s) = m.predict(&p).unwrap();
    p[m.norm_start] = 1.5;
    let (o2, s2) = m.predict(&p).unwrap();
    assert_eq!(o, o2);
    close(s2[0], 1.5 * s[0], 1e-13);
}

#[test]
fn delta_bins_and_analytic_jacobian() {
    let mut d = data(5);
    d.background = [
        Some(vec![0.0, 1.0, 2.0, 3.0, 1.0]),
        Some(vec![1.0, 2.0, 3.0, 2.0, 1.0]),
    ];
    let c = calibration();
    let mut cfg = config();
    cfg.beam = Beam::Free;
    let m = CountsModel::new(&d, &c, &cfg).unwrap();
    let p: Vec<_> = m.parameters.iter().map(|p| p.initial).collect();
    let (o, s) = m.predict(&p).unwrap();
    for k in 0..5 {
        close(o[k], 100.0 + d.background[0].as_ref().unwrap()[k], 1e-10);
        close(
            s[k],
            200.0 * (-0.2_f64).exp() + d.background[1].as_ref().unwrap()[k],
            1e-10,
        );
    }
    let jac = m.jacobian(&p).unwrap();
    for i in (0..p.len()).filter(|&i| i != cfg.groups.len()) {
        let mut a = p.clone();
        let mut b = p.clone();
        a[i] -= 1e-5;
        b[i] += 1e-5;
        let (ao, as_) = m.predict(&a).unwrap();
        let (bo, bs) = m.predict(&b).unwrap();
        for (row, (x, y)) in jac
            .iter()
            .zip(ao.into_iter().chain(as_).zip(bo.into_iter().chain(bs)))
        {
            close(row[i], (y - x) / 2e-5, 1e-6);
        }
    }
}

#[test]
fn map_and_invalid_acquisitions() {
    let good = data(1);
    let mut zero = good.clone();
    zero.open.fill(0);
    zero.sample.fill(0);
    let c = calibration();
    let cfg = config();
    let cube = CountsCube {
        regions: vec![good.clone(), zero.clone()],
    };
    let out = map_counts(&cube, &c, &cfg, &|_, _| {}).unwrap();
    assert!(out.fits[0].is_ok());
    assert_eq!(out.fits[1].as_ref().unwrap_err(), &CountsError::NoCounts);
    let mut bad = good.clone();
    bad.excluded = Some(vec![]);
    assert!(matches!(
        fit_counts(&bad, &c, &cfg),
        Err(CountsError::InvalidInput(_))
    ));
    bad.bin_edges_us.clear();
    assert_eq!(
        fit_counts(&bad, &c, &cfg).unwrap_err(),
        CountsError::EdgesRequired
    );
    assert!(
        map_counts(
            &CountsCube {
                regions: vec![good.clone(), bad]
            },
            &c,
            &cfg,
            &|_, _| panic!()
        )
        .is_err()
    );
    let mut unident = cfg;
    unident.temperature = Parameter {
        initial: 300.0,
        lower: 1.0,
        upper: 600.0,
    };
    assert!(matches!(
        fit_counts(&good, &c, &unident),
        Err(CountsError::Unidentifiable(_))
    ));
}

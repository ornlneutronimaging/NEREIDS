use std::sync::Arc;

use super::{FitRequest, IsotopeInput, PulseParams, RegionRequest, run_pixel_fit};
use ndarray::{Array2, Array3};
use nereids_endf::{resonance::ResonanceData, retrieval::EndfLibrary};

#[test]
fn gui_temperature_recovery() {
    let data: ResonanceData =
        serde_json::from_str(include_str!("../../tests/data/temperature/isotope.json")).unwrap();
    let cases: serde_json::Value =
        serde_json::from_str(include_str!("../../tests/data/temperature/counts.json")).unwrap();
    let mut errors = Vec::new();
    for case in cases.as_array().unwrap() {
        let array = |key: &str| -> Vec<f64> {
            case[key]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect()
        };
        let n = array("open").len();
        let mut request = FitRequest {
            time_edges_us: array("edges"),
            charge_ratio: 1.0,
            normalization_fitted: false,
            background_fitted: false,
            isotopes: vec![IsotopeInput {
                label: "Ta-181".into(),
                data: data.clone(),
                density: 0.0005,
            }],
            temperature_k: 300.0,
            fit_temperature: true,
            lattice: case["theta"].as_f64().map(|theta| {
                nereids_physics::lattice_doppler::PhononSpectrum::debye(theta, 256).unwrap()
            }),
            library: EndfLibrary::EndfB8_0,
            t0_us: 0.0,
            flight_path_m: 25.0,
            pulse: PulseParams {
                alpha0: 0.0,
                alpha1: case["alpha"].as_f64().unwrap(),
                beta0: 0.0,
                beta1: case["beta"].as_f64().unwrap(),
                r: case["r"].as_f64().unwrap(),
                fwhm_us: 0.0,
            },
            energy_span_ev: (1.0, 20.0),
            sample_counts: Arc::new(Array3::from_shape_vec((n, 1, 1), array("sample")).unwrap()),
            open_counts: Arc::new(Array3::from_shape_vec((n, 1, 1), array("open")).unwrap()),
            sample_first_hit: None,
            open_first_hit: None,
            excluded: Arc::new(Array2::from_elem((1, 1), false)),
            region: RegionRequest::Pixel { y: 0, x: 0 },
            binning: 1,
        };
        let fit = run_pixel_fit(&request).unwrap();
        let truth = case["true"].as_f64().unwrap();
        println!(
            "{}: true {truth:.0} K, recovered {:.6} K",
            case["label"], fit.temperature_k
        );
        assert!(fit.converged, "{}", case["label"]);
        assert!(fit.fit_temperature);
        assert_eq!(fit.thermodynamic_temperature, request.lattice.is_some());
        let sd = fit.temperature_sd_k.expect("fitted temperature covariance");
        assert!(sd.is_finite() && sd > 0.0);
        assert!((fit.densities[0] / 0.0005 - 1.0).abs() < 0.001);
        if !fit.temperature_k.is_finite() || (fit.temperature_k - truth).abs() >= 0.1 {
            errors.push(format!("{}: temperature error >= 0.1 K", case["label"]));
        }
        if truth == 100.0 {
            request.fit_temperature = false;
            let fixed = run_pixel_fit(&request).unwrap();
            assert_eq!(fixed.temperature_k, 300.0);
            assert!(!fixed.fit_temperature);
            assert_eq!(fixed.temperature_sd_k, None);
            assert!(fixed.temperature_text().contains("K (fixed)"));
        }
    }
    assert!(errors.is_empty(), "{}", errors.join("\n"));
}

use super::*;

pub(super) fn replay(data: &Dataset, isotopes: &Isotopes, map: &mut MapReport) {
    let pixel = predict_pixel(data, isotopes, map, 0, 0).unwrap();
    let checks = pixel.pixel_checks.unwrap();
    assert_eq!(checks.temperature, RetryStatus::Held);
    assert!(checks.bound_effects.is_empty());
    assert_eq!(checks.interior, [0]);
    let variance = match map.provenance.settings.path {
        FitPath::Counts => 1. / 800. + 1. / 1600.,
        FitPath::Transmission => 0.001875,
    };
    assert!((checks.conditional_covariance[0] - variance).abs() < 1e-11);
    let mut saved = checks.clone();
    let first = StartResult {
        level: 1,
        loss: 12.,
        status: "stationary".into(),
    };
    saved.temperature = RetryStatus::Attempted(TemperatureRetry {
        first,
        requested_k: 900.,
        effective_k: 700.,
        second: Err("iteration limit".into()),
        variance: Some(1.),
        replaced: false,
    });
    saved.bound_effects.push(BoundEffect {
        target: 0,
        term: "temperature".into(),
        reason: ReleaseFailure::Sensitive,
    });
    map.pixel_checks.insert(0, saved.clone());
    let report = predict_pixel(data, isotopes, map, 0, 0).unwrap();
    assert_eq!(report.pixel_checks.as_ref(), Some(&saved));
    map.pixel_checks.clear();
    assert!(
        predict_pixel(data, isotopes, map, 0, 0)
            .unwrap()
            .pixel_checks
            .is_none()
    );
    map.pixel_checks.insert(0, checks);
}

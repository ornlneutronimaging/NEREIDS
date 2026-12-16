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
    saved.shape = Some(vec![ShapeCheck {
        target: 0,
        lower: ShapeSide::Outside,
        upper: ShapeSide::Rise(6.),
    }]);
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
    let name = map.names[0].clone();
    let previous = map.estimates.get_mut(&name).unwrap().standard_error[(0, 0)];
    map.estimates.get_mut(&name).unwrap().standard_error[(0, 0)] = f64::NAN;
    let summary = map_error_summary(map);
    assert_eq!(summary.counts["temperature starts"]["failed"], 1);
    assert_eq!(summary.counts[&name]["upper side (large rise)"], 1);
    assert_eq!(summary.counts[&name]["sensitive to a limit"], 1);
    assert_eq!(summary.counts[&name]["without usable error"], 1);
    assert!(
        summary
            .lines
            .iter()
            .any(|s| s.contains("1 pixel, 0 with a usable error and 1 without one"))
    );
    let words = summary.lines.join(" ");
    assert!(words.contains("upper side") && words.contains("narrower than the error suggests"));
    assert_eq!(words.matches("was withheld").count(), 1);
    assert!(!words.contains("sensitive to a limit"));
    let effect = map.pixel_checks.get_mut(&0).unwrap();
    effect.shape.as_mut().unwrap()[0].lower = ShapeSide::Rise(2.);
    effect.bound_effects.push(BoundEffect {
        target: 0,
        term: "background coefficient 1".into(),
        reason: ReleaseFailure::Sensitive,
    });
    let both = map_error_summary(map);
    let words = both.lines.join(" ");
    assert_eq!(words.matches("was withheld").count(), 1);
    assert!(words.contains("wider than the error suggests"));
    assert_eq!(both.counts[&name]["withheld for temperature"], 1);
    assert_eq!(
        both.counts[&name]["withheld for background coefficient 1"],
        1
    );
    map.pixel_checks.insert(0, saved.clone());
    map.estimates.get_mut(&name).unwrap().standard_error[(0, 0)] = previous;
    let report = predict_pixel(data, isotopes, map, 0, 0).unwrap();
    assert_eq!(report.pixel_checks.as_ref(), Some(&saved));
    let notes = pixel_error_notes(&report);
    assert!(
        notes
            .iter()
            .any(|s| s.contains("upper side") && s.contains("does not mean the error is wrong"))
    );
    assert!(notes.iter().any(|s| s.contains("lower side")
        && s.contains("approximate: the likelihood is not symmetric over this range")));
    assert!(pixel_error_notes(&report)[0].contains("temperature limit"));
    map.pixel_checks.clear();
    assert_eq!(map_error_summary(map).counts[&name]["not evaluated"], 1);
    assert!(
        predict_pixel(data, isotopes, map, 0, 0)
            .unwrap()
            .pixel_checks
            .is_none()
    );
    map.pixel_checks.insert(0, checks);
}

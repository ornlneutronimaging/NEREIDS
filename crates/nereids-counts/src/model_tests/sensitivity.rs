use super::*;

pub(super) fn check_region_error() {
    let mut d = data(4);
    d.sample = vec![70, 80, 90, 80];
    let mut cfg = config();
    cfg.uniform_flux = true;
    let cal = calibration();
    let fitted = fit_counts(&d, &cal, &cfg).unwrap();
    let projection = fit_counts_for_projection(&d, &cal, &cfg, &FitControl::new(500)).unwrap();
    assert!(projection.sensitivity.is_none());
    cfg.keep_map_spectra = true;
    let batch = map_counts(
        &CountsCube {
            regions: vec![d.clone()],
        },
        &cal,
        &cfg,
        &|_, _| false,
    )
    .unwrap();
    let nominal = batch.fits[0].as_ref().unwrap();
    assert!(nominal.sensitivity.is_none() && !nominal.expected_sample.is_empty());
    assert_eq!(
        fitted.densities[0].to_bits(),
        nominal.densities[0].to_bits()
    );
    assert_eq!(fitted.covariance, nominal.covariance);
    let record = fitted.sensitivity.unwrap();
    assert!(record.short_spectrum && !record.conditional);
    assert_eq!((record.bins, record.interior, record.pairs), (4, 1, [3, 2]));
    assert!(
        record
            .cautions
            .iter()
            .any(|s| { s.contains("Short spectrum (4 bins)") && s.contains("79.67% to 93.47%") })
    );
    assert!(!record.software.is_empty() && record.method.contains("Bartlett"));
    assert!(record.excluded.is_empty());
    let target = &record.targets[0];
    close(target.robust_se.unwrap(), 1. / 48., 1e-9);
    close(
        target.effective_bins.unwrap(),
        720_f64.powi(2) / 129800.,
        1e-9,
    );
    assert!(record.targets[1].reason.as_ref().unwrap().contains("Fixed"));
    let one = fit_counts(&data(1), &cal, &cfg)
        .unwrap()
        .sensitivity
        .unwrap();
    assert!(
        one.targets[0]
            .reason
            .as_ref()
            .unwrap()
            .contains("two included")
    );
    cfg.groups[0].density.upper = 0.2;
    let active = fit_counts(&d, &cal, &cfg).unwrap().sensitivity.unwrap();
    assert!(
        active
            .cautions
            .iter()
            .any(|s| s.contains("Conditional") && s.contains("long spectra"))
    );
    assert!(active.conditional && active.targets[0].robust_se.is_none());
    assert!(active.targets[0].reason.as_ref().unwrap().contains("limit"));
}

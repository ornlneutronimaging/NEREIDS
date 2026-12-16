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
    assert_eq!(record.excluded.as_deref(), Some([].as_slice()));
    assert_eq!(record.lag_two_us, Some([2., 2.]));
    let mut gapped = data(70);
    gapped.open.fill(0);
    gapped.sample.fill(0);
    for (j, i) in [0, 1, 3, 4].into_iter().enumerate() {
        gapped.open[i] = 100;
        gapped.sample[i] = d.sample[j];
    }
    let estimate = |x: &CountsData| fit_counts(x, &cal, &cfg).unwrap().sensitivity.unwrap();
    let empty = estimate(&gapped);
    assert_eq!(
        (empty.bins, empty.pairs, empty.short_spectrum),
        (4, [2, 1], true)
    );
    gapped.excluded = Some(gapped.open.iter().map(|&v| v == 0).collect());
    assert_eq!(empty, estimate(&gapped));
    assert!(record.cautions.iter().any(|s| s.contains("low counts")));
    let mut sparse = data(70);
    sparse.open[..4].fill(10000);
    sparse.sample[..4].fill(8000);
    let concentrated = estimate(&sparse);
    assert_eq!(concentrated.bins, 70);
    assert!(concentrated.short_spectrum);
    assert!(!estimate(&data(70)).short_spectrum);
    let mut uneven = d.clone();
    uneven.bin_edges_us = vec![100., 101., 102., 104., 108.].into();
    assert_eq!(estimate(&uneven).lag_two_us, Some([2.5, 4.5]));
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
    assert!(active.cautions.iter().any(|s| s.contains("Conditional")));
    assert!(active.conditional && active.targets[0].robust_se.is_none());
    assert!(active.targets[0].reason.as_ref().unwrap().contains("limit"));
}

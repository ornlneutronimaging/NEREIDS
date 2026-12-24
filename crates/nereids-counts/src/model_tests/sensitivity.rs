use super::*;

pub(super) fn sensitivity_check() {
    crate::sensitivity::dense_check();
    let mut d = data(4);
    d.sample = vec![70, 80, 90, 80];
    let fit = fit_counts(&d, &calibration(), &config()).unwrap();
    let s = fit.sensitivity.unwrap();
    assert_eq!((s.bins, s.pairs), (4, [3, 2]));
    close(s.targets[0].robust_se.unwrap(), 1. / 48., 1e-9);
    assert!(s.targets[1].reason.is_some());
    d.excluded = Some(vec![false, true, false, false].into());
    let s = fit_counts(&d, &calibration(), &config())
        .unwrap()
        .sensitivity
        .unwrap();
    assert_eq!((s.bins, s.pairs), (3, [1, 1]));
    // With h = [1, 0, -1, 0] / 48, closing the gap would give 1/48.
    close(s.targets[0].robust_se.unwrap(), 2_f64.sqrt() / 48., 1e-9);
    d.excluded = None;
    d.open[2] = 0;
    d.sample[2] = 0;
    let s = fit_counts(&d, &calibration(), &config())
        .unwrap()
        .sensitivity
        .unwrap();
    assert_eq!((s.bins, s.pairs), (3, [1, 1]));
    d.open = vec![100, 0, 100, 100];
    let s = fit_counts(&d, &calibration(), &config())
        .unwrap()
        .sensitivity
        .unwrap();
    close(s.targets[0].robust_se.unwrap(), 0.15107725382716805, 1e-9);
    let s = fit_counts(&data(2), &calibration(), &config())
        .unwrap()
        .sensitivity
        .unwrap();
    assert!(s.targets[0].robust_se.is_none() && s.targets[0].reason.is_some());
}

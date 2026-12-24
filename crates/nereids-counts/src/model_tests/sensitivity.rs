use super::*;

pub(super) fn sensitivity_check() {
    crate::sensitivity::dense_check();
    let check = |d: &CountsData, c: &CountsConfig| {
        fit_counts(d, &calibration(), c)
            .unwrap()
            .sensitivity
            .unwrap()
    };
    let mut c = config();
    let mut d = data(4);
    d.sample = vec![70, 80, 90, 80];
    let s = check(&d, &c);
    assert!(
        s.targets[0].robust_se.is_none()
            && s.targets[0]
                .reason
                .as_ref()
                .unwrap()
                .contains("Fewer than 10")
    );
    assert!(s.targets[1].reason.is_some());
    assert!(check(&data(20), &c).targets[0].robust_se.is_none());

    // Five repeats clear the cutoff. Leverage is each pair’s share of all counts.
    d = data(20);
    d.sample = [70, 80, 90, 80].repeat(5);
    let s = check(&d, &c);
    close(
        s.targets[0].effective_bins.unwrap(),
        19.96918335901387,
        1e-9,
    );
    close(s.targets[0].robust_se.unwrap(), 0.00657911611178102, 1e-9);
    d.excluded = Some([false, true, false, false].repeat(5).into());
    let s = check(&d, &c);
    assert_eq!((s.bins, s.pairs), (15, [9, 9]));
    close(s.targets[0].robust_se.unwrap(), 0.008928993226488022, 1e-9);
    d.excluded = None;
    d.open = [100, 0, 100, 100].repeat(5);
    d.sample = [70, 80, 0, 80].repeat(5);
    close(
        check(&d, &c).targets[0].robust_se.unwrap(),
        0.06373291130164276,
        1e-9,
    );

    d.sample[1] = 0;
    let mut shape = vec![0.; 20];
    shape[1] = 1.;
    d.background[0] = Some(shape.into());
    let s = check(&d, &c);
    assert_eq!((s.bins, s.pairs), (20, [19, 18]));
    c.background_scales[0] = Parameter {
        initial: 0.,
        lower: 0.,
        upper: 5.,
    };
    let s = check(&d, &c);
    assert_eq!((s.bins, s.pairs), (19, [17, 17]));
}

use super::*;

pub(super) fn sensitivity_check() {
    crate::sensitivity::dense_check();
    zero_beam();
    opaque_floor();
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

    d = data(10);
    d.open = [110, 90].repeat(5);
    d.sample = [70, 90].repeat(5);
    let s = check(&d, &c);
    close(s.targets[0].effective_bins.unwrap(), 10., 1e-12);
    // Alternating scores ±(110/1000 − 70/800)/2 become ±1/80 after HC3.
    close(
        s.targets[0].robust_se.unwrap(),
        (10_f64 / 3.).sqrt() / 80.,
        1e-9,
    );
    d.open[0] += 1;
    let s = check(&d, &c);
    close(s.targets[0].effective_bins.unwrap(), 9.999972253, 1e-8);
    assert!(s.targets[0].robust_se.is_none());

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

fn opaque_floor() {
    let mut d = data(4);
    d.bin_edges_us = (0..=4).map(|i| 100. + 0.05 * f64::from(i)).collect();
    d.open = vec![40, 60, 40, 60];
    d.sample = vec![0, 0, 10, 10];
    d.exposure_ratio = 1.;
    d.background[0] = Some(vec![1.; 4].into());
    let mut c = config();
    c.uniform_flux = true;
    c.groups[0].density.initial = 0.015;
    let cal = calibration();
    let [a, b] = [3, 2].map(|i| cal.energy_scale.energy_ev(d.bin_edges_us[i]));
    // Two opaque bins followed by transmission of 1/2 and 1/4.
    let w = 100. * 2_f64.ln();
    c.background_scales[0] = Parameter {
        initial: 15.,
        lower: 0.,
        upper: 100.,
    };
    let material = Arc::make_mut(&mut c.groups[0].members[0].0);
    let xs = material.smooth.get_mut(&1).unwrap();
    xs.points = vec![
        (0.01, 2. * w),
        (a, 2. * w),
        (a + 1e-8, w),
        (b, w),
        (b + 1e-8, 74700.),
        (1000., 74700.),
    ];
    xs.boundaries = vec![6];
    for bg in [[0.; 5], [1., 0., 0., -1., 0.], [0., 0., 0., 1., 1e6]] {
        c.background = bg.map(Parameter::fixed);
        let f = fit_counts(&d, &cal, &c).unwrap();
        close(f.densities[0], 0.01, 1e-8);
        close(f.density_errors[0].unwrap(), 0.004164702, 1e-8);
        close(f.fitted_background[0].unwrap(), 20., 1e-4);
    }
    cancelled_signal();

    // A quarter count of beam can round away a subnormal transmission.
    let mut d = data(2);
    d.exposure_ratio = 1.;
    d.open[0] = 1;
    d.sample = vec![0, 50];
    d.background[0] = Some(vec![0.75, 0.].into());
    let mut c = config();
    c.groups[0].density.initial = 0.01;
    let xs = Arc::make_mut(&mut c.groups[0].members[0].0)
        .smooth
        .get_mut(&1)
        .unwrap();
    xs.points = vec![
        (0.01, w),
        (cal.energy_scale.energy_ev(101.), 74450.),
        (1000., 74450.),
    ];
    xs.boundaries = vec![3];
    xs.interp_codes = vec![1];
    assert!(matches!(
        fit_counts(&d, &cal, &c),
        Err(CountsError::NoProgress(_))
    ));

    // A tiny starting normalization still has a slope at half transmission.
    let mut d = data(1);
    d.exposure_ratio = 1.;
    d.sample[0] = 60;
    d.background[1] = Some(vec![10.].into());
    let mut c = config();
    c.groups[0].density = Parameter::fixed(2_f64.ln() / 2.);
    c.normalization[0] = Parameter {
        initial: f64::MIN_POSITIVE,
        lower: 0.,
        upper: 3.,
    };
    c.incident_flux = Some(vec![(90., 1e-16), (110., 1e-16)].into());
    let f = fit_counts(&d, &cal, &c).unwrap();
    close(f.expected_sample[0], 60., 1e-5);
    close(f.normalization[0], 1., 1e-6);

    // The weak bins can recover a thin pixel even from a start 100 times too dense.
    let mut d = data(9);
    d.exposure_ratio = 1.;
    d.open.fill(10_000);
    d.sample.fill(9802);
    d.sample[4] = 9;
    let mut c = config();
    c.groups[0].density.initial = 0.01;
    let xs = Arc::make_mut(&mut c.groups[0].members[0].0)
        .smooth
        .get_mut(&1)
        .unwrap();
    let edge = |t| cal.energy_scale.energy_ev(t);
    xs.points = vec![
        (0.01, 200.),
        (edge(105.), 70_000.),
        (edge(104.), 200.),
        (1000., 200.),
    ];
    xs.boundaries = vec![4];
    xs.interp_codes = vec![1];
    let direct = fit_counts(&d, &cal, &c).unwrap();
    let pixel = map_counts(&CountsCube { regions: vec![d] }, &cal, &c, &|_, _| false).unwrap();
    for f in [&direct, pixel.fits[0].as_ref().unwrap()] {
        close(f.densities[0], 0.000100180633, 1e-11);
        close(f.density_errors[0].unwrap(), 0.00000467959, 1e-11);
    }
}

fn cancelled_signal() {
    let mut d = data(24);
    d.exposure_ratio = 1.;
    d.sample[..12].fill(0);
    d.sample[12..].fill(55);
    let cal = calibration();
    let mut c = config();
    c.groups[0].density = Parameter::fixed(1.);
    let material = Arc::make_mut(&mut c.groups[0].members[0].0);
    let xs = material.smooth.get_mut(&1).unwrap();
    let edge = cal.energy_scale.energy_ev(d.bin_edges_us[12]);
    let depth = 2_f64.ln();
    xs.points = vec![(0.01, 0.), (edge, depth), (1000., depth)];
    xs.boundaries = vec![3];
    xs.interp_codes = vec![1];
    c.background[0] = Parameter::fixed(-(-depth).exp());
    c.normalization[0].upper = 3.;
    let f = fit_counts(&d, &cal, &c).unwrap();
    assert_eq!(f.expected_sample[..12], [0.; 12]);
    assert_eq!(f.normalization[0], 1.);
    assert_eq!(f.active_bounds[2], Some(ActiveBound::Lower));

    d.sample[12..].copy_from_slice(&[55, 45].repeat(6));
    c.normalization[0].lower = 0.1;
    assert!(matches!(
        fit_counts(&d, &cal, &c),
        Err(CountsError::NoProgress(_))
    ));
}

fn zero_beam() {
    let mut d = data(41);
    d.exposure_ratio = 1.;
    for (bins, open, sample) in [
        (0..10, 110, 72),
        (10..20, 45, 77),
        (20..30, 65, 67),
        (30..36, 64, 68),
        (36..40, 65, 69),
        (40..41, 0, 0),
    ] {
        d.open[bins.clone()].fill(open);
        d.sample[bins].fill(sample);
    }
    d.background = [0..10, 10..20].map(|range| {
        let mut shape = vec![0.; 41];
        shape[range].fill(1.);
        shape[40] = 1.;
        Some(shape.into())
    });
    let mut c = config();
    c.groups[0].density = Parameter::fixed(0.);
    c.normalization[0] = Parameter {
        initial: 1.,
        lower: 0.01,
        upper: 10.,
    };
    c.background_scales = [Parameter {
        initial: 1.,
        lower: 0.,
        upper: 100.,
    }; 2];
    let fit = |d: &CountsData, c: &CountsConfig| fit_counts(d, &calibration(), c).unwrap();
    let f = fit(&d, &c);
    close(f.covariance[2][2].unwrap().sqrt(), 0.03317619018, 1e-8);
    let s = f.sensitivity.unwrap();
    for i in [2, 10, 11] {
        let t = &s.targets[i];
        assert!(t.robust_se.is_none() && t.reason.as_ref().unwrap().contains("zero fitted beam"));
    }
    let norm = |d: &CountsData, c: &CountsConfig| {
        fit(d, c).sensitivity.unwrap().targets[2].robust_se.unwrap()
    };
    d.excluded = Some((0..41).map(|i| i == 40).collect());
    close(norm(&d, &c), 0.005946824, 1e-7);
    d.excluded = None;
    c.background_scales[0] = Parameter::fixed(20.);
    close(norm(&d, &c), 0.065887677, 1e-7);
}

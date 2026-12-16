use super::*;

pub(super) fn check() {
    use nereids_core::records::ShapeSide;
    let m = flat(1.);
    let groups = [vec![(&m, 1.)]];
    let mut cfg = TransmissionConfig::new(&groups, layout());
    cfg.layout.densities[0] = Parameter::density(2_f64.ln());
    let cube = TransmissionCube {
        rows: 1,
        columns: 1,
        times_us: &[400., 410., 420., 430.],
        bin_edges_us: None,
        incident_flux: None,
        transmission: &[0.5, 42., 0.5, 0.5],
        sigma: &[0.25, f64::INFINITY, 0.25, 0.25],
        excluded: None,
    };
    let map = map_transmission(
        &cube,
        &cfg,
        &Progress {
            cancel: &|_, _| false,
        },
    )
    .unwrap();
    let f = map.pixels[0].as_ref().unwrap();
    let check = &f.shape.as_ref().unwrap()[0];
    let s = 0.5 / 3_f64.sqrt();
    assert!((f.parameters[0].standard_error.unwrap() - s).abs() < 1e-12);
    for (probe, sign) in [(&check.lower, -1.), (&check.upper, 1.)] {
        let ShapeSide::Rise(r) = probe else { panic!() };
        let expected = 12. * (-2. * s * sign).exp_m1().powi(2);
        assert!((r - expected).abs() < 1e-10);
    }
    assert_eq!(check.lower.warning(), Some("large rise"));
    assert_eq!(check.upper.warning(), Some("small rise"));
    let mut checked = 0;
    visit_transmission_pixels_scaled(
        PixelAxis {
            times: cube.times_us,
            edges: None,
            flux: None,
            count: 2,
            global: &[false; 4],
        },
        &cfg,
        &Progress {
            cancel: &|_, _| false,
        },
        None,
        &FitControl::new(100),
        true,
        |i| {
            Ok((
                if i == 0 {
                    [0.25, 42., 0.5, 0.75]
                } else {
                    [0.5; 4]
                },
                [1.; 4],
                Some([i == 1, true, false, i == 1]),
            ))
        },
        |i, _, f| {
            let shape = f.unwrap().shape.unwrap();
            if i == 0 {
                let ShapeSide::Rise(r) = shape[0].upper else {
                    panic!()
                };
                let expected = 12. * (-2. * s).exp_m1().powi(2);
                assert!((r - expected).abs() < 1e-10);
            } else {
                assert_eq!(shape[0].upper, ShapeSide::MissingError);
            }
            checked += 1;
        },
    )
    .unwrap();
    assert_eq!(checked, 2);
}

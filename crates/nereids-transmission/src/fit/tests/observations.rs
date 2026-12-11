use super::*;

#[test]
fn excluded_times_and_bin_edges() {
    let m = flat(1.);
    let cfg = TransmissionConfig {
        groups: &[vec![(&m, 1.)]],
        layout: layout(),
    };
    let mut data = spectrum(&[0., 400., 410., 420.], &[0., 0.8, 0., 0.8], &[0.01; 4]);
    for edges in [None, Some(&[-1., 200., 405., 415., 425.][..])] {
        data.bin_edges_us = edges;
        data.excluded = None;
        assert!(matches!(
            fit_transmission(&data, &cfg),
            Err(TransmissionError::Model(ModelError::InvalidTimes))
        ));
        data.excluded = Some(&[true, false, true, false]);
        let fit = fit_transmission(&data, &cfg).unwrap();
        assert!((fit.parameters[0].value + 0.8_f64.ln()).abs() < 1e-10);
        assert!(fit.predicted[0].is_nan() && fit.predicted[2].is_nan());
    }
}

#[test]
fn infinite_sigma_per_pixel() {
    let m = flat(1.);
    let cfg = TransmissionConfig {
        groups: &[vec![(&m, 1.)]],
        layout: layout(),
    };
    let inf = f64::INFINITY;
    let cube = TransmissionCube {
        rows: 1,
        columns: 3,
        times_us: &[400., 410.],
        bin_edges_us: None,
        incident_flux: None,
        excluded: None,
        transmission: &[f64::NAN, 0.8, 0.6, 0., 0., 0.],
        sigma: &[inf, 0.1, 0.1, inf, inf, inf],
    };
    let map = map_transmission(
        &cube,
        &cfg,
        &Progress {
            cancel: &|_, _| false,
        },
    )
    .unwrap();
    for (i, transmission) in [0.8_f64, 0.6].into_iter().enumerate() {
        let fit = map.pixels[i].as_ref().unwrap();
        assert_eq!(fit.dropped_infinite_sigma, 1);
        assert!((fit.parameters[0].value + transmission.ln()).abs() < 1e-10);
    }
    assert!(matches!(
        map.pixels[2],
        Err(TransmissionError::InsufficientPoints { included: 0, .. })
    ));
}

#[test]
fn difference_failure_keeps_its_role() {
    let m = flat(1.);
    let mut cfg = TransmissionConfig {
        groups: &[vec![(&m, 1.)]],
        layout: layout(),
    };
    cfg.layout.time_zero_us = Free {
        start: 1.,
        lower: 1.,
        upper: 1_f64.next_up(),
    };
    let data = spectrum(&[400., 410.], &[0.9; 2], &[0.1; 2]);
    assert!(matches!(
        fit_transmission(&data, &cfg),
        Err(TransmissionError::Model(ModelError::DifferenceStep(
            Role::TimeZero
        )))
    ));
}

#[test]
fn unidentified_exponent_keeps_initial_value() {
    let m = flat(1.);
    let mut cfg = TransmissionConfig {
        groups: &[vec![(&m, 1.)]],
        layout: layout(),
    };
    cfg.layout.background[4] = Free {
        start: 3.,
        lower: 0.,
        upper: 8.,
    };
    let y = [(-0.1_f64).exp(); 3];
    let data = spectrum(&[400., 410., 420.], &y, &[0.1; 3]);
    let fit = fit_transmission(&data, &cfg).unwrap();
    let exponent = fit
        .parameters
        .iter()
        .find(|p| p.role == Role::Background(4))
        .unwrap();
    assert_eq!(fit.undetermined, [Role::Background(4)]);
    assert_eq!(exponent.value, 3.);
    assert_eq!(exponent.standard_error, None);
    assert_eq!(fit.iterations, 0);
    assert_eq!(fit.degrees_of_freedom, 1);
    assert_eq!(fit.covariance.len(), 1);
}

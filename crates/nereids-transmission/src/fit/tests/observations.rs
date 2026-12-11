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

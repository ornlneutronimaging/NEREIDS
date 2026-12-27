use super::*;

pub(super) fn point_response() {
    let mut l = layout();
    let free = Free {
        start: 0.05,
        lower: 0.,
        upper: 1.,
    };
    l.normalization.coefficients[1] = free;
    l.background[1] = free;
    l.instrument = Instrument::Gaussian([Fixed(12.), Fixed(0.), Fixed(0.)]);
    let m = material(vec![(1., 1.), (20., 20.)]);
    let model = TransmissionModel::new(&times(&[10.]), &[vec![(&m, 1.)]], l).unwrap();
    let p = [0.1, 0.05, 0.05];
    let mut actual = model.predict(&p).unwrap();
    actual.extend(model.jacobian(&p).unwrap());
    let mut expected = [0.; 4];
    // At 10 eV the nonrelativistic velocity approximation costs less than 0.02 ppm.
    let flight = 25e6 / (2. * 10. * 1.602176634e-19_f64 / 1.6749275e-27).sqrt();
    let width = 12. * 20. / flight;
    for i in 0..8192 {
        let z = (i as f64 + 0.5) / 512. - 8.;
        let e = 10. + width * z;
        let w = (-z * z).exp() / (512. * std::f64::consts::PI.sqrt());
        let t = (-0.1 * e).exp();
        let log = (e / 8.).ln();
        let direct = (1. + 0.05 * log) * t;
        expected[0] += w * (direct + 0.05 / e.sqrt());
        expected[1] -= w * e * direct;
        expected[2] += w * log * t;
        expected[3] += w / e.sqrt();
    }
    for (x, y) in actual.iter().zip(expected) {
        assert!((x - y).abs() < 1e-6, "{x} vs {y}");
    }
}

pub(super) fn stop_shared_spectrum() {
    use crate::fit::{
        Progress, TransmissionConfig, TransmissionCube, map_transmission_with_control,
    };
    use nereids_core::solver::FitControl;
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    let collector = std::thread::current().id();
    let polls = AtomicUsize::new(0);
    let (tx, rx) = std::sync::mpsc::channel();
    let (sent, received) = std::sync::mpsc::channel();
    let received = std::sync::Mutex::new(received);
    let timeout = std::time::Duration::from_secs(1);
    let control = FitControl {
        threads: Some(2),
        stop: &|| {
            if std::thread::current().id() != collector && SPECTRUM_BUILDS.get() > 0 {
                if polls.load(Relaxed) == 0 {
                    tx.send(()).unwrap();
                    received.lock().unwrap().recv_timeout(timeout).unwrap();
                }
                polls.fetch_add(1, Relaxed);
            }
            false
        },
        ..FitControl::new(10)
    };
    if control.pixel_workers(2) < 2 {
        return;
    }
    // The first pixel is empty. Cancel only once the second is building a shared spectrum.
    let m = material(vec![(0.1, 1.), (100., 1.)]);
    let n = 64;
    let mut sigma = vec![0.1; 2 * n];
    sigma[..n].fill(f64::INFINITY);
    let cube = TransmissionCube {
        rows: 1,
        columns: 2,
        times_us: &(0..n).map(|i| 400. + 0.01 * i as f64).collect::<Vec<_>>(),
        bin_edges_us: None,
        incident_flux: None,
        transmission: &vec![0.8; 2 * n],
        sigma: &sigma,
        excluded: None,
    };
    let progress = Progress {
        cancel: &|i, _| {
            if i == 0 {
                return false;
            }
            rx.recv_timeout(timeout).unwrap();
            crate::fixture::CANCEL_SENT.set(Some(sent.clone()));
            true
        },
    };
    let result = map_transmission_with_control(
        &cube,
        &TransmissionConfig::new(&[vec![(&m, 1.)]], layout()),
        &progress,
        None,
        &control,
    )
    .unwrap();
    assert!(!result.complete);
    assert!((1..n).contains(&polls.load(Relaxed)));
}

use super::projection::Projection;
use super::score::Terms;
use super::*;

pub(super) fn check() {
    use Role::*;
    let p = Parameter {
        initial: 0.,
        lower: -1.,
        upper: 1.,
    };
    let l = Layout::new(&[p; 3], 1, &[Pixel, Pixel, Shared]).unwrap();
    for e in [1e-8, 1e-12] {
        let mut t = Terms::zero(3);
        for i in 1..=4 {
            let a = f64::from(i == 1) - i as f64 / 15.;
            let b = f64::from(i == 2) - 2. * i as f64 / 15.;
            t.rows.push(vec![a, a + e * b, b, 1.]);
        }
        let mut proj = Projection::new(1);
        proj.extend(&l, &t, vec![None; 2]).unwrap();
        assert_eq!(proj.local[0].missing, [false; 2]);
        assert!(proj.shared(&l, &[0]).is_err());
    }
    let l = Layout::new(&[p; 3], 1, &[Pixel; 3]).unwrap();
    for unit in [1., 1e-18, 1e18] {
        let mut t = Terms::zero(3);
        t.rows = (1..=4)
            .map(|i| vec![i as f64, unit * 2_f64.powi(1 - i), 2. * i as f64, 1.])
            .collect();
        let mut proj = Projection::new(0);
        proj.extend(&l, &t, vec![None; 3]).unwrap();
        assert_eq!(proj.local[0].missing, [true, false, true]);
        let var = 1. / (85. / 64. - (3.25_f64).powi(2) / 30.);
        assert!((proj.local[0].cov[1][1] * unit * unit - var).abs() < 1e-12);
    }
    let l = Layout::new(&[p; 3], 1, &[Pixel, Shared, Shared]).unwrap();
    let mut t = Terms::zero(3);
    t.rows = vec![vec![1., 1e13, 1e-13, 0.], vec![0., 5., 5e-26, 0.]];
    let mut proj = Projection::new(2);
    for _ in 0..4096 {
        proj.extend(&l, &t, vec![None]).unwrap();
    }
    let f = proj.shared(&l, &[0]).unwrap();
    assert!((f.covariance()[0][0] * 4096. * 25. - 1.).abs() < 1e-12);
    assert!(proj.shared(&l, &[0, 1]).is_err());

    let unbounded = Parameter {
        upper: f64::INFINITY,
        ..p
    };
    let l = Layout::new(&[unbounded], 1, &[Pixel]).unwrap();
    let mut t = Terms::zero(1);
    t.rows = vec![vec![0.25, 0.]];
    let x = vec![vec![0.]];
    let evidence = l.unresolved(&x, std::slice::from_ref(&t)).unwrap();
    let local = &evidence.local[0];
    assert_eq!(local.minimum_false_error, [Some(0.5 / f64::EPSILON)]);
    assert_eq!(local.certificate_ratio, Some(8. * f64::EPSILON));
    for (s, weak) in [(2.5, false), (2.51, true), (0., true)] {
        t.sensitivity = vec![s];
        assert_eq!(
            !l.unresolved(&x, std::slice::from_ref(&t))
                .unwrap()
                .terms
                .is_empty(),
            weak
        );
    }
    for role in [Pixel, Shared] {
        let l = Layout::new(&[p; 2], 0, &[role; 2]).unwrap();
        let mut t = Terms::zero(2);
        for (r, n) in [(20., 2), (1e5, 0)] {
            t.rows = vec![vec![1e16, 1e16, 0.], vec![0., r, 0.]];
            assert_eq!(
                l.unresolved(&vec![vec![0.; 2]], std::slice::from_ref(&t))
                    .unwrap()
                    .terms
                    .len(),
                n
            );
        }
    }
    let l = Layout::new(&[p; 2], 1, &[Pixel; 2]).unwrap();
    let mut t = Terms::zero(2);
    t.rows = vec![vec![1., 1., 10.]];
    assert_eq!(
        l.unresolved(&vec![vec![0.; 2]], &[t]).unwrap().terms,
        [(Some(0), 0), (Some(0), 1)]
    );
}

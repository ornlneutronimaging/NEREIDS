use super::*;

fn close(actual: f64, reference: f64, tolerance: f64) {
    assert!(
        (actual - reference).abs() <= tolerance,
        "{actual} vs {reference}"
    );
}

#[test]
fn partition_and_polynomial_reproduction() {
    let grid = FlightTimeGrid::new(&[1.0, 2.0, 4.0, 7.0], 5, 0.0, 0.0).unwrap();
    let spline = BeamSpline::new(grid.cell_boundaries()).unwrap();
    let linear = [1.0, 4.0 / 3.0, 7.0 / 3.0, 13.0 / 3.0, 6.0, 7.0];
    let cubic = [1.0, 2.0, 8.0, 56.0, 196.0, 343.0];
    for &u in grid.nodes().iter().chain(grid.cell_boundaries()) {
        let (first, basis) = spline.basis(u).unwrap();
        assert!(!basis.is_empty() && basis.len() <= 4 && first + basis.len() <= 6);
        assert!(basis.iter().all(|&v| v > 0.0));
        close(basis.iter().sum(), 1.0, 5e-16);
        close(spline.ln_phi(&linear, u).unwrap(), u, 3e-15);
        close(spline.ln_phi(&cubic, u).unwrap(), u.powi(3), 2e-13);
    }
    assert_eq!(spline.basis(1.0).unwrap(), (0, vec![1.0]));
    assert_eq!(spline.basis(7.0).unwrap(), (5, vec![1.0]));
}

#[test]
fn geometric_knot_spacing_and_flux() {
    let grid = FlightTimeGrid::new(&[2.0, 4.0, 8.0], 3, 1.0, 8.0).unwrap();
    let spline = BeamSpline::log_uniform(&grid, 3).unwrap();
    assert_eq!(spline.coefficient_count(), 7);
    let linear = [
        1.0,
        4.0 / 3.0,
        7.0 / 3.0,
        14.0 / 3.0,
        28.0 / 3.0,
        40.0 / 3.0,
        16.0,
    ];
    let nodes = [1.0, 1.5, 2.0, 3.0, 4.0, 7.0, 8.0, 12.0, 16.0];
    for (&u, flux) in nodes.iter().zip(spline.phi(&linear, &nodes).unwrap()) {
        close(spline.ln_phi(&linear, u).unwrap(), u, 6e-15);
        close(flux / u.exp(), 1.0, 7e-15);
    }
    assert_eq!(
        BeamSpline::log_uniform(&grid, 0)
            .unwrap()
            .coefficient_count(),
        4
    );
}

#[test]
fn scipy_nonuniform_basis() {
    let spline = BeamSpline::new(&[1.0, 1.25, 2.75, 3.0, 7.25, 9.0]).unwrap();
    let coefficients = [-0.75, 1.25, 0.4, -1.0, 2.0, -0.5, 1.5, 0.25];
    let reference: Vec<Vec<f64>> = include_str!("scipy_basis.csv")
        .lines()
        .skip(1)
        .map(|line| line.split(',').map(|s| s.parse().unwrap()).collect())
        .collect();
    let nodes: Vec<_> = reference.iter().map(|r| r[0]).collect();
    assert_eq!(nodes.len(), 20);
    let design = spline.design(&nodes).unwrap();
    for (&u, (r, row)) in nodes.iter().zip(reference.iter().zip(design)) {
        let expected = &r[2..];
        assert_eq!(row.len(), expected.len());
        let start = expected.iter().position(|&v| v > 0.0).unwrap();
        let end = expected.iter().rposition(|&v| v > 0.0).unwrap();
        let (first, values) = spline.basis(u).unwrap();
        assert_eq!((first, first + values.len() - 1), (start, end));
        for (v, &b) in values.iter().zip(&expected[start..=end]) {
            close(*v, b, 5e-15);
        }
        for (&v, &b) in row.iter().zip(expected) {
            close(v, b, 5e-15);
        }
        close(spline.ln_phi(&coefficients, u).unwrap(), r[1], 5e-15);
    }
}

#[test]
fn spline_domains() {
    use SplineError::*;
    for (knots, error) in [
        (&[1.0][..], TooFewKnots),
        (&[1.0, f64::INFINITY], NonFiniteKnot),
        (&[1.0, f64::NAN], NonFiniteKnot),
        (&[1.0, 1.0], NonIncreasingKnots),
        (&[2.0, 1.0], NonIncreasingKnots),
    ] {
        assert_eq!(BeamSpline::new(knots).unwrap_err(), error);
    }
    let grid = FlightTimeGrid::new(&[1.0, 2.0], 1, 0.0, 0.0).unwrap();
    assert_eq!(
        BeamSpline::log_uniform(&grid, usize::MAX).unwrap_err(),
        UnrepresentableSpline
    );
    let spline = BeamSpline::new(&[1.0, 2.0]).unwrap();
    for u in [0.9, 2.1, f64::NAN, f64::INFINITY] {
        assert_eq!(spline.basis(u), Err(NodeOutsideRange));
        assert_eq!(spline.design(&[u]), Err(NodeOutsideRange));
        assert_eq!(spline.phi(&[0.0; 4], &[u]), Err(NodeOutsideRange));
    }
    assert_eq!(spline.ln_phi(&[1.0; 3], 1.5), Err(TooFewCoefficients));
    assert_eq!(spline.phi(&[], &[]), Err(TooFewCoefficients));
    assert_eq!(
        spline.ln_phi(&[f64::NAN; 4], 1.5),
        Err(NonFiniteCoefficient)
    );
    for value in [-1000.0, 1000.0] {
        assert_eq!(spline.phi(&[value; 4], &[1.5]), Err(FluxOutOfRange));
    }
}

#[test]
fn nonfinite_log_flux() {
    let spline = BeamSpline::new(&[1.0, 1.25, 2.75, 3.0, 7.25, 9.0]).unwrap();
    for value in [f64::MAX, -f64::MAX] {
        let expected = Err(SplineError::NonFiniteLogFlux);
        assert_eq!(spline.ln_phi(&[value; 8], 1.032), expected);
        assert_eq!(
            spline.phi(&[value; 8], &[1.032]),
            Err(SplineError::NonFiniteLogFlux)
        );
    }
}

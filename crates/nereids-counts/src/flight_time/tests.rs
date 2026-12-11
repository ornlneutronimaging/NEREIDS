use super::*;

#[test]
fn composite_polynomial_moments() {
    let edges = [2.0, 2.5, 3.5, 4.25];
    let expected = [1.125, 1.5, 2.0, 2.5, 3.5, 4.25, 5.0, 5.75, 5.875];
    let length = 4.75;
    for m in 1..=6 {
        let grid = FlightTimeGrid::new(&edges, m, 0.875, 1.625).unwrap();
        assert_eq!(grid.cell_boundaries(), expected);
        assert_eq!(grid.nodes().len(), m * (expected.len() - 1));
        assert_eq!(grid.weights().len(), grid.nodes().len());
        for degree in 0..(2 * m) {
            let exact = length / (degree + 1) as f64;
            let total: f64 = grid
                .nodes()
                .iter()
                .zip(grid.weights())
                .map(|(&u, &w)| w * ((u - expected[0]) / length).powi(degree as i32))
                .sum();
            assert!(
                (total - exact).abs() < 2e-14,
                "{m}, {degree}: {total} vs {exact}"
            );
            for ((cell, nodes), weights) in expected
                .windows(2)
                .zip(grid.nodes().chunks(m))
                .zip(grid.weights().chunks(m))
            {
                let width = cell[1] - cell[0];
                let integral: f64 = nodes
                    .iter()
                    .zip(weights)
                    .map(|(&u, &w)| {
                        assert!(u > cell[0] && u < cell[1] && w > 0.0);
                        w * ((u - cell[0]) / width).powi(degree as i32)
                    })
                    .sum();
                assert!((integral - width / (degree + 1) as f64).abs() < 2e-14);
            }
        }
    }
}

#[test]
fn grid_domains() {
    use GridError::*;
    for (edges, n, below, above, error) in [
        (&[1.0][..], 1, 0.0, 0.0, TooFewEdges),
        (&[1.0, f64::NAN], 1, 0.0, 0.0, NonFiniteEdge),
        (&[2.0, 2.0], 1, 0.0, 0.0, NonIncreasingEdges),
        (&[2.0, 1.0], 1, 0.0, 0.0, NonIncreasingEdges),
        (&[1.0, 2.0], 1, 1.0, 0.0, NonPositiveTime),
        (&[0.0, 2.0], 1, 0.0, 0.0, NonPositiveTime),
        (&[1.0, 2.0], 0, 0.0, 0.0, ZeroNodes),
        (&[1.0, 2.0], 1, -1.0, 0.0, InvalidMargin),
        (&[1.0, 2.0], 1, 0.0, f64::NAN, InvalidMargin),
        (&[1.0, 2.0], 1, f64::INFINITY, 0.0, InvalidMargin),
        (&[1.0, f64::MAX], 1, 0.0, f64::MAX, UnrepresentableGrid),
        (&[1.0, 1.0_f64.next_up()], 1, 0.0, 0.0, UnrepresentableGrid),
        (&[1.0, 2.0], usize::MAX, 0.0, 0.0, UnrepresentableGrid),
    ] {
        assert_eq!(
            FlightTimeGrid::new(edges, n, below, above).unwrap_err(),
            error
        );
    }
}

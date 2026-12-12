use super::*;

#[test]
fn test_tof_to_energy_with_delay() {
    let params = BeamlineParams {
        flight_path_m: 25.,
        delay_us: 10.,
    };
    let energies = tof_edges_to_energy_centers(&[100., 200., 300.], &params).unwrap();
    for (energy, expected) in
        energies
            .iter()
            .zip([56.71698772830145, 166.67849454847772])
    {
        assert!((energy - expected).abs() < 1e-10);
    }
}

#[test]
fn test_energy_at_time_midpoint() {
    let params = BeamlineParams {
        flight_path_m: 25.0,
        delay_us: 0.0,
    };
    let tof_edges = vec![100.0, 200.0, 300.0, 400.0];
    let centers = tof_edges_to_energy_centers(&tof_edges, &params).unwrap();
    assert_eq!(centers.len(), 3);
    for (energy, expected) in
        centers
            .iter()
            .zip([26.66855912775643, 52.270375890402605, 145.19548858445168])
    {
        assert!((energy - expected).abs() < 1e-10);
    }
}

#[test]
fn test_linspace_tof_edges() {
    let edges = linspace_tof_edges(100.0, 200.0, 5).unwrap();
    assert_eq!(edges.len(), 6);
    assert!((edges[0] - 100.0).abs() < 1e-10);
    assert!((edges[5] - 200.0).abs() < 1e-10);
    assert!((edges[1] - 120.0).abs() < 1e-10);
}

#[test]
fn test_invalid_time_grid() {
    for (name, min, max, bins) in [
        ("infinite minimum", f64::INFINITY, 200., 10),
        ("infinite maximum", 100., f64::INFINITY, 10),
        ("negative infinite minimum", f64::NEG_INFINITY, 200., 10),
        ("NaN minimum", f64::NAN, 200., 10),
        ("NaN maximum", 100., f64::NAN, 10),
        ("zero bins", 100., 200., 0),
        ("decreasing endpoints", 200., 100., 10),
        ("equal endpoints", 100., 100., 10),
        ("negative minimum", -10., 200., 10),
    ] {
        assert!(linspace_tof_edges(min, max, bins).is_err(), "{name}");
    }
}

#[test]
fn test_invalid_energy_conversion() {
    let valid = &[100., 200., 300.][..];
    for (name, edges, flight_path_m, delay_us) in [
        ("single edge", &[100.][..], 25., 0.),
        ("NaN flight path", valid, f64::NAN, 0.),
        ("infinite flight path", valid, f64::INFINITY, 0.),
        ("NaN delay", valid, 25., f64::NAN),
        ("NaN edge", &[100., f64::NAN, 300.], 25., 0.),
        ("infinite edge", &[100., f64::INFINITY, 300.], 25., 0.),
        (
            "negative infinite edge",
            &[f64::NEG_INFINITY, 200., 300.],
            25.,
            0.,
        ),
    ] {
        let params = BeamlineParams {
            flight_path_m,
            delay_us,
        };
        assert!(tof_edges_to_energy_centers(edges, &params).is_err(), "{name}");
    }
}

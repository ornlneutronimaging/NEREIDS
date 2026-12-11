use super::*;

#[test]
fn test_tof_to_energy_with_delay() {
    let params = BeamlineParams {
        flight_path_m: 25.,
        delay_us: 10.,
    };
    let energies = tof_edges_to_energy(&[100., 200., 300.], &params).unwrap();
    for (energy, expected) in
        energies
            .iter()
            .zip([38.8454041991696, 90.49580313435354, 403.3208016234768])
    {
        assert!((energy - expected).abs() < 1e-10);
    }
}

#[test]
fn test_energy_centers_geometric_mean() {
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
            .zip([27.224154109584692, 54.448308219169384, 163.34492465750816])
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
fn test_insufficient_edges() {
    let params = BeamlineParams::default();
    let result = tof_edges_to_energy(&[100.0], &params);
    assert!(result.is_err());
}

#[test]
fn test_linspace_tof_edges_rejects_inf() {
    let result = linspace_tof_edges(f64::INFINITY, 200.0, 10);
    assert!(result.is_err(), "should reject Inf tof_min");

    let result = linspace_tof_edges(100.0, f64::INFINITY, 10);
    assert!(result.is_err(), "should reject Inf tof_max");

    let result = linspace_tof_edges(f64::NEG_INFINITY, 200.0, 10);
    assert!(result.is_err(), "should reject -Inf tof_min");
}

#[test]
fn test_linspace_tof_edges_rejects_nan() {
    let result = linspace_tof_edges(f64::NAN, 200.0, 10);
    assert!(result.is_err(), "should reject NaN tof_min");

    let result = linspace_tof_edges(100.0, f64::NAN, 10);
    assert!(result.is_err(), "should reject NaN tof_max");
}

#[test]
fn test_tof_edges_to_energy_rejects_nan_flight_path() {
    let tof_edges = vec![100.0, 200.0, 300.0];

    let params_nan = BeamlineParams {
        flight_path_m: f64::NAN,
        delay_us: 0.0,
    };
    assert!(
        tof_edges_to_energy(&tof_edges, &params_nan).is_err(),
        "should reject NaN flight path"
    );

    let params_inf = BeamlineParams {
        flight_path_m: f64::INFINITY,
        delay_us: 0.0,
    };
    assert!(
        tof_edges_to_energy(&tof_edges, &params_inf).is_err(),
        "should reject Inf flight path"
    );

    let params_nan_delay = BeamlineParams {
        flight_path_m: 25.0,
        delay_us: f64::NAN,
    };
    assert!(
        tof_edges_to_energy(&tof_edges, &params_nan_delay).is_err(),
        "should reject NaN delay"
    );
}

#[test]
fn test_tof_edges_to_energy_rejects_nan_inf_edges() {
    let params = BeamlineParams {
        flight_path_m: 25.0,
        delay_us: 0.0,
    };

    let nan_edges = vec![100.0, f64::NAN, 300.0];
    assert!(
        tof_edges_to_energy(&nan_edges, &params).is_err(),
        "should reject NaN in TOF edges"
    );

    let inf_edges = vec![100.0, f64::INFINITY, 300.0];
    assert!(
        tof_edges_to_energy(&inf_edges, &params).is_err(),
        "should reject Inf in TOF edges"
    );

    let neg_inf_edges = vec![f64::NEG_INFINITY, 200.0, 300.0];
    assert!(
        tof_edges_to_energy(&neg_inf_edges, &params).is_err(),
        "should reject -Inf in TOF edges"
    );
}

#[test]
fn test_linspace_tof_edges_rejects_zero_bins() {
    let result = linspace_tof_edges(100.0, 200.0, 0);
    assert!(result.is_err(), "should reject n_bins == 0");
}

#[test]
fn test_linspace_tof_edges_rejects_reversed_range() {
    let result = linspace_tof_edges(200.0, 100.0, 10);
    assert!(result.is_err(), "should reject tof_max <= tof_min");

    let result = linspace_tof_edges(100.0, 100.0, 10);
    assert!(result.is_err(), "should reject tof_max == tof_min");
}

#[test]
fn test_linspace_tof_edges_rejects_negative() {
    let result = linspace_tof_edges(-10.0, 200.0, 10);
    assert!(result.is_err(), "should reject negative tof_min");
}

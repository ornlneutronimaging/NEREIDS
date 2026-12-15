use super::*;

pub(super) fn material(points: Vec<(f64, f64)>) -> ResonanceData {
    let n = points.len();
    ResonanceData {
        evaluation: Default::default(),
        isotope: Isotope::new(26, 56).unwrap(),
        za: 26056,
        awr: 55.419792158976,
        ranges: Vec::new(),
        smooth: [(
            1,
            Tab1 {
                boundaries: vec![n],
                interp_codes: vec![2],
                points,
            },
        )]
        .into_iter()
        .collect(),
    }
}

pub(super) fn layout() -> Layout {
    Layout {
        density_scales: vec![],
        densities: vec![Parameter::density(1.0)],
        temperature_k: Fixed(0.0),
        normalization: Normalization {
            reference_ev: 8.0,
            coefficients: [Fixed(1.0), Fixed(0.0), Fixed(0.0)],
        },
        background: [Fixed(0.0); 5],
        time_zero_us: Fixed(0.),
        path_m: Fixed(25.),
        instrument: Instrument::Gaussian([Fixed(0.0); 3]),
    }
}

pub(super) fn times(e: &[f64]) -> Vec<f64> {
    e.iter()
        .map(|&e| EnergyScale::nominal(25.).tof_us(e))
        .collect()
}

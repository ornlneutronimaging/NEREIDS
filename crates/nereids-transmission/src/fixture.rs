use crate::{
    Instrument, Layout, Normalization,
    Parameter::{self, Fixed},
};
use nereids_core::types::Isotope;
use nereids_endf::resonance::{ResonanceData, Tab1};

pub(crate) fn iron(awr: f64, points: Vec<(f64, f64)>) -> ResonanceData {
    ResonanceData {
        evaluation: Default::default(),
        isotope: Isotope::new(26, 56).unwrap(),
        za: 26056,
        awr,
        ranges: vec![],
        smooth: [(
            1,
            Tab1 {
                boundaries: vec![points.len()],
                interp_codes: vec![2],
                points,
            },
        )]
        .into_iter()
        .collect(),
    }
}

pub(crate) fn layout(density: f64, reference_ev: f64) -> Layout {
    Layout {
        density_scales: vec![],
        densities: vec![Parameter::density(density)],
        temperature_k: Fixed(0.),
        normalization: Normalization {
            reference_ev,
            coefficients: [Fixed(1.), Fixed(0.), Fixed(0.)],
        },
        background: [Fixed(0.); 5],
        time_zero_us: Fixed(0.),
        path_m: Fixed(25.),
        instrument: Instrument::Gaussian([Fixed(0.); 3]),
    }
}

thread_local! {
    pub(crate) static CANCEL_SENT: std::cell::Cell<Option<std::sync::mpsc::Sender<()>>> =
        const { std::cell::Cell::new(None) };
}

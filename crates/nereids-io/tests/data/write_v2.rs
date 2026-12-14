use nereids_io::project::{ProjectSnapshot, save_project, settings::*};

fn main() {
    let mut source = ProjectSnapshot::default();
    let density = FitParameter::Free {
        start: 0.2,
        lower: Some(0.),
        upper: Some(1.),
    };
    source.transmission.spectrum.groups.push(FitGroup {
        name: "Fe".into(),
        members: vec![(26, 54, 0.25), (26, 56, 0.75)],
        density,
    });
    source.transmission.spectrum.reference_ev = Some(4.);
    source.transmission.instrument = Some(TransmissionInstrument::Gaussian([
        FitParameter::Fixed(1.5),
        FitParameter::Fixed(0.03),
        FitParameter::Fixed(0.),
    ]));
    source.counts.spectrum.temperature = FitParameter::Fixed(315.);
    source.counts.spectrum.excluded = vec![false, true];
    source.counts.beam_shape = Some(nereids_core::types::BeamShape {
        knots_us: vec![1., 7.],
        coefficients: vec![1., 2., 2., 1.],
    });
    source.measured_edges_us = Some(vec![1., 3., 7.]);
    source.calibration = Some(SavedCalibration {
        time_zero_us: 2.,
        flight_path_m: 25.,
        resolution_path_m: 25.,
        resolution: SavedResolution::Gaussian {
            widths: [1., 0., 0.],
        },
        roles: vec!["TimeZero".into()],
        values: vec![2.],
        bounds: vec![None],
        covariance: vec![vec![Some(0.125)]],
    });
    save_project(std::path::Path::new("target/project-schema-v2.h5"), &source).unwrap();
}

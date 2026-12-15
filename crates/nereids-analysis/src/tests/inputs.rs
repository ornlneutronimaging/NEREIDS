use super::*;

pub(super) fn with_path(d: &Dataset, settings: &FitSettings) -> Dataset {
    let mut supplied = d.clone();
    if settings.path == FitPath::Transmission {
        let Measurement::Counts {
            sample, open_beam, ..
        } = &d.measurement
        else {
            unreachable!()
        };
        let values = ndarray::Zip::from(sample.view())
            .and(open_beam.view())
            .map_collect(|&s, &o| if o == 0. { 0. } else { s / o });
        let sigma = ndarray::Zip::from(sample.view())
            .and(open_beam.view())
            .and(&values)
            .map_collect(|&s, &o, &t| {
                if o == 0. {
                    f64::INFINITY
                } else {
                    ((1. / o).powi(2) * (s + t * t * o)).sqrt()
                }
            });
        supplied.measurement = Measurement::Transmission {
            values: values.into(),
            uncertainty: Uncertainty::Supplied(sigma.into()),
        };
    }
    supplied
}

pub(super) fn wrong_estimator(
    pair: &Dataset,
    supplied: &Dataset,
    isotopes: &Isotopes,
    t: &FitSettings,
    c: &FitSettings,
) {
    let pixel = Selection::Pixel(0, 0);
    let mask = Array2::from_elem((1, 1), true);
    let progress = |_, _, _| false;
    for (data, config, expected) in [
        (pair, t, "counts likelihood"),
        (supplied, c, "transmission fit"),
    ] {
        for error in [
            predict_bins(data, &pixel, isotopes, config, None, &[], 0).unwrap_err(),
            fit(data, &pixel, isotopes, config, None, &progress).unwrap_err(),
            calibrate(data, &pixel, isotopes, config, None, &progress).unwrap_err(),
            map(data, &mask, isotopes, config, None, &progress).unwrap_err(),
        ] {
            assert!(error.to_string().contains(expected), "{error}");
        }
    }
}

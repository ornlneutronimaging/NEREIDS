use super::*;

pub(super) fn fit(gui: &mut Gui) {
    let fit = gui.state_mut().state.pixel_fit_result.as_mut().unwrap();
    let f = std::sync::Arc::make_mut(fit.report.as_mut().unwrap());
    f.counts = None;
    f.statistic = nereids_analysis::Statistic::Deviance(16.);
    f.degrees_of_freedom = 8;
    f.errors_scaled_by_residual_variance = false;
    gui.run_steps(2);
    gui.get_by_label_contains(
        "deviance 16 · 8 degrees of freedom · No reference (counts spectra unavailable)",
    );
    let fit = gui.state_mut().state.pixel_fit_result.as_mut().unwrap();
    let f = std::sync::Arc::make_mut(fit.report.as_mut().unwrap());
    f.residuals.values = vec![Some(0.), None, Some(0.)];
    f.counts = Some(
        nereids_analysis::CountSpectra {
            open: vec![1, 2, 0],
            sample: vec![1, 4, 0],
            expected_open: vec![1.5, 3., 0.],
            expected_sample: vec![0.5, 3., 0.],
            densities: vec![],
            half_deviance: 8.,
            degrees_of_freedom: 8,
            iterations: 1,
            observed_transmission: vec![],
            scaled_open: vec![],
        }
        .into(),
    );
    gui.run_steps(2);
    gui.get_by_label_contains("conditional mean 1.21, SD 1.152 · 12.84 SD above");
    let fit = gui.state_mut().state.pixel_fit_result.as_mut().unwrap();
    let f = std::sync::Arc::make_mut(fit.report.as_mut().unwrap());
    f.degrees_of_freedom = 1;
    let saved = f.termination.clone();
    for stop in [nereids_analysis::ROUNDOFF, nereids_analysis::SEARCH_STOP] {
        f.termination = stop.into();
        assert_eq!(
            crate::quantity::quality(f),
            "deviance 16 · 1 degree of freedom"
        );
    }
    f.termination = saved;
    let pair = std::sync::Arc::make_mut(f.counts.as_mut().unwrap());
    pair.sample[0] = 0;
    pair.expected_sample[0] = 1e-22;
    pair.expected_open[0] = 1.;
    let text = crate::quantity::quality(f);
    assert!(
        text.contains("conditional mean") && !text.contains("zero spread"),
        "{text}"
    );
    f.degrees_of_freedom = 8;
    let s = &mut std::sync::Arc::make_mut(&mut f.provenance).settings;
    s.background_shapes[0] = Some(vec![1.; 3]);
    s.background_scales[0] = nereids_analysis::FitParameter::Fixed(1.);
    gui.run_steps(2);
    gui.get_by_label_contains("No reference (additive detector background)");
    for (value, label) in [
        (4., "1 standard deviation below 1"),
        (8., "at the expected value"),
        (
            8.000000000000002,
            "at the expected value to displayed precision",
        ),
        (12.0001, "1 standard deviation above 1"),
        (16., "2 standard deviations above 1"),
    ] {
        let fit = gui.state_mut().state.pixel_fit_result.as_mut().unwrap();
        let report = std::sync::Arc::make_mut(fit.report.as_mut().unwrap());
        report.statistic = nereids_analysis::Statistic::ChiSquare(value);
        gui.run_steps(2);
        gui.get_by_label_contains(&format!(
            "approximate reference 1 ± 0.5 (8 degrees of freedom) · {label}"
        ));
    }
    let fit = gui.state_mut().state.pixel_fit_result.as_mut().unwrap();
    let f = std::sync::Arc::make_mut(fit.report.as_mut().unwrap());
    f.errors_scaled_by_residual_variance = true;
    gui.run_steps(2);
    gui.get_by_label("χ² per degree of freedom 2 · Unweighted, no reference");
    let fit = gui.state_mut().state.pixel_fit_result.as_mut().unwrap();
    let f = std::sync::Arc::make_mut(fit.report.as_mut().unwrap());
    f.errors_scaled_by_residual_variance = false;
    f.termination = nereids_analysis::ROUNDOFF.into();
    gui.run_steps(2);
    gui.get_by_label("χ² per degree of freedom 2 · Stopped at round-off, no reference");
    let mut old = crate::state::AppState::default();
    let metric = nereids_io::project::settings::SavedMetric::Unscaled;
    old.pixel_fit_result = Some(crate::fit_display::SpectrumDisplay {
        metric,
        reduced_chi_squared: 1.,
        converged: true,
        ..Default::default()
    });
    assert_eq!(
        crate::project::snapshot_from_state(&old).saved_metric,
        metric
    );
    assert_eq!(
        crate::guided::result_widgets::saved_summary(metric, true, Some(1.)),
        "χ² per degree of freedom 1 · Unweighted, no reference"
    );
    for (reduced, estimated, counts, word) in [
        (1., false, false, "1 · degrees of freedom unknown"),
        (3., false, false, "3 · degrees of freedom unknown"),
        (7., false, false, "7 · degrees of freedom unknown"),
        (f64::NAN, false, false, "unavailable"),
        (1., true, false, "1 · Unweighted, no reference"),
        (3., true, true, "3 · degrees of freedom unknown"),
    ] {
        let mut state = crate::state::AppState::default();
        state.set_fit_input(if !counts {
            crate::state::FitInput::RawCounts
        } else {
            crate::state::FitInput::NormalizedTransmission
        });
        state.uncertainty_is_estimated = estimated;
        let mut h = Harness::builder().build_ui(move |ui| {
            let fit = crate::fit_display::SpectrumDisplay {
                metric: nereids_io::project::settings::SavedMetric::from_solver(
                    if counts { "raw_counts" } else { "lm" },
                    estimated,
                ),
                reduced_chi_squared: reduced,
                converged: true,
                ..Default::default()
            };
            crate::guided::analyze::results::fit_results_panel(ui, &state, &fit);
        });
        h.run_steps(2);
        let metric = if counts { "deviance" } else { "χ²" };
        let label = format!("{metric} per degree of freedom {word}");
        h.get_by_label_contains(&label);
    }
}

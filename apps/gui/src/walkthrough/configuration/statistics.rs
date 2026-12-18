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
    f.degrees_of_freedom = 1;
    f.residuals.values = vec![Some(0.), None, Some(0.)];
    f.counts = Some(
        nereids_analysis::CountSpectra {
            sensitivity: None,
            open: vec![1, 2, 0],
            sample: vec![1, 4, 0],
            expected_open: vec![1.5, 3., 0.],
            expected_sample: vec![0.5, 3., 0.],
            densities: vec![],
            half_deviance: 8.,
            degrees_of_freedom: 1,
            iterations: 1,
            observed_transmission: vec![],
            scaled_open: vec![],
        }
        .into(),
    );
    let pair = f.counts.as_ref().unwrap();
    let support = pair
        .sample
        .iter()
        .zip(&pair.open)
        .zip(&f.residuals.values)
        .filter(|&((&s, &o), r)| r.is_some() && s + o > 0)
        .count();
    assert_eq!(f.degrees_of_freedom, support);
    assert_eq!(pair.degrees_of_freedom, support);
    gui.run_steps(2);
    gui.get_by_label_contains("High deviance. Deviance per degree of freedom is 16.00.");
    gui.get_by_label_contains("conditional mean 1.21, SD 1.152 · 12.84 SD above");
    let fit = gui.state_mut().state.pixel_fit_result.as_mut().unwrap();
    let f = std::sync::Arc::make_mut(fit.report.as_mut().unwrap());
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
        (24., "4 standard deviations above 1"),
        (16., "2 standard deviations above 1"),
    ] {
        let fit = gui.state_mut().state.pixel_fit_result.as_mut().unwrap();
        let report = std::sync::Arc::make_mut(fit.report.as_mut().unwrap());
        report.degrees_of_freedom = 8;
        report.statistic = nereids_analysis::Statistic::ChiSquare(value);
        gui.run_steps(2);
        if value == 24. {
            gui.get_by_label_contains("High χ² per degree of freedom (3).");
        }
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

pub(in crate::walkthrough) fn check_statistics(report: &str) {
    assert!(report.contains("| Hf (nat) | 1.000000e0 |"));
    assert!(report.contains("Optimizer converged: 1. Other pixel outcomes unavailable."));
    assert!(!report.contains("failed:"));
    assert!(report.contains("Pixel errors may be correlated"));
}
pub(in crate::walkthrough) fn map_outcomes(gui: &mut Gui, original: &nereids_analysis::MapReport) {
    use nereids_analysis::{PixelCounts, ROUNDOFF_CODE, pixel_counts, pixel_status};
    let mut stale = original.clone();
    stale.status = ndarray::arr2(&[[pixel_status::MASKED, pixel_status::UNVISITED]]);
    for masked in [None, Some(2)] {
        stale.status_counts = masked.into_iter().map(|n| ("masked".into(), n)).collect();
        let (view, _) = crate::fit_display::MapDisplay::from_report(stale.clone().into());
        assert_eq!(
            view.outcomes().to_string().lines().next().unwrap(),
            "Optimizer converged: 0 · stopped at round-off: 0 · failed: 0 · masked: 1 · cancelled or unvisited: 1"
        );
    }
    let mut sample = original.clone();
    use pixel_status::{CANCELLED, FITTED, MASKED, MODEL, UNVISITED};
    sample.status = ndarray::Array2::from_shape_fn((1, 21), |(_, i)| match i {
        0..9 => FITTED,
        9..12 => MODEL,
        12..16 => MASKED,
        16 => CANCELLED,
        _ => UNVISITED,
    });
    let shape = sample.status.dim();
    sample.statistic = ndarray::Array2::zeros(shape);
    sample.degrees_of_freedom = ndarray::Array2::zeros(shape);
    sample.iterations = ndarray::Array2::zeros(shape);
    sample.refinement_level = ndarray::Array2::zeros(shape);
    sample.dropped_bins = ndarray::Array2::zeros(shape);
    sample.uniform_fallback_bins = ndarray::Array2::zeros(shape);
    sample.max_shift = ndarray::Array2::zeros(shape);
    sample.reference_ev = ndarray::Array2::zeros(shape);
    sample.max_pre_origin_fraction = None;
    sample.termination =
        ndarray::Array2::from_shape_fn(
            (1, 21),
            |(_, i)| if i == 7 || i == 8 { ROUNDOFF_CODE } else { 0 },
        );
    for m in sample.estimates.values_mut() {
        m.value = ndarray::Array2::zeros(shape);
        m.standard_error = ndarray::Array2::zeros(shape);
        m.bound = ndarray::Array2::from_shape_fn((1, 21), |(_, i)| match i {
            0..5 => 1,
            7 => 2,
            _ => 3,
        });
        m.determined = ndarray::Array2::from_shape_fn((1, 21), |(_, i)| u8::from(i >= 8));
    }
    let counts = pixel_counts(&sample).unwrap();
    let display = crate::fit_display::MapDisplay {
        pixel_counts: Some(counts),
        n_total: Some(17),
        n_converged: Some(7),
        n_failed: Some(3),
        ..Default::default()
    };
    assert_eq!(
        display.outcomes().to_string(),
        "Optimizer converged: 7 · stopped at round-off: 2 · failed: 3 · masked: 4 · cancelled or unvisited: 5\nAmong converged and round-off fits: 6 on a bound · 8 with undetermined parameters. These counts can overlap."
    );
    let legacy = crate::fit_display::MapDisplay {
        n_converged: Some(7),
        n_total: Some(17),
        n_failed: Some(3),
        converged_map: ndarray::Array2::from_shape_fn((1, 17), |(_, i)| i < 7),
        ..Default::default()
    };
    let expected = "Optimizer converged: 7 / 17 · failed: 3. Other pixel outcomes unavailable.";
    let dir = tempfile::tempdir().unwrap();
    crate::guided::result_widgets::export_markdown(dir.path(), &[], &[], &legacy, &[]).unwrap();
    let text = std::fs::read_to_string(dir.path().join("nereids_report.md")).unwrap();
    assert!(text.contains(expected));
    let mut card =
        Harness::builder().build_ui(|ui| crate::guided::result_widgets::summary_card(ui, &legacy));
    card.run_steps(2);
    card.get_by_label(expected);
    for (mask, count, expected) in [
        (Some(ndarray::arr2(&[[true, false]])), Some(2), Some(1)),
        (Some(ndarray::arr2(&[[false]])), Some(1), Some(1)),
        (None, Some(1), Some(1)),
        (None, None, None),
    ] {
        let mut state = crate::state::AppState::default();
        let mut snap = crate::project::snapshot_from_state(&state);
        snap.density_maps = Some(vec![ndarray::arr2(&[[1., 2.]])]);
        snap.converged_map = mask.clone();
        snap.n_converged = count;
        snap.n_total = Some(0);
        snap.saved_map_metric = nereids_io::project::settings::SavedMetric::Deviance;
        let path = dir.path().join(format!("map-{count:?}.h5"));
        nereids_io::project::save_project(&path, &snap).unwrap();
        crate::project::load_project_from_path(&mut state, &path);
        crate::jobs::wait(&mut state);
        let result = state.spatial_result.as_ref().unwrap();
        assert_eq!(
            result.outcomes().to_string().contains("unknown"),
            expected.is_none()
        );
        let saved = crate::project::snapshot_from_state(&state);
        assert_eq!(saved.n_converged, expected);
        assert_eq!(saved.converged_map, mask.filter(|m| m.dim() == (1, 2)));
        assert!(saved.n_total.is_none());
        assert_eq!(
            saved.saved_map_metric,
            nereids_io::project::settings::SavedMetric::Deviance
        );
    }
    press(gui, "Summary");
    gui.get_by_label_contains("Optimizer converged: 2 · stopped at round-off: 0 · failed: 0");
    gui.get_by_label_contains("Pixel errors may be correlated");
    press(gui, "Fit");
    let mut map = original.clone();
    {
        let mut example = map.clone();
        example.pixel_checks.get_mut(&0).unwrap().weight_counts = Some(30.);
        let (warned, _) = crate::fit_display::MapDisplay::from_report(std::sync::Arc::new(example));
        let warning = "Possible weighting bias in 1 fitted pixel.";
        let mut card = Harness::builder()
            .build_ui(|ui| crate::guided::result_widgets::summary_card(ui, &warned));
        card.run_steps(2);
        card.get_by_label_contains(warning);
        crate::guided::result_widgets::export_markdown(dir.path(), &[], &[], &warned, &[]).unwrap();
        let text = std::fs::read_to_string(dir.path().join("nereids_report.md")).unwrap();
        assert_eq!(text.matches(warning).count(), 1);
    }
    for m in map.estimates.values_mut() {
        m.bound[[0, 0]] = 1;
        m.determined[[0, 0]] = 0;
        m.bound[[0, 1]] = 3;
        m.determined[[0, 1]] = 1;
    }
    map.termination[[0, 1]] = ROUNDOFF_CODE;
    assert_eq!(
        pixel_counts(&map).unwrap(),
        PixelCounts {
            roundoff: 1,
            on_bound: 1,
            not_estimable: 1,
            converged: 1,
            ..Default::default()
        }
    );
    let (view, _) = crate::fit_display::MapDisplay::from_report(std::sync::Arc::new(map.clone()));
    assert!(
        view.outcomes()
            .to_string()
            .contains("Optimizer converged: 1 · stopped at round-off: 1 · failed: 0")
    );
    let values = ndarray::arr2(&[[2., 12.]]);
    assert_eq!(
        nereids_analysis::map_mean(&values, &view.converged_map),
        Some(2.)
    );
    let file = tempfile::NamedTempFile::new().unwrap();
    nereids_io::export::export_markdown_summary(
        file.path(),
        &["Hf".to_string()],
        &[values],
        &view.converged_map,
        view.outcomes(),
        &[],
    )
    .unwrap();
    let summary = std::fs::read_to_string(file.path()).unwrap();
    assert!(summary.contains("| Hf | 2.000000e0 |") && summary.contains("stopped at round-off: 1"));
    assert!(
        summary.contains("- Optimizer converged: 1")
            && summary.contains("\n- Among converged and round-off fits: 1 on a bound")
    );
    assert!(summary.contains("Equal-weight statistics"));
    map.status[[0, 0]] = pixel_status::MODEL;
    let (view, _) = crate::fit_display::MapDisplay::from_report(std::sync::Arc::new(map));
    assert!(view.outcomes().to_string().contains("failed: 1"));
    assert!(
        view.outcomes()
            .to_string()
            .contains("0 on a bound · 0 with undetermined parameters")
    );
}

pub(in crate::walkthrough) fn fit_input(gui: &Gui, is_transmission: bool) {
    use crate::state::FitInput;
    let expected = if is_transmission {
        FitInput::NormalizedTransmission
    } else {
        FitInput::RawCounts
    };
    assert_eq!(gui.state().state.fit_input, expected);
    assert_eq!(
        gui.query(By::new().role(Role::Button).label("Count dependence"))
            .is_some(),
        !is_transmission
    );
}

pub(in crate::walkthrough) fn document(
    directory: &std::path::Path,
    name: &str,
) -> serde_json::Value {
    let bytes = std::fs::read(directory.join(name)).unwrap();
    let doc: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(doc["schema_version"], "2.2");
    assert_eq!(doc["writer_version"], env!("CARGO_PKG_VERSION"));
    doc
}

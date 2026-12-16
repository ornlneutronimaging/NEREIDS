use super::*;
use crate::records::{
    Bound, GridDiagnostics, JointAcceptance, JointArchive, JointPixel, JointReport, JointRole,
    JointStop, JointValue, MapReport,
};

pub(super) fn round_trip() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/project-v21.h5");
    let mut snap = load_project(&path).unwrap();
    let m = std::sync::Arc::make_mut(snap.reports.map.as_mut().unwrap());
    assert!(m.joint.is_none());
    let key = m.names[0].clone();
    m.estimates
        .get_mut(&key)
        .unwrap()
        .standard_error
        .fill(f64::NAN);
    m.statistic.fill(f64::NAN);
    m.max_shift.fill(f64::INFINITY);
    m.max_pre_origin_fraction = Some(Array2::from_elem((1, 1), f64::NEG_INFINITY));
    let raw = serde_json::to_vec(m).unwrap();
    let decoded: MapReport = serde_json::from_slice(&raw).unwrap();
    assert!(decoded.estimates[&key].standard_error[[0, 0]].is_nan());
    assert!(decoded.statistic[[0, 0]].is_nan());
    assert_eq!(decoded.max_shift[[0, 0]], f64::INFINITY);
    assert_eq!(
        decoded.max_pre_origin_fraction.unwrap()[[0, 0]],
        f64::NEG_INFINITY
    );
    m.statistic.fill(2.);
    m.max_shift.fill(0.);
    m.max_pre_origin_fraction = None;
    let joint = JointReport {
        shared_error_checks: Default::default(),
        rank_evidence: None,
        inputs: None,
        maximum: crate::records::JointMaximum::Unverified,
        optimum: Default::default(),
        names: vec![key.clone(), "slope".into()],
        roles: vec![JointRole::Pixel, JointRole::Shared],
        fixed: vec![],
        shared: vec![0.],
        active_zero_means: Default::default(),
        shared_bounds: vec![Bound::Free],
        shared_covariance: vec![vec![0.25]],
        pixels: vec![JointPixel {
            rank_evidence: None,
            error_checks: Default::default(),
            index: 0,
            local: vec![JointValue::Estimate(0.5)],
            data_do_not_determine: vec![],
            bound: vec![Bound::Free],
            covariance: vec![vec![1.]],
            loading: vec![vec![-2.]],
            excluded_bins: vec![],
            observations: 16,
            deviance: 2.,
        }],
        pixel_count: 1,
        shared_pixel_count: 1,
        bounds_changed: None,
        excluded: Default::default(),
        flight_path_m: 10.,
        time_zero_us: 0.,
        nodes_per_bin: 4,
        pre_origin_limit: 0.01,
        exposure_ratio: 1.,
        edges_us: m.provenance.axis.values.clone(),
        excluded_bins: vec![],
        incident_flux: None,
        inferred_flux: false,
        reference_ev: 4.,
        grid: GridDiagnostics {
            uniform_fallback_bins: 0,
            bin_averaged: true,
            level: 1,
            max_shift: None,
            max_pre_origin_fraction: Some(0.),
        },
        termination: JointStop::Roundoff,
        iterations: 5,
        accepted_steps: Some(vec![JointAcceptance::Likelihood; 5]),
        score_norm: 1.,
        data_do_not_determine: vec!["slope".into()],
        no_counts: vec![],
        damped_pixels: 1,
        max_damping: 0.125,
        deviance: 2.,
        degrees_of_freedom: 14,
    };
    let mut partial = joint.clone();
    partial.pixel_count = 4;
    partial.excluded = [(1, "masked"), (2, "no counts"), (3, "masked")]
        .map(|(i, why)| (i, why.to_owned()))
        .into();
    partial.active_zero_means.insert(0);
    assert!(partial.validate().is_err());
    let zero = crate::records::JointErrorCheck::Unavailable(JointReport::ZERO_MEAN.into());
    partial
        .shared_error_checks
        .insert("slope".into(), zero.clone());
    assert!(partial.validate().is_err());
    partial.shared_covariance[0][0] = 0.;
    partial.pixels[0].loading[0][0] = 0.;
    assert_eq!(partial.local_error(0, 0), Some((1., true)));
    partial.pixels[0].error_checks.insert(key.clone(), zero);
    assert!(partial.validate().is_err());
    partial.pixels[0].covariance[0][0] = 0.;
    let bytes = serde_json::to_vec(&JointArchive::V1(partial.clone())).unwrap();
    let JointArchive::V1(again) = serde_json::from_slice(&bytes).unwrap();
    assert!(again.conditional());
    assert_eq!(again.shared_error(0), None);
    assert_eq!(again.spatial_estimate(0, &[(0, 1.)]), Some((0.5, None)));
    assert_eq!(again.shared_error_checks, partial.shared_error_checks);
    assert_eq!(again.pixels[0].error_checks, partial.pixels[0].error_checks);
    assert_eq!(again.active_zero_means, partial.active_zero_means);
    partial.active_zero_means.insert(1);
    assert!(partial.validate().is_err());
    partial.active_zero_means.remove(&1);
    assert_eq!(again.accepted_steps, partial.accepted_steps);
    assert_eq!(again.excluded, partial.excluded);
    assert_eq!(again.shared_pixel_count, 1);
    partial.shared_pixel_count = 4;
    assert!(partial.validate().is_err());
    partial.shared_pixel_count = 1;
    partial.excluded.insert(1, String::new());
    assert!(partial.validate().is_err());
    assert_eq!(joint.local_error(0, 0), Some((2_f64.sqrt(), false)));
    m.status.fill(crate::records::pixel_status::FITTED);
    let provenance = std::sync::Arc::make_mut(&mut m.provenance);
    provenance.settings.path = crate::records::FitPath::Counts;
    m.set_joint(joint.clone()).unwrap();
    m.validate_joint().unwrap();
    let key = joint.names[0].clone();
    let name = &key;
    assert_eq!(m.estimates[name].standard_error[[0, 0]], 2_f64.sqrt());
    for k in 0..13 {
        let mut bad = m.clone();
        let p = bad.estimates.get_mut(name).unwrap();
        match k {
            0 => p.value.fill(2.),
            1 => p.bound.fill(1),
            2 => p.standard_error.fill(1.),
            3 => p.determined.fill(0),
            4 => bad.names.clear(),
            5 => bad.status.fill(0),
            6 => bad.statistic.fill(9.),
            7 => bad.termination.fill(3),
            8 => bad.degrees_of_freedom.fill(0),
            9 => bad.iterations.fill(0),
            10 => bad.uniform_fallback_bins.fill(1),
            11 => bad.reference_ev.fill(2.),
            _ => bad.parameter_names.clear(),
        }
        assert!(bad.validate_joint().is_err(), "{k}");
        let bytes = serde_json::to_vec(&bad).unwrap();
        assert!(serde_json::from_slice::<MapReport>(&bytes).is_err());
    }
    use crate::records::JointErrorCheck;
    let mut sensitive = joint.clone();
    sensitive.pixels[0]
        .error_checks
        .insert(key.clone(), JointErrorCheck::Withheld(vec!["slope".into()]));
    assert!(sensitive.validate().is_err());
    sensitive.shared_bounds[0] = Bound::Lower;
    sensitive.shared_covariance[0][0] = 0.;
    sensitive.pixels[0].loading[0][0] = 0.;
    m.set_joint(sensitive.clone()).unwrap();
    assert_eq!(m.estimates[name].value[[0, 0]], 0.5);
    assert!(m.estimates[name].standard_error[[0, 0]].is_nan());
    assert_eq!(sensitive.pixels[0].covariance[0][0], 1.);
    assert_eq!(sensitive.spatial_estimate(0, &[(0, 1.)]), Some((0.5, None)));
    let mut checked = joint.clone();
    checked.pixels[0].error_checks.insert(
        key.clone(),
        JointErrorCheck::Profile {
            lower: Some("density limit".into()),
            upper: None,
        },
    );
    m.set_joint(checked.clone()).unwrap();
    assert_eq!(m.estimates[name].standard_error[[0, 0]], 2_f64.sqrt());
    let roundtrip: JointReport =
        serde_json::from_slice(&serde_json::to_vec(&checked).unwrap()).unwrap();
    assert_eq!(
        roundtrip.pixels[0].error_checks,
        checked.pixels[0].error_checks
    );
    let mut weak = joint.clone();
    weak.pixels[0].data_do_not_determine.push(key.clone());
    m.set_joint(weak).unwrap();
    assert_eq!(m.estimates[name].determined[[0, 0]], 0);
    let mut joint = joint;
    let plane = m.estimates.get_mut(&joint.names[0]).unwrap();
    plane.value.fill(f64::NAN);
    plane.determined.fill(0);
    joint.pixels[0].local[0] = JointValue::NoSampleCounts;
    joint.pixels[0].covariance[0][0] = 0.;
    joint.pixels[0].loading[0][0] = 0.;
    joint.damped_pixels = 0;
    joint.max_damping = 0.;
    let mut forbidden = joint.clone();
    forbidden.names[0] = "temperature".into();
    assert!(m.set_joint(forbidden).is_err());
    joint.names.insert(1, "temperature".into());
    joint.roles.insert(1, JointRole::Fixed);
    joint.fixed.push(300.);
    for k in 1..8 {
        joint.names.push(format!("constant {k}"));
        joint.roles.push(JointRole::Fixed);
        joint.fixed.push(0.);
    }
    let mut settings = vec![
        (0.5, None, None),
        (300., Some(300.), Some(300.)),
        (0., Some(-1.), Some(1.)),
    ];
    settings.extend([(0., Some(0.), Some(0.)); 7]);
    joint.inputs = Some(crate::records::JointInputs {
        mean_cache: None,
        configured_iterations: None,
        settings,
        reference: Some(4.),
        evaluations: vec![vec![("Fe-56".into(), 1., "a".repeat(32))]],
        response: "gaussian".into(),
        moderator: None,
        grid_tolerance: 0.1,
        max_iterations: 80,
        pixels: vec![("counts".into(), 3)],
    });
    let inputs = joint.inputs.clone();
    m.set_joint(joint).unwrap();
    let mut invalid_plane = m.clone();
    invalid_plane
        .estimates
        .get_mut(name)
        .unwrap()
        .value
        .fill(0.);
    assert!(invalid_plane.validate_joint().is_err());
    let bytes = serde_json::to_vec(m).unwrap();
    let from_text: MapReport = serde_json::from_slice(&bytes).unwrap();
    let mut invalid = serde_json::from_slice::<serde_json::Value>(&bytes).unwrap();
    invalid["joint"]["V1"]["pixels"][0]["loading"] = serde_json::json!([]);
    assert!(serde_json::from_value::<MapReport>(invalid).is_err());
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("joint.h5");
    save_project(&out, &snap).unwrap();
    let disk = load_project(&out).unwrap().reports.map.unwrap();
    for m in [&from_text, disk.as_ref()] {
        let Some(JointArchive::V1(j)) = &m.joint else {
            panic!()
        };
        assert!(matches!(j.pixels[0].local[0], JointValue::NoSampleCounts));
        assert_eq!(j.indices().no_sample_counts, (1, vec![0]));
        assert_eq!(j.inputs, inputs);
        assert_eq!(m.uniform_fallback_bins[[0, 0]], 3);
        assert!(j.local_error(0, 0).is_none());
        assert!(j.spatial_estimate(0, &[(0, 1.)]).is_none());
        assert!(m.estimates[&j.names[0]].value[[0, 0]].is_nan());
        assert_eq!(j.data_do_not_determine, ["slope"]);
        assert_eq!(j.degrees_of_freedom, 14);
        assert_eq!(j.shared_pixel_count, 1);
        assert_eq!(j.bounds_changed, None);
        assert_eq!(j.termination, JointStop::Roundoff);
        assert_eq!(j.accepted_steps, Some(vec![JointAcceptance::Likelihood; 5]));
    }
    let mut bad = snap.reports.map.take().unwrap();
    let Some(JointArchive::V1(j)) = &mut std::sync::Arc::make_mut(&mut bad).joint else {
        panic!()
    };
    j.pixels[0].loading.clear();
    snap.reports.map = Some(bad);
    assert!(save_project(&out, &snap).is_err());
    assert!(
        load_project(&out)
            .unwrap()
            .reports
            .map
            .unwrap()
            .joint
            .is_some()
    );
}

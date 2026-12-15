use super::*;
use ndarray::array;

#[test]
fn transmission_and_uncertainty() {
    let params = NormalizationParams {
        proton_charge_sample: 2.,
        proton_charge_ob: 1.,
    };
    let data = normalize(
        &array![[[25., 0., 4.]]],
        &array![[[100., 10., 0.]]],
        &params,
        None,
    )
    .unwrap();
    assert_eq!(data.transmission[[0, 0, 0]], 0.125);
    assert!((data.uncertainty[[0, 0, 0]] - 0.02795084971874737).abs() < 1e-15);
    assert_eq!(data.transmission[[0, 0, 1]], 0.);
    assert!((data.uncertainty[[0, 0, 1]] - 0.03535533905932738).abs() < 1e-15);
    assert!(data.uncertainty[[0, 0, 2]].is_infinite());
    let dark = normalize(
        &array![[[110.]]],
        &array![[[120.]]],
        &params,
        Some(&array![[100.]]),
    )
    .unwrap();
    let expected_var = (0.5_f64 / 20.).powi(2) * (110. + 0.25 * 120. + 0.25 * 100.);
    let scaled = normalize_with_dark_scales(
        &array![[[110.]]],
        &array![[[120.]]],
        &params,
        Some(&array![[100.]]),
        [0.5, 0.2],
    )
    .unwrap();
    let r = 60_f64 / 100.;
    let var = (0.5_f64 / 100.).powi(2) * (110. + r * r * 120. + (0.5 - 0.2 * r).powi(2) * 100.);
    assert!((scaled.uncertainty[[0, 0, 0]].powi(2) - var).abs() < 1e-14);
    assert!((dark.uncertainty[[0, 0, 0]].powi(2) - expected_var).abs() < 1e-14);
}

#[test]
fn sum_counts_before_division() {
    let sample = rebin_counts(&array![[[1.]], [[81.]], [[3.]]], 2);
    let beam = rebin_counts(&array![[[10.]], [[90.]], [[5.]]], 2);
    assert_eq!(sample, array![[[82.]], [[3.]]]);
    assert_eq!(beam, array![[[100.]], [[5.]]]);
    assert_eq!(sample.sum(), 85.);
    assert_eq!(beam.sum(), 105.);
    assert_eq!(rebin_edges(&[1., 2., 8., 10.], 2), [1., 8., 10.]);
    let params = NormalizationParams {
        proton_charge_sample: 1.,
        proton_charge_ob: 1.,
    };
    let data = normalize(&sample, &beam, &params, None).unwrap();
    assert_eq!(data.transmission, array![[[0.82]], [[0.6]]]);
}

#[test]
fn median_and_mad() {
    let values = [9., 1., 5., 3.];
    assert_eq!(median(&values), Some(4.));
    assert_eq!(median_abs_deviation(&values, 4.), Some(2.));
    assert_eq!(median(&[]), None);
}

#[test]
fn first_differing_edge() {
    let next = 2.0_f64.next_up();
    for (ob, index, sample, beam, detail) in [
        (
            vec![1., next, 5.],
            1,
            Some(2.),
            Some(next),
            "sample 2, open beam 2.0000000000000004",
        ),
        (
            vec![1., 2.],
            2,
            Some(4.),
            None,
            "sample 4, open beam missing",
        ),
        (
            vec![1., 2., 4., 5.],
            3,
            None,
            Some(5.),
            "sample missing, open beam 5",
        ),
    ] {
        let err = require_matching_edges(&[1., 2., 4.], &ob).unwrap_err();
        assert!(err.to_string().ends_with(detail), "{err}");
        assert!(
            matches!(err, IoError::EdgeMismatch {index:i, sample:s, open_beam:o}
            if (i,s,o) == (index,sample,beam))
        );
    }
    require_matching_edges(&[1., 2., 4.], &[1., 2., 4.]).unwrap();
}

fn stage1_two_moat_grid(a: f64, n_a: usize, b: f64, probe: f64, control: f64) -> Array3<f64> {
    let mut data = Array3::<f64>::zeros((1, 8, 8));
    data[[0, 2, 2]] = probe;
    data[[0, 5, 5]] = control;
    let mut filled = 0usize;
    for y in 0..8 {
        for x in 0..8 {
            let in_moat1 = (1..=3).contains(&y) && (1..=3).contains(&x);
            let in_moat2 = (4..=6).contains(&y) && (4..=6).contains(&x);
            if in_moat1 || in_moat2 {
                continue;
            }
            data[[0, y, x]] = if filled < n_a { a } else { b };
            filled += 1;
        }
    }
    assert_eq!(filled, 46, "8×8 minus two 3×3 moats is 46 background px");
    data
}

#[test]
fn test_region_spectrum_mean() {
    let mut data = Array3::<f64>::zeros((2, 4, 4));
    for y in 1..3 {
        for x in 1..3 {
            data[[0, y, x]] = 100.0;
            data[[1, y, x]] = 200.0;
        }
    }

    let sigma = Array3::ones(data.dim());
    let (avg, _, _) =
        region_spectrum(data.view(), sigma.view(), [(1, 1), (1, 2), (2, 1), (2, 2)]).unwrap();
    assert_eq!(avg.len(), 2);
    assert!((avg[0] - 100.0).abs() < 1e-10);
    assert!((avg[1] - 200.0).abs() < 1e-10);
}

#[test]
fn test_normalize_with_dark_current() {
    let sample = Array3::from_elem((1, 1, 1), 60.0);
    let ob = Array3::from_elem((1, 1, 1), 110.0);
    let dc = Array2::from_elem((1, 1), 10.0);
    let params = NormalizationParams {
        proton_charge_sample: 1.0,
        proton_charge_ob: 1.0,
    };

    let result = normalize(&sample, &ob, &params, Some(&dc)).unwrap();
    assert!((result.transmission[[0, 0, 0]] - 0.5).abs() < 1e-10);
    let signed = normalize_with_dark_scales(
        &array![[[1.]], [[6.]]],
        &array![[[5.]], [[2.]]],
        &params,
        Some(&array![[2.]]),
        [2., 1.],
    )
    .unwrap();
    assert_eq!(signed.transmission[[0, 0, 0]], -1.);
    assert!((signed.uncertainty[[0, 0, 0]].powi(2) - 24. / 9.).abs() < 1e-14);
    assert!(signed.uncertainty[[1, 0, 0]].is_infinite());
}

#[test]
fn test_detect_bad_pixels_union() {
    let mut sample = Array3::from_elem((3, 3, 3), 100.0);
    for t in 0..3 {
        sample[[t, 0, 0]] = 0.0;
        sample[[t, 1, 2]] = 0.0;
    }
    sample[[0, 1, 2]] = 1.0;
    let mut ob = Array3::from_elem((3, 3, 3), 200.0);
    for t in 0..3 {
        ob[[t, 0, 1]] = 0.0;
        ob[[t, 2, 2]] = 65535.0;
    }

    let mask = detect_bad_pixels(&sample, Some(&ob), Some(HOT_PIXEL_K_MAD)).unwrap();
    assert!(mask[[0, 0]], "dead-in-sample-only must be flagged");
    assert!(mask[[0, 1]], "dead-in-OB-only must be flagged");
    assert!(mask[[2, 2]], "hot-in-OB-only must be flagged");
    assert!(!mask[[1, 2]], "low-count-alive must be kept");
    assert!(!mask[[1, 1]], "normal pixel must be kept");
    assert_eq!(mask.iter().filter(|&&m| m).count(), 3);
}

#[test]
fn test_detect_dead_pixels_chunked_catches_intermittent() {
    let mut chunk0 = Array3::from_elem((3, 2, 2), 5.0);
    for t in 0..3 {
        chunk0[[t, 0, 1]] = 0.0;
    }
    let chunk1 = Array3::from_elem((3, 2, 2), 5.0);

    let mask = detect_dead_pixels_chunked(&[chunk0.clone(), chunk1.clone()]).unwrap();
    assert!(mask[[0, 1]], "intermittently dead pixel must be flagged");
    assert!(!mask[[0, 0]]);
    assert!(!mask[[1, 0]]);
    assert!(!mask[[1, 1]]);

    let summed = &chunk0 + &chunk1;
    let summed_mask = detect_dead_pixels(&summed);
    assert!(
        !summed_mask[[0, 1]],
        "summed-stack detection cannot see intermittent deadness — \
             that is exactly why the chunked variant exists"
    );
}

#[test]
fn test_detect_hot_pixels_large_psf_bright_region_not_eroded() {
    let mut data = Array3::from_elem((1, 50, 50), 100.0);
    for y in 13..37 {
        for x in 13..37 {
            data[[0, y, x]] = 400.0;
        }
    }
    for y in 14..36 {
        for x in 14..36 {
            data[[0, y, x]] = 2000.0;
        }
    }
    for y in 15..35 {
        for x in 15..35 {
            data[[0, y, x]] = 10000.0;
        }
    }

    let mask = detect_hot_pixels(&data, HOT_PIXEL_K_MAD).unwrap();
    assert!(
        mask.iter().all(|&m| !m),
        "a PSF-blurred bright scene region must not be eroded at all"
    );
}

#[test]
fn test_detect_hot_pixels_3x3_railed_blob_fully_caught() {
    let mut data = Array3::from_elem((4, 9, 9), 100.0);
    for t in 0..4 {
        for y in 3..6 {
            for x in 3..6 {
                data[[t, y, x]] = 65535.0;
            }
        }
    }

    let mask = detect_hot_pixels(&data, HOT_PIXEL_K_MAD).unwrap();
    for y in 3..6 {
        for x in 3..6 {
            assert!(
                mask[[y, x]],
                "3x3 blob pixel ({y}, {x}) must be flagged (interior included)"
            );
        }
    }
    assert_eq!(
        mask.iter().filter(|&&m| m).count(),
        9,
        "only the railed blob may be flagged"
    );
}

#[test]
fn test_detect_hot_pixels_mad_term_just_above_poisson_floor_wins() {
    let data = stage1_two_moat_grid(100.0 / 1.08, 24, 108.0, 190.0, 10_000.0);
    let mask = detect_hot_pixels(&data, HOT_PIXEL_K_MAD).unwrap();
    assert!(
        !mask[[2, 2]],
        "probe between floor and MAD thresholds must be kept when the MAD branch wins"
    );
    assert!(mask[[5, 5]], "control must be flagged");
    assert_eq!(mask.iter().filter(|&&m| m).count(), 1);
}

#[test]
fn test_detect_hot_pixels_poisson_floor_just_above_mad_term_wins() {
    let data = stage1_two_moat_grid(100.0 / 1.06, 24, 106.0, 175.0, 10_000.0);
    let mask = detect_hot_pixels(&data, HOT_PIXEL_K_MAD).unwrap();
    assert!(
        !mask[[2, 2]],
        "probe between MAD and floor thresholds must be kept when the floor wins"
    );
    assert!(mask[[5, 5]], "control must be flagged");
    assert_eq!(mask.iter().filter(|&&m| m).count(), 1);
}

#[test]
fn test_detect_hot_pixels_hard_edged_bright_rectangle_corners_only() {
    let mut data = Array3::from_elem((1, 50, 50), 100.0);
    for y in 15..35 {
        for x in 15..35 {
            data[[0, y, x]] = 10000.0;
        }
    }

    let mask = detect_hot_pixels(&data, HOT_PIXEL_K_MAD).unwrap();
    for &(y, x) in &[(15, 15), (15, 34), (34, 15), (34, 34)] {
        assert!(
            mask[[y, x]],
            "sharp convex corner ({y}, {x}) flags (documented caveat)"
        );
    }
    assert_eq!(
        mask.iter().filter(|&&m| m).count(),
        4,
        "erosion must not propagate past the convex corners"
    );
}

#[test]
fn test_detect_hot_pixels_isolated_live_pixel_keeps_global_verdict() {
    let mut data = Array3::<f64>::zeros((1, 5, 5));
    for &(y, x) in &[(0, 0), (0, 2), (0, 4), (4, 0), (4, 2), (4, 4)] {
        data[[0, y, x]] = 50.0;
    }
    data[[0, 2, 2]] = 1.0e6;

    let mask = detect_hot_pixels(&data, HOT_PIXEL_K_MAD).unwrap();
    assert!(
        mask[[2, 2]],
        "isolated live candidate in a dead field keeps the global verdict"
    );
    assert_eq!(mask.iter().filter(|&&m| m).count(), 1);
}

#[test]
fn test_detect_hot_pixels_edge_to_edge_2px_band_not_flagged_by_design() {
    let mut data = Array3::from_elem((4, 9, 9), 100.0);
    for t in 0..4 {
        for y in 3..5 {
            for x in 0..9 {
                data[[t, y, x]] = 65535.0;
            }
        }
    }

    let mask = detect_hot_pixels(&data, HOT_PIXEL_K_MAD).unwrap();
    assert!(
        mask.iter().all(|&m| !m),
        "an edge-to-edge ≥2-px railed band must NOT be flagged \
             (documented limitation — geometrically ambiguous with a \
             slit-aperture bright scene band)"
    );
}

#[test]
fn test_detect_hot_pixels_full_railed_column_caught() {
    let mut data = Array3::from_elem((4, 7, 7), 100.0);
    for t in 0..4 {
        for y in 0..7 {
            data[[t, y, 3]] = 65535.0;
        }
    }

    let mask = detect_hot_pixels(&data, HOT_PIXEL_K_MAD).unwrap();
    for y in 0..7 {
        assert!(mask[[y, 3]], "railed column pixel ({y}, 3) must be flagged");
    }
    assert_eq!(
        mask.iter().filter(|&&m| m).count(),
        7,
        "only the railed column may be flagged"
    );
}

#[test]
fn test_detect_hot_pixels_mad_scale_decides_stage1_threshold() {
    let data = stage1_two_moat_grid(8000.0, 24, 12500.0, 40_000.0, 200_000.0);
    let mask = detect_hot_pixels(&data, HOT_PIXEL_K_MAD).unwrap();
    assert!(
        !mask[[2, 2]],
        "probe below the MAD-driven threshold must be kept"
    );
    assert!(
        mask[[5, 5]],
        "control above the MAD-driven threshold must be flagged"
    );
    assert_eq!(mask.iter().filter(|&&m| m).count(), 1);
}

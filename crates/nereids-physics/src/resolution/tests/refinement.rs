use super::*;

fn reference() -> Vec<f64> {
    include_str!("../../../tests/data/voigt_reference.csv")
        .lines()
        .map(|v| v.parse().unwrap())
        .collect()
}

#[test]
fn resonant_point_quadrature() {
    let res = Resolution::Gaussian(GaussianParams::new(25., 2.5, 0., 0.).unwrap());
    let energies = [9.92, 10., 10.08];
    let line = [(10., 0.16)];
    let profile = |e: &f64| 1. / (1. + ((e - 10.) / 0.08).powi(2));
    let mut fine = working_grid(&energies, &res, &[], 0).unwrap();
    fine.energies = grid::refine_intervals(&fine.energies, &line, 0, 1, 96.).unwrap();
    fine.data_indices = energies
        .iter()
        .map(|e| fine.energies.partition_point(|x| x < e))
        .collect();
    let oracle = res
        .broaden_plain(
            &fine,
            &fine.energies.iter().map(profile).collect::<Vec<_>>(),
        )
        .unwrap();
    for level in [0, 2] {
        let grid = working_grid(&energies, &res, &line, level).unwrap();
        let values: Vec<_> = grid.energies.iter().map(profile).collect();
        let actual = res.broaden(&grid, &values).unwrap();
        let plain = res.broaden_plain(&grid, &values).unwrap();
        for (k, target) in reference()[..3].iter().enumerate() {
            assert!((actual[k] - plain[k]).abs() < 1e-13);
            assert!((actual[k] - target).abs() < if level == 0 { 5e-5 } else { 5e-7 });
            assert!((actual[k] - oracle[k]).abs() < 1e-4);
        }
    }
}

#[test]
fn resonant_bin_quadrature() {
    negligible_pre_origin_tail();
    moderator_and_tabulated_cutoffs();
    let narrow = Resolution::Gaussian(GaussianParams::new(25., 0.00005, 0., 0.0005).unwrap());
    let axis: Vec<_> = (0..=100).map(|i| 220. + f64::from(i) * 0.03).collect();
    let cells = [0, 1].map(|level| {
        narrow
            .detector_quadrature(&axis, &[], &[(48., 0.95)], level, 4)
            .unwrap()
            .grid
            .cell_boundaries()
            .len()
            - 1
    });
    assert!(cells[0] <= 24 * (axis.len() - 1));
    assert_eq!(cells[1], 2 * cells[0]);
    let res = Resolution::Gaussian(GaussianParams::new(25., 0.8, 0., 0.).unwrap());
    let edges = [97., 98.5, 99.7, 100.4, 102.7];
    let scale = EnergyScale::nominal(25.);
    let centre = scale.energy_ev(100.);
    let line = [(centre, -0.74 * scale.energy_slope(centre))];
    let profile = |t: f64| 1. / (1. + ((t - 100.) / 0.37).powi(2));
    let (lo, hi) = res.detector_flight_bounds(edges[0], edges[4]).unwrap();
    let fine = grid::refine_intervals(
        &[scale.energy_ev(hi), scale.energy_ev(lo)],
        &line,
        0,
        1,
        96.,
    )
    .unwrap();
    let times = fine.iter().rev().map(|&e| scale.tof_us(e)).collect();
    let fine = FlightTimeGrid::on_boundaries(times, 4).unwrap();
    let plain = res
        .detector_bin_probabilities(fine.nodes(), &edges)
        .unwrap();
    let mut oracle = [0.; 4];
    for ((&t, &w), row) in fine.nodes().iter().zip(fine.weights()).zip(plain) {
        for (sum, p) in oracle.iter_mut().zip(row) {
            *sum += w * profile(t) * p;
        }
    }
    let mut base_cells = 0;
    for level in [0, 1, 2] {
        let q = res
            .detector_quadrature(&edges, &[], &line, level, 4)
            .unwrap();
        let cells = q.grid.cell_boundaries().len() - 1;
        if level == 0 {
            base_cells = cells;
        }
        assert_eq!(cells, base_cells << level);
        let mut actual = [0.; 4];
        let line = q
            .interpolate(q.source_nodes().iter().map(|&t| profile(t)).collect())
            .unwrap();
        for (value, row) in line.iter().zip(q.response) {
            for (k, w) in row {
                actual[k] += w * value;
            }
        }
        for (k, target) in reference()[3..7].iter().enumerate() {
            assert!((oracle[k] - target).abs() < 1e-10);
            assert!((actual[k] - oracle[k]).abs() < if level < 2 { 2e-5 } else { 2e-8 });
        }
    }
}

#[test]
fn resonant_tail_moment() {
    let early = Resolution::Gaussian(GaussianParams::new(25., 0.3, 0.2, 0.).unwrap());
    let window = early.detector_window(&[1., 1.16], 1e-5).unwrap();
    let omitted = window.max_pre_origin_fraction;
    assert!((omitted - 2.13e-6).abs() < 5e-9, "{omitted}");
    assert!(matches!(
        early.detector_window(&[1., 1.16], 1e-6),
        Err(ResolutionError::PreOrigin { .. })
    ));
    let res = Resolution::Gaussian(GaussianParams::new(25., 1.2, 0., 0.85).unwrap());
    let grid = working_grid(&[9.92, 10., 10.08], &res, &[(10., 0.16)], 0).unwrap();
    let spectrum: Vec<_> = grid.energies.iter().map(|e| (e - 10.).powi(2)).collect();
    for (actual, expected) in res
        .broaden(&grid, &spectrum)
        .unwrap()
        .iter()
        .zip(&reference()[7..])
    {
        assert!((actual - expected).abs() < 1e-11);
    }
}

fn negligible_pre_origin_tail() {
    let end = EvaluationEnd {
        isotope: nereids_core::types::Isotope::new(74, 182).unwrap(),
        end_ev: 2500.,
        usable_ev: 2500.,
    };
    let floor = EnergyScale::nominal(25.).tof_us(end.end_ev);
    let narrow = Resolution::Gaussian(GaussianParams::from_sigma(25., 0.01, 0., 0.).unwrap());
    let outside = [floor.next_down(), floor + 1.];
    for limit in [1e-6, 0.5] {
        let error = narrow
            .sample_window(&outside, limit, Some(end))
            .unwrap_err();
        assert!(matches!(error, ResolutionError::InvalidFormat(s)
            if s.contains("W-182") && s.contains("Shorten") && s.contains(&floor.to_string())));
    }
    let edges = [floor, floor + 1.];
    let pulse = Resolution::IkedaCarpenter(Arc::new(moderator(0., 0.1, 0., 0.)));
    let held = pulse
        .sample_quadrature(&edges, &[], &[], 0, 4, 0.9, None, Some(end))
        .unwrap();
    let shift = 0.001;
    let shifted = edges.map(|e| e + shift);
    let moved = held
        .translated_sample(&pulse, &shifted, shift, Some(end))
        .unwrap();
    assert_eq!(moved.grid.cell_boundaries()[0], floor);
    assert_eq!(moved.grid.nodes().len(), held.grid.nodes().len());
    let mass = |q: &DetectorQuadrature| q.grid.weights().iter().sum::<f64>();
    assert!((mass(&moved) - mass(&held) - shift).abs() < 1e-12);
    assert!(matches!(
        held.translated_sample(&pulse, &outside, 0., Some(end)),
        Err(ResolutionError::InvalidFormat(_))
    ));

    let window = narrow.sample_window(&edges, 0.01, Some(end)).unwrap();
    let expected = 0.01 / (2. * std::f64::consts::PI).sqrt();
    assert!((window.max_pre_origin_fraction - expected).abs() < 1e-12);
    assert!(matches!(narrow.sample_window(&edges, 1e-6, Some(end)),
        Err(ResolutionError::PreOrigin { fraction, .. }) if fraction == window.max_pre_origin_fraction));

    let res = Resolution::Gaussian(GaussianParams::new(25., 1., 0.1, 3.).unwrap());
    let edges = [83., 84., 85.];
    let q = res.detector_quadrature(&edges, &[], &[], 0, 4).unwrap();
    let mut mass = [0.; 2];
    for &(i, w) in q.response.iter().flatten() {
        mass[i] += w;
    }
    assert!(q.grid.nodes().iter().all(|&t| t > 25e6 / 299_792_458.));
    let edges: Vec<_> = (0..=6).map(|i| 127.8 + f64::from(i) * 0.16).collect();
    let pulse = Resolution::IkedaCarpenter(Arc::new(moderator(0.13, 0.1, 0., 0.)));
    let held = pulse
        .stencil_response(&edges, &[], &[], 0, 4, 1e-6)
        .unwrap();
    let outside = held
        .source_nodes()
        .iter()
        .filter(|&&t| t <= 25e6 / 299_792_458.);
    assert_eq!(outside.count(), 0);
    for (observed, expected) in mass.iter().zip(&reference()[10..]) {
        assert!(
            (observed - expected).abs() < 3e-10,
            "{observed} vs {expected}"
        );
    }
    assert!(matches!(
        res.detector_quadrature(&[2., 3.], &[], &[], 0, 4),
        Err(ResolutionError::PreOrigin { .. })
    ));
    let decay = Resolution::Gaussian(GaussianParams::new(25., 0., 0., 3.).unwrap());
    assert!(decay.detector_flight_bounds(54., 60.).is_ok());
    assert!(matches!(
        decay.detector_window(&[54., 55.], 1e-8),
        Err(ResolutionError::PreOrigin { .. })
    ));
    assert!(matches!(
        decay.detector_quadrature_with_limit(&[54., 55., 60.], &[], &[], 0, 4, 1e-8),
        Err(ResolutionError::PreOrigin { .. })
    ));
    assert!(matches!(
        refine_energy_grid(&[1., 2.], &[], 20, 4),
        Err(ResolutionError::GridNotConverged { level: 20 })
    ));
}

fn moderator_and_tabulated_cutoffs() {
    let scale = EnergyScale::nominal(25.);
    let kernel = |late| {
        (
            vec![0., 10., 20., 180., 200., 220., 400.],
            vec![0., 1., 0., 0., late, 0., 0.],
        )
    };
    let mut tab = Resolution::Tabulated(Arc::new(
        TabulatedResolution::from_kernels(
            vec![scale.energy_ev(100.), scale.energy_ev(60.)],
            vec![kernel(0.0001), kernel(1e-16)],
            25.,
        )
        .unwrap(),
    ));
    let edges: Vec<_> = (0..=80).map(|j| 120. + f64::from(j) * 4.).collect();
    let first = tab.detector_axis_bounds(&edges[..2]).unwrap().0;
    let all = tab.detector_axis_bounds(&edges).unwrap().0;
    assert!((95. ..101.).contains(&first));
    assert!((60. ..62.).contains(&all));

    let mut material = nereids_testref::fixtures::u238_single_resonance();
    let mut remote = material.ranges[0].l_groups[0].resonances[0].clone();
    remote.energy = 80_000.;
    material.ranges[0].energy_high = 90_000.;
    material.ranges[0].l_groups[0].resonances.push(remote);
    let points: Vec<_> = (0..2000).map(|i| (100_000. + f64::from(i), 0.01)).collect();
    material.smooth.insert(
        1,
        nereids_endf::resonance::Tab1 {
            boundaries: vec![points.len()],
            interp_codes: vec![2],
            points,
        },
    );
    let plan = Arc::new(crate::xs::CrossSectionPlan::new(&material).unwrap());
    let features = plan.features().unwrap();
    let count_samples = |resolution: &Resolution, binned: bool| {
        let edges = [400., 400.16, 400.32];
        let energies: Vec<_> = if binned {
            resolution
                .detector_quadrature(&edges, &[], &features, 0, 4)
                .unwrap()
                .source_nodes()
                .iter()
                .map(|&t| scale.energy_ev(t))
                .collect()
        } else {
            let centres = [scale.energy_ev(400.24), scale.energy_ev(400.08)];
            working_grid(&centres, resolution, &features, 0)
                .unwrap()
                .energies
        };
        let source =
            crate::doppler::SourceSpectrum::new(plan.clone(), 300., 0, [77., 1000.]).unwrap();
        for &e in &energies {
            source.at(e).unwrap();
        }
        let samples = source.sample_count().unwrap();
        assert!(
            samples > 0 && samples <= 8 * energies.len(),
            "{samples} samples for {} detector nodes",
            energies.len()
        );
        for &e in energies.iter().rev() {
            source.at(e).unwrap();
        }
        assert_eq!(source.sample_count().unwrap(), samples);
    };
    count_samples(&triangle(25.), false);
    tab.set_coverage(KernelCoverage::nearest());
    count_samples(&tab, true);
    count_samples(
        &Resolution::Gaussian(GaussianParams::new(25., 0.12, 0., 2.4).unwrap()),
        true,
    );
    let grid = SynthesisGrid {
        e_min_ev: 0.1,
        e_max_ev: 2000.,
        n_energies: 4,
        n_tau: 80,
    };
    for burst_sigma_us in [None, Some(0.5)] {
        let params = IkedaCarpenterParams {
            alpha: EnergyLaw::SqrtE { a0: 0.03, a1: 0.4 },
            burst_sigma_us,
            ..IkedaCarpenterParams::constant(1., 0.05, 0.4)
        };
        let mut ic = IkedaCarpenter::new(params, 25., &grid).unwrap();
        ic.coverage = KernelCoverage::nearest();
        let tail = ic.decreasing_after();
        for energy in [0.01, 1., 16., 100., 1e4] {
            let k = ic.kernel(energy);
            let mut previous = k.probability(tail, tail + 1.);
            for step in 1..=100 {
                let t = tail + f64::from(step);
                let next = k.probability(t, t + 1.);
                assert!(next <= previous + 4. * f64::EPSILON);
                previous = next;
            }
        }
        let res = Resolution::IkedaCarpenter(Arc::new(ic));
        if burst_sigma_us.is_none() {
            count_samples(&res, true);
        }
        let edges = [400., 416., 417., 431., 475.];
        assert_eq!(
            res.detector_axis_bounds(&edges).unwrap().0,
            res.detector_axis_bounds(&edges[..2]).unwrap().0
        );
    }
}

pub(super) fn zero_width_folds() {
    let edges: Vec<_> = (0..=12).map(|i| 200. + 0.16 * f64::from(i)).collect();
    let h = f64::EPSILON.cbrt();
    for table in [None, Some(600), Some(9600)] {
        for burst in [true, false] {
            let probs = |q: f64| {
                let mut p = IkedaCarpenterParams::constant(0.48, 0.27, 0.);
                if burst {
                    p.burst_sigma_us = Some(q.sqrt())
                } else {
                    p.channel_fwhm_us = Some(q.sqrt())
                }
                let mut grid = SynthesisGrid::new(1., 150.);
                grid.n_energies = 2;
                grid.n_tau = table.unwrap_or(grid.n_tau);
                let ic = IkedaCarpenter::new(p, 25., &grid).unwrap();
                let r = if table.is_some() {
                    Resolution::Tabulated(Arc::new(ic.tabulated().unwrap()))
                } else {
                    Resolution::IkedaCarpenter(Arc::new(ic))
                };
                r.detector_bin_probabilities(&[200.], &edges)
                    .unwrap()
                    .pop()
                    .unwrap()
            };
            let (base, tiny, half, full) = (probs(0.), probs(1e-12), probs(h / 2.), probs(h));
            let derivative = |x: f64| {
                let a = 0.48_f64;
                let t = x - 200.;
                0.5 * a.powi(3) * t * (2. - a * t) * (-a * t).exp()
            };
            let mut error = 0.;
            let mut norm = 0.;
            for (i, b) in edges.windows(2).enumerate() {
                let expected = (derivative(b[1]) - derivative(b[0])) / if burst { 2. } else { 12. };
                let got = (4. * (half[i] - base[i]) - (full[i] - base[i])) / h;
                error += (expected - got).powi(2);
                norm += expected * expected;
                assert!((tiny[i] - base[i]).abs() < 1e-12);
            }
            // The first cell straddles the onset of the pulse, where the second derivative jumps.
            let tolerance = table.map_or(h.sqrt(), |n| {
                let cell = 18. / (n - 1) as f64 / 0.48;
                0.5 * cell / 0.16
            });
            assert!(error < tolerance * tolerance * norm);
        }
    }
}

pub(super) fn short_cells() {
    for width in [0., 1.] {
        let kernel = GaussianParams::new(25., width, 0., 2.)
            .unwrap()
            .kernel(400.);
        for dx in [1e-5, 1e-8, 1e-12] {
            let mut seen = false;
            kernel.energy_intervals(1., 1., &[1., 1. + dx], true, |_, mass, upper, curve| {
                seen = true;
                // At the mode the slope vanishes except for the one-sided exponential.
                let offset = if width == 0. { dx / 24. } else { 0. };
                assert!((upper / mass - 0.5 + offset).abs() < dx * dx + 1e-14);
                assert!((curve / mass - 1. / 12.).abs() < dx * dx + 1e-14);
            });
            assert!(seen);
        }
    }
    let kernel = GaussianParams::new(25., 0., 0., 2.).unwrap().kernel(400.);
    let h = 2_f64.powi(-30);
    let mut seen = false;
    kernel.energy_intervals(1., 1., &[1. - h, 1. + h], true, |_, mass, upper, curve| {
        seen = true;
        assert!((mass / (-(-h / 2.).exp_m1()) - 1.).abs() < 1e-14);
        assert!((upper / mass - 0.75).abs() < h);
        assert!((curve / mass - 1. / 12.).abs() < h);
    });
    assert!(seen);
}

pub(super) fn triangle(path: f64) -> Resolution {
    Resolution::Tabulated(Arc::new({
        let mut t =
            TabulatedResolution::from_text("delay\n----\n1 0\n-1 0\n1 1\n3 0", path).unwrap();
        t.coverage = KernelCoverage::nearest();
        t
    }))
}

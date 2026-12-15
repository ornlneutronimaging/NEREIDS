use super::ikeda_carpenter::{EnergyLaw, IkedaCarpenterParams, SynthesisGrid, ic_pulse};
use super::*;

fn instrument(path: f64) -> Resolution {
    Resolution::Gaussian(GaussianParams::new(path, 1.0, 0.0, 0.0).unwrap())
}

fn pulse(path: f64) -> Resolution {
    let grid = SynthesisGrid {
        e_min_ev: 1.0,
        e_max_ev: 150.0,
        n_energies: 2,
        n_tau: 4001,
    };
    let params = IkedaCarpenterParams::constant(1.0, 0.25, 0.25);
    Resolution::IkedaCarpenter(Arc::new(IkedaCarpenter::new(params, path, &grid).unwrap()))
}

fn triangle(path: f64) -> Resolution {
    Resolution::Tabulated(Arc::new({
        let mut t =
            TabulatedResolution::from_text("delay\n----\n1 0\n-1 0\n1 1\n3 0", path).unwrap();
        t.coverage = KernelCoverage::nearest();
        t
    }))
}

#[test]
fn error_function_values() {
    for (x, reference) in [
        (-6.0, 2.0),
        (-1.0, 1.842700792949715),
        (0.0, 1.0),
        (1.0, 0.15729920705028513),
        (6.0, 2.1519736712498916e-17),
        (26.0, 5.663192408856143e-296),
    ] {
        let got = gaussian::complementary_error(x);
        assert!((got - reference).abs() <= 3.0 * f64::EPSILON * reference);
    }
}

#[test]
fn emission_area_and_mean() {
    let (alpha, beta, r) = (1.0, 0.25, 0.25);
    let h = 0.005;
    let mut area = 0.0;
    let mut first = 0.0;
    for i in 0..40000 {
        let t = (i as f64 + 0.5) * h;
        let mass = ic_pulse(alpha, beta, r, t) * h;
        area += mass;
        first += t * mass;
    }
    assert!((area - 1.0).abs() < 1e-10);
    assert!((first - 3.0 / alpha - r / beta).abs() < 1e-10);
    for u in [-0.049, 0.0, 0.049] {
        let alpha = 1.0 + u;
        let expected = match u {
            x if x < 0.0 => 0.054711124225500625,
            0.0 => 0.06131324019524039,
            _ => 0.06822444551951594,
        };
        assert!((ic_pulse(alpha, 1.0, 1.0, 1.0) - expected).abs() < 4e-16);
    }
}

#[test]
fn rates_on_emission_clock() {
    let grid = SynthesisGrid {
        e_min_ev: 1.0,
        e_max_ev: 10.0,
        n_energies: 2,
        n_tau: 1001,
    };
    for rate in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        let p = IkedaCarpenterParams::constant(rate, 0.1, 0.0);
        assert!(matches!(
            IkedaCarpenter::new(p, 25.0, &grid),
            Err(ResolutionError::InvalidRate)
        ));
    }
    let p = IkedaCarpenterParams {
        alpha: EnergyLaw::Const(1e-10),
        ..IkedaCarpenterParams::constant(1.0, 1.0, 0.0)
    };
    let mut ic = IkedaCarpenter::new(p, 25.0, &grid).unwrap();
    assert!(ic.kernel_at(11.).is_err());
    ic.coverage = KernelCoverage::nearest();
    assert_eq!(ic.kernel_at(11.).unwrap(), ic.kernel_at(10.).unwrap());
    assert_eq!(ic.coverage.extensions()[0].end, 11.);
    let (x, y) = ic.kernel_at(1.0).unwrap();
    let mode = y
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    assert!((x[mode] - 2e10).abs() <= x[1] - x[0]);
}

#[test]
fn detector_bin_quadrature() {
    let cases = [
        (
            instrument(25.0),
            [
                0.07864960352514258,
                0.42135039647485745,
                0.42135039647485745,
                0.07863855827664329,
                1.1045248499292724e-5,
                1.0442224e-45,
                0.0,
            ],
            2e-13,
        ),
        (
            Resolution::Gaussian(GaussianParams::new(25.0, 1.0, 0.0, 2.0).unwrap()),
            [
                0.08628288883562563,
                0.23790017031937574,
                0.25196472545642884,
                0.2677140689482987,
                0.15142318290964438,
                0.0047149635305598755,
                6.567706172422854e-14,
            ],
            2e-13,
        ),
        (
            triangle(25.0),
            [0.0, 0.125, 0.375, 0.5, 0.0, 0.0, 0.0],
            1e-14,
        ),
        (
            pulse(25.0),
            [
                0.0,
                0.0,
                0.06160766777248299,
                0.4058481392551616,
                0.4821171817330822,
                0.05042682996382404,
                1.8127544918397058e-7,
            ],
            2e-13,
        ),
    ];
    let edges = [-12., -1., 0., 1., 3., 10., 60., 160.].map(|x| 200. + x);
    for (resolution, reference, tolerance) in cases {
        let rows = resolution
            .detector_bin_probabilities(&[200.], &edges)
            .unwrap();
        if let Resolution::Gaussian(g) = &resolution {
            let k = g.kernel(200.);
            let mut edge = None;
            for pair in edges.windows(2) {
                let (lo, hi) = (pair[0] - 200., pair[1] - 200.);
                assert_eq!(
                    k.adjacent_probability(lo, hi, &mut edge),
                    k.probability(lo, hi)
                );
            }
        }
        for (p, q) in rows[0].iter().zip(reference) {
            assert!((p - q).abs() < tolerance, "{p} != {q}");
        }
        assert!((rows[0].iter().sum::<f64>() - 1.0).abs() < 1e-12);
        let whole = resolution
            .detector_bin_probabilities(&[200.], &[-1e300, 1e300])
            .unwrap();
        assert_eq!(whole[0], [1.0]);
    }
}

#[test]
fn exponential_area_and_mean() {
    let resolution = Resolution::Gaussian(GaussianParams::new(25., 1., 0., 2.).unwrap());
    let edges: Vec<_> = (-1500..=10000).map(|i| 100. + i as f64 * 0.01).collect();
    let mass = resolution
        .detector_bin_probabilities(&[100.], &edges)
        .unwrap();
    let mean: f64 = mass[0]
        .iter()
        .zip(edges.windows(2))
        .map(|(p, t)| p * (0.5 * (t[0] + t[1]) - 100.))
        .sum();
    assert!((mass[0].iter().sum::<f64>() - 1.).abs() < 1e-12);
    assert!((mean - (2. - 0.8390281953653043)).abs() < 1e-11);
}

#[test]
fn gaussian_widths_and_quadrature() {
    let scale = EnergyScale::nominal(25.);
    let center = 10.;
    let jac = -scale.energy_slope(center);
    let w = 0.02;
    let width = jac * w;
    let energies: Vec<_> = (-250..=250)
        .map(|i| center + width * i as f64 / 40.)
        .collect();
    let mut impulse = vec![0.; energies.len()];
    impulse[250] = 1.;
    for g in [
        GaussianParams::new(25., w, 0., 0.).unwrap(),
        GaussianParams::from_sigma(25., w / 2.0_f64.sqrt(), 0., 0.).unwrap(),
        GaussianParams::from_fwhm(25., 2. * std::f64::consts::LN_2.sqrt() * w, 0., 0.).unwrap(),
    ] {
        let res = Resolution::Gaussian(g);
        let grid = working_grid(&energies, &res, &[], 0).unwrap();
        let nearest = res
            .broaden_sampled(&energies, &impulse, SpectrumEnds::Nearest)
            .unwrap();
        let supported = res
            .broaden_sampled(&energies, &impulse, SpectrumEnds::Supported)
            .unwrap();
        assert_eq!(nearest.extensions.len(), 2);
        assert_eq!(supported.unsupported_points, nearest.unsupported_points);
        assert!(supported.values[0].is_nan() && supported.values[500].is_nan());
        assert!(supported.extensions.is_empty());
        let y = nearest.values;
        assert_eq!(supported.values[250], y[250]);
        let variance = y
            .iter()
            .zip(&energies)
            .map(|(p, e)| p * (e - center).powi(2))
            .sum::<f64>()
            / y.iter().sum::<f64>();
        assert!((variance / (width * width) - (0.5 + 1.0 / (6.0 * 40.0_f64.powi(2)))).abs() < 2e-6);
        let line: Vec<_> = grid
            .energies
            .iter()
            .map(|e| (-((e - center) / width).powi(2)).exp())
            .collect();
        let broadened = res.broaden(&grid, &line).unwrap();
        let z = (energies[290] - center) / width;
        assert!((broadened[290] - (-z * z / 2.).exp() / 2.0_f64.sqrt()).abs() < 5e-5);
    }
}

#[test]
fn rebound_path_and_window_support() {
    for build in [instrument as fn(f64) -> Resolution, triangle, pulse] {
        let rebound = build(25.).with_flight_path(26.).unwrap();
        let true_path = build(26.);
        let energies: Vec<_> = (0..81).map(|i| 10. + i as f64 * 0.01).collect();
        let a = working_grid(&energies, &rebound, &[], 0).unwrap();
        let b = working_grid(&energies, &true_path, &[], 0).unwrap();
        assert!(a.energies.last() > energies.last());
        assert_eq!(a.energies, b.energies);
        let y: Vec<_> = a
            .energies
            .iter()
            .map(|e| (-10. * (e - 10.9).powi(2)).exp())
            .collect();
        assert_eq!(
            rebound.broaden(&a, &y).unwrap(),
            true_path.broaden(&b, &y).unwrap()
        );
    }
}

#[test]
fn delayed_linear_spectrum_at_window_edge() {
    let scale = EnergyScale::nominal(25.);
    let data: Vec<_> = (0..=100)
        .rev()
        .map(|i| scale.energy_ev(100. + i as f64 * 0.01))
        .collect();
    let res = triangle(25.);
    let grid = working_grid(&data, &res, &[], 0).unwrap();
    let values: Vec<_> = grid
        .energies
        .iter()
        .map(|e| 0.6 + 0.1 * (scale.tof_us(*e) - 100.))
        .collect();
    let y = res.broaden(&grid, &values).unwrap();
    assert!((y.last().unwrap() - 0.5).abs() < 1e-5);
}

#[test]
fn emission_mean_between_reference_energies() {
    let params = IkedaCarpenterParams {
        alpha: EnergyLaw::SqrtE { a0: 0.5, a1: 0.5 },
        ..IkedaCarpenterParams::constant(1.0, 0.25, 0.25)
    };
    let grid = SynthesisGrid {
        e_min_ev: 1.0,
        e_max_ev: 100.0,
        n_energies: 2,
        n_tau: 600,
    };
    let res =
        Resolution::IkedaCarpenter(Arc::new(IkedaCarpenter::new(params, 25.0, &grid).unwrap()));
    let flight = EnergyScale::nominal(25.0).tof_us(9.0);
    let edges: Vec<_> = (0..=16000).map(|i| flight + i as f64 * 0.01).collect();
    let mass = res.detector_bin_probabilities(&[flight], &edges).unwrap();
    let mean: f64 = mass[0]
        .iter()
        .enumerate()
        .map(|(i, p)| p * (i as f64 + 0.5) * 0.01)
        .sum();
    assert!((mean - 2.5).abs() < 1e-9);
}

#[test]
fn narrow_line_between_detector_samples() {
    let center = 10.0;
    let extent = 0.01;
    let line_width = 0.0003;
    let scale = EnergyScale::nominal(25.0);
    let w = -0.001 / scale.energy_slope(center);
    let res = Resolution::Gaussian(GaussianParams::new(25.0, w, 0.0, 0.0).unwrap());
    for count in [10, 1000] {
        let data: Vec<_> = (0..=count)
            .map(|i| center - extent + 0.0005 + 2.0 * extent * i as f64 / count as f64)
            .collect();
        let mut grid = working_grid(&data, &res, &[], 0).unwrap();
        grid.sample_resonances(&[(center, line_width)]);
        let input: Vec<_> = grid
            .energies
            .iter()
            .map(|e| (-((e - center) / line_width).powi(2)).exp())
            .collect();
        let result = res.broaden(&grid, &input).unwrap();
        let target = data[count / 2];
        let combined = line_width.hypot(-scale.energy_slope(target) * w);
        let expected = line_width / combined * (-((target - center) / combined).powi(2)).exp();
        assert!((result[count / 2] - expected).abs() < 0.0005);
    }
}

#[test]
fn negligible_storage_weight_keeps_finite_energy_bounds() {
    let g = SynthesisGrid {
        e_min_ev: 1.0,
        e_max_ev: 100.0,
        n_tau: 128,
        n_energies: 2,
    };
    let r = Resolution::IkedaCarpenter(Arc::new(
        IkedaCarpenter::new(IkedaCarpenterParams::constant(1.0, 0.001, 1e-20), 25.0, &g).unwrap(),
    ));
    let scale = EnergyScale::nominal(25.0);
    let e = scale.energy_ev(200.0);
    let (_, upper) = r.energy_bounds(e, e).unwrap();
    let sharp = Resolution::IkedaCarpenter(Arc::new(
        IkedaCarpenter::new(IkedaCarpenterParams::constant(1000., 0.1, 1e-10), 25., &g).unwrap(),
    ));
    let edges = [1000., 1001.];
    let q = sharp
        .detector_quadrature_with_limit(&edges, &[], &[], 0, 4, 1e-6)
        .unwrap();
    let earlier: Vec<_> = q
        .grid
        .nodes()
        .iter()
        .map(|&t| f64::from(t < edges[0]))
        .collect();
    let prompt = q.integrate(&earlier).unwrap()[0];
    assert!(
        (prompt - 0.003).abs() < 1e-8,
        "incident contribution {prompt:e}"
    );
    let edges: Vec<_> = (0..=5000).map(|i| 1000. + f64::from(i) * 0.01).collect();
    for width in [5., 11.] {
        let params = IkedaCarpenterParams {
            burst_sigma_us: Some(width),
            ..IkedaCarpenterParams::constant(0.2, 0.1, 0.)
        };
        let wide =
            Resolution::IkedaCarpenter(Arc::new(IkedaCarpenter::new(params, 25., &g).unwrap()));
        let grid = FlightTimeGrid::on_boundaries(edges.clone(), 4).unwrap();
        assert!(matches!(
            DetectorQuadrature::on_grid(&wide, &edges, grid, None, 0., 1e-6, true),
            Err(ResolutionError::ResponseSize{needed,limit}) if needed>limit
        ));
    }
    let edges: Vec<_> = (0..=2773).map(|j| 127.8 + 0.16 * f64::from(j)).collect();
    let burst = IkedaCarpenterParams {
        burst_sigma_us: Some(0.3),
        ..IkedaCarpenterParams::constant(8., 0.1, 0.13)
    };
    let mut pulse =
        Resolution::IkedaCarpenter(Arc::new(IkedaCarpenter::new(burst, 25., &g).unwrap()));
    pulse.set_coverage(KernelCoverage::nearest());
    let q = pulse
        .detector_quadrature_with_limit(&edges, &[], &[], 0, 4, 1e-6)
        .unwrap();
    assert!(q.response.is_empty());
    let held = pulse
        .stencil_response(&edges[799..811], &[], &[(50., 0.25)], 0, 4, 1e-6)
        .unwrap();
    assert!(held.source_nodes()[0] > 90.);
    let times = held.interpolate(held.source_nodes().to_vec()).unwrap();
    for (i, (&actual, &expected)) in times.iter().zip(held.grid.nodes()).enumerate() {
        if held.first_receiving_bin(i).is_some() {
            assert!((actual - expected).abs() < 1e-10);
        }
    }
    let g = SynthesisGrid {
        e_max_ev: 300.,
        ..g
    };
    for alpha in [EnergyLaw::Const(0.1), EnergyLaw::SqrtE { a0: 0.01, a1: 0. }] {
        let params = IkedaCarpenterParams {
            alpha,
            ..IkedaCarpenterParams::constant(0.1, 0.1, 0.41)
        };
        let mut pulse =
            Resolution::IkedaCarpenter(Arc::new(IkedaCarpenter::new(params, 25., &g).unwrap()));
        pulse.set_coverage(KernelCoverage::nearest());
        let edges = [127.8, 127.96, 128.12, 130.6, 158., 345., 568.];
        let project = |compact| {
            let grid =
                FlightTimeGrid::on_boundaries(vec![10., 121., 127.9, 185., 295., 480.], 8).unwrap();
            let input: Vec<_> = grid.nodes().iter().map(|t| t.cos()).collect();
            let q =
                DetectorQuadrature::on_grid(&pulse, &edges, grid, None, 0., 1e-6, compact).unwrap();
            assert_eq!(q.response.is_empty(), compact);
            q.integrate(&input).unwrap()
        };
        for (fast, direct) in project(true).into_iter().zip(project(false)) {
            assert!((fast - direct).abs() < 1e-9, "{fast} vs {direct}");
        }
    }
    let quantile = 42.91560742312621;
    assert!((200.0 - scale.tof_us(upper) - quantile).abs() < 1e-8);
    let channel = 0.35;
    let params = IkedaCarpenterParams {
        channel_fwhm_us: Some(channel),
        ..IkedaCarpenterParams::constant(1.0, 0.025, 1e-20)
    };
    let folded =
        Resolution::IkedaCarpenter(Arc::new(IkedaCarpenter::new(params, 25.0, &g).unwrap()));
    let (_, upper) = folded.energy_bounds(e, e).unwrap();
    let horizon = 200.0 - scale.tof_us(upper);
    assert!(
        (horizon - 42.92530304643272).abs() < 0.15,
        "horizon {horizon}"
    );
}

fn moderator(r: f64, beta: f64, burst: f64, channel: f64) -> IkedaCarpenter {
    let grid = SynthesisGrid {
        e_min_ev: 5.,
        e_max_ev: 300.,
        n_energies: 3,
        n_tau: 129,
    };
    let p = IkedaCarpenterParams {
        alpha: EnergyLaw::SqrtE { a0: 0.48, a1: 0.27 },
        burst_sigma_us: Some(burst),
        channel_fwhm_us: Some(channel),
        ..IkedaCarpenterParams::constant(1., beta, r)
    };
    let mut ic = IkedaCarpenter::new(p, 25., &grid).unwrap();
    ic.coverage = KernelCoverage::nearest();
    ic
}

fn check_moderator_bins(nested: bool) {
    let mut largest = 0.0_f64;
    let mut checked = 0;
    for row in include_str!("../../tests/data/moderator_bins.csv")
        .lines()
        .skip(1)
    {
        let v: Vec<f64> = row.split(',').map(|x| x.parse().unwrap()).collect();
        let (beta, burst, channel) = (v[1], v[2], v[3]);
        let near_equal_rates = beta == 7. && burst > 0. && channel > 0.;
        let wide_burst = burst == 2. && channel == 0.35;
        if (near_equal_rates || wide_burst) != nested {
            continue;
        }
        let res = Resolution::IkedaCarpenter(Arc::new(moderator(v[0], beta, burst, channel)));
        let source = v[4];
        let k = v[6] as usize;
        let edges: Vec<_> = (0..=k + 1)
            .filter(|&j| j < 4 || j >= k)
            .map(|j| v[5] + 0.16 * j as f64)
            .collect();
        let grid = FlightTimeGrid::on_boundaries(
            (0..=8)
                .map(|i| source - 0.1 + 0.025 * f64::from(i))
                .collect(),
            8,
        )
        .unwrap();
        let q = DetectorQuadrature::on_grid(&res, &edges, grid, None, 0., 1e-6, true).unwrap();
        let mass = *q
            .integrate(&vec![1.; q.grid.nodes().len()])
            .unwrap()
            .last()
            .unwrap();
        largest = largest.max((mass - v[7]).abs() / v[7]);
        assert!((mass - v[7]).abs() < 1e-8 * v[7], "{row}: {mass}");
        checked += 1;
    }
    assert_eq!(checked, if nested { 10 } else { 130 });
    eprintln!("{checked} independent bin integrals, largest relative error {largest:e}");
}

#[test]
#[ignore = "slow"]
fn nested_moderator_bin_quadrature() {
    check_moderator_bins(true);
}

#[test]
fn folded_moderator_quadrature_between_references() {
    let limit = EnergyScale::nominal(30.).light_time_us();
    let first = limit.next_up();
    let params = IkedaCarpenterParams::constant(1e9, 0.05, 0.);
    let grid = SynthesisGrid::new(1., 10.);
    let ic = IkedaCarpenter::new(params, 30., &grid).unwrap();
    let res = Resolution::IkedaCarpenter(Arc::new(ic));
    let near = res
        .stencil_response(&[first, first + 1.], &[], &[], 0, 4, 1e-6)
        .unwrap();
    assert!(near.source_nodes().iter().all(|&t| t > limit));
    assert!(res.with_flight_path(f64::MAX).is_err());
    let params = IkedaCarpenterParams {
        alpha: EnergyLaw::SqrtE { a0: 0.5, a1: 0.5 },
        channel_fwhm_us: Some(0.35),
        ..IkedaCarpenterParams::constant(1., 0.25, 0.25)
    };
    let grid = SynthesisGrid {
        e_min_ev: 1.,
        e_max_ev: 81.,
        n_energies: 16,
        n_tau: 600,
    };
    let res =
        Resolution::IkedaCarpenter(Arc::new(IkedaCarpenter::new(params, 25., &grid).unwrap()));
    let t = EnergyScale::nominal(25.).tof_us(9.);
    let edges = [t, t + 1., t + 3.];
    let bins = res.detector_bin_probabilities(&[t], &edges).unwrap();
    for (p, expected) in bins[0]
        .iter()
        .zip([0.24774321964783583, 0.5300509194261223])
    {
        assert!((p - expected).abs() < 0.001);
    }
    for (burst, channel) in [(true, false), (false, true), (true, true)] {
        let bin = |width| {
            let ic = moderator(
                0.13,
                0.1,
                if burst { width } else { 0. },
                if channel { width } else { 0. },
            );
            ic.kernel(29.).probability(0.75, 0.91)
        };
        let zero = bin(0.);
        let change = bin(0.001) - zero;
        assert!(change.abs() > 1e-10);
        assert!(((bin(0.002) - zero) / change - 4.).abs() < 0.001);
        assert!((bin(6e-6) - zero).abs() < 1e-10);
    }
    check_moderator_bins(false);
    for (burst, channel) in [
        (0., 0.1),
        (0., 1.),
        (0.15, 0.025),
        (0.01, 0.),
        (0.3, 0.),
        (0.8, 0.),
        (2., 0.),
    ] {
        let res = Resolution::IkedaCarpenter(Arc::new(moderator(0.13, 0.1, burst, channel)));
        let edges = [127.8, 127.96, 128.12, 128.28, 133.8, 133.96, 180., 180.16];
        let project = |compact| {
            let grid =
                FlightTimeGrid::on_boundaries(vec![100., 127.7, 127.9, 128.4, 170.], 8).unwrap();
            let input: Vec<_> = grid.nodes().iter().map(|t| 1. + 0.8 * t.cos()).collect();
            let q =
                DetectorQuadrature::on_grid(&res, &edges, grid, None, 0., 1e-6, compact).unwrap();
            assert_eq!(q.response.is_empty(), compact);
            q.integrate(&input).unwrap()
        };
        for (fast, exact) in project(true).into_iter().zip(project(false)) {
            assert!(
                (fast - exact).abs() < 1e-8 * exact,
                "{burst} {channel}: {fast} {exact}"
            );
        }
    }
    let edges: Vec<_> = (0..=91).map(|i| 127.8 + f64::from(i) * 0.16).collect();
    let light = 25e6 / 299_792_458.;
    let alpha = 0.48 * 300_f64.sqrt() + 0.27;
    for (fraction, beta) in [(0.13, 0.1_f64), (0.134, 0.1286)] {
        let expected = fraction
            * (alpha / (alpha - beta)).powi(3)
            * (-beta * (127.8 - light)).exp()
            * -(-beta * 0.16).exp_m1()
            / (beta * 0.16);
        let res = Resolution::IkedaCarpenter(Arc::new(moderator(fraction, beta, 0., 0.)));
        assert!(matches!(
            res.detector_window(&[light, 1.], 1e-6),
            Err(ResolutionError::InvalidTime)
        ));
        assert!(matches!(
            res.detector_bin_probabilities(&[light], &edges),
            Err(ResolutionError::InvalidTime)
        ));
        let window = res.detector_window(&edges, 1e-6).unwrap();
        assert!(window.bounds.0 > light);
        assert!((window.max_pre_origin_fraction - expected).abs() < 1e-16);
        let refusal = res.detector_window(&edges, 1e-8).unwrap_err().to_string();
        assert!(refusal.contains("127.800000") && refusal.contains("storage fraction"));
        let plain = res.detector_quadrature(&edges, &[], &[], 0, 4).unwrap();
        let fast = res
            .detector_quadrature_with_limit(&edges, &[], &[], 0, 4, 1e-6)
            .unwrap();
        let input: Vec<_> = fast
            .grid
            .nodes()
            .iter()
            .map(|t| 0.5 + 0.4 * (3. * t).cos())
            .collect();
        let positive = fast.integrate(&input).unwrap();
        let negative = fast
            .integrate(&input.iter().map(|x| -x).collect::<Vec<_>>())
            .unwrap();
        assert!(
            positive
                .iter()
                .zip(negative)
                .all(|(&p, n)| p >= 0. && (p + n).abs() < 1e-13)
        );
        for (a, b) in positive.iter().zip(plain.integrate(&input).unwrap()) {
            assert!((a - b).abs() < 1e-8 * 0.16, "{a} {b}");
        }
    }
    let response = |fraction| {
        let pulse = Resolution::IkedaCarpenter(Arc::new(moderator(fraction, 0.1, 0., 0.)));
        let q = pulse
            .detector_quadrature_with_limit(&edges[..5], &[], &[], 0, 4, 1e-6)
            .unwrap();
        let source: Vec<_> = q
            .grid
            .nodes()
            .iter()
            .map(|t| 0.9 - 0.2 * (-((t - 126.) / 0.8).powi(2)).exp())
            .collect();
        let mass = q.integrate(&vec![1.; source.len()]).unwrap();
        q.integrate(&source)
            .unwrap()
            .into_iter()
            .zip(mass)
            .map(|(y, m)| y / m)
            .collect::<Vec<_>>()
    };
    for r in [0., 7e-11, 0.13] {
        let cost: f64 = response(r)
            .iter()
            .zip(response(r + 1e-12))
            .map(|(a, b)| ((a - b) / 0.003).powi(2))
            .sum();
        eprintln!("R={r:.3e}, delta chi-square={cost:.6e}");
        assert!(cost < 1e-12);
    }
    let prompt = Resolution::IkedaCarpenter(Arc::new(moderator(0., 0.1, 0., 0.)));
    let message = prompt
        .detector_window(&[0.5, 0.66], 1e-6)
        .unwrap_err()
        .to_string();
    assert!(message.contains("slowing-down rate") && !message.contains("storage lifetime"));
    let truth = Resolution::IkedaCarpenter(Arc::new(moderator(0.13, 0.1, 0., 0.)));
    let refusal = truth
        .detector_window(&[110., 110.16], 1e-6)
        .unwrap_err()
        .to_string();
    assert!(refusal.contains("118.1080") && refusal.contains("pre_origin_limit"));
}

#[test]
fn tabulated_midpoint_preserves_delay_and_width() {
    let reference = 1e40;
    let kernel = (vec![0., 1., 2.], vec![0., 1., 0.]);
    let result =
        TabulatedResolution::from_kernels(vec![1., reference], vec![kernel.clone(), kernel], 25.);
    assert!(
        matches!(result, Err(ResolutionError::InvalidFormat(s)) if s.contains(&reference.to_string()))
    );
    let grid = SynthesisGrid::new(1., reference);
    let params = IkedaCarpenterParams::constant(1., 0.1, 0.);
    let result = IkedaCarpenter::new(params, 25., &grid);
    assert!(
        matches!(result, Err(ResolutionError::InvalidFormat(s)) if s.contains("reference energy"))
    );
    let table = TabulatedResolution::from_kernels(
        vec![1.0, 16.0],
        vec![
            (vec![2.0, 3.0, 4.0], vec![0.0, 1.0, 0.0]),
            (vec![-1.0, 3.0, 7.0], vec![0.0, 1.0, 0.0]),
        ],
        25.0,
    )
    .unwrap();
    let resolution = Resolution::Tabulated(Arc::new(table));
    assert!(resolution.with_flight_path(f64::MAX).is_err());
    let t = EnergyScale::nominal(25.0).tof_us(4.0);
    let edges = [t + 1.0, t + 2.0, t + 3.0, t + 4.0, t + 5.0];
    let outside = EnergyScale::nominal(25.).tof_us(32.);
    assert!(
        resolution
            .detector_bin_probabilities(&[outside], &[outside, outside + 6.])
            .is_err()
    );
    let masses = resolution.detector_bin_probabilities(&[t], &edges).unwrap();
    for (p, expected) in masses[0].iter().zip([0.125, 0.375, 0.375, 0.125]) {
        assert!((p - expected).abs() < 1e-13);
    }
}

#[test]
fn extreme_width_and_rate_limits() {
    let r = Resolution::Gaussian(GaussianParams::new(25.0, 1e-320, 0.0, 2.0).unwrap());
    let p = r
        .detector_bin_probabilities(&[200.0], &[201.0, 205.0])
        .unwrap()[0][0];
    assert!((p - ((-0.5_f64).exp() - (-2.5_f64).exp())).abs() < 1e-14);
    let p = ikeda_carpenter::ic_pulse(1e155, 1.0, 1.0, 1.0);
    assert!((p - (-1.0_f64).exp()).abs() < 1e-14);
}

#[test]
fn prepared_rows_match_plain_at_window_edges() {
    let energies: Vec<_> = (0..81).map(|i| 9.6 + 0.01 * f64::from(i)).collect();
    for base in [
        Resolution::Gaussian(GaussianParams::new(25., 0.5, 0.005, 0.8).unwrap()),
        pulse(25.),
        triangle(25.),
    ] {
        for path in [25., 32.] {
            let res = base.with_flight_path(path).unwrap();
            let mut grid = working_grid(&energies, &res, &[], 0).unwrap();
            grid.sample_resonances(&[(10.001, 0.002)]);
            let prepared = grid.prepared.as_ref().unwrap();
            assert!(prepared.matches(&res, &grid));
            let ones = vec![1.; grid.energies.len()];
            assert_eq!(prepared.apply(&ones).unwrap(), vec![1.; energies.len()]);
            for center in [energies[0], 10.001, energies[80]] {
                let spectrum: Vec<_> = grid
                    .energies
                    .iter()
                    .map(|e| 0.9 - 0.8 * (-((e - center) / 0.002).powi(2)).exp())
                    .collect();
                let expected = res.broaden_plain(&grid, &spectrum).unwrap();
                let actual = res.broaden(&grid, &spectrum).unwrap();
                for (a, b) in actual.iter().zip(expected) {
                    assert!((a - b).abs() <= 32. * f64::EPSILON, "{a} != {b}");
                }
            }
        }
    }
}

#[test]
fn broaden_uses_current_grid_and_kernel() {
    let delta = Resolution::Gaussian(GaussianParams::new(25., 0., 0., 0.).unwrap());
    for t in 400..600 {
        let e = EnergyScale::nominal(25.).energy_ev(f64::from(t));
        assert_eq!(working_grid(&[e], &delta, &[], 0).unwrap().energies, [e]);
    }
    let energies = [9.8, 9.9, 10., 10.1, 10.2];
    let original = instrument(25.);
    let mut grid = working_grid(&energies, &original, &[], 0).unwrap();
    let mut values: Vec<_> = grid.energies.iter().map(|e| (4.0 * e).sin()).collect();
    let other = original.with_flight_path(30.).unwrap();
    assert_eq!(
        other.broaden(&grid, &values),
        other.broaden_plain(&grid, &values)
    );
    grid.energies[1] = 0.5 * (grid.energies[0] + grid.energies[1]);
    grid.data_indices.pop();
    assert_eq!(
        original.broaden(&grid, &values),
        original.broaden_plain(&grid, &values)
    );
    values.pop();
    assert_eq!(
        original.broaden(&grid, &values),
        Err(ResolutionError::LengthMismatch)
    );
}

#[test]
fn gaussian_quadratic_moment() {
    let res = Resolution::Gaussian(GaussianParams::new(25., 1.2, 0., 0.).unwrap());
    let energies = [9.85, 9.92, 10., 10.09, 10.18];
    let grid = working_grid(&energies, &res, &[], 1).unwrap();
    let values: Vec<_> = grid.energies.iter().map(|e| (e - 10.).powi(2)).collect();
    let output = res.broaden(&grid, &values).unwrap();
    let plain = res.broaden_plain(&grid, &values).unwrap();
    for ((&e, value), other) in energies.iter().zip(output).zip(plain) {
        let width = -1.2 * EnergyScale::nominal(25.).energy_slope(e);
        let expected = (e - 10.).powi(2) + width.powi(2) / 2.;
        assert!((value - expected).abs() < 1e-13);
        assert!((value - other).abs() < 1e-14);
    }
}

mod refinement;

mod increments;

use super::*;
use nereids_endf::resonance::Tab1;
use nereids_testref::fixtures::{
    ex001_hydrogen_single_resonance, synthetic_swave_slbw, u238_single_resonance,
};

pub(crate) fn compare_oracle(data: &nereids_endf::resonance::ResonanceData, probes: &[f64]) {
    let plan = CrossSectionPlan::new(data).unwrap();
    let knots = integration_knots(&plan);
    for t in [1., 77., 296., 1000., 2000.] {
        let mut energies = probes.to_vec();
        let handover = BOLTZMANN_EV_PER_K * t / (data.awr * f64::EPSILON.sqrt());
        energies.extend([0.0253, 0.1 * handover, 0.5 * handover]);
        if t == 2000. {
            energies.push(6_500_000. / data.awr);
        }
        for range in data.ranges.iter().filter(|r| r.resolved) {
            let lo = 0.001_f64;
            let hi = range.energy_high;
            energies.extend((0..=8).map(|i| lo * (hi / lo).powf(f64::from(i) / 8.)));
            for edge in [range.energy_low, range.energy_high] {
                let width = doppler_width(edge, data.awr, t).unwrap();
                energies.extend(
                    [edge - 0.5 * width, edge, edge + 0.5 * width]
                        .into_iter()
                        .filter(|&e| e > 0.),
                );
            }
        }
        let before = plan.doppler.lock().unwrap().hits;
        let actual = broaden(&plan, &energies, t).unwrap();
        let hits = plan.doppler.lock().unwrap().hits - before;
        let expected = energies.iter().filter(|&&e| e < handover).count();
        assert!(expected > 0);
        assert_eq!(hits, expected, "ZA {} at {t} K", data.za);
        let independent = CrossSectionPlan::new(data).unwrap();
        let mut largest = [0_f64; 2];
        for (i, &e) in energies.iter().enumerate().rev() {
            let reference = plain(&plan, &[e], t, &knots).unwrap();
            let before = independent.doppler.lock().unwrap().hits;
            let single = broaden(&independent, &[e], t).unwrap();
            assert_eq!(
                independent.doppler.lock().unwrap().hits - before,
                usize::from(e < handover),
                "ZA {} at {e} eV, {t} K",
                data.za
            );
            for (k, (batch, one, expected, tol)) in [
                (actual.sigma[i], single.sigma[0], reference.sigma[0], 1e-6),
                (
                    actual.dsigma_dt[i],
                    single.dsigma_dt[0],
                    reference.dsigma_dt[0],
                    1e-5,
                ),
            ]
            .into_iter()
            .enumerate()
            {
                assert_eq!(channels(batch), channels(one));
                for (c, (a, b)) in channels(batch)
                    .into_iter()
                    .zip(channels(expected))
                    .enumerate()
                {
                    let fraction = (a - b).abs() / (tol * b.abs() + 1e-9);
                    assert!(
                        fraction <= 1.,
                        "ZA {} E={e} T={t} kind={k} channel={c}: {a} versus {b}",
                        data.za
                    );
                    largest[k] = largest[k].max(fraction);
                }
            }
        }
        eprintln!(
            "oracle ZA={} T={t} table={hits}/{} largest fractions {largest:?}",
            data.za,
            energies.len()
        );
    }
}

fn compare_source(source: &SourceSpectrum<'_>, energies: &[f64], reference: &Broadened) {
    for (i, &e) in energies.iter().enumerate() {
        let actual = source.at(e).unwrap();
        for (a, expected, tol) in [
            (actual[0], reference.sigma[i].total, 1e-6),
            (actual[1], reference.dsigma_dt[i].total, 1e-5),
        ] {
            assert!(
                (a - expected).abs() <= tol * expected.abs() + 1e-9,
                "source at {e} eV: {a} vs {expected}"
            );
        }
    }
}

fn step_limits(text: &str, left: f64, right: f64) -> f64 {
    let data = nereids_endf::parser::parse_endf(text).unwrap();
    let e = 18.83_f64;
    let table = &data.smooth[&1];
    assert!(
        table
            .points
            .windows(2)
            .any(|w| w == [(e, left), (e, right)])
    );
    assert!((table.evaluate(e.next_down()).unwrap() - left).abs() < 1e-12 * left);
    assert_eq!(table.evaluate(e).unwrap(), right);
    assert!((table.evaluate(e.next_up()).unwrap() - right).abs() < 1e-12 * right);
    let plan = CrossSectionPlan::new(&data).unwrap();
    let probes = [e.next_down(), e, e.next_up()];
    let values = broaden(&plan, &probes, 296.).unwrap();
    let reference = plain(&plan, &probes, 296., &integration_knots(&plan)).unwrap();
    let center = values.sigma[1].total;
    for (value, limit) in values.sigma.iter().zip(&reference.sigma) {
        assert!(value.total.is_finite());
        assert!((value.total - limit.total).abs() <= 1e-6 * limit.total.abs() + 1e-9);
        assert!((value.total - center).abs() <= 1e-10 * center.abs());
    }
    center
}

#[test]
fn free_gas_moments() {
    let line = [(1., 0.02, 100.)];
    let floor = 150_f64;
    for value in [0., -1., f64::NAN, f64::INFINITY] {
        for (t, theta, e, width, mass, field) in [
            (value, 400., 1., 0.02, 100., "effective temperature"),
            (300., value, 1., 0.02, 100., "Debye temperature"),
            (300., 400., value, 0.02, 100., "neutron energy"),
            (300., 400., 1., value, 100., "natural resonance width"),
            (300., 400., 1., 0.02, value, "mass ratio"),
        ] {
            let message = sample_temperature(t, theta, &[(e, width, mass)])
                .unwrap_err()
                .to_string();
            assert!(message.contains(field), "{message}");
        }
    }
    assert!(sample_temperature(300., 400., &[]).is_err());
    for t in [floor.next_down(), floor] {
        assert!(
            sample_temperature(t, 400., &line)
                .unwrap_err()
                .to_string()
                .contains("3/8")
        );
    }
    let low = sample_temperature(floor.next_up(), 400., &line).unwrap();
    let expected = (5. * (floor.next_up() - floor) * 400_f64.powi(3) / PI.powi(4))
        .sqrt()
        .sqrt();
    assert!((low.sample_k / expected - 1.).abs() < 1e-12);
    assert!(low.weak_binding_ratios[0] < 1. && !low.caution.is_empty());
    let weak = sample_temperature(300., 400., &[(0.0001, 0.0001, 100.)]).unwrap();
    assert!(weak.weak_binding_ratios[0] < 0.1);
    assert!(sample_temperature(300., 1e-320, &[(1., 0.002, 100.)]).is_err());
    assert!(weak.caution.contains("much greater than one"));
    let step = "      74186        184          0          0          0          07443 1451
      74186        184          0          0          0          07443 3  1
          0          0          0          0          1          47443 3  1
          4          2                                            7443 3  1
          1          2      18.83          2      18.83          67443 3  1
         40          6                                            7443 3  1";
    let z = (18.83 * 184. / (BOLTZMANN_EV_PER_K * 296.)).sqrt();
    let expected = 4. * (1. + 0.5 / z.powi(2) + 1. / (z * std::f64::consts::PI.sqrt()));
    assert!((step_limits(step, 2., 6.) - expected).abs() < 1e-6 * expected);
    for material in [
        include_str!("../../../../tests/data/rml/W-182-lrf7.endf"),
        include_str!("../../../../tests/data/rml/Fe-56-lrf3.endf"),
    ] {
        let data = nereids_endf::parser::parse_endf(material).unwrap();
        let plan = std::sync::Arc::new(CrossSectionPlan::new(&data).unwrap());
        let lines = plan.features().unwrap();
        if data.za == 74182 {
            let span = [4.22, 21.];
            let probes: Vec<_> = (0..=64)
                .map(|i| (span[1] - span[0]) * (f64::from(i) / 64.) + span[0])
                .collect();
            let knots = integration_knots(&plan);
            for t in [77., 296., 1000.] {
                let reference = plain(&plan, &probes, t, &knots).unwrap();
                for level in [0, 1] {
                    let source = SourceSpectrum::new(plan.clone(), t, level, [77., 1000.]).unwrap();
                    compare_source(&source, &probes, &reference);
                    let samples = source.sample_count().unwrap();
                    assert!(samples > 0 && samples <= 8 * probes.len());
                    let again = source.at(probes[0]).unwrap();
                    source.at(1000.).unwrap();
                    assert_eq!(source.at(probes[0]).unwrap(), again);
                    assert!(source.sample_count().unwrap() > samples);
                }
            }
        }
        compare_oracle(
            &data,
            &lines
                .iter()
                .flat_map(|&(e, w)| [e, e + 0.35 * w])
                .collect::<Vec<_>>(),
        );
    }
    let mut data = u238_single_resonance();
    data.ranges.clear();
    for (mt, law, points) in [
        (2, 2, vec![(1e-24, -2.0), (1e12, -2.0)]),
        (102, 5, vec![(1e-24, 1e12), (1e12, 1e-6)]),
    ] {
        data.smooth.insert(
            mt,
            Tab1 {
                boundaries: vec![2],
                interp_codes: vec![law],
                points,
            },
        );
    }
    let plan = CrossSectionPlan::new(&data).unwrap();
    let t = 3000.0;
    let thermal = BOLTZMANN_EV_PER_K * t / data.awr;
    for (z, ratio, slope) in [
        (0.01_f64, 112.84167793582948, 56.41707777924808),
        (0.5, 2.4402822123745844, 1.040999755626093),
        (1.5, 1.2204386087665895, 0.21469003255006905),
        (5.0, 1.019999999999999, 0.01999999999996925),
        (100.0, 1.00005, 5e-5),
    ] {
        let e = z * z * thermal;
        let b = broaden(&plan, &[e], t).unwrap();
        let xs = b.sigma[0];
        let dt = b.dsigma_dt[0];
        let inv_v = 1.0 / e.sqrt();
        eprintln!(
            "z={z} constant={} inverse_speed={} slope={}",
            xs.elastic / -2.0,
            xs.capture,
            dt.elastic * t / -2.0
        );
        assert!((xs.elastic + 2.0 * ratio).abs() < 1e-10 * ratio);
        assert!((dt.elastic * t + 2.0 * slope).abs() < 1e-10 * ratio);
        assert!((xs.capture - inv_v).abs() < 1e-10 * inv_v);
        assert!(dt.capture.abs() * t < 1e-10 * inv_v);
        assert!((xs.total - (inv_v - 2.0 * ratio)).abs() < 1e-10 * (inv_v + 2.0 * ratio));
    }
}

#[test]
fn isolated_capture_voigt() {
    let awr = 180.;
    let centre = 21.122;
    let natural = doppler_width(centre, awr, 77.).unwrap() / 5.;
    let foil = synthetic_swave_slbw(awr, centre, natural * 0.25, natural * 0.75, 0.001);
    let spectrum = std::sync::Arc::new(CrossSectionPlan::new(&foil).unwrap());
    let knots = integration_knots(&spectrum);
    let mut max_error = [[0_f64; 2]; 2];
    for temp in [77., 296., 1000.] {
        let width = doppler_width(centre, awr, temp).unwrap();
        let mut probes = vec![centre];
        for sign in [-1., 1.] {
            probes.extend((0..=64).map(|i| centre + sign * width * (2.5 + f64::from(i) / 32.)));
        }
        let reference = plain(&spectrum, &probes, temp, &knots).unwrap();
        for lower in [0., 77., temp] {
            for (level, errors) in max_error.iter_mut().enumerate() {
                let source =
                    SourceSpectrum::new(spectrum.clone(), temp, level, [lower, 1000.]).unwrap();
                compare_source(&source, &probes, &reference);
                for (j, depth) in [300., 1000.].into_iter().enumerate() {
                    let density = depth / reference.sigma[0].total;
                    for (&e, xs) in probes.iter().zip(&reference.sigma) {
                        let direct = (-density * xs.total).exp();
                        let lazy = (-density * source.at(e).unwrap()[0]).exp();
                        errors[j] = errors[j].max((direct - lazy).abs());
                    }
                }
            }
        }
    }
    eprintln!("maximum absolute transmission error by level and peak optical depth: {max_error:?}");
    assert!(max_error.into_iter().flatten().all(|e| e <= 5e-7));

    let er = 100000.;
    let data = synthetic_swave_slbw(236.006, er, 0.01, 0.03, 5.0);
    let plan = CrossSectionPlan::new(&data).unwrap();
    let temp = 0.02_f64.powi(2) * data.awr / (4.0 * er * BOLTZMANN_EV_PER_K);
    assert!((doppler_width(er, data.awr, temp).unwrap() - 0.02).abs() < 1e-15);
    for (de, reference, slope) in [
        (-0.04, 1.2238979063184845, 0.22633780018773472),
        (-0.01, 3.414374851028828, -0.45429712737787403),
        (0.0, 3.7316044338898737, -0.6736152123298679),
        (0.02, 2.659561524235352, -0.04032308359045881),
        (0.06, 0.5700408550183008, 0.0921855214812681),
    ] {
        let b = broaden(&plan, &[er + de], temp).unwrap();
        eprintln!(
            "offset={de} capture={} T*derivative={}",
            b.sigma[0].capture,
            b.dsigma_dt[0].capture * temp
        );
        assert!((b.sigma[0].capture - reference).abs() < 1e-6 * reference);
        assert!((b.dsigma_dt[0].capture * temp - slope).abs() < 1e-6 * reference);
    }
}

#[test]
#[ignore = "slow"]
fn sammy_ex001_capture() {
    if let Some(path) = std::env::var_os("NEREIDS_JENDL5_W186") {
        step_limits(
            &std::fs::read_to_string(path).unwrap(),
            9.84197e-11,
            2.961210e-9,
        );
    }
    let mut multichannel = nereids_testref::fixtures::u238_three_resonances();
    for level in &mut multichannel.ranges[0].l_groups[0].resonances {
        level.gfa = 0.008;
        level.gfb = 0.012;
    }
    compare_oracle(&multichannel, &[0.0253, 6.674]);
    for text in [
        include_str!("../../../../tests/data/samtry/tr050_co59_transmission_endf/t050a.end"),
        include_str!("../../../../tests/data/samtry/tr129_multi_isotope_endf_total_xs/t120_1125_2"),
    ] {
        let records = text
            .trim_end()
            .rsplit_once('\n')
            .filter(|(_, last)| last.trim() == "2")
            .map_or(text, |(body, _)| body);
        let data = nereids_endf::parser::parse_endf(records).unwrap();
        let plan = std::sync::Arc::new(CrossSectionPlan::new(&data).unwrap());
        let lines = plan.features().unwrap();
        let mut probes = vec![0.001, 0.01, 0.0253, 0.1, 1., 10., 100.];
        for (e, w) in lines
            .iter()
            .filter(|(e, _)| *e > 0.)
            .step_by((lines.len() / 40).max(1))
        {
            probes.extend([*e, e + 0.25 * w]);
        }
        compare_oracle(&data, &probes);
    }
    let data = ex001_hydrogen_single_resonance();
    let plan = CrossSectionPlan::new(&data).unwrap();
    for (energy, reference) in [
        (9.35942, 5.4125807788),
        (9.85722, 238.1729827317),
        (9.98685, 285.6111456228),
        (10.00918, 285.2175881633),
        (10.12818, 241.3304410052),
        (10.34297, 91.4783098707),
        (10.53823, 18.3744223751),
    ] {
        let xs = broaden(&plan, &[energy], 300.0).unwrap().sigma[0].capture;
        // Larson III.A.2–3: the 396-node auxiliary grid underintegrates the capture line by up to 0.768%.
        assert!(
            (xs * 0.999999 / reference - 1.0).abs() < 0.0077,
            "{energy} eV: {xs} vs {reference}"
        );
    }
}

#[test]
fn resolution_rejects_unsorted_energies() {
    use crate::resolution::{GaussianParams, Resolution, ResolutionError};
    let resolution = Resolution::Gaussian(GaussianParams::new(25.0, 0.5, 0.005, 0.0).unwrap());
    let result = crate::resolution::working_grid(&[2.0, 1.0], &resolution, &[], 0);
    assert!(matches!(result, Err(ResolutionError::UnsortedEnergies)));
}

fn narrow_step_slope() {
    let mut data = u238_single_resonance();
    data.ranges.clear();
    data.smooth.insert(
        2,
        Tab1 {
            boundaries: vec![3],
            interp_codes: vec![1],
            points: vec![(2500., 0.), (10000., 1.), (40000., 1.)],
        },
    );
    let plan = CrossSectionPlan::new(&data).unwrap();
    let result = broaden(&plan, &[10000.], 296.).unwrap();
    let r = (BOLTZMANN_EV_PER_K * 296. / (data.awr * 10000.)).sqrt();
    let exact = (r / (2. * PI.sqrt()) + r * r / 4.) / 296.;
    let slope = result.dsigma_dt[0].total;
    assert!((slope / exact - 1.).abs() < 1e-8, "{slope:e} vs {exact:e}");

    let step = |x: f64| {
        let mut terms = [0.; 3 * CHANNELS];
        if x > 1. / 3. {
            terms[2 * CHANNELS] = 1e-12;
        }
        Ok(terms)
    };
    let limit = [1e-15; CHANNELS];
    let panel = quadrature::integrate(&step, 0., 1., 0, Some(&limit)).unwrap();
    assert!(panel.error[0] <= limit[0]);
    assert!((panel.moments[2 * CHANNELS] - 2e-12 / 3.).abs() < limit[0]);
}

fn narrow_linear_slope() {
    let mut data = u238_single_resonance();
    data.ranges.clear();
    data.smooth.insert(
        2,
        Tab1 {
            boundaries: vec![2],
            interp_codes: vec![2],
            points: vec![(0.1, 1.), (10., 10.)],
        },
    );
    let plan = CrossSectionPlan::new(&data).unwrap();
    let result = broaden(&plan, &[0.10001], 1e-6).unwrap();
    let exact = (BOLTZMANN_EV_PER_K / data.awr) * (10. / 11.) * (0.5 / 0.10001 + 3.);
    let slope = result.dsigma_dt[0].total;
    assert!((slope / exact - 1.).abs() < 1e-8, "{slope:e} vs {exact:e}");
    data.smooth.get_mut(&2).unwrap().interp_codes[0] = 4;
    let curved = CrossSectionPlan::new(&data).unwrap();
    assert_eq!(
        broaden(&curved, &[0.10001], 1e-6)
            .err()
            .unwrap()
            .to_string(),
        "unresolved Doppler derivative: residual quadrature exceeds tolerance"
    );
}

fn narrow_rounded_samples() {
    let mut data = u238_single_resonance();
    data.ranges.clear();
    let (h, y) = (2f64.powi(-14), 2f64.powi(-21));
    data.smooth.insert(
        2,
        Tab1 {
            boundaries: vec![2],
            interp_codes: vec![2],
            points: vec![(1. - h, 1. - y), (1. + h, 1. + y)],
        },
    );
    let plan = CrossSectionPlan::new(&data).unwrap();
    let expected = 133. * BOLTZMANN_EV_PER_K / (256. * data.awr);
    let error = match broaden(&plan, &[1.], 1e-25) {
        Ok(result) => panic!("{} vs {expected:e}", result.dsigma_dt[0].total),
        Err(err) => err,
    };
    assert_eq!(
        error.to_string(),
        "unresolved Doppler derivative for 1 eV at 0.0000000000000000000000001 K: round-off exceeds the thermal moment"
    );
}

#[test]
fn narrow_free_gas_moments() {
    narrow_step_slope();
    narrow_linear_slope();
    narrow_rounded_samples();
    increments::local_interpolation();
    let mut data = u238_single_resonance();
    data.ranges.clear();
    data.smooth.insert(
        2,
        Tab1 {
            boundaries: vec![2],
            interp_codes: vec![2],
            points: vec![(0.1, 1.0), (10.0, 1.0)],
        },
    );
    let plan = CrossSectionPlan::new(&data).unwrap();
    let expected = BOLTZMANN_EV_PER_K / (2.0 * data.awr);
    let handover = f64::EPSILON.sqrt() * data.awr / BOLTZMANN_EV_PER_K;
    for ratio in [0.999, 1.001] {
        let t = handover * ratio;
        let result = broaden(&plan, &[1.], t).unwrap();
        assert!((result.dsigma_dt[0].total - expected).abs() < 1e-9);
        assert!(
            (result.sigma[0].total - (1. + t * expected)).abs() < 1e-12,
            "ratio {ratio} value {} expected {}",
            result.sigma[0].total,
            1. + t * expected
        );
    }
    let near = 0.10001;
    assert_eq!(plan.evaluate_one(near).unwrap().total, 1.);
    let err = broaden(&plan, &[near], 0.).err().unwrap();
    assert_eq!(
        err.to_string(),
        "unresolved narrow-kernel derivative for 0.10001 eV at 0 K: round-off exceeds tolerance"
    );
    for v in [-1., 0., f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            broaden(&plan, &[v], 0.).err().unwrap().to_string(),
            format!("expected a positive finite neutron energy, got {v} eV")
        );
        let result = broaden(&plan, &[1.], v);
        if v == 0. {
            assert_eq!(result.unwrap().sigma[0].total, 1.);
        } else {
            assert_eq!(
                result.err().unwrap().to_string(),
                "temperature must be non-negative and finite"
            );
        }
    }
    let cold = plan.evaluate_one(near).unwrap();
    let knots = integration_knots(&plan);
    for t in [1e-20, 1e-8] {
        let u = doppler_width(1., data.awr, t).unwrap() / 2.;
        assert!(
            narrow_kernel(&plan, near, t, u, cold, &knots)
                .unwrap()
                .is_none()
        );
        let hot = broaden(&plan, &[near], t).unwrap();
        assert!((hot.sigma[0].total - (1. + t * expected / near)).abs() < 1e-12);
        let slope = hot.dsigma_dt[0].total;
        assert!(
            (slope / 1.8254772367733268e-6 - 1.).abs() < 1e-10,
            "{t} K: {slope}"
        );
    }
    let mut linear = data.clone();
    linear.smooth.get_mut(&2).unwrap().points[1].1 = 10.;
    let sloped = CrossSectionPlan::new(&linear).unwrap();
    assert_eq!(
        broaden(&sloped, &[near], 1e-20).err().unwrap().to_string(),
        "unresolved Doppler derivative for 0.10001 eV at 0.00000000000000000001 K: round-off exceeds the thermal moment"
    );
    let resonance = u238_single_resonance();
    let ge = nereids_endf::parser::parse_endf(include_str!(
        "../../../../tests/data/endf/Ge-76-urr.endf"
    ))
    .unwrap();
    let mesh = CrossSectionPlan::new(&ge).unwrap();
    let speeds = integration_knots(&mesh);
    assert!(
        mesh.integration_breaks()
            .iter()
            .all(|e| speeds.contains(&e.sqrt()))
    );
    let resonant_plan = CrossSectionPlan::new(&resonance).unwrap();
    let e = 6.67;
    let threshold = handover * e;
    let knots = integration_knots(&resonant_plan);
    for ratio in [0.999, 1.001] {
        let t = ratio * threshold;
        let before = resonant_plan.doppler.lock().unwrap().hits;
        let result = broaden(&resonant_plan, &[e], t).unwrap();
        assert_eq!(
            resonant_plan.doppler.lock().unwrap().hits - before,
            usize::from(ratio > 1.)
        );
        let reference = plain(&resonant_plan, &[e], t, &knots).unwrap();
        assert!(
            (result.sigma[0].total - reference.sigma[0].total).abs()
                <= 1e-6 * reference.sigma[0].total.abs()
        );
        assert!(
            (result.dsigma_dt[0].total - reference.dsigma_dt[0].total).abs()
                <= 1e-5 * reference.dsigma_dt[0].total.abs() + 1e-9
        );
    }
    for t in [0.0, 1e-20, 1e-12, 1e-9, 1e-6] {
        let b = broaden(&plan, &[1.0], t).unwrap();
        assert!((b.dsigma_dt[0].total / expected - 1.0).abs() < 1e-8);
        assert_eq!(b.sigma[0].total, 1.0 + t * expected);
    }
}

#[test]
fn unsupported_interval_inside_kernel() {
    let mut data = u238_single_resonance();
    let range = &mut data.ranges[0];
    range.energy_low = 6.70;
    range.energy_high = 6.71;
    range.resolved = false;
    data.smooth.insert(
        2,
        Tab1 {
            boundaries: vec![2],
            interp_codes: vec![2],
            points: vec![(0.01, 0.), (100., 0.)],
        },
    );
    let plan = std::sync::Arc::new(CrossSectionPlan::new(&data).unwrap());
    let source = SourceSpectrum::new(plan.clone(), 300., 0, [77., 300.]).unwrap();
    let u = doppler_width(1., data.awr, 300.).unwrap() / 2.;
    for i in 0..=40 {
        let distance = 12.01 + 3. * f64::from(i) / 40.;
        for e in [
            (6.70_f64.sqrt() - u * distance).powi(2),
            (6.71_f64.sqrt() + u * distance).powi(2),
        ] {
            let direct = broaden(&plan, &[e], 300.).unwrap();
            assert_eq!(
                source.at(e).unwrap(),
                [direct.sigma[0].total, direct.dsigma_dt[0].total]
            );
        }
    }

    assert!(matches!(
        source.at(6.674),
        Err(CrossSectionError::UnsupportedRange { range_index: 0, .. })
    ));
    assert_eq!(plan.evaluate_one(6.674).unwrap().total, 0.0);
    assert!(matches!(
        broaden(&plan, &[6.674], 300.0),
        Err(CrossSectionError::UnsupportedRange { range_index: 0, energy_ev }) if (6.70..=6.71).contains(&energy_ev)
    ));
    let mut bounded = u238_single_resonance();
    bounded.ranges[0].energy_low = 5.;
    bounded.ranges[0].energy_high = 8.;
    let plan = std::sync::Arc::new(CrossSectionPlan::new(&bounded).unwrap());
    for t in [77., 296.] {
        let source = SourceSpectrum::new(plan.clone(), t, 0, [77., 296.]).unwrap();
        let u = doppler_width(1., bounded.awr, t).unwrap() / 2.;
        let energies = [
            1.,
            (5_f64.sqrt() - u).powi(2),
            (8_f64.sqrt() + u).powi(2),
            20.,
        ];
        let reference = broaden(&plan, &energies, t).unwrap();
        compare_source(&source, &energies, &reference);
        assert_eq!(source.at(energies[0]).unwrap(), [0.; 2]);
        assert!(reference.sigma[1].total > 0. && reference.sigma[2].total > 0.);
        assert_eq!(source.at(energies[3]).unwrap(), [0.; 2]);
    }
    let case = nereids_testref::sammy::read_case(
        &std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/data/samtry/tr047_fe56_transmission_cooled"),
    )
    .unwrap();
    let data = &case.resonance_data[0].0;
    assert_eq!(
        (data.ranges[0].energy_low, data.ranges[0].energy_high),
        (0., 2e7)
    );
    let plan = std::sync::Arc::new(CrossSectionPlan::new(data).unwrap());
    for t in [77., 296.] {
        let source = SourceSpectrum::new(plan.clone(), t, 0, [77., 296.]).unwrap();
        let energies = [0.0253, 1., 2e7 + 1e4];
        compare_source(&source, &energies, &broaden(&plan, &energies, t).unwrap());
    }
}

#[test]
fn cold_resonance_capture_slope() {
    let mut data = u238_single_resonance();
    let bounded = std::sync::Arc::new(CrossSectionPlan::new(&data).unwrap());
    let cold = bounded.evaluate_one(9999.).unwrap();
    assert_eq!(
        broaden(&bounded, &[9999.], 0.).err().unwrap().to_string(),
        "unresolved narrow-kernel derivative for 9999 eV at 0 K: round-off exceeds tolerance"
    );
    let source = SourceSpectrum::new(bounded, 0., 0, [0., 0.]).unwrap();
    let [value, _] = source.at(9999.).unwrap();
    assert!((value / cold.total - 1.).abs() < 1e-8);
    data.ranges[0].energy_high = 2e4;
    let plan = CrossSectionPlan::new(&data).unwrap();
    for (energy, capture, slope) in [
        (0.0253, 1.241074587752997, 2.0602652777929535e-7),
        (1.001151955538169, 0.2710059034399454, 7.079977030062392e-8),
        (6.674, 22522.461500180554, -731.9104749593944),
        (100.0, 0.00010019074672355013, 1.3441630628943056e-12),
        (1000.0, 2.7967221469580347e-7, 3.1255443533011434e-16),
        (9999.0, 8.74020169629658e-10, 9.59413254822318e-20),
    ] {
        let result = broaden(&plan, &[energy], 0.0).unwrap();
        assert!((result.sigma[0].capture / capture - 1.0).abs() < 1e-8);
        assert!((result.dsigma_dt[0].capture / slope - 1.0).abs() < 1e-6);
        assert_eq!(result.dsigma_dt[0].reaction, result.dsigma_dt[0].capture);
    }
}

#[test]
fn cold_multichannel_capture_slope() {
    for (first, second) in [(0.02, 0.0), (0.008, 0.012)] {
        let mut data = u238_single_resonance();
        let level = &mut data.ranges[0].l_groups[0].resonances[0];
        level.gfa = first;
        level.gfb = second;
        let plan = CrossSectionPlan::new(&data).unwrap();
        for (energy, capture, slope) in [
            (6.674, 6825.216609166179, -67.21391162697088),
            (1000.0, 2.7967221455046697e-7, 3.125544346417129e-16),
            (9900.0, 8.960467950127716e-10, 9.934477308122882e-20),
        ] {
            let result = broaden(&plan, &[energy], 0.0).unwrap();
            assert!((result.sigma[0].capture / capture - 1.0).abs() < 1e-8);
            assert!((result.dsigma_dt[0].capture / slope - 1.0).abs() < 1e-6);
        }
    }
}

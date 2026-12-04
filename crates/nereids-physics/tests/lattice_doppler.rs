use nereids_core::constants::BOLTZMANN_EV_PER_K;
use nereids_core::types::Isotope;
use nereids_endf::resonance::test_support::synthetic_isotope;
use nereids_endf::resonance::{
    ParticlePair, ResonanceData, ResonanceFormalism, ResonanceRange, RmlChannel, RmlRange,
    RmlResonance, RmlSpinGroup, SmoothCrossSections, Tab1,
};
use nereids_endf::sammy::{parse_sammy_inp, parse_sammy_par, sammy_to_resonance_data};
use nereids_physics::continuous_doppler::Channel;
use nereids_physics::lattice_doppler::{LatticeError, PhononSpectrum, broaden_in_lattice};
use nereids_physics::reich_moore::CrossSectionPlan;

const KELVIN: f64 = 300.0;
const AWR: f64 = 179.4;
const STEP_EV: f64 = 2.5e-4;
const POINTS: usize = 81;

/// A spectrum rising as ω² and falling to zero at 20 meV.
fn tabulated() -> Vec<f64> {
    (0..POINTS)
        .map(|i| {
            let x = i as f64 / (POINTS - 1) as f64;
            x * x * (1.0 - x.powi(4))
        })
        .collect()
}

fn spectrum() -> PhononSpectrum {
    PhononSpectrum::new(STEP_EV, tabulated()).expect("spectrum")
}

/// `∫ρ(ω)·f(ω) dω` over the spectrum as [`PhononSpectrum`] defines it,
/// by Simpson's rule on each segment.
fn over_spectrum(f: impl Fn(f64) -> f64) -> f64 {
    over_spectrum_in(200, f)
}

fn over_spectrum_in(n: usize, f: impl Fn(f64) -> f64) -> f64 {
    let rho = tabulated();
    let density = |omega: f64| {
        let i = ((omega / STEP_EV) as usize).min(POINTS - 2);
        if i == 0 {
            rho[1] * (omega / STEP_EV).powi(2)
        } else {
            rho[i] + (rho[i + 1] - rho[i]) * (omega / STEP_EV - i as f64)
        }
    };
    let simpson = |g: &dyn Fn(f64) -> f64| -> f64 {
        let h = STEP_EV / n as f64;
        (0..POINTS - 1)
            .map(|i| {
                let a = i as f64 * STEP_EV;
                (0..n)
                    .map(|k| {
                        let x = a + k as f64 * h;
                        h / 6.0 * (g(x) + 4.0 * g(x + 0.5 * h) + g(x + h))
                    })
                    .sum::<f64>()
            })
            .sum()
    };
    let weighted = |w: f64| {
        let w = w.max(1e-12);
        density(w) * f(w)
    };
    simpson(&weighted) / simpson(&|w| density(w))
}

fn power(exponent: f64) -> ResonanceData {
    let (x0, x1) = (1e-3, 1e3);
    let table = Tab1 {
        boundaries: vec![2],
        interp_codes: vec![if exponent == 0.0 { 2 } else { 5 }],
        points: vec![(x0, x0.powf(exponent)), (x1, x1.powf(exponent))],
    };
    ResonanceData {
        isotope: Isotope::new(73, 181).expect("isotope"),
        za: 73181,
        awr: AWR,
        smooth: SmoothCrossSections {
            total: Some(table),
            ..SmoothCrossSections::default()
        },
        ranges: Vec::new(),
    }
}

/// A constant cross section broadened over a Debye spectrum stays constant at
/// 0.5 eV, where the zero-phonon line weighs 2.5–35%, and at 197.5 eV.
#[test]
fn a_debye_cutoff_leaves_a_constant_cross_section_constant() {
    let spectrum = PhononSpectrum::debye(240.0, 200).expect("spectrum");
    let data = power(0.0);
    for kelvin in [301.79, 1093.0] {
        let broadened = broaden_in_lattice(&[0.5, 197.5], &data, kelvin, &spectrum, Channel::Total)
            .unwrap_or_else(|e| panic!("{kelvin} K: {e}"));
        for value in &broadened.values {
            assert!((value - 1.0).abs() <= 1e-9, "{kelvin} K: {value}");
        }
    }
}

#[test]
fn the_lattice_keeps_the_kernel_s_mass_mean_variance_and_skew() {
    let kt = BOLTZMANN_EV_PER_K * KELVIN;
    let coth = |w: f64| 1.0 / (w / (2.0 * kt)).tanh();
    let kt_eff = 0.5 * over_spectrum(|w| w * coth(w));
    let kt_eff_slope = 0.5
        * over_spectrum(|w| {
            let x = w / (2.0 * kt);
            w * x / (KELVIN * x.sinh().powi(2))
        });
    let skew = over_spectrum(|w| w * w);
    let energies = [8.0, 15.0, 30.0, 45.0];
    let broadened = |exponent: f64| {
        broaden_in_lattice(
            &energies,
            &power(exponent),
            KELVIN,
            &spectrum(),
            Channel::Total,
        )
        .expect("broadened")
    };
    let [one, first, second, third] = [0.0, 1.0, 2.0, 3.0].map(broadened);
    for (k, &e) in energies.iter().enumerate() {
        let r = e / AWR;
        let variance = 2.0 * r * kt_eff;
        assert!(
            (one.values[k] - 1.0).abs() <= 1e-10,
            "{e}: {}",
            one.values[k]
        );
        assert!(one.derivatives[k].abs() <= 1e-12, "{e}");
        assert!(
            (first.values[k] - e).abs() <= 1e-10 * e,
            "{e}: {}",
            first.values[k]
        );
        let spread = second.values[k] - e * e;
        assert!(
            (spread - variance).abs() <= 1e-8 * variance + 1e-14 * e * e,
            "{e}: {spread} {variance}"
        );
        let slope = second.derivatives[k];
        let expected = 2.0 * r * kt_eff_slope;
        assert!(
            (slope - expected).abs() <= 1e-8 * expected + 1e-14 * e * e,
            "{e}: {slope} {expected}"
        );
        let skewed = third.values[k] - e.powi(3) - 3.0 * e * variance;
        assert!(
            (skewed + r * skew).abs() <= 1e-5 * r * skew + 1e-13 * e.powi(3),
            "{e}: {skewed} {}",
            r * skew
        );
    }
}

fn simpson_weight(j: usize, last: usize, h: f64) -> f64 {
    let w = if j == 0 || j == last {
        1.0
    } else if j % 2 == 1 {
        4.0
    } else {
        2.0
    };
    w * h / 3.0
}

#[test]
fn a_resonance_broadened_in_the_lattice_is_the_direct_fourier_integral() {
    let isotope = synthetic_isotope(73, 181, 20.0, 0.01, 0.06);
    let plan = CrossSectionPlan::new(&isotope);
    let kt = BOLTZMANN_EV_PER_K * KELVIN;
    let coth = |w: f64| 1.0 / (w / (2.0 * kt)).tanh();
    let kt_eff = 0.5 * over_spectrum(|w| w * coth(w));
    let g0 = over_spectrum_in(40, |w| coth(w) / w);
    let energies = [19.8, 19.95, 20.0, 20.1, 20.4];
    let lattice = broaden_in_lattice(&energies, &isotope, KELVIN, &spectrum(), Channel::Total)
        .expect("broadened");
    for (k, &e) in energies.iter().enumerate() {
        let r = e / isotope.awr;
        assert!((-r * g0).exp() < 1e-20);
        let (end, dt) = ((40.0 / (r * kt_eff)).sqrt(), 0.04);
        let steps = 2 * (end / (2.0 * dt)).ceil() as usize;
        let psi: Vec<(f64, f64, f64, f64)> = (0..=steps)
            .map(|j| {
                let t = j as f64 * dt;
                let re = over_spectrum_in(40, |w| coth(w) * (w * t).cos() / w) - g0;
                let im = -over_spectrum_in(40, |w| (w * t).sin() / w);
                let magnitude = (r * re).exp();
                let weight = simpson_weight(j, steps, dt);
                (
                    t,
                    weight,
                    magnitude * (r * im).cos(),
                    magnitude * (r * im).sin(),
                )
            })
            .collect();
        let kernel = |epsilon: f64| -> f64 {
            psi.iter()
                .map(|&(t, w, re, im)| {
                    let (sin, cos) = (epsilon * t).sin_cos();
                    w * (cos * re - sin * im)
                })
                .sum::<f64>()
                / std::f64::consts::PI
        };
        let reach = 10.0 * (2.0 * r * kt_eff).sqrt();
        let (h, nodes) = (4e-4, 2 * (reach / 4e-4).ceil() as usize);
        let direct: f64 = (0..=nodes)
            .map(|m| {
                let epsilon = r - reach + m as f64 * h;
                simpson_weight(m, nodes, h)
                    * kernel(epsilon)
                    * plan.evaluate_one(e + r - epsilon).total
            })
            .sum();
        let value = lattice.values[k];
        assert!(
            (value - direct).abs() <= 1e-6 * direct,
            "{e}: {value} {direct}"
        );
    }
}

#[test]
fn the_temperature_slope_is_that_of_the_broadened_cross_section() {
    let isotope = synthetic_isotope(73, 181, 20.0, 0.01, 0.06);
    let energies = [19.7, 19.9, 20.0, 20.05, 20.3];
    let at = |kelvin: f64| {
        broaden_in_lattice(&energies, &isotope, kelvin, &spectrum(), Channel::Capture)
            .expect("broadened")
    };
    let (here, step) = (at(KELVIN), 0.05);
    let (up, down) = (at(KELVIN + step), at(KELVIN - step));
    for (k, energy) in energies.iter().enumerate() {
        let difference = (up.values[k] - down.values[k]) / (2.0 * step);
        let slope = here.derivatives[k];
        assert!(
            (slope - difference).abs() <= 1e-6 * slope.abs().max(1e-3 * here.values[k]),
            "{energy}: {slope} {difference}"
        );
    }
}

/// Spectra, temperatures, grids, masses, tables and spans the lattice kernel cannot
/// handle are refused; a scaled or band spectrum still broadens.
#[test]
fn invalid_spectra_inputs_and_unresolvable_spans_are_refused() {
    {
        for (step, density) in [
            (0.0, vec![0.0, 1.0]),
            (1e-3, vec![0.5, 1.0]),
            (1e-3, vec![0.0, -1.0, 1.0]),
            (1e-3, vec![0.0, 0.0]),
            (1e-3, vec![0.0]),
        ] {
            assert!(matches!(
                PhononSpectrum::new(step, density),
                Err(LatticeError::InvalidSpectrum(_))
            ));
        }
        assert!(PhononSpectrum::debye(0.0, 100).is_err());
        let isotope = synthetic_isotope(73, 181, 20.0, 0.01, 0.06);
        let broaden = |energies: &[f64], kelvin: f64| {
            broaden_in_lattice(energies, &isotope, kelvin, &spectrum(), Channel::Total)
        };
        assert!(matches!(
            broaden(&[20.0], 0.0),
            Err(LatticeError::InvalidTemperature(_))
        ));
        assert!(matches!(
            broaden(&[0.05, 20.0], KELVIN),
            Err(LatticeError::BelowZero(_))
        ));
        assert!(matches!(broaden(&[], KELVIN), Err(LatticeError::Grid(_))));
    }

    {
        let scaled = PhononSpectrum::new(1e-3, vec![0.0, 1e308, 1e308]).expect("scaled");
        assert_eq!(
            scaled,
            PhononSpectrum::new(1e-3, vec![0.0, 1.0, 1.0]).expect("unit")
        );
        assert!(PhononSpectrum::new(1e-320, vec![0.0, 1.0]).is_err());
        let one = power(0.0);
        let broaden = |data: &ResonanceData, energies: &[f64], kelvin: f64, s: &PhononSpectrum| {
            broaden_in_lattice(energies, data, kelvin, s, Channel::Total)
        };
        let massless = ResonanceData {
            awr: f64::NAN,
            ..one.clone()
        };
        assert!(matches!(
            broaden(&massless, &[20.0], KELVIN, &spectrum()),
            Err(LatticeError::Grid(_))
        ));
        let mut band = vec![0.0; 301];
        band[200] = 1.0;
        let band = PhononSpectrum::new(1e-4, band).expect("band");
        // A band narrower than the time span resolves keeps its weight over a constant.
        let lines = broaden(&one, &[2.0], 1.0, &band).expect("a band spectrum");
        assert!((lines.values[0] - 1.0).abs() <= 1e-7, "{}", lines.values[0]);
        let jump = constant_with(vec![(1e-3, 1.0), (20.0, 1.0), (20.0, 2.0), (1e3, 2.0)]);
        assert!(matches!(
            broaden(&jump, &[20.1], KELVIN, &spectrum()),
            Err(LatticeError::Jump(_))
        ));
        let narrow = synthetic_isotope(73, 181, 20.0, 5e-6, 5e-6);
        let many: Vec<f64> = (0..2000).map(|k| 19.0 + 1e-3 * k as f64).collect();
        assert!(matches!(
            broaden(&narrow, &many, KELVIN, &spectrum()),
            Err(LatticeError::TooMuchWork(_))
        ));
        let soft = PhononSpectrum::debye(1e-16, 2).expect("soft");
        assert!(matches!(
            broaden(&one, &[20.0], KELVIN, &soft),
            Err(LatticeError::TooManyPoints(_))
        ));
        // σ = E stays E at every temperature, and at 1 eV the zero-phonon line
        // weighs e^{−2W} ≈ 0.05.
        let energies = [1.0, 100.0];
        let wide = broaden(&power(1.0), &energies, KELVIN, &spectrum()).expect("each in reach");
        for (k, &e) in energies.iter().enumerate() {
            let (value, slope) = (wide.values[k], wide.derivatives[k]);
            assert!((value / e - 1.0).abs() <= 1e-7, "{e}: {value}");
            assert!(slope.abs() <= 1e-9 * value, "{e}: {slope}");
        }
    }
}

/// The text of the SAMMY case's file `name`.
fn sammy_clm(name: &str) -> String {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/sammy-clm");
    std::fs::read_to_string(dir.join(name)).expect(name)
}

/// The rows of the SAMMY case's table `name`.
fn rows<const N: usize>(name: &str) -> Vec<[f64; N]> {
    sammy_clm(name)
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| {
            let f: Vec<f64> = l
                .split_whitespace()
                .map(|x| x.parse().expect("number"))
                .collect();
            f.try_into().expect("columns")
        })
        .collect()
}

#[test]
fn a_resonance_broadened_in_the_lattice_matches_sammy_s_crystal_lattice_model() {
    let inp = parse_sammy_inp(&sammy_clm("clm.inp")).expect("inp");
    assert_eq!(inp.temperature_k, 293.16);
    let data =
        sammy_to_resonance_data(&inp, &parse_sammy_par(&sammy_clm("u238.par")).expect("par"))
            .expect("resonances");
    // SAMMY's crystal-lattice model recoils by E/(A + 1).
    let data = ResonanceData {
        awr: data.awr + 1.0,
        ..data
    };
    let spectrum_file = sammy_clm("taper.clm");
    let mut lines = spectrum_file
        .lines()
        .skip_while(|l| !l.starts_with("CONTINUOUS"))
        .skip(1);
    let header: Vec<f64> = lines
        .next()
        .expect("step")
        .split_whitespace()
        .map(|x| x.parse().expect("number"))
        .collect();
    let density: Vec<f64> = lines
        .take_while(|l| !l.trim().is_empty())
        .flat_map(|l| {
            l.split_whitespace()
                .map(|x| x.parse::<f64>().expect("number"))
        })
        .collect();
    assert_eq!(density.len(), header[1] as usize);
    let spectrum = PhononSpectrum::new(header[0], density).expect("spectrum");
    let answers: Vec<[f64; 3]> = rows("answers.txt");
    let energies: Vec<f64> = answers.iter().map(|a| a[0]).collect();
    let ours = broaden_in_lattice(
        &energies,
        &data,
        inp.temperature_k,
        &spectrum,
        Channel::Total,
    )
    .expect("broadened");
    for (k, &[energy, lattice, _]) in answers.iter().enumerate() {
        let residual = ours.values[k] / lattice - 1.0;
        assert!(residual.abs() <= 1e-5, "{energy}: {residual:e}");
    }
}

#[test]
fn a_weakly_bound_lattice_has_the_squared_norm_of_sammy_s_free_gas() {
    let inp = parse_sammy_inp(&sammy_clm("clm.inp")).expect("inp");
    let data =
        sammy_to_resonance_data(&inp, &parse_sammy_par(&sammy_clm("u238.par")).expect("par"))
            .expect("resonances");
    let spectrum = PhononSpectrum::debye(5.0, 2).expect("spectrum");
    let free_gas: Vec<[f64; 2]> = rows("free_gas.txt");
    let energies: Vec<f64> = free_gas.iter().map(|a| a[0]).collect();
    let ours = broaden_in_lattice(
        &energies,
        &data,
        inp.temperature_k,
        &spectrum,
        Channel::Total,
    )
    .expect("broadened");
    // Σσ² hardly sees a shift of the kernel, such as the free gas's 2.5kT/A;
    // here R = E/A leaves −2.7e-5 and R = E/(A + 1) leaves +1.45e-3.
    let ratio = ours.values.iter().map(|s| s * s).sum::<f64>()
        / free_gas.iter().map(|a| a[1] * a[1]).sum::<f64>()
        - 1.0;
    assert!(ratio.abs() <= 2.5e-4, "{ratio:e}");
}

fn constant_with(table: Vec<(f64, f64)>) -> ResonanceData {
    ResonanceData {
        smooth: SmoothCrossSections {
            total: Some(Tab1 {
                boundaries: vec![table.len()],
                interp_codes: vec![2],
                points: table,
            }),
            ..SmoothCrossSections::default()
        },
        ..power(0.0)
    }
}

#[test]
fn a_file_3_peak_narrower_than_the_phonon_step_is_broadened_with_its_area() {
    let (centre, half_width, height) = (20.0, 1e-4, 1000.0);
    let peak = constant_with(vec![
        (1e-3, 0.0),
        (centre - half_width, 0.0),
        (centre, height),
        (centre + half_width, 0.0),
        (1e3, 0.0),
    ]);
    let step = 3e-2;
    let energies: Vec<f64> = (0..=40).map(|k| 19.4 + step * k as f64).collect();
    let broadened = broaden_in_lattice(&energies, &peak, KELVIN, &spectrum(), Channel::Total)
        .expect("broadened");
    let area: f64 = broadened
        .values
        .windows(2)
        .map(|w| 0.5 * step * (w[0] + w[1]))
        .sum();
    let expected = height * half_width;
    assert!((area / expected - 1.0).abs() <= 1e-3, "{area} {expected}");
}

/// A level narrower than the phonon step, written as LRF=3 and as LRF=7,
/// broadens the same: the lattice step resolves the narrowest level of both forms.
#[test]
fn a_narrow_lrf7_level_broadens_as_its_lrf3_form() {
    let (e0, gn, gg, radius) = (20.0, 1e-4, 1e-4, 6.0);
    let lrf3 = synthetic_isotope(73, 181, e0, gn, gg);
    let awr = lrf3.awr;
    let pair = |mass_a: f64, mass_b: f64, spin_a: f64, mt: u32| ParticlePair {
        mass_a,
        mass_b,
        charge_a: 0.0,
        charge_b: 73.0,
        spin_a,
        spin_b: 0.0,
        q_value: 0.0,
        mt,
        penetrability: mt == 2,
        shift: false,
    };
    let channel = |pair: usize, radius: f64| RmlChannel {
        pair,
        l: 0,
        channel_spin: 0.5,
        boundary: 0.0,
        radius_phase: radius,
        radius_true: radius,
    };
    let rml = RmlRange {
        pairs: vec![pair(0.0, awr + 1.0, 1.0, 102), pair(1.0, awr, 0.5, 2)],
        incident_pair: 1,
        photon_pair: 0,
        spin_groups: vec![RmlSpinGroup {
            j: 0.5,
            parity: 1,
            channels: vec![channel(0, 0.0), channel(1, radius)],
            resonances: vec![RmlResonance {
                energy: e0,
                widths: vec![gg, gn],
            }],
            background: vec![],
        }],
    };
    let lrf7 = ResonanceData {
        ranges: vec![ResonanceRange {
            formalism: ResonanceFormalism::RMatrixLimited,
            scattering_radius: 0.0,
            naps: 0,
            l_groups: vec![],
            r_external: vec![],
            r_matrix_limited: Some(rml),
            ..lrf3.ranges[0].clone()
        }],
        ..lrf3.clone()
    };
    let energies = [19.8, 19.95, 20.0, 20.05, 20.2];
    let broaden = |data: &ResonanceData| {
        broaden_in_lattice(&energies, data, KELVIN, &spectrum(), Channel::Capture)
            .expect("broadened")
            .values
    };
    for (a, b) in broaden(&lrf3).iter().zip(broaden(&lrf7)) {
        assert!((a - b).abs() <= 1e-9 * a, "{a} {b}");
    }
}

use rand::{SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, Poisson};
use std::f64::consts::PI;
use std::fs::File;
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use tiff::encoder::{TiffEncoder, colortype::Gray32};

pub(super) const BINS: usize = 240;
pub(super) const SIDE: usize = 16;
pub(super) const PATH_M: f64 = 25.;
pub(super) const T0_US: f64 = 2.;
pub(super) const TEMPERATURE_K: f64 = 296.;
pub(super) const REFERENCE: [f64; 2] = [0.001, 0.001];
pub(super) const THIN: [f64; 2] = [0.00025, 0.00045];
pub(super) const THICK: [f64; 2] = [0.00065, 0.00035];

pub(super) fn edge(i: usize) -> f64 {
    221. + i as f64 * 0.25
}

pub(crate) fn shift_scale(source: &crate::state::AppState) -> (crate::state::AppState, f64) {
    let mut s = crate::jobs::snapshot(source)();
    let fit = s.pixel_fit_result.as_mut().unwrap();
    let r = std::sync::Arc::make_mut(fit.report.as_mut().unwrap());
    for (name, value) in [("time origin", 2.), ("flight path", 10.1)] {
        let e = r.estimates.iter_mut().find(|e| e.name == name).unwrap();
        e.bound = nereids_analysis::Bound::Free;
        e.value = value;
    }
    (
        s,
        nereids_core::units::EnergyScale {
            t0_us: 2.,
            flight_path_m: 10.1,
        }
        .energy_ev(405.),
    )
}

pub(crate) fn reference_energy(path: f64, time: f64) -> f64 {
    let beta = path * 1e6 / 299_792_458. / time;
    939_565_420.520_388_7 * (-0.5 * (-beta * beta).ln_1p()).exp_m1()
}

fn cross_section(time: f64, mass: f64, resonance: f64) -> f64 {
    let energy = reference_energy(PATH_M, time - T0_US);
    let speed = energy.sqrt();
    let thermal = (8.617333262e-5 * TEMPERATURE_K / mass).sqrt();
    let mut sum = 0.;
    for i in -32..=32 {
        let x = f64::from(i) * 0.1875;
        let v = speed + x * thermal;
        let e = v * v;
        let k2 = 2. * 939565420.52 * (mass / (mass + 1.)).powi(2) * e / 197326980.4_f64.powi(2);
        let gn = 0.15 * (e / resonance).sqrt();
        let total_width = gn + 0.8;
        let sigma = PI * gn * total_width
            / (100. * k2 * ((e - resonance).powi(2) + (total_width / 2.).powi(2)));
        sum += (-x * x).exp() * (v / speed).powi(2) * sigma;
    }
    sum * 0.1875 / PI.sqrt()
}

fn stack(dir: &Path, name: &str) -> TiffEncoder<BufWriter<File>> {
    TiffEncoder::new(BufWriter::new(File::create(dir.join(name)).unwrap())).unwrap()
}

fn attenuation(density: [f64; 2], xs: [f64; 2]) -> f64 {
    (-density[0] * xs[0] - density[1] * xs[1]).exp()
}

fn integrate<const N: usize>(response: impl Fn([f64; 2]) -> [f64; N]) -> Vec<[f64; N]> {
    let mut bins = vec![[0.; N]; BINS];
    let bin_width = edge(1) - edge(0);
    let step = bin_width / 16.;
    let start = edge(0) - 9.;
    let stop = edge(BINS) + 9.;
    let flux = 16000. / bin_width;
    let quadrature = [
        (-0.8611363115940526, 0.3478548451374539),
        (-0.3399810435848563, 0.6521451548625461),
        (0.3399810435848563, 0.6521451548625461),
        (0.8611363115940526, 0.3478548451374539),
    ];
    for i in 0..((stop - start) / step).round() as usize {
        let time = start + (i as f64 + 0.5) * step;
        let width = 1.0_f64.hypot((time - T0_US) * 0.01 / PATH_M);
        let fe = cross_section(time, 55., 48.);
        let f = cross_section(time, 19., 58.);
        let values = response([fe, f]);
        let first = ((time - 8. * width - edge(0)) / bin_width)
            .floor()
            .clamp(0., BINS as f64) as usize;
        let end = ((time + 8. * width - edge(0)) / bin_width)
            .ceil()
            .clamp(0., BINS as f64) as usize;
        for (bin, acc) in bins.iter_mut().enumerate().take(end).skip(first) {
            let middle = edge(bin) + 0.5 * bin_width;
            let probability = quadrature
                .iter()
                .map(|&(node, weight)| {
                    let offset = (middle + 0.5 * bin_width * node - time) / width;
                    weight * (-offset * offset).exp()
                })
                .sum::<f64>()
                * bin_width
                / (2. * PI.sqrt() * width);
            let incident = flux * step * probability;
            for (sum, value) in acc.iter_mut().zip(values) {
                *sum += incident * value;
            }
        }
    }
    bins
}

pub(super) fn transmission_mean_pulls() -> [f64; 2] {
    use ndarray::{Array2, array};

    let region_pull = |density| -> [f64; 2] {
        let bins: Vec<_> = integrate(|xs @ [fe, f]| {
            let t = attenuation(density, xs);
            [1., t, -fe * t, -f * t, fe * fe * t, fe * f * t, f * f * t]
        })
        .into_iter()
        .map(|[beam, sample, d_fe, d_f, h_fe, h_cross, h_f]| {
            let t = sample / beam;
            let weight = beam / (t * (1. + t));
            let ratio_bias = t / beam;
            let weight_cov = -(1. + 3. * t) / beam;
            let gradient = array![d_fe, d_f] / beam;
            let hessian = array![[h_fe, h_cross], [h_cross, h_f]] / beam;
            (weight, ratio_bias, weight_cov, gradient, hessian)
        })
        .collect();
        let information = Array2::from_shape_fn((2, 2), |(a, b)| {
            bins.iter()
                .map(|(w, _, _, j, _)| w * j[a] * j[b])
                .sum::<f64>()
        });
        let (aa, ab, bb) = (
            information[[0, 0]],
            information[[0, 1]],
            information[[1, 1]],
        );
        let covariance = array![[bb, -ab], [-ab, aa]] / (aa * bb - ab * ab);
        std::array::from_fn(|a| {
            let column = covariance.column(a);
            let se = column[a].sqrt();
            bins.iter()
                .map(|(w, r, q, j, h)| {
                    let jc = j.dot(&column);
                    let projection = w * jc;
                    let leverage = w * j.dot(&covariance.dot(j));
                    let curvature = (h * &covariance).sum();
                    let displacement = projection * (r + (1. - leverage) * q - 0.5 * curvature);
                    let studentization =
                        w * (jc * column.dot(&h.dot(&column)) + 0.5 * jc * jc * projection * q);
                    displacement / se + studentization / se.powi(3)
                })
                .sum::<f64>()
        })
    };
    let thin = region_pull(THIN);
    let thick = region_pull(THICK);
    std::array::from_fn(|a| (thin[a] + thick[a]) / 2.)
}

pub(crate) fn normalization_files(dir: &Path) -> PathBuf {
    for (name, counts) in [
        ("sample.tif", 50),
        ("open.tif", 100),
        ("reference-open.tif", 200),
    ] {
        let mut tiff = stack(dir, name);
        for frame in 0..4 {
            tiff.write_image::<Gray32>(4, 4, &[counts + frame; 16])
                .unwrap();
        }
    }
    let axis = dir.join("edges.txt");
    std::fs::write(
        &axis,
        (0..=4)
            .map(|i| format!("{}\n", edge(i)))
            .collect::<String>(),
    )
    .unwrap();
    axis
}

pub(super) fn generate(dir: &Path) -> PathBuf {
    let mut rng = StdRng::seed_from_u64(1947);
    let mut sample = stack(dir, "sample.tif");
    let mut open = stack(dir, "open.tif");
    let mut reference = stack(dir, "reference.tif");
    let mut reference_open = stack(dir, "reference-open.tif");
    for [thin, thick, reference_counts, open_counts] in integrate(|xs| {
        let [thin, thick, reference] = [THIN, THICK, REFERENCE].map(|d| attenuation(d, xs));
        [thin, thick, reference, 1.]
    }) {
        let beam = Poisson::new(open_counts).unwrap();
        let distributions = [thin, thick, reference_counts].map(|m| Poisson::new(m).unwrap());
        let mut frames = [[0u32; SIDE * SIDE]; 4];
        for i in 0..SIDE * SIDE {
            let half = usize::from(i % SIDE >= SIDE / 2);
            frames[0][i] = distributions[half].sample(&mut rng) as u32;
            frames[1][i] = beam.sample(&mut rng) as u32;
            frames[2][i] = distributions[2].sample(&mut rng) as u32;
            frames[3][i] = beam.sample(&mut rng) as u32;
        }
        for (encoder, frame) in [&mut sample, &mut open, &mut reference, &mut reference_open]
            .into_iter()
            .zip(frames)
        {
            encoder
                .write_image::<Gray32>(SIDE as u32, SIDE as u32, &frame)
                .unwrap();
        }
    }
    let path = dir.join("edges.txt");
    std::fs::write(
        &path,
        (0..=BINS)
            .map(|i| format!("{}\n", edge(i)))
            .collect::<String>(),
    )
    .unwrap();
    path
}

pub(crate) fn material(z: u32, a: u32) -> nereids_endf::resonance::ResonanceData {
    use nereids_endf::resonance::{
        LGroup, Resonance, ResonanceData, ResonanceFormalism, ResonanceRange,
    };
    let (mass, energy) = match (z, a) {
        (26, 56) => (55., 48.),
        (9, 19) => (19., 58.),
        _ => panic!("No synthetic evaluation for ({z},{a})"),
    };
    ResonanceData {
        evaluation: Default::default(),
        isotope: nereids_core::types::Isotope::new(z, a).unwrap(),
        za: z * 1000 + a,
        awr: mass,
        smooth: Default::default(),
        ranges: vec![ResonanceRange {
            energy_low: 1e-5,
            energy_high: 1e6,
            resolved: true,
            formalism: ResonanceFormalism::SLBW,
            target_spin: 0.,
            scattering_radius: 1e-5,
            naps: 1,
            ap_table: None,
            l_groups: vec![LGroup {
                l: 0,
                awr: mass,
                apl: 0.,
                qx: 0.,
                lrx: 0,
                resonances: vec![Resonance {
                    energy,
                    j: 0.5,
                    gn: 0.15,
                    gg: 0.8,
                    gfa: 0.,
                    gfb: 0.,
                }],
            }],
            rml: None,
            urr: None,
            r_external: vec![],
        }],
    }
}

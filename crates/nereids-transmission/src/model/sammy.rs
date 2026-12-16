use super::*;
use Parameter::Fixed;
use nereids_core::types::Isotope;
use nereids_endf::resonance::{
    LGroup, Resonance, ResonanceData, ResonanceFormalism, ResonanceRange,
};

fn check(
    input: [f64; 7],
    lines: [[f64; 3]; 3],
    deck: &str,
    curve: &str,
    expected_rows: usize,
    tolerance: f64,
) {
    let [temp, path, density, radius, dl, dg, de] = input;
    let awr = 55.419792158976;
    let [s_wave, p_wave] = [0, 1].map(|l| {
        let resonances = lines
            .iter()
            .enumerate()
            .filter(|(i, _)| (*i == 2) == (l == 1))
            .map(|(_, &[energy, gn, gg])| Resonance {
                energy,
                j: 0.5,
                gn,
                gg,
                gfa: 0.,
                gfb: 0.,
            })
            .collect();
        let group = LGroup {
            l,
            awr,
            apl: 0.,
            qx: 0.,
            lrx: 0,
            resonances,
        };
        ResonanceData {
            evaluation: Default::default(),
            isotope: Isotope::new(26, 56).unwrap(),
            za: 26056,
            awr,
            smooth: Default::default(),
            ranges: vec![ResonanceRange {
                energy_low: 1e-5,
                energy_high: 2e7,
                resolved: true,
                formalism: ResonanceFormalism::ReichMoore,
                target_spin: 0.,
                scattering_radius: radius,
                naps: 1,
                ap_table: None,
                l_groups: vec![group],
                rml: None,
                urr: None,
                r_external: vec![],
            }],
        }
    });
    let mut cards = deck
        .lines()
        .skip_while(|line| line.trim() != "TRANSMISSION")
        .skip(1);
    let weights = [0, 1].map(|l| {
        let header = cards.next().unwrap();
        let channel = cards.next().unwrap();
        assert_eq!(channel[18..20].trim().parse::<u32>().unwrap(), l);
        header[20..30].trim().parse::<f64>().unwrap()
    });
    let l = Layout {
        density_scales: vec![],
        densities: weights.map(|weight| Fixed(density * weight)).to_vec(),
        temperature_k: Fixed(temp),
        normalization: Normalization {
            reference_ev: 1150.,
            coefficients: [Fixed(1.), Fixed(0.), Fixed(0.)],
        },
        background: [Fixed(0.); 5],
        time_zero_us: Fixed(0.),
        path_m: Fixed(path),
        instrument: Instrument::Gaussian([
            Fixed(dg / (2. * 2.0_f64.ln().sqrt())),
            Fixed(dl / 6.0_f64.sqrt()),
            Fixed(de),
        ]),
    };
    let mut grid: Vec<f64> = Vec::new();
    let mut row_indices = Vec::new();
    let rows: Vec<(f64, f64)> = curve
        .lines()
        .skip(1)
        .map(|line| {
            let mut fields = line.split_whitespace();
            let energy = fields.next().unwrap().parse::<f64>().unwrap() * 1000.;
            let xs = fields.nth(2).unwrap().parse::<f64>().unwrap();
            (energy, xs)
        })
        .collect();
    assert_eq!(rows.len(), expected_rows);
    for &(e, _) in &rows {
        if let Some(&last) = grid.last() {
            let n = ((e - last) / 0.035_f64).ceil() as usize;
            grid.extend((1..n).map(|i| last + (e - last) * i as f64 / n as f64));
        }
        row_indices.push(grid.len());
        grid.push(e);
    }
    let times: Vec<_> = grid
        .iter()
        .map(|&e| EnergyScale::nominal(path).tof_us(e))
        .collect();
    let model =
        TransmissionModel::new(&times, &[vec![(&s_wave, 1.)], vec![(&p_wave, 1.)]], l).unwrap();
    let y = model.predict(&[]).unwrap();
    for ((e, xs), i) in rows.iter().zip(row_indices) {
        let expected = (-density * xs).exp();
        assert!(
            (y[i] - expected).abs() <= tolerance,
            "{e} eV: {} versus {expected}",
            y[i]
        );
    }
}

#[test]
fn tr007() {
    check(
        [329.0, 80.263, 0.2179, 6.0, 0.025, 0.022, 0.022],
        [
            [-2070.0, 186.6, 1.45],
            [27650.0, 1480.0, 1.4],
            [1151.07, 0.062, 0.6],
        ],
        include_str!(
            "../../../../tests/data/samtry/tr007_fe56_transmission_doppler_resolution/t007a.inp"
        ),
        include_str!(
            "../../../../tests/data/samtry/tr007_fe56_transmission_doppler_resolution/answers/raa.plt"
        ),
        99,
        // At saturation use absolute T: the 6.25-decay cutoff and 0.035 eV interpolation contribute <0.002.
        0.002,
    );
}

#[test]
fn tr022() {
    check(
        [181.0, 80.263, 0.0175, 6.003, 0.0249, 0.0219, 0.0217],
        [
            [-2070.0, 186.71, 1.45],
            [27651.0, 1479.7, 1.4],
            [1151.1, 0.059158, 0.58376],
        ],
        include_str!("../../../../tests/data/samtry/tr022_fe56_transmission_exp_tail/t022a.inp"),
        include_str!(
            "../../../../tests/data/samtry/tr022_fe56_transmission_exp_tail/answers/raa.plt"
        ),
        129,
        // The 6.25-decay cutoff, grid curvature and HEGA displacement (3kT/A times the T slope) give 0.0023.
        0.0023,
    );
}

#[test]
fn tr047() {
    check(
        [181.0, 80.263, 0.01754, 6.0, 0.025, 0.022, 0.022],
        [
            [-2070.0, 186.6, 1.45],
            [27650.0, 1480.0, 1.4],
            [1151.07, 0.062, 0.6],
        ],
        include_str!("../../../../tests/data/samtry/tr047_fe56_transmission_cooled/t047a.inp"),
        include_str!(
            "../../../../tests/data/samtry/tr047_fe56_transmission_cooled/answers/raa.plt"
        ),
        129,
        // The 6.25-decay cutoff plus the 0.035 eV interpolation allowance (0.000052 in T) gives 0.002.
        0.002,
    );
}

use super::*;
use Parameter::Fixed;
use nereids_core::types::Isotope;
use nereids_endf::resonance::{
    LGroup, Resonance, ResonanceData, ResonanceFormalism, ResonanceRange,
};

fn check(input: [f64; 7], lines: [[f64; 3]; 3], table: &[(f64, f64)], tolerance: f64) {
    let [temp, path, density, radius, dl, dg, de] = input;
    let awr = 55.419792158976;
    let mut groups = Vec::new();
    for l in [0, 1] {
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
        groups.push(LGroup {
            l,
            awr,
            apl: 0.,
            qx: 0.,
            lrx: 0,
            resonances,
        });
    }
    let m = ResonanceData {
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
            l_groups: groups,
            rml: None,
            urr: None,
            r_external: vec![],
        }],
    };
    let l = Layout {
        densities: vec![Fixed(density)],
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
    let mut ix = Vec::new();
    for &(e, _) in table {
        if let Some(&last) = grid.last() {
            let n = ((e - last) / 0.15_f64).ceil() as usize;
            grid.extend((1..n).map(|i| last + (e - last) * i as f64 / n as f64));
        }
        ix.push(grid.len());
        grid.push(e);
    }
    let times: Vec<_> = grid
        .iter()
        .map(|&e| EnergyScale::nominal(path).tof_us(e))
        .collect();
    let model = TransmissionModel::new(&times, &[vec![(&m, 1.)]], l).unwrap();
    let y = model.predict(&[]).unwrap();
    let mut sum = 0.;
    for ((e, xs), i) in table.iter().zip(ix) {
        let expected = (-density * xs).exp();
        eprintln!("SAMMY {temp} K {density} {e} eV: {} vs {expected}", y[i]);
        sum += (-y[i].ln() / density / xs - 1.).abs();
    }
    assert!(
        sum / (table.len() as f64) < tolerance,
        "mean relative apparent cross section error {}",
        sum / table.len() as f64
    );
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
        &[
            (1140.6261, 8.6257816),
            (1145.9555, 9.4755467),
            (1148.7416, 20.032155),
            (1151.3224, 46.734066),
            (1153.9118, 13.952478),
            (1156.727, 9.1453039),
            (1162.6068, 8.5385746),
        ],
        0.04,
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
        &[
            (1140.536, 8.6126113),
            (1143.942, 8.8455718),
            (1147.364, 10.400328),
            (1150.802, 75.25904),
            (1154.255, 11.034987),
            (1157.723, 8.8682081),
            (1161.207, 8.58471),
        ],
        0.02,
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
        &[
            (1142.8315, 8.7523365),
            (1146.2445, 9.5182069),
            (1149.6733, 39.814614),
            (1153.1183, 18.875981),
            (1156.5783, 9.1413789),
            (1160.0532, 8.6513303),
            (1163.5446, 8.510788),
        ],
        0.03,
    );
}

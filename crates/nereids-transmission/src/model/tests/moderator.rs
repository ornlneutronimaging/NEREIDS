use super::*;

fn fixture() -> (ResonanceData, Vec<f64>, Vec<f64>) {
    let tungsten = nereids_endf::parser::parse_endf(include_str!(
        "../../../../../tests/data/rml/W-182-lrf3.endf"
    ))
    .unwrap();
    storage_fixture(tungsten)
}

fn storage_model<'a>(
    limited: &'a ResonanceData,
    mid: &[f64],
    early: &[f64],
    level: usize,
) -> TransmissionModel<'a> {
    let shape = [
        Fixed(0.48),
        Fixed(0.27),
        Fixed(0.1),
        Free {
            start: 0.,
            lower: 0.,
            upper: 0.3,
        },
        Fixed(0.),
        Fixed(0.),
    ];
    let mut pulse = layout();
    pulse.densities = vec![Fixed(0.00018)];
    pulse.instrument = Instrument::Moderator(nereids_physics::resolution::Moderator::new(
        nereids_physics::resolution::ikeda_carpenter::SynthesisGrid {
            e_min_ev: 5.,
            e_max_ev: 300.,
            n_energies: 3,
            n_tau: 32,
        },
        shape,
    ));
    if let Instrument::Moderator(m) = &mut pulse.instrument {
        m.coverage = nereids_physics::resolution::KernelCoverage::nearest();
    }
    TransmissionModel::at_level(mid, &[vec![(limited, 1.)]], pulse, level, Some(early), None)
        .unwrap()
}

pub(super) fn storage_column() {
    let (limited, mid, early) = fixture();
    let model_at = |level| storage_model(&limited, &mid, &early, level);
    let response = |level, r: f64| {
        let m = model_at(level);
        let base = m.expand(&[0.]).unwrap();
        let rp = m
            .layout
            .instrument
            .build(&[0.48, 0.27, 0.1, r, 0., 0.], 25.)
            .unwrap();
        let grid = m.geometry(&Values::new(&base, 1), None, &[rp]).unwrap();
        let at = |v| m.evaluate(&[v], false, Some(&grid)).unwrap();
        (at(0.), at(r))
    };
    let h = 1e-4;
    let (a, b) = response(2, h);
    let (c, d) = response(3, h);
    let mut grid_error = 0.0_f64;
    let mut column_error = 0.0_f64;
    for ((((&a, &b), &c), &d), slope) in a
        .iter()
        .zip(&b)
        .zip(&c)
        .zip(&d)
        .zip(model_at(2).jacobian(&[0.]).unwrap())
    {
        grid_error = grid_error.max((a - c).abs()).max((b - d).abs());
        column_error = column_error.max((slope - (d - c) / h).abs());
        assert!(
            (a - c).abs().max((b - d).abs()) < 1e-8,
            "{} {}",
            a - c,
            b - d
        );
        assert!(
            (slope - (d - c) / h).abs() < 1e-5,
            "column {slope}, fine {}",
            (d - c) / h
        );
    }
    eprintln!("resonant moderator grid error {grid_error:e}, R column error {column_error:e}");
}

pub(super) fn storage_objective() {
    let (limited, mid, early) = fixture();
    let model_at = |level| storage_model(&limited, &mid, &early, level);
    let h = 1e-4;
    let target = model_at(2).predict(&[0.]).unwrap();
    let objective = |level, r| {
        model_at(level)
            .predict(&[r])
            .unwrap()
            .iter()
            .zip(&target)
            .map(|(y, t)| ((y - t) / 0.003).powi(2))
            .sum::<f64>()
    };
    let r = 0.13;
    let derivative = |level| (objective(level, r + h) - objective(level, r - h)) / (2. * h);
    let model = model_at(1);
    let score: f64 = model
        .predict(&[r])
        .unwrap()
        .iter()
        .zip(&target)
        .zip(model.jacobian(&[r]).unwrap())
        .map(|((y, t), j)| 2. * (y - t) * j / 0.003_f64.powi(2))
        .sum();
    let fine = derivative(2);
    let coarse = derivative(1);
    eprintln!(
        "full objective R derivative {fine:e}, shared-grid score {score:e}, refinement change {:e}",
        fine - coarse
    );
    assert!((fine - score).abs() < 1e-6 * fine.abs());
    assert!((fine - coarse).abs() < 1e-6 * fine.abs());
    let truncated = model_at(1);
    let target = truncated.predict(&[0.13]).unwrap();
    let perturbed = truncated.predict(&[0.13 + 1e-12]).unwrap();
    let delta: f64 = target
        .iter()
        .zip(perturbed)
        .map(|(a, b)| ((a - b) / 0.003).powi(2))
        .sum();
    assert!(delta < 1e-12);
    eprintln!("pre-origin objective change {delta:e}");
}

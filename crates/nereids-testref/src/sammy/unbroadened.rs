use super::{convert::sammy_to_resonance_data_multi, parse_sammy_par, read_conditions};
use nereids_endf::resonance::ResonanceData;
use nereids_physics::xs::CrossSectionPlan;

fn parameters(input: &str, parameters: &str) -> Vec<(ResonanceData, f64)> {
    let conditions = read_conditions(input, parameters).unwrap();
    let par = parse_sammy_par(parameters).unwrap();
    let mut data = sammy_to_resonance_data_multi(&conditions, &par).unwrap();
    for range in data.iter_mut().flat_map(|(d, _)| &mut d.ranges) {
        for group in &mut range.l_groups {
            group
                .resonances
                .retain(|r| r.gn != 0.0 || r.gg != 0.0 || r.gfa != 0.0 || r.gfb != 0.0);
        }
    }
    data
}

fn compare(data: &[(ResonanceData, f64)], rows: &[(f64, f64)]) {
    let plans: Vec<_> = data
        .iter()
        .map(|(m, w)| (CrossSectionPlan::new(m).unwrap(), w))
        .collect();
    for &(energy, expected) in rows {
        let total: f64 = plans
            .iter()
            .map(|(p, w)| p.evaluate_one(energy).unwrap().total * **w)
            .sum();
        let evaluate = |e| {
            plans
                .iter()
                .map(|(p, w)| p.evaluate_one(e).unwrap().total * **w)
                .sum::<f64>()
        };
        let de = 5e-7 * energy;
        let rounding = 5e-7 * expected
            + (evaluate(energy + de) - total)
                .abs()
                .max((evaluate(energy - de) - total).abs());
        assert!(
            (total - expected).abs() <= rounding,
            "{energy} eV: {total} vs {expected}, rounding {rounding}"
        );
    }
}

#[test]
fn tr101_aluminum_p_waves() {
    let data = parameters(
        include_str!("../../../../tests/data/samtry/tr101_al27_total_xs_new_format/t101a.inp"),
        include_str!("../../../../tests/data/samtry/tr101_al27_total_xs_new_format/t101a.par"),
    );
    compare(
        &data,
        &[
            (760010.07, 2.5587573),
            (779621.89, 3.9206691),
            (799951.97, 2.9819276),
        ],
    );
}

#[test]
fn tr037_nickel_reconstruction() {
    let data = parameters(
        include_str!(
            "../../../../tests/data/samtry/tr037_ni60_transmission_reconstruct/t037x06.inp"
        ),
        include_str!("../../../../tests/data/samtry/tr037_ni60_transmission_reconstruct/t006a.par"),
    );
    compare(
        &data,
        &[
            (120000.00, 4.4937403),
            (156436.58, 17.393764),
            (200000.00, 12.093972),
        ],
    );
}

#[test]
fn tr050_cobalt_total() {
    let data = super::parse_endf_deck(include_str!(
        "../../../../tests/data/samtry/tr050_co59_transmission_endf/t050a.end"
    ))
    .unwrap();
    compare(
        &[(data, 1.0)],
        &[
            (2000.0377, 1.3351456),
            (2424.3506, 1.1333623),
            (2999.9929, 1.4952868),
        ],
    );
}

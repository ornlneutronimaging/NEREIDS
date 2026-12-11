use crate::reich_moore::{cross_sections_at_energy, cross_sections_on_grid};
use nereids_endf::resonance::ResonanceFormalism;
use nereids_testref::fixtures::u238_with_formalism;
use std::f64::consts::PI;

#[test]
fn closed_competitive_channel_preserves_the_isolated_peak() {
    let k_fm = 0.000_351_489_230_253_588_25_f64;
    let expected = 4.0 * PI * 0.12 / (100.0 * k_fm.powi(2) * (0.12 + 0.08));
    for formalism in [ResonanceFormalism::SLBW, ResonanceFormalism::MLBW] {
        let mut data = u238_with_formalism(formalism);
        data.awr = 4.0;
        let range = &mut data.ranges[0];
        range.scattering_radius = 0.0;
        range.naps = 0;
        let group = &mut range.l_groups[0];
        group.awr = 4.0;
        let res = &mut group.resonances[0];
        res.energy = 4.0;
        res.gn = 0.12;
        res.gg = 0.08;
        let no_competition = cross_sections_at_energy(&data, 4.0);
        let group = &mut data.ranges[0].l_groups[0];
        group.qx = -8.0;
        group.lrx = 1;
        for xs in [
            cross_sections_at_energy(&data, 4.0),
            cross_sections_on_grid(&data, &[4.0])[0],
        ] {
            assert_eq!(xs.skipped_ranges, 0);
            assert_eq!(xs.total, no_competition.total);
            assert!((xs.total - expected).abs() < 1e-12 * expected);
        }
    }
}

#[test]
fn first_open_competitive_group_is_reported_at_threshold() {
    for formalism in [ResonanceFormalism::SLBW, ResonanceFormalism::MLBW] {
        let mut data = u238_with_formalism(formalism);
        let range = &mut data.ranges[0];
        let group = &mut range.l_groups[0];
        group.lrx = 1;
        group.qx = -80.0;
        let mut other = group.clone();
        other.l = 1;
        other.awr = 4.0;
        other.qx = -8.0;
        range.l_groups.push(other);
        let energies = [10.0_f64.next_down(), 10.0, 10.0_f64.next_up(), 11.0];
        let grid = cross_sections_on_grid(&data, &energies);
        for (i, energy) in energies.into_iter().enumerate() {
            for xs in [cross_sections_at_energy(&data, energy), grid[i]] {
                if i == 0 {
                    assert!(xs.total > 0.0);
                    assert_eq!(xs.skipped_ranges, 0);
                } else {
                    assert_eq!([xs.total, xs.elastic, xs.capture, xs.fission], [0.0; 4]);
                    assert_eq!(xs.skipped_ranges, 1);
                }
            }
        }
        for qx in [0.0, 8.0] {
            data.ranges[0].l_groups[1].qx = qx;
            for xs in [
                cross_sections_at_energy(&data, 1.0),
                cross_sections_on_grid(&data, &[1.0])[0],
            ] {
                assert_eq!((xs.total, xs.skipped_ranges), (0.0, 1));
            }
        }
    }
}

#[test]
fn mixed_ranges_recover_the_u238_peak() {
    let mut data = u238_with_formalism(ResonanceFormalism::MLBW);
    let mut upper = data.ranges[0].clone();
    upper.energy_low = 100.0;
    data.ranges[0].energy_high = upper.energy_low;
    let group = &mut data.ranges[0].l_groups[0];
    group.lrx = 1;
    group.qx = -10.0;
    data.ranges.push(upper);
    let grid = cross_sections_on_grid(&data, &[6.674, 20.0, 100.0]);
    for xs in [cross_sections_at_energy(&data, 6.674), grid[0]] {
        assert_eq!(xs.skipped_ranges, 0);
        assert!((xs.total - 23_994.272_125_701_58).abs() < 1e-8);
    }
    for xs in [cross_sections_at_energy(&data, 20.0), grid[1]] {
        assert_eq!((xs.total, xs.skipped_ranges), (0.0, 1));
    }
    assert!(grid[2].total > 0.0);
    assert_eq!(grid[2].skipped_ranges, 0);

    data.ranges[0].l_groups[0].lrx = 0;
    data.ranges[1].l_groups[0].lrx = 1;
    for xs in [
        cross_sections_at_energy(&data, 100.0),
        cross_sections_on_grid(&data, &[100.0])[0],
    ] {
        assert_eq!((xs.total, xs.skipped_ranges), (0.0, 1));
    }
}

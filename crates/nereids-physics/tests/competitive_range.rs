use nereids_endf::resonance::ResonanceFormalism;
use nereids_physics::reich_moore::{cross_sections_at_energy, cross_sections_on_grid};
use nereids_testref::fixtures::u238_with_formalism;

#[test]
fn competitive_width_range_is_skipped() {
    let mut data = u238_with_formalism(ResonanceFormalism::MLBW);
    data.ranges[0].l_groups[0].lrx = 1;
    assert_eq!(cross_sections_at_energy(&data, 6.674).total, 0.0);
    assert_eq!(cross_sections_on_grid(&data, &[6.674])[0].total, 0.0);
}

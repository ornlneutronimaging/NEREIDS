use nereids_endf::resonance::ResonanceFormalism;
use nereids_physics::xs::CrossSectionPlan;
use nereids_testref::fixtures::u238_with_formalism_wide_range;
#[test]
fn slbw_capture_scales_as_one_over_v_below_resonance() {
    let data = u238_with_formalism_wide_range(ResonanceFormalism::SLBW);
    let e_lo = 0.001_f64;
    let e_hi = 4.0 * e_lo;

    let plan = CrossSectionPlan::new(&data).unwrap();
    let xs_lo = plan.evaluate_one(e_lo).unwrap();
    let xs_hi = plan.evaluate_one(e_hi).unwrap();
    let ratio = xs_lo.capture / xs_hi.capture;
    assert!((ratio - 2.0).abs() < 0.02, "capture ratio {ratio}");
}
#[test]
fn mlbw_capture_scales_as_one_over_v_below_resonance() {
    let data = u238_with_formalism_wide_range(ResonanceFormalism::MLBW);
    let e_lo = 0.001_f64;
    let e_hi = 4.0 * e_lo;
    let plan = CrossSectionPlan::new(&data).unwrap();
    let xs_lo = plan.evaluate_one(e_lo).unwrap();
    let xs_hi = plan.evaluate_one(e_hi).unwrap();

    let ratio = xs_lo.capture / xs_hi.capture;
    assert!((ratio - 2.0).abs() < 0.02, "capture ratio {ratio}");
}

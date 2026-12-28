use super::*;
use crate::state::{AppState, SpectrumAxis};
use egui_plot::{PlotBounds, PlotMemory};

pub(super) fn manual(ctx: &egui::Context, results: bool) -> PlotBounds {
    let id = egui::Id::new(("spectrum range", results));
    let mut mem = PlotMemory::load(ctx, id).unwrap();
    let mut zoom = *mem.bounds();
    zoom.expand_x(-zoom.width() * 0.1);
    mem.auto_bounds.x = false;
    mem.set_bounds(zoom);
    mem.store(ctx, id);
    zoom
}

pub(super) fn bounds(ctx: &egui::Context) -> PlotBounds {
    ctx.data(|d| d.get_temp(egui::Id::new("spectrum bounds")))
        .unwrap()
}

pub(super) fn file_path(source: &AppState) {
    let mut s = crate::jobs::snapshot(source)();
    s.input_mode = crate::state::InputMode::TransmissionTiff;
    s.fit_input = crate::state::FitInput::NormalizedTransmission;
    s.selected_pixel = Some((0, 0));
    s.axis.unit = nereids_analysis::SpectrumUnit::EnergyEv;
    s.axis.kind = nereids_analysis::SpectrumValueKind::BinCenters;
    s.axis.values = s.energies.clone().unwrap();
    s.guided_step = GuidedStep::Analyze;
    s.analyze_spectrum_axis = SpectrumAxis::TofMicroseconds;
    s.before_calibration = Some(nereids_analysis::Geometry {
        flight_path_m: Some(23.1),
        ..s.geometry
    });
    let mut view = Harness::builder().build_ui_state(crate::guided::analyze::analyze_step, s);
    manual(&view.ctx, false);
    let s = view.state_mut();
    s.before_calibration.as_mut().unwrap().flight_path_m = Some(30.);
    let time = nereids_analysis::detector_time(s.axis.values[0], s.fit_geometry()).unwrap();
    view.run_steps(2);
    assert!(
        bounds(&view.ctx).range_x().contains(&time),
        "{time} {:?}",
        bounds(&view.ctx)
    );
    view.state_mut()
        .before_calibration
        .as_mut()
        .unwrap()
        .time_zero_us = None;
    view.step();
    view.get_by_label("Check the flight path and time origin in Set up.");
}

pub(super) fn loading(source: &AppState) {
    use crate::guided::analyze::run::inspect;
    let mut s = crate::jobs::snapshot(source)();
    s.map_cursor = Some((0, 0));
    inspect(&mut s, 0, 0).unwrap();
    s.fit_energy_range = Some((2., 2.5));
    s.geometry.flight_path_m = Some(30.);
    s.paused.insert(crate::notice::Operation::Inspect);
    let mut view = Harness::builder().build_ui_state(crate::guided::results::results_step, s);
    let zoom = manual(&view.ctx, true);
    view.state_mut().map_cursor = Some((0, 1));
    view.run_steps(2);
    view.get_by_label("Current data only.");
    assert_eq!(bounds(&view.ctx).range_x(), zoom.range_x());
    inspect(view.state_mut(), 0, 1).unwrap();
    view.run_steps(2);
    assert_eq!(bounds(&view.ctx).range_x(), zoom.range_x());
}

use super::*;

pub(super) fn energy(root: &std::path::Path, sample: &std::path::Path) {
    use nereids_io::spectrum::SpectrumUnit::EnergyEv;
    let values = root.join("energy.txt");
    std::fs::write(&values, "48\n49\n50\n51\n").unwrap();
    for early in [true, false] {
        let mut gui = start();
        step(&mut gui, GuidedStep::Load);
        pick(&mut gui, "Sample folder", sample);
        press(&mut gui, "Pre-normalized transmission");
        gui.run_steps(3);
        pick(&mut gui, "Spectrum file", &values);
        if early {
            activate(&mut gui, Role::RadioButton, "Energy (eV)");
        }
        dispatch(&mut gui, Role::Button, "Axis values");
        if !early {
            activate(&mut gui, Role::RadioButton, "Energy (eV)");
        }
        let s = &mut gui.state_mut().state;
        assert_eq!(s.axis.unit, EnergyEv);
        s.unweighted = true;
        s.geometry.flight_path_m = Some(25.);
        s.geometry.time_zero_us = Some(0.);
        crate::guided::normalize::prepare_transmission(s);
        assert_eq!(
            s.energies.as_ref().unwrap().as_slice(),
            &[48., 49., 50., 51.]
        );
        gui.run_steps(3);
        pick(&mut gui, "Spectrum file", &values);
        press(&mut gui, "Replace");
        activate(&mut gui, Role::RadioButton, crate::quantity::TIME_AXIS);
        press(&mut gui, "Cancel spectrum change");
        assert_eq!(gui.state().state.axis.unit, EnergyEv);
        assert!(gui.state().state.normalized.is_some());
    }
}

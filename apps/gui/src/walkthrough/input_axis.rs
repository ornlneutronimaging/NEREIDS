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
        let other = root.join("other-axis.txt");
        std::fs::write(&other, "710\n720\n730\n740\n").unwrap();
        if early {
            std::fs::copy(&other, &values).unwrap();
            press(&mut gui, "Reload files");
            press(&mut gui, "Replace");
            gui.get_by_label("Choose time or energy for this spectrum.");
            press(&mut gui, "Cancel spectrum change");
            assert_eq!(gui.state().state.axis.unit, EnergyEv);
            assert!(gui.state().state.normalized.is_some());
            std::fs::write(&values, "48\n49\n50\n51\n").unwrap();
        }
        pick(&mut gui, "Choose sample", &root.join("sample.tif"));
        press(&mut gui, "Replace");
        press(&mut gui, "Pre-normalized transmission");
        if early {
            activate(&mut gui, Role::RadioButton, crate::quantity::TIME_AXIS);
        }
        pick(&mut gui, "Spectrum file", &other);
        if !early {
            gui.get_by_label("Choose time or energy for this spectrum.");
            activate(&mut gui, Role::RadioButton, crate::quantity::TIME_AXIS);
        }
        press(&mut gui, "Axis values");
        let s = &mut gui.state_mut().state;
        assert_eq!(
            s.axis.unit,
            nereids_io::spectrum::SpectrumUnit::TofMicroseconds
        );
        assert_eq!(s.axis.values, [710., 720., 730., 740.]);
        s.unweighted = true;
        s.geometry.flight_path_m = Some(25.);
        s.geometry.time_zero_us = Some(0.);
        crate::guided::normalize::prepare_transmission(s);
        assert!(s.energies.as_ref().unwrap()[0] < 10.);
    }
}

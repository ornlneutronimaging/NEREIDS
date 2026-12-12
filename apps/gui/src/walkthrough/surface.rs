use super::*;
use crate::state::{FitInput, InputMode};
use std::path::Path;
use tiff::encoder::{TiffEncoder, colortype::Gray32Float};

const KINDS: [InputMode; 4] = [
    InputMode::TiffPair,
    InputMode::TransmissionTiff,
    InputMode::Hdf5Histogram,
    InputMode::Hdf5Event,
];

pub(super) fn defaults(index: usize) {
    let kind = KINDS[index];
    let mut gui = start();
    gui.set_size(egui::vec2(1024., 700.));
    flow(&mut gui, kind, |gui, _| layout(gui), true);
    if index == 0 || index == 2 {
        extras(&mut gui, |gui, name| {
            if name == "map" {
                layout(gui)
            }
        });
    }
}

fn layout(gui: &Gui) {
    let state = &gui.state().state;
    assert!(!state.expert);
    let step = state.guided_step;
    let ctx = state.egui_ctx.as_ref().unwrap();
    let screen = ctx.content_rect();
    let accent = crate::theme::ThemeColors::from_ctx(ctx).accent;
    let filled = gui
        .output()
        .shapes
        .iter()
        .filter(
            |s| matches!(&s.shape,egui::Shape::Rect(r) if r.fill==accent && r.rect.height()>10.),
        )
        .count();
    assert!(filled <= 1, "{step:?}: {filled} filled actions");
    let mut controls: Vec<(String, egui::Rect)> = Vec::new();
    for node in gui.query_all(By::new()) {
        let n = node.accesskit_node();
        if !matches!(
            n.role(),
            Role::Button
                | Role::CheckBox
                | Role::ComboBox
                | Role::RadioButton
                | Role::Slider
                | Role::SpinButton
                | Role::Link
                | Role::TextInput
                | Role::Switch
                | Role::DisclosureTriangle
        ) {
            continue;
        }
        let rect = node.rect();
        let name = n.label().unwrap_or_else(|| format!("{:?}", n.role()));
        if [
            "Transmission",
            "Measured",
            "Fit",
            "c · OB",
            "TOF position",
            "Fitted",
            "Expected sample",
            "Expected open",
        ]
        .contains(&name.as_str())
            && n.role() == Role::CheckBox
        {
            continue;
        }
        assert!(
            screen.contains_rect(rect) && rect.is_positive(),
            "{step:?}: {name} clipped {rect:?}"
        );
        for (other, b) in &controls {
            assert!(
                !rect.shrink(0.5).intersects(b.shrink(0.5)),
                "{step:?}: {name} {rect:?} overlaps {other} {b:?}"
            );
        }
        controls.push((name, rect));
    }
    let count = controls
        .iter()
        .filter(|(name, r)| !(r.top() < 48. && name.chars().any(|c| c.is_ascii_digit())))
        .count();
    assert!((1..=14).contains(&count), "{step:?}: {count} {controls:?}");
    eprintln!(
        "{:?} {step:?} controls={count} filled={filled}",
        state.input_mode
    );
}

fn flow(gui: &mut Gui, kind: InputMode, mut visit: impl FnMut(&mut Gui, &str), extended: bool) {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data");
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let path = fixtures.join("missing-flight-path.h5");
    let is_transmission = kind == InputMode::TransmissionTiff;
    let stack = |name: &str, value: f32| {
        let file = root.join(name);
        let mut writer = TiffEncoder::new(std::fs::File::create(&file).unwrap()).unwrap();
        let mut pixels = [value; 64];
        if name == "sample.tif" {
            for (i, pixel) in pixels.iter_mut().enumerate() {
                let (x, y) = (i % 8, i / 8);
                if x < 2 || y < 2 || x > 5 || y > 5 {
                    *pixel = 80.;
                }
                if x == 2 || y == 2 {
                    *pixel = 30.;
                }
            }
        }
        for _ in 0..16 {
            writer.write_image::<Gray32Float>(8, 8, &pixels).unwrap();
        }
        file
    };
    let sample = match kind {
        InputMode::TiffPair => stack("sample.tif", 50.),
        InputMode::TransmissionTiff => stack("transmission.tif", 0.5),
        _ => path.clone(),
    };
    let axis = root.join("edges.txt");
    std::fs::write(
        &axis,
        (0..=16)
            .map(|i| format!("{}\n", 400 + i * 10))
            .collect::<String>(),
    )
    .unwrap();
    gui.run_steps(3);
    visit(gui, "home");
    pick(gui, "Open data", &sample);
    if kind == InputMode::Hdf5Event {
        combo(gui, "Input kind", "Event file");
        let s = &mut gui.state_mut().state;
        s.event_n_bins = 16;
        s.event_tof_min_us = 400.;
        s.event_tof_max_us = 560.;
    }
    if matches!(kind, InputMode::TransmissionTiff | InputMode::TiffPair) {
        pick(gui, "Spectrum file", &axis);
    }
    if is_transmission {
        pick(gui, "Supply uncertainties", &stack("uncertainty.tif", 0.01));
    } else {
        let open = if kind == InputMode::TiffPair {
            stack("beam.tif", 100.)
        } else {
            path
        };
        pick(gui, "Open beam", &open);
        if kind == InputMode::Hdf5Event {
            press(gui, "Bin events");
        }
    }
    assert_eq!(gui.state().state.input_mode, kind);
    visit(gui, "load");
    press(gui, "Continue to Set up");
    let mut source = crate::state::AppState::default();
    crate::project::load_project_from_path(&mut source, &fixtures.join("single-pixel.h5"));
    let s = &mut gui.state_mut().state;
    s.isotope_entries = source.isotope_entries;
    s.counts_settings = source.counts_settings;
    s.transmission_settings = source.transmission_settings;
    crate::panel_settings::apply(s);
    gui.run_steps(2);
    number(gui, "Flight path (m)", 12.5);
    number(gui, "Time origin (µs)", 0.);
    visit(gui, "setup");
    if extended {
        shortcut(gui, egui::Modifiers::COMMAND, egui::Key::S);
        assert!(gui.state().state.show_save_modal);
        press(gui, "Cancel");
        let saved = root.join("setup.nrd.h5");
        save(gui, &saved);
        pick(gui, "Open project", &saved);
        assert_eq!(gui.state().state.guided_step, GuidedStep::Configure);
        assert!(!gui.state().state.has_results());
    }
    press(gui, "Continue to Normalize");
    visit(gui, "normalize");
    press(
        gui,
        if is_transmission {
            "Prepare transmission"
        } else {
            "Normalize"
        },
    );
    visit(gui, "preview");
    press(gui, "Continue to Analyze");
    let expected = if is_transmission {
        FitInput::NormalizedTransmission
    } else {
        FitInput::RawCounts
    };
    assert_eq!(gui.state().state.fit_input, expected);
    visit(gui, "analyze");
    press(gui, "Fit pixel");
    assert_eq!(
        gui.state().state.guided_step,
        GuidedStep::Results,
        "{}",
        gui.state().state.status_message
    );
    visit(gui, "results");
    if extended {
        let before = gui
            .state()
            .state
            .pixel_fit_result
            .as_ref()
            .unwrap()
            .densities
            .clone();
        press(gui, "Export");
        pick(gui, "Choose export folder", root);
        press(gui, "Export results");
        assert!(root.join("fit.json").is_file());
        let saved = root.join("fit.nrd.h5");
        save(gui, &saved);
        for _ in 0..5 {
            shortcut(gui, egui::Modifiers::ALT, egui::Key::ArrowLeft);
        }
        press(gui, "fit.nrd.h5");
        let state = &gui.state().state;
        assert_eq!(state.guided_step, GuidedStep::Results);
        assert_eq!(state.pixel_fit_result.as_ref().unwrap().densities, before);
    }
}

#[test]
#[ignore = "slow: four input kinds through export and project reload with optional gallery rendering"]
fn input_round_trips() {
    #[cfg(not(feature = "gallery"))]
    for kind in KINDS {
        let mut gui = start();
        gui.set_size(egui::vec2(1440., 900.));
        flow(&mut gui, kind, |gui, _| layout(gui), true);
        extras(&mut gui, |_, _| {});
    }
    #[cfg(feature = "gallery")]
    capture();
}

fn extras(gui: &mut Gui, mut visit: impl FnMut(&mut Gui, &str)) {
    for name in ["Residuals", "Provenance", "Export"] {
        press(gui, name);
        visit(gui, name);
    }
    press(gui, "Fit");
    tools::tool_round_trip(gui, &mut visit);
    press(gui, "Save");
    visit(gui, "save");
    press(gui, "Cancel");
    let prev = |gui: &mut Gui| shortcut(gui, egui::Modifiers::ALT, egui::Key::ArrowLeft);
    prev(gui);
    activate(gui, Role::CheckBox, "Expert");
    visit(gui, "analyze-expert");
    activate(gui, Role::CheckBox, "Expert");
    combo(gui, "Fit target", "Map");
    press(gui, "Fit map");
    let start = Instant::now();
    while gui.state().state.is_fitting {
        assert!(start.elapsed() < Duration::from_secs(2));
        gui.step();
    }
    gui.run_steps(3);
    assert_eq!(gui.state().state.guided_step, GuidedStep::Results);
    visit(gui, "map");
    combo(gui, "Map", "Fit quality");
    visit(gui, "fit-quality");
    press(gui, "Summary");
    visit(gui, "summary");
    prev(gui);
    combo(gui, "Fit target", "Pixel");
    press(gui, "Fit pixel");
    press(gui, "Inspect map");
    assert!(gui.state().state.inspecting_map());
    press(gui, "Single fit");
    assert!(!gui.state().state.inspecting_map());
    assert!(gui.state().state.pixel_fit_result.is_some());
    prev(gui);
    prev(gui);
    activate(gui, Role::CheckBox, "Expert");
    visit(gui, "normalize-expert");
    prev(gui);
    visit(gui, "setup-expert");
    gui.get_by_label("Calibrate from a reference sample")
        .click_accesskit();
    gui.run_steps(16);
    visit(gui, "reference");
    prev(gui);
    visit(gui, "load-expert");
    activate(gui, Role::CheckBox, "Expert");
    prev(gui);
    press(gui, "Periodic table");
    visit(gui, "periodic-table");
    press(gui, "Close");
    tools::tool_round_trip(gui, |gui, s| visit(gui, &format!("home-{s}")));
}

#[cfg(feature = "gallery")]
fn capture() {
    use crate::state::ThemePreference;
    use std::io::Write;
    let output = std::path::PathBuf::from(
        std::env::var_os("NEREIDS_GALLERY_DIR").expect("Set NEREIDS_GALLERY_DIR"),
    );
    std::fs::create_dir_all(&output).unwrap();
    let mut index = std::fs::File::create(output.join("index.md")).unwrap();
    writeln!(index, "# NEREIDS desktop screens").unwrap();
    for (width, height) in [(1440, 900), (1024, 700)] {
        for (theme, preference) in [
            ("light", ThemePreference::Light),
            ("dark", ThemePreference::Dark),
        ] {
            for kind in KINDS {
                let mut gui = Harness::builder()
                    .with_size([width as f32, height as f32])
                    .with_pixels_per_point(1.)
                    .wgpu()
                    .build_eframe(|cc| {
                        egui_extras::install_image_loaders(&cc.egui_ctx);
                        crate::theme::configure_fonts(&cc.egui_ctx);
                        let mut app = NereidsApp::new(&cc.egui_ctx, None);
                        app.state.theme_preference = preference;
                        app.state.file_dialogs.test_picks = Some(Default::default());
                        app
                    });
                writeln!(index, "\n## {kind:?} · {theme} · {width} × {height}\n").unwrap();
                let mut record = |gui: &mut Gui, screen: &str| {
                    gui.remove_cursor();
                    gui.run_steps(3);
                    let image = gui.render().unwrap();
                    assert_eq!(image.dimensions(), (width, height));
                    let slug = screen.to_lowercase().replace(' ', "-");
                    let name = format!("{kind:?}-{slug}-{theme}-{width}.png");
                    image.save(output.join(&name)).unwrap();
                    writeln!(index, "- [{screen}]({name})").unwrap();
                };
                flow(&mut gui, kind, &mut record, false);
                if width == 1440 && matches!(kind, InputMode::TiffPair | InputMode::Hdf5Histogram) {
                    extras(&mut gui, &mut record);
                }
            }
        }
    }
}

pub(super) fn preferences() {
    use crate::state::ThemePreference;
    struct Storage(std::collections::HashMap<String, String>);
    impl eframe::Storage for Storage {
        fn get_string(&self, key: &str) -> Option<String> {
            self.0.get(key).cloned()
        }
        fn set_string(&mut self, key: &str, value: String) {
            self.0.insert(key.into(), value);
        }
        fn flush(&mut self) {}
    }
    let mut storage = Storage(Default::default());
    let mut gui = start();
    activate(&mut gui, Role::CheckBox, "Expert");
    press(&mut gui, "Help");
    press(&mut gui, "Dark");
    eframe::App::save(gui.state_mut(), &mut storage);
    let saved = NereidsApp::new(&egui::Context::default(), Some(&storage));
    assert!(saved.state.expert);
    assert_eq!(saved.state.theme_preference, ThemePreference::Dark);
}

use super::*;
use std::path::Path;
use tiff::encoder::{TiffEncoder, colortype::Gray32Float};

fn transmission(root: &Path, gui: &Gui) {
    let norm = gui.state().state.normalized.as_ref().unwrap();
    for (name, data) in [
        ("transmission.tif", &norm.transmission),
        ("uncertainty.tif", &norm.uncertainty),
    ] {
        let mut out = TiffEncoder::new(std::io::BufWriter::new(
            std::fs::File::create(root.join(name)).unwrap(),
        ))
        .unwrap();
        for frame in data.outer_iter() {
            let pixels: Vec<f32> = frame.iter().map(|v| *v as f32).collect();
            out.write_image::<Gray32Float>(frame.ncols() as u32, frame.nrows() as u32, &pixels)
                .unwrap();
        }
    }
}

pub(super) fn capture() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let edges = fixture::generate(root);
    #[cfg(feature = "gallery")]
    let mut index = Index::new();
    for counts in [true, false] {
        let path = if counts { "counts" } else { "transmission" };
        #[cfg(feature = "gallery")]
        let mut gui = Harness::builder()
            .with_size([1440., 900.])
            .with_pixels_per_point(1.)
            .wgpu()
            .build_eframe(app);
        #[cfg(not(feature = "gallery"))]
        let mut gui = start();
        #[cfg(feature = "gallery")]
        let mut visit = |gui: &mut Gui, name: &str| index.record(gui, path, name);
        #[cfg(not(feature = "gallery"))]
        let mut visit = |_: &mut Gui, _: &str| {};
        gui.run_steps(4);
        visit(&mut gui, "home");
        if counts {
            press(&mut gui, "Periodic table");
            visit(&mut gui, "periodic-table");
            press(&mut gui, "Close");
            tools::tool_round_trip(&mut gui, |gui, s| visit(gui, &format!("home-{s}")));
        }
        let sample = if counts {
            "sample.tif"
        } else {
            "transmission.tif"
        };
        pick(&mut gui, "Open data", &root.join(sample));
        configuration::tiff_kind(&mut gui, counts);
        configuration::axis(&mut gui, &edges);
        if counts {
            pick(&mut gui, "Choose open beam", &root.join("open.tif"));
        } else {
            pick(
                &mut gui,
                "Supply uncertainties",
                &root.join("uncertainty.tif"),
            );
        }
        visit(&mut gui, "load");
        press(&mut gui, "Continue to Set up");
        visit(&mut gui, "setup-empty");
        configure(&mut gui);
        visit(&mut gui, "setup-expert");
        let mode = gui.state().state.resolution_mode.clone();
        let enabled = gui.state().state.resolution_enabled;
        combo(&mut gui, "Family", "Moderator");
        assert_eq!(
            gui.state().state.resolution_mode,
            crate::state::ResolutionMode::moderator()
        );
        visit(&mut gui, "setup-moderator");
        gui.state_mut().state.resolution_mode = mode;
        gui.state_mut().state.resolution_enabled = enabled;
        activate(&mut gui, Role::CheckBox, "Expert");
        visit(&mut gui, "setup");
        press(&mut gui, "Continue to Normalize");
        if counts {
            number(&mut gui, "Exposure ratio", 1.);
        }
        visit(&mut gui, "normalize");
        press(
            &mut gui,
            if counts {
                "Normalize"
            } else {
                "Prepare transmission"
            },
        );
        visit(&mut gui, "preview");
        if counts {
            transmission(root, &gui);
        }
        press(&mut gui, "Continue to Analyze");
        assert_eq!(
            gui.state().state.fit_input == crate::state::FitInput::RawCounts,
            counts
        );
        surface::check_defaults(&gui);
        experiment::set_temperature(&mut gui, 293.6);
        visit(&mut gui, "analyze");
        activate(&mut gui, Role::CheckBox, "Expert");
        visit(&mut gui, "analyze-expert");
        activate(&mut gui, Role::CheckBox, "Expert");
        gui.get(By::new().role(Role::Button).label("Fit pixel"))
            .click_accesskit();
        gui.run_steps(4);
        feedback::settle(&mut gui);
        check_status(&gui);
        assert_eq!(gui.state().state.guided_step, GuidedStep::Results);
        let values = gui
            .state()
            .state
            .pixel_fit_result
            .as_ref()
            .unwrap()
            .densities
            .clone();
        eprintln!("{path} densities {values:?}");
        assert_eq!(values.len(), 2);
        visit(&mut gui, "results");
        for name in ["Residuals", "Provenance", "Export"] {
            press(&mut gui, name);
            visit(&mut gui, name);
        }
        press(&mut gui, "Fit");
        if counts {
            tools::tool_round_trip(&mut gui, &mut visit);
        }
        press(&mut gui, "Save");
        visit(&mut gui, "save");
        press(&mut gui, "Cancel");
        #[cfg(not(feature = "gallery"))]
        surface::round_trip(&mut gui, root);
        step(&mut gui, GuidedStep::Analyze);
        combo(&mut gui, "Fit target", "Map");
        press(&mut gui, "Fit map");
        let since = Instant::now();
        feedback::settle_for(&mut gui, Duration::from_secs(240));
        gui.run_steps(4);
        let map = gui.state().state.spatial_result.as_ref().unwrap();
        assert_eq!(map.n_total.unwrap(), fixture::SIDE * fixture::SIDE);
        eprintln!(
            "{path} map {} / {} in {:?}",
            map.n_converged.unwrap(),
            map.n_total.unwrap(),
            since.elapsed()
        );
        visit(&mut gui, "map");
        combo(&mut gui, "Map", "Fit statistic");
        visit(&mut gui, "fit-quality");
        combo(&mut gui, "Map", "Fit status");
        visit(&mut gui, "fit-status");
        press(&mut gui, "Summary");
        visit(&mut gui, "summary");
        if counts {
            activate(&mut gui, Role::CheckBox, "Expert");
            step(&mut gui, GuidedStep::Normalize);
            visit(&mut gui, "normalize-expert");
            step(&mut gui, GuidedStep::Configure);
            gui.get_by_label("Calibrate from a reference sample")
                .click_accesskit();
            gui.run_steps(16);
            visit(&mut gui, "reference");
            step(&mut gui, GuidedStep::Load);
            visit(&mut gui, "load-expert");
            activate(&mut gui, Role::CheckBox, "Expert");
            failures::exercise(&mut gui, root, &mut visit);
            failures::tool_failures(&mut gui, root, &mut visit);
            failures::inputs(&mut gui, root, &mut visit);
        }
    }
    #[cfg(feature = "gallery")]
    assert!(
        index.expected.is_empty(),
        "Missing tutorial images {:?}",
        index.expected
    );
}

#[cfg(feature = "gallery")]
struct Index {
    output: std::path::PathBuf,
    file: std::fs::File,
    expected: std::collections::BTreeSet<&'static str>,
}

#[cfg(feature = "gallery")]
impl Index {
    fn new() -> Self {
        use std::io::Write;
        let output = std::path::PathBuf::from(
            std::env::var_os("NEREIDS_GALLERY_DIR").expect("Set NEREIDS_GALLERY_DIR"),
        );
        std::fs::create_dir_all(&output).unwrap();
        let mut file = std::fs::File::create(output.join("index.md")).unwrap();
        writeln!(file,"# NEREIDS desktop screens\n\n16 × 16 pixels · Fe-56 and F-19 · 240 time bins · Poisson noise · seed 1947\n\nThe transmission input and uncertainties come from the counts normalization.\n\n| Path | Screen | Light 1440 | Dark 1440 | Light 1024 | Dark 1024 | Large light 1440 | Large dark 1440 | Large light 1024 | Large dark 1024 | Larger light 1440 | Larger dark 1440 | Larger light 1024 | Larger dark 1024 |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|").unwrap();
        Self {
            output,
            file,
            expected: include_str!("../../tests/guide-images.txt")
                .lines()
                .collect(),
        }
    }
    fn record(&mut self, gui: &mut Gui, path: &str, screen: &str) {
        use crate::state::ThemePreference;
        use std::io::Write;
        let slug = screen.to_lowercase().replace(' ', "-");
        write!(self.file, "| {path} | {screen} |").unwrap();
        gui.remove_cursor();
        use crate::theme::TextSize;
        for size in [TextSize::Default, TextSize::Large, TextSize::Larger] {
            if size != TextSize::Default
                && (gui.state().state.expert
                    || !matches!(
                        slug.as_str(),
                        "home"
                            | "load"
                            | "setup"
                            | "setup-empty"
                            | "normalize"
                            | "preview"
                            | "analyze"
                            | "results"
                            | "residuals"
                            | "provenance"
                            | "export"
                            | "map"
                            | "fit-quality"
                            | "fit-status"
                            | "summary"
                            | "forward-model"
                            | "detectability"
                            | "home-forward-model"
                            | "home-detectability"
                            | "periodic-table"
                            | "save"
                    ))
            {
                write!(self.file, " — | — | — | — |").unwrap();
                continue;
            }
            gui.state_mut().state.display.size = size;
            for (width, height) in [(1440, 900), (1024, 700)] {
                for (theme, preference) in [
                    ("light", ThemePreference::Light),
                    ("dark", ThemePreference::Dark),
                ] {
                    gui.set_size(egui::vec2(width as f32, height as f32));
                    gui.state_mut().state.theme_preference = preference;
                    gui.run_steps(5);
                    let image = gui.render().unwrap();
                    assert_eq!(image.dimensions(), (width, height));
                    let suffix = if size == TextSize::Larger {
                        "-larger"
                    } else if size == TextSize::Large {
                        "-large"
                    } else {
                        ""
                    };
                    let name = format!("{path}-{slug}-{theme}-{width}{suffix}.png");
                    let file = self.output.join(&name);
                    image.save(&file).unwrap();
                    if self.expected.remove(name.as_str())
                        && let Some(folder) = std::env::var_os("NEREIDS_GUIDE_DIR")
                    {
                        std::fs::create_dir_all(&folder).unwrap();
                        std::fs::copy(file, Path::new(&folder).join(&name)).unwrap();
                    }
                    write!(self.file, " [{theme}]({name}) |").unwrap();
                }
            }
        }
        gui.state_mut().state.display.size = TextSize::Default;
        writeln!(self.file).unwrap();
        gui.set_size(egui::vec2(1440., 900.));
        gui.run_steps(4);
    }
}

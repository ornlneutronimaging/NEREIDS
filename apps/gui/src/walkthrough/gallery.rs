use super::*;
use std::path::Path;
use tiff::encoder::{TiffEncoder, colortype::Gray32Float};

pub(super) fn transmission(root: &Path, gui: &Gui) {
    write_transmission(root, gui, false);
}

pub(super) fn write_transmission(root: &Path, gui: &Gui, reverse: bool) {
    let norm = gui.state().state.normalized.as_ref().unwrap();
    for (name, data) in [
        ("transmission.tif", &norm.transmission),
        ("uncertainty.tif", &norm.uncertainty),
    ] {
        let mut out = TiffEncoder::new(std::io::BufWriter::new(
            std::fs::File::create(root.join(name)).unwrap(),
        ))
        .unwrap();
        let mut frames = data.outer_iter();
        while let Some(frame) = if reverse {
            frames.next_back()
        } else {
            frames.next()
        } {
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
        #[cfg(feature = "gallery")]
        let mut gui = Harness::builder()
            .with_size([1440., 900.])
            .with_pixels_per_point(1.)
            .wgpu()
            .build_eframe(app);
        #[cfg(not(feature = "gallery"))]
        let mut gui = start();
        #[cfg(feature = "gallery")]
        let mut visit = |gui: &mut Gui, name: &str| {
            if counts {
                index.record(gui, name);
            }
        };
        #[cfg(not(feature = "gallery"))]
        let mut visit = |_: &mut Gui, _: &str| {};
        gui.run_steps(4);
        visit(&mut gui, "home");
        let sample = if counts {
            "sample.tif"
        } else {
            "transmission.tif"
        };
        pick(&mut gui, "Open data", &root.join(sample));
        pick(&mut gui, "Spectrum file", &edges);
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
        access::walk(&mut gui);
        press(&mut gui, "Continue to Set up");
        configure(&mut gui);
        activate(&mut gui, Role::CheckBox, "Expert");
        visit(&mut gui, "setup");
        press(&mut gui, "Continue to Normalize");
        if counts {
            number(&mut gui, "Exposure ratio", 1.);
        }
        access::walk(&mut gui);
        press(
            &mut gui,
            if counts {
                "Normalize"
            } else {
                "Prepare transmission"
            },
        );
        visit(&mut gui, "preview");
        access::walk(&mut gui);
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
        if access::matrix() {
            access::walk(&mut gui);
        }
        gui.get(By::new().role(Role::Button).label("Fit pixel"))
            .click_accesskit();
        gui.run_steps(4);
        feedback::settle(&mut gui);
        check_status(&gui);
        assert_eq!(gui.state().state.guided_step, GuidedStep::Results);
        assert_eq!(pixel_fit(&gui).densities.len(), 2);
        visit(&mut gui, "results");
        if access::matrix() {
            access::analysis_dialogs(&mut gui);
        }
        press(&mut gui, "Save");
        press(&mut gui, "Cancel");
        #[cfg(not(feature = "gallery"))]
        surface::round_trip(&mut gui, root);
        step(&mut gui, GuidedStep::Analyze);
        combo(&mut gui, "Fit target", "Map");
        press(&mut gui, "Fit map");
        feedback::settle_for(&mut gui, Duration::from_secs(240));
        gui.run_steps(4);
        let map = gui.state().state.spatial_result.as_ref().unwrap();
        assert_eq!(map.n_total, fixture::SIDE * fixture::SIDE);
        visit(&mut gui, "map");
        if access::matrix() {
            assert!(gui.state().state.inspecting_map());
            combo(&mut gui, "Map", "Fit quality");
            assert!(access::walk(&mut gui), "map scale was never checked");
        }
        access::pixels(&gui);
        if counts {
            failures::exercise(&mut gui, root, &mut visit);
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
    expected: std::collections::BTreeSet<&'static str>,
}

#[cfg(feature = "gallery")]
impl Index {
    fn new() -> Self {
        let output = std::path::PathBuf::from(std::env::var_os("NEREIDS_GALLERY_DIR").unwrap());
        std::fs::create_dir_all(&output).unwrap();
        Self {
            output,
            expected: include_str!("../../tests/guide-images.txt")
                .lines()
                .collect(),
        }
    }
    fn record(&mut self, gui: &mut Gui, screen: &str) {
        let name = format!("counts-{screen}-light-1440.png");
        assert!(self.expected.remove(name.as_str()), "{name}");
        gui.remove_cursor();
        gui.state_mut().state.theme_preference = crate::state::ThemePreference::Light;
        gui.run_steps(5);
        let image = gui.render().unwrap();
        assert_eq!(image.dimensions(), (1440, 900));
        image.save(self.output.join(&name)).unwrap();
        if let Some(folder) = std::env::var_os("NEREIDS_GUIDE_DIR") {
            std::fs::create_dir_all(&folder).unwrap();
            std::fs::copy(self.output.join(&name), Path::new(&folder).join(name)).unwrap();
        }
    }
}

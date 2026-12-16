//! Desktop application for neutron resonance imaging.

mod app;
mod counts;
mod edits;
mod file_dialog;
mod fit_display;
mod guided;
mod jobs;
mod logging;
mod notice;
mod panel_settings;
mod project;
mod project_calibration;
mod quantity;
mod state;
mod telemetry;
mod theme;
mod transmission;
mod widgets;

fn main() -> eframe::Result {
    #[cfg(target_os = "linux")]
    if let Err(e) = file_dialog::desktop::initialize() {
        eprintln!("Desktop launch unavailable. {e}");
    }
    logging::init();

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_min_inner_size([1024.0, 700.0])
            .with_inner_size([1280.0, 800.0])
            .with_title("NEREIDS — Neutron Resonance Resolved Imaging"),
        renderer: eframe::Renderer::Glow,
        ..Default::default()
    };

    let project_arg = std::env::args().nth(1).map(std::path::PathBuf::from);

    eframe::run_native(
        "NEREIDS",
        options,
        Box::new(move |cc| {
            egui_extras::install_image_loaders(&cc.egui_ctx);

            let mut app = app::NereidsApp::new(&cc.egui_ctx, cc.storage);
            app.state.notices.previous_crash(&logging::log_dir());
            if let Some(ref path) = project_arg {
                project::load_project_from_path(&mut app.state, path);
            }
            Ok(Box::new(app))
        }),
    )
}

#[cfg(test)]
#[path = "../citation.rs"]
mod citation;

#[cfg(test)]
mod startup;

#[cfg(test)]
mod walkthrough;

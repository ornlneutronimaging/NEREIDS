//! Desktop application for neutron resonance imaging.

mod app;
mod counts;
mod file_dialog;
mod fit_display;
mod guided;
mod logging;
mod panel_settings;
mod project;
mod project_calibration;
mod state;
mod telemetry;
mod theme;
mod transmission;
mod widgets;

fn main() -> eframe::Result {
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
            theme::configure_fonts(&cc.egui_ctx);
            let mut app = app::NereidsApp::new(&cc.egui_ctx, cc.storage);
            if let Some(ref path) = project_arg {
                if path.exists() {
                    tracing::info!(path = %path.display(), "loading project from CLI arg");
                    project::load_project_from_path(&mut app.state, path);
                } else {
                    tracing::warn!(
                        path = %path.display(),
                        "CLI project arg does not exist; ignoring"
                    );
                }
            }
            Ok(Box::new(app))
        }),
    )
}

#[cfg(test)]
mod startup;

#[cfg(test)]
mod walkthrough;

use super::{DialogIntent, DialogOptions, Mode, PathBuf};
use egui::text::{CCursor, CCursorRange};
use std::sync::mpsc;

pub(super) enum Step {
    Waiting,
    Cancel,
    Picked(PathBuf),
}

pub(super) struct PathField {
    pub(super) mode: Mode,
    title: &'static str,
    path: String,
    initial: Option<CCursorRange>,
    check: Option<mpsc::Receiver<Result<(PathBuf, bool), String>>>,
    replace: Option<PathBuf>,
    error: String,
}

impl PathField {
    pub(super) fn new(mode: Mode, opts: DialogOptions, last: Option<PathBuf>) -> Self {
        let mut dir = opts.directory.or(last).unwrap_or_default();
        dir.push("");
        let mut path = dir.to_str().unwrap_or_default().to_owned();
        let start = path.chars().count();
        let name = opts.file_name.unwrap_or_default();
        let stem = name
            .strip_suffix(".nrd.h5")
            .or_else(|| name.strip_suffix(".png"))
            .unwrap_or(&name);
        path.push_str(&name);
        Self {
            mode,
            title: opts.title.unwrap_or("Enter path"),
            path,
            initial: Some(CCursorRange::two(
                CCursor::new(start),
                CCursor::new(start + stem.chars().count()),
            )),
            check: None,
            replace: None,
            error: String::new(),
        }
    }

    pub(super) fn show(&mut self, ctx: &egui::Context, intent: &mut DialogIntent) -> Step {
        use mpsc::TryRecvError;
        let mut step = Step::Waiting;
        let mut confirming = false;
        if let Some(rx) = &self.check {
            match rx.try_recv() {
                Ok(Ok((file, false))) => step = Step::Picked(file),
                Ok(Ok((file, true))) => {
                    self.replace = Some(file);
                    confirming = true;
                    self.check = None;
                }
                Ok(Err(message)) => {
                    self.error = message;
                    self.check = None;
                }
                Err(TryRecvError::Disconnected) => return Step::Cancel,
                Err(TryRecvError::Empty) => {}
            }
        }
        let modal = egui::Modal::new("linux_path".into()).show(ctx, |ui| {
            ui.set_max_width(420.);
            let title = ui.heading(self.title);
            if let Some(file) = &self.replace {
                ui.label(format!("Replace the existing file at {}?", file.display()));
                if ui.button("Replace").clicked() && !confirming {
                    if let DialogIntent::SaveTilePng { replace, .. } = intent {
                        *replace = true;
                    }
                    step = Step::Picked(file.clone());
                }
            } else if self.check.is_some() {
                ui.label("Checking path…");
            } else {
                ui.label("No file dialog is available from zenity or xdg-desktop-portal.");
                let mut edit = egui::TextEdit::singleline(&mut self.path)
                    .desired_width(400.)
                    .show(ui);
                let response = edit.response.response.labelled_by(title.id);
                let opening = self.initial.is_some();
                if let Some(range) = self.initial.take() {
                    response.request_focus();
                    edit.state.cursor.set_char_range(Some(range));
                    edit.state.store(ctx, response.id);
                }
                if !self.error.is_empty() {
                    ui.label(&self.error);
                }
                let label = match self.mode {
                    Mode::PickFile => "Open",
                    Mode::PickFolder => "Select folder",
                    Mode::SaveFile => "Save",
                };
                let enter = response.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                if (ui.button(label).clicked() || enter) && !opening {
                    let (tx, rx) = mpsc::channel();
                    self.check = Some(rx);
                    let ctx = ctx.clone();
                    let mode = self.mode;
                    let path = self.path.clone();
                    let project = matches!(intent, DialogIntent::SaveProjectAs { .. });
                    std::thread::spawn(move || {
                        let _ = tx.send(check(mode, path, project));
                        ctx.request_repaint();
                    });
                }
            }
            let cancel = ui.button("Cancel");
            if confirming {
                cancel.request_focus();
            }
            if cancel.clicked() {
                step = Step::Cancel;
            }
        });
        if modal.should_close() {
            Step::Cancel
        } else {
            step
        }
    }
}

fn check(mode: Mode, text: String, project: bool) -> Result<(PathBuf, bool), String> {
    use std::fs;
    let mut path = std::path::absolute(&text).map_err(|e| e.to_string())?;
    match mode {
        Mode::PickFile if !path.is_file() => Err("Enter the path to an existing file.".into()),
        Mode::PickFolder if !path.is_dir() => Err("Enter the path to an existing folder.".into()),
        Mode::SaveFile => {
            if text.ends_with('/') || path.is_dir() {
                return Err("Enter a file name.".into());
            }
            if project {
                path = crate::project::ensure_extension(path);
            } else if !text.to_ascii_lowercase().ends_with(".png") {
                path.as_mut_os_string().push(".png");
            }
            match fs::symlink_metadata(&path) {
                Ok(_) if path.is_file() => Ok((path, true)),
                Ok(_) => Err("Cannot replace a broken link, folder or special file.".into()),
                Err(e)
                    if e.kind() == std::io::ErrorKind::NotFound
                        && path.parent().is_some_and(|dir| dir.is_dir()) =>
                {
                    Ok((path, false))
                }
                Err(e) => Err(e.to_string()),
            }
        }
        _ => Ok((path, false)),
    }
}

#[cfg(test)]
pub(super) fn exercise() {
    use super::{DialogIntent::*, FileDialogs, ResolutionTarget::*, SaveDataMode};
    use egui::{Event, Key};
    use egui_kittest::{Harness, kittest::Queryable};
    use std::{
        fs,
        time::{Duration, Instant},
    };

    let dir = tempfile::tempdir().unwrap();
    let folder = dir.path();
    let file = folder.join("é.txt");
    fs::write(&file, "1").unwrap();
    let d = FileDialogs {
        last_dir: Some(folder.into()),
        ..Default::default()
    };
    #[allow(deprecated)]
    let mut gui = Harness::builder().build_state(|ctx, d: &mut FileDialogs| d.drive_in_app(ctx), d);
    let wait = |gui: &mut Harness<'_, FileDialogs>| {
        let start = Instant::now();
        while gui
            .state()
            .active_in_app
            .as_ref()
            .is_some_and(|(_, f)| f.check.is_some())
        {
            assert!(start.elapsed() < Duration::from_secs(5));
            std::thread::sleep(Duration::from_millis(1));
            gui.step();
        }
        gui.run_steps(2);
    };
    for intent in [
        OpenProject,
        OpenData,
        Uncertainties,
        TiffOpenBeam,
        SpectrumFile,
        InstallLocalEndf {
            library: Default::default(),
        },
        ResolutionFile(Configure),
        ResolutionFile(ForwardModel),
        ResolutionFile(Detectability),
        Hdf5OpenBeam {
            mode: super::InputMode::Hdf5Event,
            event_params: super::AppState::default().active_binning(),
        },
        Hdf5OpenBeam {
            mode: super::InputMode::Hdf5Histogram,
            event_params: super::AppState::default().active_binning(),
        },
    ] {
        gui.state_mut()
            .open_in_app(Mode::PickFile, intent.clone(), Default::default());
        gui.run_steps(3);
        gui.state_mut()
            .pick_file(ExportDirectory, Default::default());
        gui.event(Event::Paste("é.txt".into()));
        gui.run_steps(2);
        gui.key_press(Key::Enter);
        gui.run_steps(2);
        wait(&mut gui);
        assert_eq!(gui.state_mut().take_any(), Some((intent, file.clone())));
    }
    for intent in [OpenData, TiffOpenBeam, ExportDirectory] {
        gui.state_mut()
            .open_in_app(Mode::PickFolder, intent.clone(), Default::default());
        gui.run_steps(3);
        gui.get_by_label("Select folder").click();
        gui.run_steps(3);
        wait(&mut gui);
        assert_eq!(gui.state_mut().take_any(), Some((intent, folder.into())));
    }
    for (intent, ext) in [
        (
            SaveProjectAs {
                mode: SaveDataMode::Embedded,
            },
            "nrd.h5",
        ),
        (
            SaveProjectAs {
                mode: SaveDataMode::Linked,
            },
            "nrd.h5",
        ),
        (
            SaveTilePng {
                tile_idx: 0,
                label: "Fe56".into(),
                replace: false,
            },
            "png",
        ),
    ] {
        let path = folder.join(format!("other.{ext}"));
        fs::write(&path, b"before").unwrap();
        gui.state_mut().open_in_app(
            Mode::SaveFile,
            intent,
            DialogOptions {
                file_name: Some(format!("é.{ext}")),
                ..Default::default()
            },
        );
        gui.key_press(Key::Enter);
        gui.run_steps(3);
        gui.event(Event::Text("other".into()));
        gui.run_steps(2);
        gui.key_press(Key::Enter);
        gui.run_steps(2);
        wait(&mut gui);
        gui.get_by_label_contains(&format!("{}?", path.display()));
        assert!(gui.get_by_label("Cancel").is_focused());
        assert_eq!(fs::read(&path).unwrap(), b"before");
        gui.get_by_label("Replace").click();
        gui.run_steps(3);
        let (picked, actual) = gui.state_mut().take_any().unwrap();
        assert_eq!(actual, path);
        if ext == "png" {
            assert!(matches!(picked, SaveTilePng { replace: true, .. }));
        }
    }
    gui.state_mut()
        .open_in_app(Mode::PickFile, OpenProject, Default::default());
    gui.run_steps(2);
    gui.key_press(Key::Escape);
    gui.run_steps(2);
    assert!(gui.state().active_in_app.is_none());
    gui.state_mut()
        .open_in_app(Mode::PickFile, OpenProject, Default::default());
    let (send, receive) = mpsc::channel();
    gui.state_mut().active_in_app.as_mut().unwrap().1.check = Some(receive);
    gui.run_steps(2);
    gui.key_press(Key::Escape);
    gui.run_steps(2);
    assert!(send.send(Ok((file.clone(), false))).is_err());
    assert_eq!(gui.state_mut().take_any(), None);
    #[cfg(unix)]
    {
        let link = folder.join("run_Spectra.txt");
        std::os::unix::fs::symlink(&file, &link).unwrap();
        gui.state_mut()
            .open_in_app(Mode::PickFile, SpectrumFile, Default::default());
        gui.run_steps(2);
        gui.event(Event::Paste("run_Spectra.txt".into()));
        gui.run_steps(2);
        gui.key_press(Key::Enter);
        gui.run_steps(2);
        wait(&mut gui);
        assert_eq!(gui.state_mut().take_any(), Some((SpectrumFile, link)));
        std::os::unix::fs::symlink("missing", folder.join("run.nrd.h5")).unwrap();
        assert!(
            check(
                Mode::SaveFile,
                folder.join("run.h5").display().to_string(),
                true
            )
            .is_err()
        );
        assert_eq!(
            check(
                Mode::SaveFile,
                folder.join("other").display().to_string(),
                false
            )
            .unwrap(),
            (folder.join("other.png"), true)
        );
    }
}

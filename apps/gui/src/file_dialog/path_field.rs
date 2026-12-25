use super::{DialogIntent, DialogOptions, Mode, PathBuf};
use egui::text::CCursorRange;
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
    folder: PathBuf,
    opening: bool,
    check: Option<mpsc::Receiver<Result<(PathBuf, bool), String>>>,
    replace: Option<PathBuf>,
    error: String,
}

impl PathField {
    pub(super) fn new(mode: Mode, opts: DialogOptions, last: Option<PathBuf>) -> Self {
        Self {
            mode,
            title: opts.title.unwrap_or("Enter path"),
            folder: opts.directory.or(last).unwrap_or_else(|| ".".into()),
            path: opts.file_name.unwrap_or_default(),
            opening: true,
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
            } else if self.check.is_some() {
                ui.label("Checking path…");
            } else {
                ui.label(
                    "Enter a full path, use ~ for home, or enter a path relative to this folder.",
                );
                ui.label(self.folder.display().to_string());
                let mut edit = egui::TextEdit::singleline(&mut self.path)
                    .desired_width(400.)
                    .show(ui);
                let response = edit.response.response.labelled_by(title.id);
                let opening = std::mem::take(&mut self.opening);
                if opening {
                    response.request_focus();
                    edit.state
                        .cursor
                        .set_char_range(Some(CCursorRange::select_all(&edit.galley)));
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
                    let folder = self.folder.clone();
                    let text = self.path.clone();
                    let project = matches!(intent, DialogIntent::SaveProjectAs { .. });
                    std::thread::spawn(move || {
                        let _ = tx.send(check(mode, &folder, &text, project));
                        ctx.request_repaint();
                    });
                }
            }
            let cancel = ui.button("Cancel");
            if confirming {
                cancel.request_focus();
            }
            if let Some(file) = &self.replace {
                let replace = ui.push_id("replace_path", |ui| ui.button("Replace")).inner;
                if !confirming && replace.clicked() {
                    if let DialogIntent::SaveTilePng { replace, .. } = intent {
                        *replace = true;
                    }
                    step = Step::Picked(file.clone());
                }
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

fn check(
    mode: Mode,
    folder: &std::path::Path,
    text: &str,
    project: bool,
) -> Result<(PathBuf, bool), String> {
    use std::fs;
    let path = match std::path::Path::new(text).strip_prefix("~") {
        Ok(rest) => std::env::home_dir()
            .ok_or("Cannot find the home folder.")?
            .join(rest),
        Err(_) => folder.join(text),
    };
    let mut path = std::path::absolute(path).map_err(|e| e.to_string())?;
    match mode {
        Mode::PickFile if !path.is_file() => Err("Enter the path to an existing file.".into()),
        Mode::PickFolder if !path.is_dir() => Err("Enter the path to an existing folder.".into()),
        Mode::SaveFile => {
            if text == "~" || matches!(text.rsplit('/').next(), Some("" | "." | "..")) {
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
    use super::{DialogIntent::*, FileDialogs, InputMode::*, ResolutionTarget::*, SaveDataMode::*};
    use egui::{Event, Key};
    use egui_kittest::{Harness, kittest::Queryable};
    use std::{
        fs,
        time::{Duration, Instant},
    };

    let dir = tempfile::tempdir().unwrap();
    let folder = dir.path();
    let other = folder.join("data");
    let nested = folder.join(
        other
            .strip_prefix("/")
            .unwrap_or(std::path::Path::new("nested")),
    );
    fs::create_dir_all(&nested).unwrap();
    fs::create_dir_all(&other).unwrap();
    for text in ["", ".", "..", "~", "data/", "data/."] {
        assert!(check(Mode::SaveFile, folder, text, false).is_err());
    }
    for (project, ext) in [(false, "png"), (true, "nrd.h5")] {
        let target = folder.join(format!("data.{ext}"));
        assert_eq!(
            check(Mode::SaveFile, folder, "data", project).unwrap(),
            (target.clone(), false)
        );
        fs::create_dir(target).unwrap();
        assert!(check(Mode::SaveFile, folder, "data", project).is_err());
    }
    let file = folder.join("é.txt");
    fs::write(&file, "1").unwrap();
    let d = FileDialogs {
        last_dir: Some(folder.into()),
        ..Default::default()
    };
    #[allow(deprecated)]
    let mut gui = Harness::builder().build_state(|ctx, d: &mut FileDialogs| d.drive_in_app(ctx), d);
    let submit = |gui: &mut Harness<'_, FileDialogs>, text: &str| {
        gui.run_steps(3);
        gui.event(Event::Paste(text.into()));
        gui.run_steps(2);
        gui.key_press(Key::Enter);
        gui.run_steps(2);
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
    let beam = |mode| Hdf5OpenBeam {
        mode,
        event_params: super::AppState::default().active_binning(),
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
        beam(Hdf5Event),
        beam(Hdf5Histogram),
    ] {
        gui.state_mut()
            .open_in_app(Mode::PickFile, intent.clone(), Default::default());
        gui.state_mut()
            .pick_file(ExportDirectory, Default::default());
        submit(&mut gui, "é.txt");
        assert_eq!(gui.state_mut().take_any(), Some((intent, file.clone())));
    }
    for intent in [OpenData, TiffOpenBeam, ExportDirectory] {
        gui.state_mut()
            .open_in_app(Mode::PickFolder, intent.clone(), Default::default());
        submit(&mut gui, ".");
        assert_eq!(gui.state_mut().take_any(), Some((intent, folder.into())));
    }
    let png = SaveTilePng {
        tile_idx: 0,
        label: "Fe56".into(),
        replace: false,
    };
    let project = |mode| (SaveProjectAs { mode }, "nrd.h5");
    for (intent, ext) in [project(Embedded), project(Linked), (png, "png")] {
        gui.state_mut().last_dir = Some(folder.into());
        let path = other.join(format!("other.{ext}"));
        fs::write(&path, b"before").unwrap();
        fs::write(nested.join(path.file_name().unwrap()), b"wrong").unwrap();
        gui.state_mut().open_in_app(
            Mode::SaveFile,
            intent,
            DialogOptions {
                file_name: Some(format!("é.{ext}")),
                ..Default::default()
            },
        );
        gui.key_press(Key::Enter);
        submit(&mut gui, path.to_str().unwrap());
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
    gui.state_mut().last_dir = Some(folder.into());
    let full = other.join("run.tif");
    fs::write(&full, "right").unwrap();
    fs::write(nested.join("run.tif"), "wrong").unwrap();
    gui.state_mut()
        .open_in_app(Mode::PickFile, OpenData, Default::default());
    submit(&mut gui, full.to_str().unwrap());
    assert_eq!(gui.state_mut().take_any(), Some((OpenData, full)));
    gui.state_mut().last_dir = Some(folder.into());
    assert_eq!(
        check(Mode::PickFolder, folder, "~", false).unwrap().0,
        std::env::home_dir().unwrap()
    );
    gui.state_mut()
        .open_in_app(Mode::PickFile, OpenProject, Default::default());
    let (send, receive) = mpsc::channel();
    gui.state_mut().active_in_app.as_mut().unwrap().1.check = Some(receive);
    gui.run_steps(2);
    gui.key_press(Key::Escape);
    gui.run_steps(2);
    assert!(send.send(Ok((file.clone(), false))).is_err());
    assert_eq!(gui.state_mut().take_any(), None);
    gui.state_mut()
        .open_in_app(Mode::SaveFile, project(Linked).0, Default::default());
    let existing = other.join("other.nrd.h5");
    let (send, receive) = mpsc::channel();
    gui.state_mut().active_in_app.as_mut().unwrap().1.check = Some(receive);
    gui.run_steps(3);
    let pos = gui.get_by_label("Cancel").rect().center();
    let button = |pressed| Event::PointerButton {
        pos,
        pressed,
        button: egui::PointerButton::Primary,
        modifiers: egui::Modifiers::NONE,
    };
    gui.event(Event::PointerMoved(pos));
    gui.step();
    gui.event(button(true));
    gui.step();
    assert!(gui.ctx.egui_is_using_pointer());
    send.send(Ok((existing.clone(), true))).unwrap();
    gui.step();
    gui.get_by_label("Replace");
    gui.event(button(false));
    gui.run_steps(2);
    assert_eq!(gui.state_mut().take_any(), None);
    assert_eq!(fs::read(existing).unwrap(), b"before");
    if gui.state().active_in_app.is_some() {
        gui.key_press(Key::Escape);
        gui.run_steps(2);
    }
    #[cfg(unix)]
    {
        let link = folder.join("run_Spectra.txt");
        std::os::unix::fs::symlink(&file, &link).unwrap();
        gui.state_mut()
            .open_in_app(Mode::PickFile, SpectrumFile, Default::default());
        submit(&mut gui, "run_Spectra.txt");
        assert_eq!(gui.state_mut().take_any(), Some((SpectrumFile, link)));
        std::os::unix::fs::symlink("missing", folder.join("run.nrd.h5")).unwrap();
        assert!(check(Mode::SaveFile, folder, "run.h5", true).is_err());
        assert_eq!(
            check(Mode::SaveFile, &other, "other", false).unwrap(),
            (other.join("other.png"), true)
        );
    }
}

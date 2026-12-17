#[test]
fn desktop_descriptors() {
    use std::process::{Command, Stdio};
    fn inherited(dir: &str, project: &std::path::Path) -> bool {
        std::fs::read_dir(dir)
            .unwrap()
            .flatten()
            .any(|entry| std::fs::read_link(entry.path()).is_ok_and(|p| p == project))
    }
    initialize().unwrap();
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().canonicalize().unwrap().join("example.h5");
    let file = hdf5::File::create(&path).unwrap();
    assert!(inherited("/proc/thread-self/fd", &path));
    let (tx, rx) = mpsc::channel();
    let (done, wait) = mpsc::channel();
    let project = path.clone();
    launch(move || {
        assert!(!inherited("/proc/thread-self/fd", &project));
        let mut child = Command::new("cat").stdin(Stdio::piped()).spawn().unwrap();
        assert!(!inherited(&format!("/proc/{}/fd", child.id()), &project));
        tx.send(()).unwrap();
        let _ = wait.recv_timeout(std::time::Duration::from_secs(10));
        drop(child.stdin.take());
        assert!(child.wait().unwrap().success());
        tx.send(()).unwrap();
    });
    rx.recv_timeout(std::time::Duration::from_secs(10)).unwrap();
    drop(file);
    hdf5::File::open_rw(path).unwrap();
    done.send(()).unwrap();
    rx.recv_timeout(std::time::Duration::from_secs(10)).unwrap();
}

//! The model runner must not leave a server or its storage behind.

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

/// A private temporary directory, which the runner puts Qdrant's storage in.
struct Temp(PathBuf);

impl Temp {
    fn new(name: &str) -> Self {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("model-cleanup-{name}-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn storages(&self) -> usize {
        let entries = fs::read_dir(&self.0).unwrap();
        entries
            .filter(|e| e.as_ref().unwrap().file_type().unwrap().is_dir())
            .count()
    }

    fn runner(&self, qdrant: &Path) -> Child {
        Command::new(env!("CARGO_BIN_EXE_conformance"))
            .args(["model", "--qdrant-binary"])
            .arg(qdrant)
            .env("TMPDIR", &self.0)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap()
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn eventually(what: &str, mut done: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !done() {
        assert!(Instant::now() < deadline, "{what}");
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn a_terminated_runner_stops_qdrant_and_removes_its_storage() {
    let temp = Temp::new("term");
    // Never answers, so the runner is still waiting for it when interrupted.
    let fake = temp.0.join("qdrant");
    let pid = temp.0.join("pid");
    fs::write(
        &fake,
        format!("#!/bin/sh\necho $$ > '{}'\nexec sleep 60\n", pid.display()),
    )
    .unwrap();
    fs::set_permissions(&fake, fs::Permissions::from_mode(0o755)).unwrap();
    for signal in ["-TERM", "-INT"] {
        let _ = fs::remove_file(&pid);
        let mut runner = temp.runner(&fake);
        let server = || fs::read_to_string(&pid).unwrap_or_default();
        eventually("Qdrant never started", || server().ends_with('\n'));
        assert_eq!(temp.storages(), 1);
        let sent = Command::new("kill")
            .args([signal, &runner.id().to_string()])
            .status()
            .unwrap();
        assert!(sent.success());
        eventually("the runner ignored the signal", || {
            runner.try_wait().unwrap().is_some()
        });
        assert!(!runner.wait().unwrap().success());
        let proc = Path::new("/proc").join(server().trim());
        assert!(!proc.exists(), "{signal} orphaned the server");
        assert_eq!(temp.storages(), 0, "{signal} left the storage behind");
    }
}

#[test]
fn a_missing_qdrant_binary_leaves_no_storage() {
    let temp = Temp::new("missing");
    let status = temp.runner(&temp.0.join("absent")).wait().unwrap();
    assert!(!status.success());
    assert_eq!(temp.storages(), 0);
}

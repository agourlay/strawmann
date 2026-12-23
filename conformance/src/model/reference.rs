//! A private Qdrant that the runner starts itself, so that a history can kill
//! and restart it. `--qdrant <URL>` still compares against a server someone
//! else owns; there a restart is a no-op, as it is on Strawmann.

use super::rpc::Collection;
use anyhow::{Context, Result, bail, ensure};
use qdrant_client::Qdrant;
use qdrant_client::config::QdrantConfig;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

static REFERENCE: OnceLock<Reference> = OnceLock::new();

pub(super) struct Reference {
    binary: PathBuf,
    dir: PathBuf,
    env: Vec<(String, String)>,
    commit: Option<String>,
    pub url: String,
    child: Mutex<Option<Child>>,
    replaced: AtomicUsize,
}

/// The server's environment: nothing inherited that configures Qdrant (no
/// cluster, storage, service or config overrides), loopback only, storage
/// and snapshots inside the private directory.
pub(super) fn environment(
    inherited: impl IntoIterator<Item = (String, String)>,
    http: u16,
    grpc: u16,
) -> Vec<(String, String)> {
    let mut env: Vec<_> = inherited
        .into_iter()
        .filter(|(k, _)| !k.starts_with("QDRANT_"))
        .collect();
    for (k, v) in [
        ("RUN_MODE", "production".to_owned()),
        ("QDRANT__TELEMETRY_DISABLED", "true".to_owned()),
        ("QDRANT__SERVICE__HOST", "127.0.0.1".to_owned()),
        ("QDRANT__SERVICE__HTTP_PORT", http.to_string()),
        ("QDRANT__SERVICE__GRPC_PORT", grpc.to_string()),
        ("QDRANT__LOG_LEVEL", "WARN".to_owned()),
        ("QDRANT__STORAGE__STORAGE_PATH", "./storage".to_owned()),
        ("QDRANT__STORAGE__SNAPSHOTS_PATH", "./snapshots".to_owned()),
    ] {
        env.retain(|(key, _)| key != k);
        env.push((k.to_owned(), v));
    }
    env
}

/// A pinned campaign must not run against another build.
pub(super) fn check_commit(pin: Option<&str>, got: Option<&str>) -> Result<()> {
    if let Some(pin) = pin {
        ensure!(got == Some(pin), "Expected Qdrant {pin}, got {got:?}");
    }
    Ok(())
}

fn free_port() -> Result<u16> {
    Ok(TcpListener::bind("127.0.0.1:0")?.local_addr()?.port())
}

impl Reference {
    /// Start the server and register it for `restart`. Call `stop` (or let
    /// `Stop` do it) before the process exits: statics are never dropped.
    pub(super) async fn start(binary: &Path, commit: Option<String>) -> Result<&'static Self> {
        let binary = binary
            .canonicalize()
            .with_context(|| binary.display().to_string())?;
        let (http, grpc) = (free_port()?, free_port()?);
        let dir = std::env::temp_dir().join(format!("model-qdrant-{:016x}", rand::random::<u64>()));
        std::fs::create_dir(&dir).with_context(|| format!("create {}", dir.display()))?;
        let reference = Self {
            binary,
            dir,
            env: environment(std::env::vars(), http, grpc),
            commit,
            url: format!("http://127.0.0.1:{grpc}"),
            child: Mutex::new(None),
            replaced: AtomicUsize::new(0),
        };
        ensure!(REFERENCE.set(reference).is_ok(), "Qdrant started twice");
        let reference = REFERENCE.get().unwrap();
        *reference.child.lock().unwrap() = Some(reference.spawn()?);
        reference.ready().await?;
        Ok(reference)
    }

    pub(super) fn get() -> Option<&'static Self> {
        REFERENCE.get()
    }

    fn spawn(&self) -> Result<Child> {
        Command::new(&self.binary)
            .current_dir(&self.dir)
            .env_clear()
            .envs(self.env.iter().map(|(k, v)| (k, v)))
            .spawn()
            .with_context(|| format!("start {}", self.binary.display()))
    }

    fn client(&self) -> Result<Qdrant> {
        Ok(Qdrant::new(
            QdrantConfig::from_url(&self.url)
                .skip_compatibility_check()
                .timeout(Duration::from_secs(1)),
        )?)
    }

    async fn ready(&self) -> Result<()> {
        let deadline = Instant::now() + Duration::from_secs(30);
        let client = self.client()?;
        while Instant::now() < deadline {
            if let Some(status) = self
                .child
                .lock()
                .unwrap()
                .as_mut()
                .and_then(|c| c.try_wait().transpose())
            {
                bail!("Qdrant exited during startup ({:?})", status?);
            }
            if let Ok(reply) = client.health_check().await {
                return check_commit(self.commit.as_deref(), reply.commit.as_deref());
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        bail!("Qdrant did not start within 30 seconds")
    }

    /// Kill the server without warning, as a crash would, and start it again
    /// on the same storage and ports. Acknowledged writes must survive.
    pub(super) async fn restart(&self, collection: &Collection<'_>) -> Result<()> {
        self.kill()?;
        *self.child.lock().unwrap() = Some(self.spawn()?);
        self.ready().await?;
        // The trial's own client must reach the collection again.
        let deadline = Instant::now() + Duration::from_secs(30);
        while let Err(e) = collection.client.collection_info(collection.name).await {
            if Instant::now() > deadline {
                return Err(e).context("collection unreachable 30 s after restart");
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        Ok(())
    }

    pub(super) fn kill(&self) -> Result<()> {
        if let Some(c) = self.child.lock().unwrap().as_mut() {
            c.kill()?;
            c.wait()?;
        }
        Ok(())
    }

    /// Before a trial: replace a server that a previous one crashed, or that
    /// did not come back from a restart. Its storage goes too, since loading it
    /// may be what fails. A bug that kills Qdrant can then still be reduced,
    /// and the seeds after it still run.
    pub(super) async fn revive(&self) -> Result<()> {
        if self.client()?.health_check().await.is_ok() {
            return Ok(());
        }
        eprintln!("Qdrant is gone, starting it again on empty storage");
        self.replace()?;
        self.ready().await
    }

    /// How many times the server had to be replaced. A trial that crashes it
    /// reports a mismatch, so in a campaign without one this must be zero.
    pub(super) fn replaced(&self) -> usize {
        self.replaced.load(Ordering::Relaxed)
    }

    fn replace(&self) -> Result<()> {
        self.replaced.fetch_add(1, Ordering::Relaxed);
        self.stop();
        std::fs::create_dir(&self.dir).with_context(|| format!("create {}", self.dir.display()))?;
        *self.child.lock().unwrap() = Some(self.spawn()?);
        Ok(())
    }

    pub(super) fn stop(&self) {
        if let Some(mut c) = self.child.lock().unwrap().take() {
            let _ = c.kill();
            let _ = c.wait();
        }
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// Stops the registered server when the campaign ends, including on error,
/// on panic, and on SIGINT or SIGTERM (`run` turns those into an error).
pub(super) struct Stop;

impl Drop for Stop {
    fn drop(&mut self) {
        if let Some(reference) = REFERENCE.get() {
            reference.stop();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qdrant_gets_a_private_loopback_environment() {
        let inherited = [
            ("QDRANT__CLUSTER__ENABLED", "true"),
            ("QDRANT__STORAGE__STORAGE_PATH", "/persistent"),
            ("QDRANT__SERVICE__HOST", "0.0.0.0"),
            ("PATH", "/usr/bin"),
        ]
        .map(|(k, v)| (k.to_owned(), v.to_owned()));
        let env: std::collections::BTreeMap<_, _> =
            environment(inherited, 1234, 1235).into_iter().collect();
        assert!(!env.contains_key("QDRANT__CLUSTER__ENABLED"));
        assert_eq!(env["QDRANT__SERVICE__HOST"], "127.0.0.1");
        assert_eq!(env["QDRANT__SERVICE__GRPC_PORT"], "1235");
        assert_eq!(env["QDRANT__STORAGE__STORAGE_PATH"], "./storage");
        assert_eq!(env["QDRANT__STORAGE__SNAPSHOTS_PATH"], "./snapshots");
        assert_eq!(env["PATH"], "/usr/bin");
    }

    #[test]
    fn a_crashed_server_is_replaced_on_empty_storage() {
        let dir = std::env::temp_dir().join(format!("model-test-{:016x}", rand::random::<u64>()));
        std::fs::create_dir(&dir).unwrap();
        // Exits at once, as a server that cannot load its storage does.
        let reference = Reference {
            binary: "/bin/true".into(),
            dir: dir.clone(),
            env: Vec::new(),
            commit: None,
            url: "http://127.0.0.1:1".into(),
            child: Mutex::new(None),
            replaced: AtomicUsize::new(0),
        };
        let first = reference.spawn().unwrap();
        let pid = first.id();
        *reference.child.lock().unwrap() = Some(first);
        std::fs::write(dir.join("corrupt"), "x").unwrap();
        reference.replace().unwrap();
        assert!(!dir.join("corrupt").exists());
        assert_eq!(reference.replaced(), 1);
        assert_ne!(reference.child.lock().unwrap().as_ref().unwrap().id(), pid);
        reference.stop();
        assert!(!dir.exists());
        reference.stop();
    }

    #[test]
    fn a_pinned_campaign_refuses_another_build() {
        assert!(check_commit(Some("abc"), Some("abc")).is_ok());
        assert!(check_commit(None, Some("anything")).is_ok());
        let wrong = check_commit(Some("abc"), Some("def")).unwrap_err();
        assert!(wrong.to_string().contains("Expected Qdrant abc"));
        assert!(check_commit(Some("abc"), None).is_err());
    }
}

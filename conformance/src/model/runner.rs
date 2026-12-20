use anyhow::{Context, Result, ensure};
use qdrant_client::{Qdrant, QdrantError, config::QdrantConfig, qdrant::DeleteCollectionBuilder};
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::time::Duration;

use super::{Trace, rpc::Collection};

// Each attempt owns its process. This also lets a crash participate in shrinking.
struct Server(Child);
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn start(binary: &Path, capacity: usize) -> Result<(Server, String)> {
    let child = Command::new(binary)
        .args([
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--io-threads",
            "1",
            "--workers",
            "2",
            "--capacity",
            &capacity.to_string(),
            "--connections",
            "8",
            "--max-dim",
            "8",
        ])
        .stderr(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .with_context(|| format!("start {} (run zig build first)", binary.display()))?;
    let mut server = Server(child);
    let output = server.0.stdout.take().context("missing server stdout")?;
    let errors = server.0.stderr.take().context("missing server stderr")?;
    std::thread::spawn(move || {
        for line in BufReader::new(errors).lines().map_while(Result::ok) {
            if !line.starts_with("index: ") {
                eprintln!("{line}");
            }
        }
    });
    let (send, recv) = mpsc::channel();
    std::thread::spawn(move || {
        for line in BufReader::new(output).lines().map_while(Result::ok) {
            if let Some(port) = line
                .strip_prefix("strawmann listening on 127.0.0.1:")
                .and_then(|s| s.parse::<u16>().ok())
            {
                let _ = send.send(port);
            }
        }
    });
    let port = recv
        .recv_timeout(Duration::from_secs(10))
        .context("waiting for Strawmann listening banner")?;
    Ok((server, format!("http://127.0.0.1:{port}")))
}

pub enum Target<'a> {
    Local(&'a Path),
    Reference(&'a str),
}

// A reduction has to fail at the same observation on the same target.
// Human-readable errors can contain IDs, ports or values that change as
// unrelated operations are removed.
// A probe has its own phase (including any batch slot). Keep the
// checkpoint separate so adding context never masks that phase.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Checkpoint {
    Rebuilt(usize),
    Incremental(usize),
}

impl std::fmt::Display for Checkpoint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    InitialSchema,
    Mutation,
    PostWrite,
    Schema,
    Count,
    Scroll,
    Get,
    Search,
    Rerank,
    OrderScroll,
    OrderQuery,
    QueryBatch,
    BatchItem(usize),
    Facet,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Violation(pub &'static str);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StatusMismatch(pub i32, pub Option<i32>);

impl std::fmt::Display for Phase {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::fmt::Display for Violation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}
impl std::fmt::Display for StatusMismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "status {} vs {:?}", self.0, self.1)
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Cause {
    Invariant(Violation),
    Rpc(Option<i32>),
    Status(StatusMismatch),
    Other(String),
}

#[derive(Debug, PartialEq, Eq)]
pub struct Class {
    target: &'static str,
    operation: std::mem::Discriminant<super::Op>,
    checkpoint: Option<Checkpoint>,
    phase: Option<Phase>,
    cause: Cause,
}

pub struct Failure {
    pub at: usize,
    pub class: Class,
    pub detail: String,
}

impl Failure {
    pub(super) fn new(target: &'static str, at: usize, op: &super::Op, e: &anyhow::Error) -> Self {
        let cause = if let Some(mismatch) = e.downcast_ref::<StatusMismatch>() {
            Cause::Status(*mismatch)
        } else if let Some(source) = e.downcast_ref::<QdrantError>() {
            Cause::Rpc(crate::engine::grpc_status_code(source))
        } else if let Some(violation) = e.downcast_ref::<Violation>() {
            Cause::Invariant(*violation)
        } else {
            Cause::Other(e.root_cause().to_string())
        };
        let phase = e.downcast_ref::<Phase>().copied();
        let class = Class {
            target,
            operation: std::mem::discriminant(op),
            checkpoint: e.downcast_ref::<Checkpoint>().copied(),
            phase,
            cause,
        };
        Self {
            at,
            class,
            detail: format!("{e:#}"),
        }
    }
}

pub(super) fn status<T: std::fmt::Debug>(r: Result<T, QdrantError>, code: i32) -> Result<()> {
    let got = r.as_ref().err().and_then(crate::engine::grpc_status_code);
    if got != Some(code) {
        return Err(
            anyhow::anyhow!("expected gRPC {code}, got {r:?}").context(StatusMismatch(code, got))
        );
    }
    Ok(())
}

pub(super) struct Session {
    _server: Option<Server>,
    pub client: Qdrant,
    pub url: String,
}

impl Target<'_> {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Local(_) => "strawmann",
            Self::Reference(_) => "qdrant",
        }
    }

    pub(super) fn session(&self, capacity: usize) -> Result<Session> {
        let (server, url) = match self {
            Self::Local(path) => {
                let (proc, url) = start(path, capacity)?;
                (Some(proc), url)
            }
            Self::Reference(url) => (None, (*url).to_owned()),
        };
        let client = Qdrant::new(
            QdrantConfig::from_url(&url)
                .skip_compatibility_check()
                .timeout(Duration::from_secs(5)),
        )?;
        Ok(Session {
            _server: server,
            client,
            url,
        })
    }

    pub async fn trial(&self, trace: &Trace) -> Result<Option<Failure>> {
        let session = self.session(trace.capacity)?;
        let client = &session.client;
        let name = format!("model_{:032x}", rand::random::<u128>());
        let collection = Collection {
            client,
            name: &name,
            layout: trace.layout,
            metric: trace.metric,
        };
        // Only clean up a collection after an acknowledged create. Never reuse
        // a caller's name, including on a failed or timed-out create.
        collection
            .create()
            .await
            .with_context(|| format!("{} create {name}", self.label()))?;
        let mut state = trace.initial();
        let mut failure = None;
        for (at, op) in trace.ops.iter().enumerate() {
            if at == 0
                && let Err(e) = collection
                    .schema(&state)
                    .await
                    .context(Phase::InitialSchema)
            {
                failure = Some(Failure::new(self.label(), at, op, &e));
                break;
            }
            state.apply(op);
            if let Err(e) = collection.check(&state, op).await {
                failure = Some(Failure::new(self.label(), at, op, &e));
                break;
            }
        }
        if matches!(self, Self::Reference(_)) {
            let dropped = client
                .delete_collection(DeleteCollectionBuilder::new(&name))
                .await;
            if !matches!(&dropped,Ok(r) if r.result) {
                let msg = format!("cleanup of {name} failed: {dropped:?}");
                ensure!(failure.is_some(), "{msg}");
                eprintln!("{msg}");
            }
        }
        Ok(failure)
    }
}

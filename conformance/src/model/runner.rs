use anyhow::{Context, Result, ensure};
use qdrant_client::{Qdrant, QdrantError, config::QdrantConfig, qdrant::DeleteCollectionBuilder};
use std::collections::{BTreeMap, btree_map::Entry};
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::time::Duration;

use super::{
    Op, State, Trace,
    rpc::Collection,
    state::{Client, Delivery, Dispatch},
};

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
    Restart,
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
    /// The JSON tag of the operation that failed, such as `rank_index`. For a
    /// rebuild that is the probe, so that the ledger can name it.
    pub op: String,
}

impl Failure {
    pub(super) fn target(&self) -> &'static str {
        self.class.target
    }

    /// The named model invariant this failure broke, or `rpc <Code>` for a
    /// request the model expected to succeed, as the ledger names them.
    pub(super) fn violation(&self) -> Option<String> {
        match self.class.cause {
            Cause::Invariant(Violation(name)) => Some(name.to_owned()),
            Cause::Rpc(Some(code)) => Some(format!("rpc {:?}", tonic::Code::from(code))),
            Cause::Rpc(None) | Cause::Status(_) | Cause::Other(_) => None,
        }
    }

    pub(super) fn new(target: &'static str, at: usize, op: &super::Op, e: &anyhow::Error) -> Self {
        let cause = if let Some(mismatch) = e.downcast_ref::<StatusMismatch>() {
            Cause::Status(*mismatch)
        } else if let Some(source) = e.downcast_ref::<QdrantError>() {
            Cause::Rpc(crate::engine::grpc_status_code(source))
        } else if let Some(status) = e.downcast_ref::<tonic::Status>() {
            // Requests the pinned client cannot build go out on raw tonic.
            Cause::Rpc(Some(status.code() as i32))
        } else if let Some(violation) = e.downcast_ref::<Violation>() {
            Cause::Invariant(*violation)
        } else {
            Cause::Other(e.root_cause().to_string())
        };
        let phase = e.downcast_ref::<Phase>().copied();
        let checkpoint = e.downcast_ref::<Checkpoint>().copied();
        let class = Class {
            target,
            operation: std::mem::discriminant(op),
            checkpoint,
            phase,
            cause,
        };
        let failing = match (op, checkpoint) {
            (
                super::Op::Rebuild { probes },
                Some(Checkpoint::Rebuilt(slot) | Checkpoint::Incremental(slot)),
            ) => probes.get(slot).unwrap_or(op),
            _ => op,
        };
        let tag = serde_json::to_value(failing)
            .ok()
            .and_then(|v| Some(v.get("op")?.as_str()?.to_owned()));
        Self {
            at,
            class,
            detail: format!("{e:#}"),
            op: tag.unwrap_or_default(),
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

impl Session {
    pub(super) fn connection(&self) -> Result<Qdrant> {
        let mut config = QdrantConfig::from_url(&self.url)
            .skip_compatibility_check()
            .timeout(Duration::from_secs(5));
        config.set_pool_size(1);
        Ok(Qdrant::new(config)?)
    }

    async fn dispatch(
        &self,
        clients: &mut BTreeMap<Client, Qdrant>,
        observer: &Collection<'_>,
        state: &State,
        event: &Dispatch,
    ) -> Result<()> {
        if event.delivery != Delivery::DropRequest {
            let client = match clients.entry(event.client) {
                Entry::Vacant(slot) => slot.insert(self.connection()?),
                Entry::Occupied(slot) => slot.into_mut(),
            };
            let writer = Collection {
                client,
                ..*observer
            };
            // The harness checks completion even if the simulated caller
            // never sees the response. A timeout cannot mask a server error.
            writer.check_mutation(state, &event.action).await?;
        }
        if matches!(event.delivery, Delivery::DropRequest | Delivery::LoseReply) {
            clients.remove(&event.client);
        }
        observer.post_write(state).await
    }
}

impl Target<'_> {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Local(_) => "strawmann",
            Self::Reference(_) => "qdrant",
        }
    }

    pub(super) async fn session(&self, capacity: usize) -> Result<Session> {
        let (server, url) = match self {
            Self::Local(path) => {
                let (proc, url) = start(path, capacity)?;
                (Some(proc), url)
            }
            Self::Reference(url) => {
                if let Some(server) = super::reference::Reference::get() {
                    server.revive().await?;
                }
                (None, (*url).to_owned())
            }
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

    /// Only a Qdrant this runner started can be restarted. Afterwards the
    /// trial's own client must reach the collection again.
    async fn restart(&self, collection: &Collection<'_>) -> Result<()> {
        let (Self::Reference(_), Some(server)) = (self, super::reference::Reference::get()) else {
            return Ok(());
        };
        server.restart().await?;
        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        loop {
            match collection.client.collection_info(collection.name).await {
                Ok(_) => return Ok(()),
                Err(e) if std::time::Instant::now() > deadline => {
                    return Err(e).context("collection unreachable 30 s after restart");
                }
                Err(_) => tokio::time::sleep(Duration::from_millis(100)).await,
            }
        }
    }

    pub async fn trial(&self, trace: &Trace) -> Result<Option<Failure>> {
        let session = self.session(trace.capacity).await?;
        let client = &session.client;
        let name = format!("model_{:032x}", rand::random::<u128>());
        let collection = Collection {
            client,
            name: &name,
            layout: trace.layout,
            metric: trace.metric,
            storage: trace.storage,
        };
        // Only clean up a collection after an acknowledged create. Never reuse
        // a caller's name, including on a failed or timed-out create.
        collection
            .create()
            .await
            .with_context(|| format!("{} create {name}", self.label()))?;
        let mut clients = BTreeMap::new();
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
            let result = if matches!(op, Op::Restart) {
                self.restart(&collection).await.context(Phase::Restart)
            } else {
                Ok(())
            };
            if let Err(e) = result {
                failure = Some(Failure::new(self.label(), at, op, &e));
                break;
            }
            let result = if let Op::Dispatch(event) = op {
                session
                    .dispatch(&mut clients, &collection, &state, event)
                    .await
            } else {
                collection.check(&state, op).await
            };
            if let Err(e) = result {
                let found = Failure::new(self.label(), at, op, &e);
                // A known Qdrant divergence that clears once the optimizers
                // are done does not end the history. Campaigns only; replays
                // load no ledger.
                if let Some(ledger) = super::LEDGER.get()
                    && let Some(entry) = ledger.known(&found)
                {
                    let lasting = ledger
                        .lasting(async || {
                            let read = async {
                                collection.settle(&state).await?;
                                collection.observe(&state, op).await
                            };
                            let e = read.await.err()?;
                            Some(Failure::new(self.label(), at, op, &e))
                        })
                        .await;
                    if lasting.is_some() {
                        failure = lasting;
                        break;
                    }
                    super::KNOWN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    println!(
                        "seed {} step {}: known Qdrant divergence ({}): {}",
                        trace.seed,
                        at + 1,
                        entry.qdrant,
                        found.detail
                    );
                    continue;
                }
                failure = Some(found);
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

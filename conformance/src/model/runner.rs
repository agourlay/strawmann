use anyhow::{Context, Result, ensure};
use qdrant_client::{Qdrant, config::QdrantConfig, qdrant::DeleteCollectionBuilder};
use std::collections::{BTreeMap, btree_map::Entry};
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::time::Duration;

use super::{
    divergence::Ledger,
    failure::{Failure, Phase, Violation, invariant},
    races::{Deferred, OBSERVERS},
    reference::Reference,
    rpc::{Collection, Graph},
    state::{Client, Delivery, Dispatch, Op, State},
    trace::Trace,
};

// Each attempt owns its process. This also lets a crash participate in shrinking.
struct Server(Child);
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

impl Server {
    /// A crash while the last answer was already out fails no request.
    fn check_alive(&mut self) -> Result<()> {
        let status = self.0.try_wait()?;
        invariant!("server exit", status.is_none(), "ended with {status:?}");
        Ok(())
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
            "16",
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

pub(super) struct Session {
    server: Option<Server>,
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

impl Deferred {
    fn failures(&self, label: &'static str, at: usize) -> impl Iterator<Item = Failure> + Clone {
        let failures = self.failures.iter();
        failures.map(move |(read, e)| Failure::during_race(label, at, read, e))
    }

    /// The first failure the ledger does not list, or the first of all.
    fn worst(&self, label: &'static str, at: usize, ledger: &Ledger) -> Option<Failure> {
        let mut failures = self.failures(label, at);
        let unknown = failures.clone().find(|f| ledger.known(f).is_none());
        unknown.or_else(|| failures.next())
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
            server,
            client,
            url,
        })
    }

    /// Only a Qdrant this runner started can be killed and restarted.
    fn reference(&self) -> Option<&'static Reference> {
        Reference::get().filter(|_| matches!(self, Self::Reference(_)))
    }

    pub async fn trial(&self, trace: &Trace, ledger: &Ledger) -> Result<Option<Failure>> {
        let mut session = self.session(trace.capacity).await?;
        let client = &session.client;
        let name = format!("model_{:032x}", rand::random::<u128>());
        let collection = Collection {
            client,
            name: &name,
            layout: trace.layout,
            metric: trace.metric,
            storage: trace.storage,
            graph: trace.graph.then_some(match self {
                Self::Local(_) => Graph::Strawmann,
                Self::Reference(_) => Graph::Qdrant,
            }),
        };
        // Only clean up a collection after an acknowledged create. Never reuse
        // a caller's name, including on a failed or timed-out create.
        collection
            .create()
            .await
            .with_context(|| format!("{} create {name}", self.label()))?;
        let mut clients = BTreeMap::new();
        let mut racers = Vec::new();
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
            let mut deferred = Deferred::default();
            let result = if let Op::Race(race) = op {
                while racers.len() < race.clients.len() + OBSERVERS {
                    racers.push(session.connection()?);
                }
                let race = collection.check_race(
                    &racers,
                    &state,
                    race,
                    self.reference(),
                    matches!(self, Self::Local(_)),
                );
                let race = race.await;
                race.map(|reads| deferred = reads)
            } else {
                Ok(())
            };
            state.apply(op);
            let result = if result.is_err() {
                result
            } else if let (Op::Restart, Some(server)) = (op, self.reference()) {
                server.restart(&collection).await.context(Phase::Restart)
            } else {
                Ok(())
            };
            if let Err(e) = result {
                failure = Some(Failure::new(self.label(), at, op, &e));
                break;
            }
            let raced = deferred.worst(self.label(), at, ledger);
            let result = if raced.is_some() {
                Ok(())
            } else if let Op::Dispatch(event) = op {
                session
                    .dispatch(&mut clients, &collection, &state, event)
                    .await
            } else if matches!(op, Op::Race(_)) {
                collection.observe(&state, op).await
            } else {
                collection.check(&state, op).await
            };
            let failed = result.err();
            let failed = failed.map(|e| Failure::new(self.label(), at, op, &e));
            if let Some(found) = raced.or(failed) {
                // A known Qdrant divergence that clears once the optimizers
                // are done does not end the history.
                if ledger.known(&found).is_some() {
                    let lasting = ledger
                        .lasting(async || {
                            let own = async {
                                collection.settle(&state).await?;
                                collection.observe(&state, op).await
                            };
                            if let Err(e) = own.await {
                                return Some(Failure::new(self.label(), at, op, &e));
                            }
                            for read in &deferred.reads {
                                if let Err(e) = collection.observe(&state, read).await {
                                    let label = self.label();
                                    return Some(Failure::during_race(label, at, read, &e));
                                }
                            }
                            None
                        })
                        .await;
                    if lasting.is_some() {
                        failure = lasting;
                        break;
                    }
                    // A race can have several, all known if the worst is.
                    let mut all: Vec<_> = deferred.failures(self.label(), at).collect();
                    if all.is_empty() {
                        all.push(found);
                    }
                    for line in ledger.excuse(&all) {
                        println!("seed {} step {}: {line}", trace.seed, at + 1);
                    }
                    continue;
                }
                failure = Some(found);
                break;
            }
        }
        if let (None, Some(op), Some(server)) = (&failure, trace.ops.last(), &mut session.server)
            && let Err(e) = server.check_alive()
        {
            failure = Some(Failure::new(self.label(), trace.ops.len() - 1, op, &e));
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

#[test]
fn a_race_reports_the_failure_the_ledger_does_not_list() {
    let ledger = r##"[
        {"ops":["race facet"],"violation":"facet length","qdrant":"#1"},
        {"ops":["race text"],"violation":"text hits","qdrant":"#2"}
    ]"##;
    let ledger = Ledger::parse(ledger, &Default::default()).unwrap();
    let facet = Op::Facet {
        filter: None,
        limit: 4,
    };
    let e = |name| anyhow::anyhow!("x").context(Violation(name));
    let mut deferred = Deferred::default();
    assert!(deferred.worst("qdrant", 0, &ledger).is_none());
    deferred.failures.push((facet.clone(), e("facet length")));
    let known = deferred.worst("qdrant", 0, &ledger).unwrap();
    assert!(ledger.known(&known).is_some());
    // Not the same read outside a race.
    let quiet = Failure::new("qdrant", 0, &facet, &e("facet length"));
    assert!(ledger.known(&quiet).is_none());
    assert_eq!(ledger.excused(), 0);
    let text = Op::Text {
        query: "rose".into(),
        filter: None,
    };
    deferred.failures.push((text, e("text hits")));
    let all: Vec<_> = deferred.failures("qdrant", 0).collect();
    let lines = ledger.excuse(&all);
    assert_eq!((lines.len(), ledger.excused()), (2, 2));
    assert!(
        lines[1].starts_with("known Qdrant divergence (#2)"),
        "{lines:?}"
    );
    deferred.failures.push((facet, e("facet count")));
    let unknown = deferred.worst("qdrant", 0, &ledger).unwrap();
    assert_eq!(unknown.violation().as_deref(), Some("facet count"));
}

#[test]
fn a_server_that_ended_is_noticed() {
    let start = |args: &[&str]| Server(Command::new("sleep").args(args).spawn().unwrap());
    start(&["60"]).check_alive().unwrap();
    let mut ended = start(&["0"]);
    ended.0.wait().unwrap();
    assert!(ended.check_alive().is_err());
}

//! How a trial fails, and what makes two failures the same.
use super::state::Op;
use anyhow::Result;
use qdrant_client::QdrantError;

macro_rules! invariant {
    ($name:literal,$condition:expr,$($msg:tt)*) => {
        if !$condition {
            return Err(anyhow::anyhow!($($msg)*).context(Violation($name)));
        }
    };
}

pub(super) use invariant;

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
    Text,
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
    operation: std::mem::Discriminant<Op>,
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

    pub(super) fn new(target: &'static str, at: usize, op: &Op, e: &anyhow::Error) -> Self {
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
                Op::Rebuild { probes },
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

    /// `read` failed while a race ran. The ledger names it apart from the same
    /// read in a quiet collection, as `race facet` does.
    pub(super) fn during_race(
        target: &'static str,
        at: usize,
        read: &Op,
        e: &anyhow::Error,
    ) -> Self {
        let mut failure = Self::new(target, at, read, e);
        failure.op.insert_str(0, "race ");
        failure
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

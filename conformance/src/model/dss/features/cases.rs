//! Each workload includes a bounded, versioned script on isolated collections.
//! Only a prefix is valid after reduction. Fixed expected replies must never
//! survive a removed prerequisite (e.g. deleting a rejected write's setup).
mod graph;
mod lifecycle;
mod payload;
mod queries;
mod vectors;

use super::{Semantics, stable::Shape};
use crate::model::{
    rpc,
    scenarios::{dense, facets, main_dense, num, point, query, ranked},
};
use anyhow::{Context, Result, ensure};
use prost::Message;
use qdrant_client::qdrant as q;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{collections::HashMap, sync::OnceLock};

const NAME: &str = "probe";
type Scores = Vec<(u64, f64)>;
type Verify = dyn Fn(&[u8]) -> Result<()> + Sync + Send;

struct Rpc {
    method: &'static str,
    bytes: Vec<u8>,
    status: u32,
    verify: Box<Verify>,
}
#[derive(Default)]
struct Plan(Vec<Rpc>);

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Suite {
    Rebuild,
    Cosine,
    Euclid,
    Manhattan,
    MaxSim,
    Vectorless,
    Capacity,
    Strict,
    Arrays,
    Geo,
    Text,
    Filters,
    Storage,
    Sparse,
    Advanced,
    Management,
    Vacuum,
    Codes,
}
const ALL: [Suite; 18] = [
    Suite::Rebuild,
    Suite::Cosine,
    Suite::Euclid,
    Suite::Manhattan,
    Suite::MaxSim,
    Suite::Vectorless,
    Suite::Capacity,
    Suite::Strict,
    Suite::Arrays,
    Suite::Geo,
    Suite::Text,
    Suite::Filters,
    Suite::Storage,
    Suite::Sparse,
    Suite::Advanced,
    Suite::Management,
    Suite::Vacuum,
    Suite::Codes,
];
impl Suite {
    fn label(self) -> &'static str {
        match self {
            Self::Rebuild => "rebuilt",
            Self::Cosine => "cosine",
            Self::Euclid => "euclid",
            Self::Manhattan => "manhattan",
            Self::MaxSim => "maxsim",
            Self::Vectorless => "vectorless",
            Self::Capacity => "capacity",
            Self::Strict => "strict",
            Self::Arrays => "arrays",
            Self::Geo => "geo",
            Self::Text => "text",
            Self::Filters => "filters",
            Self::Storage => "storage",
            Self::Sparse => "sparse_extended",
            Self::Advanced => "advanced",
            Self::Management => "management",
            Self::Vacuum => "vacuum",
            Self::Codes => "codes",
        }
    }
    fn plan(self, alternate: bool) -> Plan {
        let mut p = Plan::default();
        match self {
            Self::Rebuild => vectors::rebuild(&mut p, alternate),
            Self::Cosine => vectors::numeric(&mut p, q::Distance::Cosine, alternate),
            Self::Euclid => vectors::numeric(&mut p, q::Distance::Euclid, alternate),
            Self::Manhattan => vectors::numeric(&mut p, q::Distance::Manhattan, alternate),
            Self::MaxSim => vectors::multi(&mut p),
            Self::Vectorless => lifecycle::vectorless(&mut p),
            Self::Capacity => lifecycle::capacity(&mut p, alternate),
            Self::Strict => lifecycle::strict(&mut p),
            Self::Arrays => payload::arrays(&mut p),
            Self::Geo => payload::geo(&mut p),
            Self::Text => payload::text(&mut p),
            Self::Filters => payload::filters(&mut p),
            Self::Storage => vectors::storage(&mut p),
            Self::Sparse => queries::sparse(&mut p, alternate),
            Self::Advanced => queries::advanced(&mut p),
            Self::Management => lifecycle::management(&mut p),
            Self::Vacuum => graph::vacuum(&mut p),
            Self::Codes => graph::codes(&mut p),
        }
        p
    }
}
static PLANS: [[OnceLock<Plan>; 2]; ALL.len()] =
    [const { [const { OnceLock::new() }; 2] }; ALL.len()];
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(in crate::model::dss) struct Step {
    suite: Suite,
    alternate: bool,
    index: u8,
}
impl Step {
    fn ops(self) -> &'static [Rpc] {
        &PLANS[self.suite as usize][usize::from(self.alternate)]
            .get_or_init(|| self.suite.plan(self.alternate))
            .0
    }
    fn op(self) -> &'static Rpc {
        &self.ops()[usize::from(self.index)]
    }
    pub(super) fn follows(self, previous: Option<Self>) -> bool {
        usize::from(self.index) < self.ops().len()
            && match previous {
                None => self.index == 0,
                Some(prev) => {
                    self.suite == prev.suite
                        && self.alternate == prev.alternate
                        && prev.index.checked_add(1) == Some(self.index)
                }
            }
    }
    pub(super) fn label(self) -> &'static str {
        self.suite.label()
    }
    pub(super) fn wire(self) -> (&'static str, Vec<u8>) {
        (self.op().method, self.op().bytes.clone())
    }
    pub(super) fn complete(self) -> bool {
        usize::from(self.index) + 1 == self.ops().len()
    }
    pub(super) fn describe(self) -> String {
        format!("{}[{}] {}", self.label(), self.index, self.op().method)
    }
    pub(super) fn status(self) -> u32 {
        self.op().status
    }
    pub(super) fn check(self, bytes: &[u8]) -> Result<()> {
        (self.op().verify)(bytes)
    }
}
pub(super) fn steps(seed: u64) -> impl Iterator<Item = Step> {
    let first = Step {
        suite: ALL[(seed % ALL.len() as u64) as usize],
        alternate: (seed / ALL.len() as u64) % 2 == 1,
        index: 0,
    };
    (0..u8::try_from(first.ops().len()).unwrap()).map(move |index| Step { index, ..first })
}
pub(super) fn covered(stats: &Semantics) -> bool {
    ALL.iter().all(|s| stats.0.contains_key(s.label()))
}

fn completed(bytes: &[u8]) -> Result<()> {
    let response = q::PointsOperationResponse::decode(bytes)?;
    ensure!(
        response.result.as_ref().is_some_and(rpc::completed),
        "incomplete operation"
    );
    Ok(())
}
fn changed(bytes: &[u8]) -> Result<()> {
    ensure!(
        q::CollectionOperationResponse::decode(bytes)?.result,
        "collection change refused"
    );
    Ok(())
}
fn create(name: &str, params: q::VectorParams) -> q::CreateCollection {
    let mut vectors = q::VectorsConfigBuilder::default();
    vectors.add_named_vector_params("main", params);
    q::CreateCollectionBuilder::new(name)
        .vectors_config(vectors)
        .hnsw_config(q::HnswConfigDiffBuilder::default().m(0))
        .build()
}
fn params(dim: u64) -> q::VectorParams {
    q::VectorParamsBuilder::new(dim, q::Distance::Dot).build()
}
fn row(id: u64, data: serde_json::Value) -> q::PointStruct {
    let mut r = dense(id, [id as f32, 1.]);
    r.payload = data
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.clone(), v.clone().into()))
        .collect();
    r
}
fn sorted(mut scores: Scores) -> Scores {
    scores.sort_by(|a, b| b.1.total_cmp(&a.1));
    scores
}

impl Plan {
    fn add(
        &mut self,
        method: &'static str,
        bytes: Vec<u8>,
        verify: impl Fn(&[u8]) -> Result<()> + Send + Sync + 'static,
    ) {
        self.0.push(Rpc {
            method,
            bytes,
            status: 0,
            verify: Box::new(verify),
        });
    }
    fn refused(&mut self, method: &'static str, msg: impl Message, status: u32) {
        self.add(method, msg.encode_to_vec(), |_| {
            anyhow::bail!("unexpected success")
        });
        self.reject(status);
    }
    fn reject(&mut self, status: u32) {
        self.0.last_mut().unwrap().status = status;
    }
    fn create(&mut self, request: q::CreateCollection) {
        self.add("create", request.encode_to_vec(), changed);
    }
    fn plain(&mut self) {
        self.create(create(NAME, params(2)));
    }
    fn drop_collection(&mut self, name: &str) {
        self.add(
            "drop",
            q::DeleteCollectionBuilder::new(name)
                .build()
                .encode_to_vec(),
            changed,
        );
    }
    fn write(&mut self, name: &str, rows: Vec<q::PointStruct>) {
        self.add(
            "upsert",
            Shape::Upsert.encode(q::UpsertPointsBuilder::new(name, rows).wait(true).build()),
            completed,
        );
    }
    fn delete(&mut self, id: u64) {
        self.delete_all([id]);
    }
    fn delete_all(&mut self, ids: impl IntoIterator<Item = u64>) {
        let ids: Vec<_> = ids.into_iter().map(q::PointId::from).collect();
        self.add(
            "delete",
            q::DeletePoints {
                collection_name: NAME.into(),
                wait: Some(true),
                points: Some(ids.into()),
                ..Default::default()
            }
            .encode_to_vec(),
            completed,
        );
    }
    fn index(&mut self, name: &str, key: &str, kind: q::FieldType) {
        self.add(
            "create_index",
            q::CreateFieldIndexCollection {
                collection_name: name.into(),
                field_name: key.into(),
                field_type: Some(kind as i32),
                wait: Some(true),
                ..Default::default()
            }
            .encode_to_vec(),
            completed,
        );
    }
    fn search(&mut self, req: q::QueryPoints, scores: Scores) {
        self.add("query", req.encode_to_vec(), move |bytes| {
            ranked(&q::QueryResponse::decode(bytes)?.result, &scores)
        });
    }
    fn members(&mut self, name: &str, filter: q::Filter, ids: &[u64]) {
        let expected = ids.to_vec();
        let count = ids.len() as u64;
        self.add(
            "count",
            q::CountPointsBuilder::new(name)
                .exact(true)
                .filter(filter.clone())
                .build()
                .encode_to_vec(),
            move |bytes| {
                let got = q::CountResponse::decode(bytes)?
                    .result
                    .context("missing count")?
                    .count;
                ensure!(got == count, "count {got} expected {count}");
                Ok(())
            },
        );
        self.add(
            "scroll",
            q::ScrollPointsBuilder::new(name)
                .filter(filter)
                .limit(64)
                .build()
                .encode_to_vec(),
            move |bytes| {
                let page = q::ScrollResponse::decode(bytes)?;
                let got = page
                    .result
                    .iter()
                    .map(|r| num(r.id.as_ref()))
                    .collect::<Result<Vec<_>>>()?;
                ensure!(
                    page.next_page_offset.is_none() && got == expected,
                    "members {got:?} expected {expected:?}"
                );
                Ok(())
            },
        );
    }
    fn facets(&mut self, name: &str, key: &str, expected: Vec<(&'static str, u64)>) {
        let req = q::FacetCounts {
            collection_name: name.into(),
            key: key.into(),
            exact: Some(true),
            limit: Some(16),
            ..Default::default()
        };
        self.add("facet", req.encode_to_vec(), move |bytes| {
            let hits = q::FacetResponse::decode(bytes)?.hits;
            ensure!(
                facets(&hits, &expected),
                "facets {hits:?} expected {expected:?}"
            );
            Ok(())
        });
    }
    fn schema(
        &mut self,
        name: &str,
        check: impl Fn(q::CollectionInfo) -> Result<()> + Send + Sync + 'static,
    ) {
        self.add(
            "schema",
            q::GetCollectionInfoRequest {
                collection_name: name.into(),
            }
            .encode_to_vec(),
            move |bytes| {
                check(
                    q::GetCollectionInfoResponse::decode(bytes)?
                        .result
                        .context("missing collection")?,
                )
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::dss::{
        History, Reply, Request,
        features::{Models, Probe},
    };

    #[test]
    fn all_scripts_are_bounded_and_stable_across_fresh_builds() {
        let mut methods = std::collections::BTreeSet::new();
        let mut labels = std::collections::BTreeSet::new();
        for seed in 0..32 {
            let history = History::generated(44, Some(seed), Some(9));
            assert!(history.valid());
            let mut cases = Vec::new();
            for c in history.rounds.iter().flat_map(|r| &r.calls) {
                let (method, bytes) = if let Request::Model(p) = &c.request {
                    if let Probe::Case(step) = **p {
                        cases.push(step);
                    }
                    p.wire()
                } else {
                    continue;
                };
                assert!(bytes.len() <= 8192);
                methods.insert(method);
            }
            assert_eq!(cases, steps(seed).collect::<Vec<_>>());
            let first = cases[0];
            labels.insert(first.label());
            let fresh = first.suite.plan(first.alternate);
            assert_eq!(fresh.0.len(), cases.len());
            for (rpc, case) in fresh.0.into_iter().zip(cases) {
                assert_eq!((rpc.method, rpc.bytes), case.wire(), "{case:?}");
                assert_eq!(rpc.status, case.status());
            }
        }
        assert_eq!(labels.len(), ALL.len());
        for method in [
            "health",
            "exists",
            "list",
            "create_vector",
            "drop_vector",
            "query_batch",
            "schema",
        ] {
            assert!(methods.contains(method), "{method}");
        }
    }

    #[test]
    fn removed_prerequisites_and_spliced_scripts_are_invalid() {
        let mut h = History::generated(7, Some(0), None);
        let first = h
            .rounds
            .iter()
            .position(
                |r| matches!(&r.calls[0].request,Request::Model(p) if matches!(**p,Probe::Case(_))),
            )
            .unwrap();
        h.rounds.truncate(first + 4);
        assert!(h.valid());
        h.rounds.remove(first + 1);
        assert!(!h.valid());
        let a = steps(0).next().unwrap();
        assert!(!steps(1).nth(1).unwrap().follows(Some(a)));
        assert!(!Step { index: 255, ..a }.follows(None));
    }

    #[test]
    fn setup_and_failed_checks_do_not_earn_coverage() {
        let mut steps = steps(Suite::Cosine as u64);
        let first = steps.next().unwrap();
        let mut model = Models::default();
        let mut stats = Semantics::default();
        let mut reply = Reply {
            delivered: true,
            status: 0,
            body: q::CollectionOperationResponse {
                result: true,
                ..Default::default()
            }
            .encode_to_vec(),
        };
        model
            .check(&Probe::Case(first), &reply, &mut stats, 0)
            .unwrap();
        assert!(stats.0.is_empty());
        let last = steps.last().unwrap();
        reply.body = q::QueryResponse::default().encode_to_vec();
        assert!(
            model
                .check(&Probe::Case(last), &reply, &mut stats, 0)
                .is_err()
        );
        assert!(stats.0.is_empty());
    }
    #[test]
    fn sampled_ids_obey_filters_and_cannot_repeat() {
        let step = steps(Suite::Advanced as u64).last().unwrap();
        let response = |ids: [u64; 2]| {
            q::QueryResponse {
                result: ids
                    .into_iter()
                    .map(|id| q::ScoredPoint {
                        id: Some(id.into()),
                        ..Default::default()
                    })
                    .collect(),
                ..Default::default()
            }
            .encode_to_vec()
        };
        assert!(step.check(&response([3, 1])).is_ok());
        assert!(step.check(&response([1, 1])).is_err());
        assert!(step.check(&response([1, 2])).is_err());
    }
}

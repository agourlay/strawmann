//! The server scheduler and live runner share Op, state transitions, protobuf
//! builders and reference scoring. Every page is materialized before replay.
mod cases;
mod generate;
mod oracle;
mod stable;
mod wire;
use super::{Mode, Request, Round};
use crate::model::{
    rpc::Requests,
    scenarios::fusion::Fusion,
    state::{
        Change, Id, Input, Layout, Metric, Op, OpKind, Predicate, Search, Space, State, Target,
        Vector,
    },
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub(super) use generate::{extend, sweep};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum Probe {
    #[serde(rename = "case_v1")]
    Case(cases::Step),
    Create,
    CreateCorpus,
    Schema,
    Live(Op),
    Corpus(Op),
    Idf,
    Lookup,
    Fusion(Fusion),
    Recommend,
    Discover,
    Groups,
    Count(Predicate),
    Page {
        filter: Option<Predicate>,
        offset: Option<Id>,
        limit: u8,
    },
}

fn requests(corpus: bool) -> Requests<'static> {
    Requests {
        name: if corpus { "corpus" } else { "hybrid" },
        metric: Metric::Dot,
        layout: Layout::Hybrid,
        storage: crate::model::state::Storage::Float32,
        graph: None,
    }
}
fn dense() -> Search {
    Search {
        space: Space::Main,
        query: Input::Vector(Vector::Dense([1, 0, 0])),
        limit: 12,
        offset: 0,
        threshold: None,
        filter: None,
        with_data: false,
    }
}
fn sparse() -> Search {
    Search {
        space: Space::Sparse,
        query: Input::Vector(Vector::Sparse {
            indices: [1, 1024],
            values: [1, 2],
        }),
        ..dense()
    }
}

#[derive(Default)]
pub(super) struct Models {
    main: State,
    corpus: State,
    last: Option<cases::Step>,
}

impl Models {
    fn apply(&mut self, probe: &Probe) {
        match probe {
            Probe::Case(step) => self.last = Some(*step),
            Probe::Create => self.main.layout = Layout::Hybrid,
            Probe::CreateCorpus => self.corpus.layout = Layout::Hybrid,
            Probe::Live(op) => self.main.apply(op),
            Probe::Corpus(op) => self.corpus.apply(op),
            Probe::Schema
            | Probe::Idf
            | Probe::Lookup
            | Probe::Fusion(_)
            | Probe::Recommend
            | Probe::Discover
            | Probe::Groups
            | Probe::Count(_)
            | Probe::Page { .. } => {}
        }
    }

    fn accepts(&self, p: &Probe) -> bool {
        let main = self.main.layout == Layout::Hybrid;
        let corpus = self.corpus.layout == Layout::Hybrid;
        match p {
            Probe::Case(step) => main && corpus && step.follows(self.last),
            Probe::Create => !main,
            Probe::CreateCorpus => !corpus,
            Probe::Live(op) => {
                // The reads are those `wire` has a request for.
                let sent = matches!(op.kind(), OpKind::Rows | OpKind::Refused | OpKind::Schema)
                    || matches!(
                        op,
                        Op::Get { .. }
                            | Op::Facet { .. }
                            | Op::Order(_)
                            | Op::Search(_)
                            | Op::Rerank { .. }
                            | Op::QueryBatch { .. }
                    );
                main && sent && self.main.valid(op) && op.unambiguous(&self.main, Metric::Dot)
            }
            Probe::Corpus(op) => {
                corpus
                    && matches!(op, Op::Write { .. } | Op::Modify { .. } | Op::Vector { .. })
                    && self.corpus.valid(op)
            }
            Probe::Schema => main,
            Probe::Idf => corpus,
            Probe::Lookup => corpus && main,
            Probe::Fusion(_) | Probe::Groups | Probe::Recommend | Probe::Discover => {
                main && [2, 4, 6, 8].iter().all(|k| {
                    self.main
                        .rows
                        .get(k)
                        .is_some_and(|row| row.vectors.contains_key(&Space::Main))
                }) && self.main.rows.keys().all(|id| id.is_multiple_of(2))
            }
            Probe::Count(f) => {
                main && self.main.valid(&Op::Select {
                    filter: f.clone(),
                    page: 1,
                })
            }
            Probe::Page { filter, limit, .. } => {
                main && (1..=64).contains(limit)
                    && filter.as_ref().is_none_or(|f| {
                        self.main.valid(&Op::Select {
                            filter: f.clone(),
                            page: *limit,
                        })
                    })
            }
        }
    }
}

pub(super) fn valid(rounds: &[Round]) -> bool {
    let mut m = Models::default();
    for r in rounds {
        for c in &r.calls {
            if let Request::Model(p) = &c.request {
                if r.options.mode != Mode::Model || !m.accepts(p) {
                    return false;
                }
                m.apply(p);
            }
        }
    }
    true
}

impl Probe {
    pub(super) fn can_race(&self, other: &Self) -> bool {
        self.observer().as_ref() == Some(other)
    }

    fn observer(&self) -> Option<Self> {
        match self {
            Probe::Corpus(_) => Some(Probe::Idf),
            Probe::Live(Op::Modify { .. } | Op::Index { .. } | Op::RankIndex { .. }) => {
                Some(Probe::Count(Predicate::AtLeast(0)))
            }
            Probe::Live(Op::Write { .. } | Op::Vector { .. } | Op::Batch { .. }) => {
                Some(Probe::Live(Op::Search(sparse())))
            }
            Probe::Live(Op::Reject { .. } | Op::RejectBatch { .. } | Op::Aux { .. }) => {
                Some(Probe::Page {
                    filter: None,
                    offset: None,
                    limit: 64,
                })
            }
            Probe::Case(_)
            | Probe::Live(_)
            | Probe::Create
            | Probe::CreateCorpus
            | Probe::Schema
            | Probe::Idf
            | Probe::Lookup
            | Probe::Fusion(_)
            | Probe::Recommend
            | Probe::Discover
            | Probe::Groups
            | Probe::Count(_)
            | Probe::Page { .. } => None,
        }
    }

    pub(super) fn fanout(&self) -> usize {
        if let Self::Live(Op::QueryBatch {
            searches,
            missing: None,
        }) = self
        {
            searches.len().saturating_sub(1)
        } else {
            0
        }
    }
    pub(super) fn describe(&self) -> String {
        if let Self::Case(step) = self {
            step.describe()
        } else {
            self.label().into()
        }
    }

    pub(super) fn label(&self) -> &'static str {
        match self {
            Self::Case(step) => step.label(),
            Self::Schema => "schema",
            Self::Create | Self::CreateCorpus => "create",
            Self::Idf => "idf",
            Self::Lookup => "lookup",
            Self::Fusion(_) => "fusion",
            Self::Recommend => "recommend",
            Self::Discover => "discover",
            Self::Groups => "groups",
            Self::Count(_) => "count",
            Self::Page {
                offset: Some(_), ..
            } => "next_page",
            Self::Page {
                filter: Some(_), ..
            } => "filtered_page",
            Self::Page { .. } => "snapshot",
            Self::Corpus(_) => "corpus_change",
            Self::Live(op) => generate::label(op),
        }
    }
}

#[derive(Debug, Default)]
pub(super) struct Semantics(pub BTreeMap<&'static str, usize>);
impl Semantics {
    pub(super) fn covered(&self) -> bool {
        self.core_covered() && cases::covered(self)
    }
    fn core_covered(&self) -> bool {
        [
            "schema",
            "recommend",
            "discover",
            "groups",
            "idf",
            "lookup",
            "fusion",
            "count",
            "next_page",
            "filtered_page",
            "index",
            "drop_index",
            "batch",
            "reject_batch",
            "vector",
            "drop_vector",
            "aux",
            "drop_aux",
            "get",
            "facet",
            "rerank",
            "fanout",
            "query_error",
            "conditional",
            "insert",
            "update",
            "merge",
            "clear",
            "remove",
            "replace",
            "ordered",
            "sparse",
            "filtered_delete",
        ]
        .iter()
        .all(|key| self.0.contains_key(key))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::dss::{History, Reply};
    use crate::model::state;
    use crate::model::state::{Mode as Write, Row};
    use prost::Message;
    use qdrant_client::qdrant as q;

    #[test]
    fn seeded_workloads_share_operations_and_preserve_wire_order() {
        let mut lengths = std::collections::BTreeSet::new();
        for seed in 0..64 {
            let h = History::new(seed);
            assert!(h.valid());
            lengths.insert(h.rounds.len());
            let mut stats = Semantics::default();
            for c in h.rounds.iter().flat_map(|r| &r.calls) {
                if let Request::Model(p) = &c.request {
                    *stats.0.entry(p.label()).or_default() += 1;
                    if seed < 4 {
                        assert_eq!(p.wire(), p.wire(), "{p:?}");
                    }
                }
            }
            assert!(stats.core_covered(), "{stats:?}");
        }
        assert!(lengths.len() > 1);
    }

    #[test]
    fn schema_changes_and_observer_dependencies_survive_reduction() {
        let mut h = History::new(0);
        let create = h
            .rounds
            .iter()
            .position(|r| matches!(&r.calls[0].request,Request::Model(p) if **p==Probe::Create))
            .unwrap();
        h.rounds.remove(create);
        assert!(!h.valid());
        let mut h = History::new(1);
        let pair = h
            .rounds
            .iter_mut()
            .find(|r| r.options.mode == Mode::Model && r.calls.len() == 2)
            .unwrap();
        pair.calls.swap(0, 1);
        assert!(!h.valid());
    }

    #[test]
    fn operations_without_a_simulator_request_are_refused() {
        let mut m = Models::default();
        m.apply(&Probe::Create);
        let text = Op::FieldIndex {
            field: crate::model::fields::Field::Text,
            kind: Some(crate::model::fields::IndexKind::Ranked),
        };
        m.apply(&Probe::Live(text));
        assert!(m.accepts(&Probe::Live(Op::Search(dense()))));
        for op in [
            Op::Approximate(dense()),
            Op::Text {
                query: "rose".into(),
                filter: None,
            },
            Op::Groups(state::Groups {
                search: dense(),
                by: state::GroupKey::Tag,
                default_limit: false,
                size: None,
            }),
            Op::Formula(state::Formula {
                prefetch: dense(),
                tag: "red".into(),
                rank: 0,
                limit: 1,
            }),
            Op::Recommend(state::Recommend {
                space: Space::Main,
                positive: vec![Input::Vector(Vector::Dense([1, 0, 0]))],
                negative: vec![],
                strategy: state::Strategy::Average,
                filter: None,
                limit: 1,
            }),
            Op::Raw(state::Raw::Broken {
                call: state::RawCall::Count,
                damage: state::Damage::Overlong,
                id: 1,
            }),
            Op::Optimize,
            Op::Quantize {
                storage: crate::model::state::Storage::Scalar,
            },
            Op::Restart,
        ] {
            assert!(m.main.valid(&op));
            assert!(!m.accepts(&Probe::Live(op.clone())), "{op:?}");
        }
    }

    #[test]
    fn idf_is_computed_from_live_holders_and_rejects_stale_hits() {
        let mut m = Models::default();
        m.apply(&Probe::CreateCorpus);
        m.apply(&Probe::Corpus(Op::Write {
            mode: Write::Upsert,
            rows: vec![
                Row {
                    id: 2,
                    vectors: [(
                        Space::Sparse,
                        Vector::Sparse {
                            indices: [1, 1024],
                            values: [1, 1],
                        },
                    )]
                    .into(),
                    payload: Default::default(),
                },
                Row {
                    id: 4,
                    vectors: Default::default(),
                    payload: Default::default(),
                },
            ],
        }));
        let reply = Reply {
            delivered: true,
            status: 0,
            body: q::QueryResponse {
                result: vec![q::ScoredPoint {
                    id: Some(2u64.into()),
                    score: 3. * (2.0_f32 / 1.5).ln(),
                    ..Default::default()
                }],
                ..Default::default()
            }
            .encode_to_vec(),
        };
        let mut stats = Semantics::default();
        m.check(&Probe::Idf, &reply, &mut stats, 0).unwrap();
        m.apply(&Probe::Corpus(Op::Modify {
            target: Target::Id(2),
            change: Change::DropVector(Space::Sparse),
        }));
        assert!(m.check(&Probe::Idf, &reply, &mut stats, 0).is_err());
    }
}

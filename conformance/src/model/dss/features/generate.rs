use super::*;
use crate::model::{
    generate::Generator,
    state::{Direction, MissingKind, MissingQuery, Mode as Write, Offer, Order, Payload, Row},
};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

pub(super) fn label(op: &Op) -> &'static str {
    match op {
        Op::Write { mode, .. } => match mode {
            Write::Insert => "insert",
            Write::Update => "update",
            Write::Upsert => "upsert",
            Write::If(_) | Write::UpdateIf(_) => "conditional",
        },
        Op::Modify { target, change } => match change {
            Change::Replace(_) => "replace",
            Change::Merge(_) => "merge",
            Change::RemoveTag => "remove",
            Change::SetOffers(_) => "nested",
            Change::Clear => "clear",
            Change::DropVector(_) => "drop_vector",
            Change::Delete if matches!(target, Target::Filter(_)) => "filtered_delete",
            Change::Delete => "delete",
        },
        Op::Batch { .. } => "batch",
        Op::RejectBatch { .. } => "reject_batch",
        Op::Reject { .. } => "reject",
        Op::Get { .. } => "get",
        Op::Select { .. } => "filtered_page",
        Op::Order(_) => "ordered",
        Op::Search(s) if matches!(s.query, Input::ById { .. }) => "by_id",
        Op::Search(s) if s.space == Space::Sparse => "sparse",
        Op::Search(_) => "search",
        Op::Approximate(_) => "approximate",
        Op::Facet { .. } => "facet",
        Op::Optimize => "optimize",
        Op::Quantize { .. } => "quantize",
        Op::Restart => "restart",
        Op::Vector { .. } => "vector",
        Op::Index { enabled: true } => "index",
        Op::Index { enabled: false } => "drop_index",
        Op::RankIndex { .. } => "rank_index",
        Op::Aux { enabled: true } => "aux",
        Op::Aux { enabled: false } => "drop_aux",
        Op::Rerank { .. } => "rerank",
        Op::QueryBatch {
            missing: Some(_), ..
        } => "query_error",
        Op::QueryBatch { .. } => "fanout",
        Op::Rebuild { .. } | Op::Dispatch(_) => unreachable!("not a single RPC"),
    }
}

fn row(id: Id, x: i8, y: i8) -> Row {
    Row {
        id,
        vectors: [
            (Space::Main, Vector::Dense([x, 1, 0])),
            (
                Space::Sparse,
                Vector::Sparse {
                    indices: [1, 1024],
                    values: [y, 1],
                },
            ),
        ]
        .into(),
        payload: Payload {
            tag: Some(if id < 6 { "red" } else { "blue" }.into()),
            rank: Some(i16::from(id / 4)),
            offers: None,
        },
    }
}
fn modify(id: Id, change: Change) -> Op {
    Op::Modify {
        target: Target::Id(id),
        change,
    }
}
fn write(mode: Write, rows: Vec<Row>) -> Op {
    Op::Write { mode, rows }
}

struct Builder<'a> {
    rounds: &'a mut Vec<Round>,
    models: Models,
    counts: BTreeMap<&'static str, usize>,
}

impl Builder<'_> {
    fn push(&mut self, p: Probe) {
        debug_assert!(self.models.accepts(&p), "{p:?}");
        *self.counts.entry(p.label()).or_default() += 1;
        self.models.apply(&p);
        let concurrent = p.observer();
        let calls = std::iter::once(p)
            .chain(concurrent)
            .map(|p| Request::Model(Box::new(p)));
        self.rounds.push(Round::case(Mode::Model, calls));
    }
    fn pages(&mut self, filter: Option<Predicate>, limit: u8) {
        let mut keys: Vec<_> = self
            .models
            .main
            .selected(filter.as_ref())
            .into_iter()
            .map(|r| r.id)
            .collect();
        keys.sort_by_key(|k| (k % 2, *k));
        self.push(Probe::Page {
            filter: filter.clone(),
            offset: None,
            limit,
        });
        for key in keys.into_iter().skip(limit.into()).step_by(limit.into()) {
            self.push(Probe::Page {
                filter: filter.clone(),
                offset: Some(key),
                limit,
            });
        }
    }
    fn operation(&mut self, op: Op) {
        if let Op::Select { filter, page } = op {
            self.push(Probe::Count(filter.clone()));
            self.pages(Some(filter), page);
            return;
        }
        let mutation = !matches!(
            op,
            Op::Search(_)
                | Op::Facet { .. }
                | Op::Get { .. }
                | Op::Rerank { .. }
                | Op::Order(_)
                | Op::QueryBatch { .. }
        );
        let schema = matches!(op, Op::Index { .. } | Op::RankIndex { .. } | Op::Aux { .. });
        self.push(Probe::Live(op));
        if schema {
            self.push(Probe::Schema);
        }
        if mutation {
            self.pages(None, 64);
        }
    }

    fn directed(&mut self) {
        self.push(Probe::Create);
        self.push(Probe::CreateCorpus);
        self.operation(write(
            Write::Upsert,
            vec![row(2, 7, 1), row(4, 5, 4), row(6, 3, 6), row(8, 1, 2)],
        ));
        self.operation(Op::Index { enabled: true });
        self.operation(Op::RankIndex { enabled: true });
        self.operation(Op::Order(Order {
            direction: Direction::Desc,
            start: None,
            filter: None,
            page: 2,
        }));
        self.operation(Op::Select {
            filter: Predicate::AtLeast(0),
            page: 2,
        });
        self.operation(Op::Get {
            id: 2,
            missing: 255,
            space: Space::Sparse,
        });
        self.operation(Op::Search(Search {
            offset: 1,
            limit: 2,
            with_data: true,
            ..sparse()
        }));
        self.operation(Op::Rerank {
            prefetch: Search {
                limit: 2,
                ..sparse()
            },
            rescore: Search {
                with_data: true,
                ..dense()
            },
        });
        for f in [Fusion::Reciprocal, Fusion::Weighted, Fusion::Distribution] {
            self.push(Probe::Fusion(f));
        }
        self.push(Probe::Recommend);
        self.push(Probe::Discover);
        self.push(Probe::Groups);
        self.operation(Op::QueryBatch {
            searches: vec![
                dense(),
                sparse(),
                Search {
                    query: Input::ById { id: 2 },
                    ..dense()
                },
            ],
            missing: None,
        });
        self.operation(Op::RejectBatch { id: 2 });
        self.operation(Op::Batch {
            row: row(10, 9, 3),
            rank: 3,
            mark: Some("batch".into()),
        });
        self.operation(write(Write::Insert, vec![row(2, 99, 1), row(12, 5, 1)]));
        self.operation(write(Write::Update, vec![row(2, 4, 1), row(14, 3, 1)]));
        self.operation(write(
            Write::UpdateIf(Predicate::Tag("red".into())),
            vec![row(2, 9, 1), row(8, 8, 2)],
        ));
        self.operation(modify(
            4,
            Change::SetOffers(vec![
                Offer {
                    shop: "r".into(),
                    price: 2,
                },
                Offer {
                    shop: "b".into(),
                    price: 6,
                },
            ]),
        ));
        self.operation(Op::Select {
            filter: Predicate::Offer("r".into(), 4),
            page: 1,
        });
        self.operation(modify(
            4,
            Change::Merge(Payload {
                tag: Some("unique".into()),
                ..Default::default()
            }),
        ));
        self.operation(modify(4, Change::RemoveTag));
        self.operation(modify(
            6,
            Change::Replace(Payload {
                tag: Some("last".into()),
                ..Default::default()
            }),
        ));
        self.operation(modify(6, Change::Clear));
        self.operation(Op::Facet {
            filter: None,
            limit: 10,
        });
        self.operation(Op::Modify {
            target: Target::Filter(Predicate::Tag("batch".into())),
            change: Change::Delete,
        });
        self.operation(Op::Index { enabled: false });
        self.operation(Op::Index { enabled: true });
        self.operation(Op::Facet {
            filter: None,
            limit: 10,
        });
        self.operation(Op::Aux { enabled: true });
        self.operation(Op::Vector {
            id: 2,
            space: Space::Aux,
            value: Vector::Dense([8, 1, 0]),
        });
        self.operation(Op::Aux { enabled: false });
        self.operation(Op::Aux { enabled: true });
        self.operation(Op::Search(Search {
            space: Space::Aux,
            ..dense()
        }));
        self.operation(modify(2, Change::DropVector(Space::Sparse)));
        for (kind, id) in [(MissingKind::Vector, 2), (MissingKind::Point, 255)] {
            self.operation(Op::QueryBatch {
                searches: vec![dense(), sparse()],
                missing: Some(MissingQuery {
                    slot: 1,
                    kind,
                    id,
                    space: Space::Sparse,
                }),
            });
        }
        self.push(Probe::Corpus(write(
            Write::Upsert,
            vec![row(2, -4, 3), row(4, 3, 1)],
        )));
        self.push(Probe::Idf);
        self.push(Probe::Lookup);
        self.push(Probe::Corpus(Op::Vector {
            id: 2,
            space: Space::Sparse,
            value: Vector::Sparse {
                indices: [3, 2048],
                values: [2, 1],
            },
        }));
        self.push(Probe::Idf);
        self.push(Probe::Corpus(modify(4, Change::DropVector(Space::Sparse))));
        self.push(Probe::Idf);
        self.push(Probe::Corpus(modify(2, Change::DropVector(Space::Main))));
        self.push(Probe::Lookup);
        self.pages(None, 64);
    }
}

pub(in crate::model::dss) fn extend(rounds: &mut Vec<Round>, seed: u64) {
    let mut b = Builder {
        rounds,
        models: Models::default(),
        counts: BTreeMap::new(),
    };
    b.directed();
    for step in cases::steps(seed) {
        b.push(Probe::Case(step));
    }
    let mut g = Generator(ChaCha8Rng::seed_from_u64(seed));
    // Keep underrepresented operation families in play without sharing
    // mutable feedback across seeds. Retain the winning inputs in the trace.
    for _ in 0..g.0.random_range(14..=28) {
        let op = (0..6)
            .map(|_| g.next(&b.models.main, Metric::Dot))
            .min_by_key(|op| b.counts.get(label(op)).copied().unwrap_or_default())
            .unwrap();
        if b.rounds.len() + b.models.main.rows.len() + 3 >= 256 {
            break;
        }
        b.operation(op);
    }
    b.pages(None, 64);
}

#[derive(Debug, Clone, Copy)]
enum Site {
    Upsert,
    Merge,
    Index,
    Graph,
}

impl Site {
    fn history(self, seed: u64, after: u16) -> super::super::History {
        use super::super::History;
        let mut h = History::generated(seed, None, None);
        h.rounds.truncate(1);
        let inject = |mode, req| {
            let mut r = Round::case(mode, [req]);
            r.options.fail_after = Some(after);
            r
        };
        if matches!(self, Self::Graph) {
            h.rounds.push(Round::case(
                Mode::Normal,
                [Request::Upsert((1..=16).map(|id| (id, id as i8)).collect())],
            ));
            h.rounds.push(inject(Mode::BuildFailure, Request::Query));
            h.rounds.push(Round::case(Mode::Recovery, [Request::Query]));
            h.rounds.push(Round::case(Mode::Normal, [Request::Scroll]));
            return h;
        }
        let call = |p| Request::Model(Box::new(p));
        let live = |op| call(Probe::Live(op));
        let index = || Op::Index { enabled: true };
        let snapshot = || {
            call(Probe::Page {
                filter: None,
                limit: 64,
                offset: None,
            })
        };
        let mut add = |c| h.rounds.push(Round::case(Mode::Model, [c]));
        add(call(Probe::Create));
        add(live(write(Write::Upsert, vec![row(2, 2, 1), row(4, 4, 3)])));
        if !matches!(self, Self::Index) {
            add(live(index()));
        }
        let target = match self {
            Self::Upsert => write(Write::Upsert, vec![row(2, -4, -1), row(8, 7, 3)]),
            Self::Merge => Op::Modify {
                target: Target::Filter(Predicate::Tag("red".into())),
                change: Change::Merge(Payload {
                    tag: Some("changed".into()),
                    ..Default::default()
                }),
            },
            Self::Index => index(),
            Self::Graph => unreachable!(),
        };
        h.rounds.push(inject(Mode::Model, live(target.clone())));
        h.rounds.push(Round::case(Mode::Model, [snapshot()]));
        h.rounds
            .push(Round::case(Mode::Model, [call(Probe::Schema)]));
        if !matches!(self, Self::Index) {
            h.rounds.push(Round::case(
                Mode::Model,
                [live(Op::Facet {
                    filter: None,
                    limit: 8,
                })],
            ));
            h.rounds.push(Round::case(Mode::Model, [live(target)]));
            h.rounds.push(Round::case(Mode::Model, [snapshot()]));
        }
        h
    }
}

pub(in crate::model::dss) fn sweep(
    args: &super::super::Args,
    binary: &std::path::Path,
    seed: u64,
) -> anyhow::Result<()> {
    use super::super::{audit::Coverage, checked_trial};
    for site in [Site::Upsert, Site::Merge, Site::Index, Site::Graph] {
        for after in 0..=256 {
            let mut history = site.history(seed, after);
            let mut coverage = Coverage::default();
            checked_trial(args, binary, &mut history, false, &mut coverage)
                .map_err(|e| e.context(format!("{site:?} allocation {after}")))?;
            if coverage.sweep_faults == 0 {
                anyhow::ensure!(after > 0, "{site:?}: no allocations reached");
                println!("DSS {site:?} passed {after} injected failures and a clean run");
                break;
            }
            anyhow::ensure!(after < 256, "allocation budget exhausted for {site:?}");
        }
    }
    Ok(())
}

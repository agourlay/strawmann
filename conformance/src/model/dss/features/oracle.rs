use super::super::Reply;
use super::*;
use crate::model::{
    batch, order,
    response::{check_facets, check_hits, check_row},
    rpc::id,
    scenarios,
};
use anyhow::{Context, Result, ensure};
use prost::Message;
use qdrant_client::qdrant as q;

impl Models {
    fn status(&self, p: &Probe) -> u32 {
        match p {
            Probe::Case(step) => step.status(),
            Probe::Live(Op::Reject { .. } | Op::RejectBatch { .. }) => 3,
            Probe::Live(Op::Order(_)) if !self.main.rank_index => 3,
            Probe::Live(Op::Modify {
                target: Target::Id(k),
                change,
            }) if !matches!(change, Change::Delete) && !self.main.rows.contains_key(k) => 5,
            Probe::Lookup if self.source().is_none() => 5,
            Probe::Live(_)
            | Probe::Corpus(_)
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
            | Probe::Page { .. } => 0,
        }
    }
    fn source(&self) -> Option<Vector> {
        self.corpus.rows.get(&2)?.vectors.get(&Space::Main).copied()
    }
    fn idf(&self, bytes: &[u8]) -> Result<()> {
        let docs = self
            .corpus
            .rows
            .iter()
            .filter_map(|(&key, row)| {
                let Vector::Sparse { indices, values } = row.vectors.get(&Space::Sparse)? else {
                    return None;
                };
                Some((
                    u64::from(key),
                    indices
                        .iter()
                        .copied()
                        .zip(values.iter().copied().map(i16::from))
                        .collect(),
                ))
            })
            .collect();
        let scores = scenarios::vectors::score_terms(&docs, &[(1, 1), (1024, 2)].into(), true);
        scenarios::ranked(&q::QueryResponse::decode(bytes)?.result, &scores)
    }

    pub(in crate::model::dss) fn check(
        &mut self,
        p: &Probe,
        reply: &Reply,
        stats: &mut Semantics,
        elapsed: u32,
    ) -> Result<()> {
        let expected = self.status(p);
        ensure!(
            reply.delivered && expected == reply.status,
            "expected status {expected}, got {}",
            reply.status
        );
        if expected == 0 {
            self.success(p, &reply.body, elapsed)?;
            self.apply(p);
        } else {
            ensure!(reply.body.is_empty(), "body on error");
        }
        // A setup RPC or a truncated prefix cannot satisfy the scenario gate.
        if !matches!(p, Probe::Case(step) if !step.complete()) {
            *stats.0.entry(p.label()).or_default() += 1;
        }
        Ok(())
    }

    fn success(&self, p: &Probe, bytes: &[u8], elapsed: u32) -> Result<()> {
        let state = &self.main;
        let check = |s: &Search, hits| {
            check_hits(Metric::Dot, state, s, s.scores(state, Metric::Dot), hits)
        };
        match p {
            Probe::Case(step) => step.check(bytes)?,
            Probe::Create | Probe::CreateCorpus => ensure!(
                q::CollectionOperationResponse::decode(bytes)?.result,
                "failed creation"
            ),
            Probe::Page {
                filter,
                offset,
                limit,
            } => {
                let mut rows = state.selected(filter.as_ref());
                rows.sort_by_key(|r| (r.id % 2, r.id));
                if let Some(k) = offset {
                    rows.retain(|r| (r.id % 2, r.id) >= (*k % 2, *k));
                }
                let page = q::ScrollResponse::decode(bytes)?;
                let len = usize::from(*limit);
                ensure!(
                    page.next_page_offset == rows.get(len).map(|r| id(r.id)),
                    "cursor mismatch"
                );
                ensure!(page.result.len() == len.min(rows.len()), "page length");
                for (got, r) in page.result.into_iter().zip(rows) {
                    ensure!(got.id == Some(id(r.id)), "wrong row");
                    check_row(r, got, Metric::Dot, crate::model::state::Storage::Float32)?;
                }
            }
            Probe::Count(f) => ensure!(
                q::CountResponse::decode(bytes)?
                    .result
                    .context("missing count")?
                    .count
                    == state.selected(Some(f)).len() as u64,
                "wrong count"
            ),
            Probe::Schema => {
                let info = q::GetCollectionInfoResponse::decode(bytes)?
                    .result
                    .context("missing schema")?;
                // This single-segment server reports an exact live count,
                // including an explicit zero for an empty collection.
                ensure!(
                    info.points_count == Some(state.rows.len() as u64),
                    "expected {} live points, got {:?}",
                    state.rows.len(),
                    info.points_count
                );
                crate::model::response::check_schema(Metric::Dot, state, info)?;
            }
            Probe::Idf => self.idf(bytes)?,
            Probe::Lookup => check(
                &Search {
                    query: Input::Vector(self.source().context("missing lookup vector")?),
                    ..dense()
                },
                q::QueryResponse::decode(bytes)?.result,
            )?,
            Probe::Recommend | Probe::Discover => {
                let dot = |key, query| query_vector_score(state, key, query);
                let mut expected = Vec::new();
                for &k in state.rows.keys().filter(|&&k| k != 2 && k != 4) {
                    let positive = dot(k, state.rows[&2].vectors[&Space::Main])?;
                    let negative = dot(k, state.rows[&4].vectors[&Space::Main])?;
                    let target = dot(k, Vector::Dense([1, 1, 0]))?;
                    let score = if matches!(p, Probe::Recommend) {
                        positive + target - negative
                    } else {
                        let rank = match positive.total_cmp(&negative) {
                            std::cmp::Ordering::Equal => 0.,
                            std::cmp::Ordering::Less => -1.,
                            std::cmp::Ordering::Greater => 1.,
                        };
                        rank + 0.5 * (1. + target / (1. + target.abs()))
                    };
                    expected.push((u64::from(k), score));
                }
                expected.sort_by(|a, b| b.1.total_cmp(&a.1));
                scenarios::ranked(&q::QueryResponse::decode(bytes)?.result, &expected)?;
            }
            Probe::Groups => {
                // Score the nested dense top three, then the sparse top
                // two within that set. One dense winner per tag survives.
                let middle = Search {
                    limit: 2,
                    ..sparse()
                };
                let first = Search {
                    limit: 3,
                    ..dense()
                };
                let mut eligible = first.reranked(state, Metric::Dot, &middle);
                eligible.sort_by(|a, b| b.1.total_cmp(&a.1));
                eligible.truncate(2);
                let mut winners = dense().scores(state, Metric::Dot);
                winners.retain(|(id, _)| eligible.iter().any(|(k, _)| k == id));
                winners.sort_by(|a, b| b.1.total_cmp(&a.1));
                let groups = q::QueryGroupsResponse::decode(bytes)?
                    .result
                    .context("missing groups")?
                    .groups;
                ensure!(groups.len() == 2 && winners.len() == 2, "group count");
                for (g, (k, score)) in groups.iter().zip(winners) {
                    let tag = state.rows[&k]
                        .payload
                        .tag
                        .clone()
                        .context("missing group key")?;
                    ensure!(
                        g.id.as_ref().and_then(|i| i.kind.as_ref())
                            == Some(&q::group_id::Kind::StringValue(tag)),
                        "group key"
                    );
                    scenarios::ranked(&g.hits, &[(k.into(), score.into())])?;
                }
            }
            Probe::Fusion(f) => {
                let branches = [dense(), sparse()].map(|s| {
                    let mut scores = s.scores(state, Metric::Dot);
                    scores.sort_by(|a, b| b.1.total_cmp(&a.1));
                    scores
                        .into_iter()
                        .take(3)
                        .map(|(i, x)| (u64::from(i), f64::from(x)))
                        .collect()
                });
                scenarios::ranked(
                    &q::QueryResponse::decode(bytes)?.result,
                    &f.scores(&branches),
                )?;
            }
            Probe::Live(Op::Order(o)) => {
                let page = q::ScrollResponse::decode(bytes)?;
                ensure!(page.next_page_offset.is_none(), "unexpected ordered cursor");
                order::check_first(state, o, page.result)?;
            }
            Probe::Live(Op::Get { id: key, space, .. }) => {
                let mut rows = q::GetResponse::decode(bytes)?.result;
                ensure!(
                    rows.len() == 1 && rows[0].id == Some(id(*key)),
                    "wrong get membership"
                );
                let mut expected = state.rows[key].clone();
                expected.vectors.retain(|s, _| s == space);
                check_row(
                    &expected,
                    rows.pop().unwrap(),
                    Metric::Dot,
                    crate::model::state::Storage::Float32,
                )?;
            }
            Probe::Live(Op::Facet { filter, limit }) => check_facets(
                state,
                filter.as_ref(),
                *limit,
                &q::FacetResponse::decode(bytes)?.hits,
            )?,
            Probe::Live(Op::Search(s)) => check(s, q::QueryResponse::decode(bytes)?.result)?,
            Probe::Live(Op::Rerank { prefetch, rescore }) => check_hits(
                Metric::Dot,
                state,
                rescore,
                prefetch.reranked(state, Metric::Dot, rescore),
                q::QueryResponse::decode(bytes)?.result,
            )?,
            Probe::Live(Op::QueryBatch { searches, missing }) => {
                let results = batch::check_response(bytes, searches.len(), *missing, elapsed)?;
                for (s, hits) in searches.iter().zip(results) {
                    check(s, hits)?;
                }
            }
            Probe::Live(Op::Batch { mark, .. }) => {
                let out = q::UpdateBatchResponse::decode(bytes)?;
                ensure!(
                    out.result.len() == if mark.is_some() { 4 } else { 2 }
                        && out
                            .result
                            .iter()
                            .all(|r| r.status() == q::UpdateStatus::Completed),
                    "partial batch"
                );
            }
            Probe::Live(_) | Probe::Corpus(_) => ensure!(
                q::PointsOperationResponse::decode(bytes)?
                    .result
                    .is_some_and(|r| r.status() == q::UpdateStatus::Completed),
                "mutation incomplete"
            ),
        }
        Ok(())
    }
}

fn query_vector_score(state: &State, key: Id, query: Vector) -> Result<f64> {
    let v = state.rows[&key]
        .vectors
        .get(&Space::Main)
        .context("missing example vector")?;
    query
        .score(*v, Metric::Dot)
        .map(f64::from)
        .context("missing score")
}

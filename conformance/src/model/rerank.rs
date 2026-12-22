//! A prefetch cutoff determines eligibility before the final scoring pass.
//! Keep whole tie groups at the cutoff so the candidate set is unambiguous.
use super::rpc::Collection;
use super::state::{Id, Metric, Search, State};
use anyhow::Result;
use qdrant_client::qdrant as q;
use std::collections::BTreeSet;

pub(super) fn best_first(metric: Metric, scores: &mut [(Id, f32)]) {
    scores.sort_by(|a, b| {
        if metric.higher_is_better() {
            b.1.total_cmp(&a.1)
        } else {
            a.1.total_cmp(&b.1)
        }
    });
}

impl Search {
    fn candidates(&self, state: &State, metric: Metric) -> Vec<(Id, f32)> {
        let mut scores = self.scores(state, metric);
        best_first(metric, &mut scores);
        scores
    }

    pub fn complete_limit(&self, state: &State, metric: Metric) -> usize {
        let scores = self.candidates(state, metric);
        let mut end = usize::from(self.limit);
        while end < scores.len() && end > 0 && (scores[end].1 - scores[end - 1].1).abs() <= 1e-6 {
            end += 1;
        }
        end
    }

    pub fn reranked(&self, state: &State, metric: Metric, rescore: &Search) -> Vec<(Id, f32)> {
        let candidates: BTreeSet<_> = self
            .candidates(state, metric)
            .into_iter()
            .take(self.limit.into())
            .map(|r| r.0)
            .collect();
        rescore
            .scores(state, metric)
            .into_iter()
            .filter(|(k, _)| candidates.contains(k))
            .collect()
    }
}

impl Collection<'_> {
    pub async fn check_rerank(
        &self,
        state: &State,
        prefetch: &Search,
        rescore: &Search,
    ) -> Result<()> {
        let request = rerank(self.query(prefetch), self.query(rescore));
        let hits = self.client.query(request).await?.result;
        self.check_hits(
            state,
            rescore,
            prefetch.reranked(state, self.metric, rescore),
            hits,
        )
    }
}

pub(super) fn rerank(first: q::QueryPoints, mut request: q::QueryPoints) -> q::QueryPoints {
    request.prefetch.push(q::PrefetchQuery {
        query: first.query,
        using: first.using,
        params: first.params,
        filter: first.filter,
        score_threshold: first.score_threshold,
        limit: first.limit,
        ..Default::default()
    });
    request
}

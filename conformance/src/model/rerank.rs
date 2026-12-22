//! A prefetch cutoff determines eligibility before the final scoring pass.
//! Keep whole tie groups at the cutoff so the candidate set is unambiguous.
use super::response::check_hits;
use super::rpc::Collection;
use super::state::{Id, Metric, Search, State};
use anyhow::Result;
use std::collections::BTreeSet;

impl Search {
    fn candidates(&self, state: &State, metric: Metric) -> Vec<(Id, f32)> {
        let mut scores = self.scores(state, metric);
        metric.best_first(&mut scores);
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
        let request = self.requests().rerank(prefetch, rescore);
        let hits = self.client.query(request).await?.result;
        check_hits(
            self.metric,
            state,
            rescore,
            prefetch.reranked(state, self.metric, rescore),
            hits,
        )
    }
}

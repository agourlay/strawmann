//! Queries that score the candidates of a first one again.
use super::response::check_hits;
use super::rpc::Collection;
use super::state::{Search, State};
use anyhow::Result;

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

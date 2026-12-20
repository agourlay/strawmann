//! Materialize the oracle's live rows without any of the original mutation
//! history. Both collections must independently satisfy every recorded read.
use super::{
    rpc::Collection,
    runner::Phase,
    state::{Mode, Op, State},
};
use anyhow::{Context, Result, ensure};
use qdrant_client::qdrant::DeleteCollectionBuilder;

impl Collection<'_> {
    pub(super) async fn check_rebuild(&self, state: &State, probes: &[Op]) -> Result<()> {
        let name = format!("model_rebuilt_{:032x}", rand::random::<u128>());
        let fresh = Collection {
            client: self.client,
            name: &name,
            metric: self.metric,
            layout: self.layout,
        };
        fresh.create().await.context("create rebuilt collection")?;
        let result = async {
            let mut copy = State {
                layout: state.layout,
                ..Default::default()
            };
            let setup = [
                state.aux.then_some(Op::Aux { enabled: true }),
                (!state.rows.is_empty()).then(|| Op::Write {
                    mode: Mode::Upsert,
                    rows: state.rows.values().cloned().collect(),
                }),
                state.rank_index.then_some(Op::RankIndex { enabled: true }),
                state.indexed.then_some(Op::Index { enabled: true }),
            ];
            for op in setup.into_iter().flatten() {
                copy.apply(&op);
                Box::pin(fresh.check(&copy, &op))
                    .await
                    .context("load rebuilt collection")?;
            }
            ensure!(&copy == state, "rebuilt model differs");
            fresh.schema(state).await?;
            for (slot, probe) in probes.iter().enumerate() {
                Box::pin(fresh.check(state, probe))
                    .await
                    .context(Phase::Rebuilt(slot))?;
                Box::pin(self.check(state, probe))
                    .await
                    .context(Phase::Incremental(slot))?;
            }
            Ok(())
        }
        .await;
        // Only a successfully created collection reaches this point.
        let deleted = self
            .client
            .delete_collection(DeleteCollectionBuilder::new(&name))
            .await?;
        ensure!(deleted.result, "failed to remove rebuilt collection {name}");
        result
    }
}

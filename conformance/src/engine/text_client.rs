use super::*;

/// The codes the client puts on a channel that failed (its `channel_pool`
/// drops the channel on these); a refused connection is `Internal`.
const CHANNEL_FAULTS: [i32; 4] = [
    tonic::Code::Cancelled as i32,
    tonic::Code::Unknown as i32,
    tonic::Code::Internal as i32,
    tonic::Code::Unavailable as i32,
];

impl Engine {
    /// A collection for the `text` query: a 4-dimension placeholder vector the
    /// query never reads (see `TEXT_PLACEHOLDER`), and `field` indexed as text
    /// with BM25 scoring and the tokenizer options in `params`
    /// (decisions.md, 2026-10-07).
    pub async fn recreate_text_collection(
        &self,
        name: &str,
        field: &str,
        params: crate::text_inputs::TextParams,
        points: u64,
    ) -> anyhow::Result<()> {
        use qdrant_client::qdrant::{
            CreateFieldIndexCollectionBuilder, FieldType, TextIndexParamsBuilder, TokenizerType,
        };
        self.recreate(
            name,
            CollectionSpec::new(TEXT_PLACEHOLDER_DIM as u64, Metric::Dot, points),
        )
        .await?;
        let mut index = TextIndexParamsBuilder::new(TokenizerType::Word)
            .lowercase(params.lowercase)
            .bm25_scoring();
        if params.english_stopwords {
            index = index.stopwords_language("english".to_string());
        }
        if params.english_stemmer {
            index = index.snowball_stemmer("english".to_string());
        }
        self.client
            .create_field_index(
                CreateFieldIndexCollectionBuilder::new(name, field, FieldType::Text)
                    .field_index_params(index)
                    .wait(true),
            )
            .await?;
        Ok(())
    }

    /// Point `i` carries `docs[i]` under `field`, as an array: its values'
    /// tokens concatenate into one document in both engines. Ids are row
    /// indices (§4.3). Each point also carries `TEXT_PARITY_KEY`, `keyword_0`
    /// on even rows and `keyword_1` on odd, so a filter can narrow the
    /// candidates without touching the text field (the differ's filter
    /// property); the values are the ones bfb's keyword filter draws at
    /// cardinality 2, so a benchmark collection holds the same payloads.
    pub async fn upsert_text(
        &self,
        name: &str,
        field: &str,
        docs: &[Vec<String>],
    ) -> anyhow::Result<()> {
        const TARGET_BYTES: usize = 256 * 1024;
        let mut batch: Vec<PointStruct> = Vec::new();
        let mut bytes = 0usize;
        for (i, values) in docs.iter().enumerate() {
            let parity = crate::text_inputs::parity_of(i);
            let payload = qdrant_client::Payload::try_from(
                serde_json::json!({ field: values, TEXT_PARITY_KEY: parity }),
            )
            .expect("an object of a string array and a string is a payload");
            bytes += values.iter().map(String::len).sum::<usize>() + 64;
            let id = u64::try_from(i).expect("row index fits u64");
            batch.push(PointStruct::new(id, TEXT_PLACEHOLDER.to_vec(), payload));
            if bytes >= TARGET_BYTES || i + 1 == docs.len() {
                self.client
                    .upsert_points(
                        UpsertPointsBuilder::new(name, std::mem::take(&mut batch)).wait(true),
                    )
                    .await?;
                bytes = 0;
            }
        }
        Ok(())
    }

    /// BM25 over `field`'s text index for each query, in order: Qdrant dev's
    /// `Query.text` with `k1` and `b` sent explicitly, under `filter` when one
    /// is given, which narrows the candidates.
    #[allow(clippy::too_many_arguments)]
    pub async fn query_text_filtered(
        &self,
        name: &str,
        field: &str,
        queries: &[String],
        limit: u64,
        k1: f32,
        b: f32,
        filter: Option<&Filter>,
    ) -> anyhow::Result<Vec<Returned>> {
        use qdrant_client::qdrant::{Query, TextQueryBuilder};
        const BATCH: usize = 32;
        let mut out = Vec::with_capacity(queries.len());
        for chunk in queries.chunks(BATCH) {
            let batch: Vec<_> = chunk
                .iter()
                .map(|q| {
                    let mut qb = QueryPointsBuilder::new(name)
                        .query(Query::new_text(TextQueryBuilder::new(q.clone()).k(k1).b(b)))
                        .using(field)
                        .limit(limit);
                    if let Some(f) = filter {
                        qb = qb.filter(f.clone());
                    }
                    qb.build()
                })
                .collect();
            let resp = self
                .client
                .query_batch(QueryBatchPointsBuilder::new(name, batch))
                .await?;
            check_batch_size(chunk.len(), resp.result.len())?;
            for r in resp.result {
                out.push(self.to_returned(r.result)?);
            }
        }
        Ok(out)
    }

    /// The gRPC status code of one `text` query (0 when it is answered), for
    /// T0's refusal agreement: `using` absent, or naming a field with no
    /// scoring text index. A server that cannot be reached refused nothing:
    /// that is an error, since the same on both sides would pass T0.
    pub async fn text_query_status(
        &self,
        name: &str,
        using: Option<&str>,
        query: &str,
    ) -> anyhow::Result<i32> {
        use qdrant_client::qdrant::{Query, TextQueryBuilder};
        let mut qb = QueryPointsBuilder::new(name)
            .query(Query::new_text(TextQueryBuilder::new(query)))
            .limit(10);
        if let Some(u) = using {
            qb = qb.using(u);
        }
        match self
            .client
            .query_batch(QueryBatchPointsBuilder::new(name, vec![qb.build()]))
            .await
        {
            Ok(_) => Ok(GRPC_OK),
            Err(e) => match grpc_status_code(&e) {
                Some(code) if !CHANNEL_FAULTS.contains(&code) => Ok(code),
                _ => Err(e.into()),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test(flavor = "multi_thread")]
    async fn an_unreachable_engine_is_not_a_refusal() {
        let eng = Engine::connect_quiet("gone", "http://127.0.0.1:1").unwrap();
        let got = eng.text_query_status("c", None, "alpha").await;
        assert!(got.is_err(), "{got:?}");
    }
}

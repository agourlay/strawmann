//! One client, both engines.
//!
//! §8.5: "`conformance/` is a Rust binary using the same `qdrant-client` crate
//! that bfb uses. This is deliberate: one client, one encoder, one decoder,
//! both engines. Any difference observed is then necessarily server-side, not
//! an artefact of how the harness talks to each engine."
//!
//! That is the entire reason this file exists as a thin wrapper rather than as
//! two engine-specific adapters. `Engine` holds a `Qdrant` client and a label;
//! nothing else differs between the two arms. If a future change adds a
//! conditional on `label`, it has broken the property the tier results depend
//! on. The one exception is `EngineKind`, which the server states itself and
//! only collection setup strawmANN has no counterpart for reads.

use crate::oracle::Metric;
use crate::score::Returned;
use qdrant_client::qdrant::point_id::PointIdOptions;
use qdrant_client::qdrant::{
    CreateCollectionBuilder, DeleteCollectionBuilder, Distance, Filter,
    OptimizersConfigDiffBuilder, PointId, PointStruct, QueryBatchPointsBuilder, QueryPointsBuilder,
    RetrievedPoint, ScoredPoint, ScrollPointsBuilder, SearchParamsBuilder, UpsertPointsBuilder,
    VectorParamsBuilder,
};
use qdrant_client::{Qdrant, config::QdrantConfig};

/// The vector every text-collection point carries: strawmANN's collections
/// require one (Qdrant's do not), both engines hold the same, and the `text`
/// query never reads it.
const TEXT_PLACEHOLDER_DIM: usize = 4;
const TEXT_PLACEHOLDER: [f32; TEXT_PLACEHOLDER_DIM] = [1.0, 0.0, 0.0, 0.0];

/// The keyword every text-collection point carries beside its text:
/// `keyword_0` on even rows, `keyword_1` on odd.
pub const TEXT_PARITY_KEY: &str = "parity";

/// The `max_segment_size` (in KB) that lets Qdrant's optimizer merge a corpus
/// of `points` x `dim` into one graph.
///
/// `workloads.max_segment_size_kb` computes exactly this for the *measured*
/// collections, which is why they are held to one graph and the differ's were
/// not: `recreate_collection_hnsw` sent no `optimizers_config` at all, so
/// Qdrant's default ceiling applied and a 1536-dimension corpus split where a
/// 128-dimension one did not.
///
/// What that cost: the differ measured Qdrant's recall@10 at
/// 0.9831 against strawmANN's 0.9667 and T3 failed on non-overlapping CIs,
/// while the recall sweep over the measured collection had the two within
/// 0.0030 at every `ef`. Qdrant was not more accurate; it was searching more
/// graphs at the same `ef`, and 0.9831 is its own ef=256 figure. The whole
/// dbpedia-openai-1m run lost its comparative licence to a collection setting.
///
/// Sized from the corpus rather than a constant, for the reason the Python
/// side gives: a threshold that does not scale with the collection it governs
/// silently stops applying at the next tier up. Four bytes per component,
/// times the points, times four for index overhead and headroom.
pub fn max_segment_size_kb(points: u64, dim: u64) -> u64 {
    let corpus_kb = points.saturating_mul(dim).saturating_mul(4) / 1024;
    corpus_kb.saturating_mul(4).max(1)
}

/// One populated graph, as strawmANN serves: the ceiling above, and the
/// segment-count target the `equal-work` policy already exports to the engine.
///
/// Both are needed. `default_segment_number` alone is a target the optimizer
/// cannot reach while a merged segment would exceed `max_segment_size`, which
/// is precisely the state the differ was in.
///
/// And, since qdrant#11587 (dev dee95af44), an `indexing_threshold` above the
/// corpus while it loads: see `upload_indexing_threshold_kb`.
fn one_graph_optimizers(points: u64, dim: u64) -> OptimizersConfigDiffBuilder {
    OptimizersConfigDiffBuilder::default()
        .default_segment_number(1)
        .max_segment_size(max_segment_size_kb(points, dim))
        .indexing_threshold(upload_indexing_threshold_kb(points, dim))
}

/// Qdrant's own default `indexing_threshold` (KB, `config/config.yaml`), which
/// the differ's collections ran under while `recreate` sent none.
pub const QDRANT_INDEXING_THRESHOLD_KB: u64 = 10_000;

/// The `indexing_threshold` (in KB) a collection loads under; `finish_index`
/// lowers it to `QDRANT_INDEXING_THRESHOLD_KB` afterwards.
///
/// qdrant#11587 refuses a merge whose largest input is more than 70% of the
/// batch, so a collection indexed while it loads settles at two indexed
/// segments about one build in three (the 1209 pairs), whatever
/// `default_segment_number` and `max_segment_size` say. Under the threshold
/// nothing is indexed and every point stays in the one appendable segment, so
/// lowering it builds one graph. `workloads.upload_indexing_threshold_kb`
/// computes the same for the measured collections: twice the ceiling.
pub fn upload_indexing_threshold_kb(points: u64, dim: u64) -> u64 {
    max_segment_size_kb(points, dim)
        .saturating_mul(2)
        .max(QDRANT_INDEXING_THRESHOLD_KB)
}

/// Which server answers on a URL, from its own `HealthCheck` title rather
/// than its port: strawmANN and Qdrant both serve on 6334 in `fullrun.py`, and
/// a Qdrant elsewhere is still Qdrant.
///
/// Nothing on the query path branches on this. It decides only the collection
/// setup strawmANN has no counterpart for (the optimizer threshold
/// `finish_index` lowers, the REST telemetry `populated_segments` reads).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngineKind {
    Qdrant,
    Strawmann,
}

impl EngineKind {
    /// strawmANN answers `strawmann`; Qdrant `qdrant - vector search engine`.
    /// Any other title is refused rather than guessed at.
    pub fn from_title(title: &str) -> anyhow::Result<EngineKind> {
        let t = title.trim().to_ascii_lowercase();
        if t.starts_with("strawmann") {
            Ok(EngineKind::Strawmann)
        } else if t.starts_with("qdrant") {
            Ok(EngineKind::Qdrant)
        } else {
            anyhow::bail!("HealthCheck title {title:?} is neither strawmANN's nor Qdrant's")
        }
    }
}

pub struct Engine {
    pub label: String,
    pub client: Qdrant,
    url: String,
    kind: std::sync::OnceLock<EngineKind>,
}

const QDRANT_GRPC: u16 = 6334;
const QDRANT_REST: u16 = 6333;

/// One GET on the REST port beside a gRPC `url`. HTTP/1.0, so the reply is
/// not chunked and ends when the server closes: this runs once per differ run.
fn rest_get(url: &str, path: &str) -> anyhow::Result<serde_json::Value> {
    use std::io::{Read, Write};
    let rest = url.split("://").nth(1).unwrap_or(url);
    let (host, port) = rest
        .trim_end_matches('/')
        .rsplit_once(':')
        .unwrap_or((rest, ""));
    anyhow::ensure!(
        port == QDRANT_GRPC.to_string(),
        "{url} is not Qdrant's gRPC port"
    );
    let addr = std::net::ToSocketAddrs::to_socket_addrs(&(host, QDRANT_REST))?
        .next()
        .ok_or_else(|| anyhow::anyhow!("{host} does not resolve"))?;
    let timeout = std::time::Duration::from_secs(30);
    let mut s = std::net::TcpStream::connect_timeout(&addr, timeout)?;
    s.set_read_timeout(Some(timeout))?;
    write!(s, "GET {path} HTTP/1.0\r\nHost: {host}\r\n\r\n")?;
    let mut body = Vec::new();
    s.read_to_end(&mut body)?;
    let at = body
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| anyhow::anyhow!("no HTTP header end"))?;
    anyhow::ensure!(
        body.starts_with(b"HTTP/1.") && body.get(9..12) == Some(b"200".as_slice()),
        "not a 200"
    );
    Ok(serde_json::from_slice(&body[at + 4..])?)
}

/// Segments of `collection` holding at least one point, in a `/telemetry`
/// document. `None` when the document does not list the collection.
pub fn populated_segments(doc: &serde_json::Value, collection: &str) -> Option<usize> {
    let colls = doc.pointer("/result/collections/collections")?.as_array()?;
    let c = colls
        .iter()
        .find(|c| c.get("id").and_then(|v| v.as_str()) == Some(collection))?;
    let segments = c
        .get("shards")?
        .as_array()?
        .iter()
        .filter_map(|sh| sh.pointer("/local/segments")?.as_array())
        .flatten();
    Some(
        segments
            .filter(|seg| {
                seg.pointer("/info/num_points")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0)
                    > 0
            })
            .count(),
    )
}

/// The filter each query of a batch carries: one for all, or one each
/// (`None` for a query that carries none).
#[derive(Clone, Copy)]
pub enum Filters<'a> {
    One(&'a Filter),
    Each(&'a [Option<Filter>]),
}

impl<'a> Filters<'a> {
    fn for_query(self, qi: usize) -> Option<&'a Filter> {
        match self {
            Filters::One(f) => Some(f),
            Filters::Each(fs) => fs.get(qi).and_then(Option::as_ref),
        }
    }
}

/// The knobs of one `Engine::query` batch. `Default` is an HNSW search at
/// the server's default ef, no offset, no quantization params, no filter.
#[derive(Clone, Copy, Default)]
pub struct SearchOpts<'a> {
    /// `params.exact`, which §6.5 makes the recall ground truth and W9's
    /// benchmark: it must never be silently served by an index.
    pub exact: bool,
    pub hnsw_ef: Option<u64>,
    /// For §8.6's offset-consistency property, which is
    /// `query(limit=L, offset=O) == query(limit=L+O)[O..]` and needs a
    /// request that actually carries an offset. Zero sends none.
    pub offset: u64,
    /// §8.5 T4: the quantization params a query sends, none when `None`.
    pub quant: Option<QuantSearch>,
    /// `quantization.oversampling`, sent only with `quant`: §8.6's
    /// quantization-dominance property is a statement about how recall moves
    /// with oversampling.
    pub oversampling: Option<f64>,
    /// W12's recall is only a recall if the sweep searches the way the row
    /// does *and* is scored against a truth restricted to the same condition
    /// (docs/workloads.md W12 point 3). This is the search half; the truth
    /// half is `oracle::compute_filtered`. A vector-db-benchmark `tests.jsonl`
    /// gives each query its own condition (findings 55): `Filters::Each`.
    pub filter: Option<Filters<'a>>,
    /// ACORN, sent only on the queries that carry a filter.
    pub acorn: bool,
}

/// Which vectors of a quantized collection a query searches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantSearch {
    /// `ignore: true`: the fp32 path on the quantized collection, which is
    /// what makes a quantized and an fp32 run differ *only* in the encoding
    /// rather than in the collection.
    Fp32,
    /// The quantized vectors, their candidates rescored in fp32 or not.
    Quantized { rescore: bool },
}

impl QuantSearch {
    /// `QuantizationSearchParams`' `(ignore, rescore)`.
    pub fn wire(self) -> (bool, bool) {
        match self {
            QuantSearch::Fp32 => (true, false),
            QuantSearch::Quantized { rescore } => (false, rescore),
        }
    }
}

impl SearchOpts<'_> {
    /// An exact search.
    pub fn exact() -> Self {
        SearchOpts {
            exact: true,
            ..Default::default()
        }
    }

    /// An HNSW search at `ef`.
    pub fn ann(ef: u64) -> Self {
        SearchOpts {
            hnsw_ef: Some(ef),
            ..Default::default()
        }
    }
}

pub fn to_distance(m: Metric) -> Distance {
    match m {
        Metric::Dot => Distance::Dot,
        Metric::Cosine => Distance::Cosine,
        Metric::Euclid => Distance::Euclid,
        Metric::Manhattan => Distance::Manhattan,
    }
}

impl Engine {
    pub fn connect(label: &str, url: &str) -> anyhow::Result<Engine> {
        // §2: the client's compatibility check calls HealthCheck on
        // construction and compares the returned version against its own. A
        // mismatch is a warning; a failure to answer is fatal. Leaving the
        // check enabled is deliberate — it is part of what T0 verifies.
        Self::with_config(label, url, client_config(url, true))
    }

    /// `connect` without the compatibility check, for the per-row utilities
    /// (config readback, drop, recall sweeps, dumps). T0 still runs it in the
    /// differ; here it only repeated one warning per call, 236 times in a night
    /// (1102), burying anything else on stderr.
    pub fn connect_quiet(label: &str, url: &str) -> anyhow::Result<Engine> {
        Self::with_config(label, url, client_config(url, false))
    }

    fn with_config(label: &str, url: &str, config: QdrantConfig) -> anyhow::Result<Engine> {
        let client = Qdrant::new(config)?;
        Ok(Engine {
            label: label.to_string(),
            client,
            url: url.to_string(),
            kind: std::sync::OnceLock::new(),
        })
    }

    /// The server behind this client, asked once (`EngineKind`).
    pub async fn kind(&self) -> anyhow::Result<EngineKind> {
        if let Some(k) = self.kind.get() {
            return Ok(*k);
        }
        let reply = self.client.health_check().await?;
        let k = EngineKind::from_title(&reply.title)?;
        Ok(*self.kind.get_or_init(|| k))
    }
}

/// The client's settings; `check` is the compatibility check `connect` keeps.
fn client_config(url: &str, check: bool) -> QdrantConfig {
    // The default client timeout is far too short for bulk ingest at the
    // headline dimension.
    //
    // Qdrant indexes *while* it ingests, so a `wait(true)` upsert of a
    // 256 KB batch can block for many seconds once the collection is large
    // and the optimizer is busy — long enough that the client cancels the
    // request. The failure surfaces as `The operation was cancelled Timeout
    // expired`, which reads like a server fault and is not one: the server
    // was healthy and mid-optimization throughout.
    //
    // This is a property of the *comparison target*, not of our harness, so
    // the right response is to wait rather than to shrink the batches or
    // drop `wait`. Both would change what is being measured.
    let config = Qdrant::from_url(url)
        .timeout(std::time::Duration::from_secs(600))
        .connect_timeout(std::time::Duration::from_secs(30));
    if check {
        config
    } else {
        config.skip_compatibility_check()
    }
}

/// What a vector collection is created with.
#[derive(Clone, Copy)]
pub struct CollectionSpec {
    pub dim: u64,
    pub metric: Metric,
    /// The point count the one-graph segment ceiling is sized from
    /// (`one_graph_optimizers`). Stated by the caller rather than taken from
    /// the rows loaded: the metamorphic permutation collections hold a slice
    /// of the base and are sized for all of it.
    pub points: u64,
    /// §6.5's `m` and `ef_construct`, sent explicitly when set.
    ///
    /// Both engines default to `m=16, ef_construct=100`, so the defaults were
    /// already matched — but "matched by coincidence of defaults" is not the
    /// same as "controlled", and a sweep needs to set them.
    pub hnsw_m: Option<u64>,
    pub hnsw_ef_construct: Option<u64>,
    /// §8.5 T4 needs a *quantized* collection alongside the fp32 one, so the
    /// same query can be scored both ways and the difference measured: SQ8 at
    /// bfb's 0.99 quantile (§6.7), kept in RAM so the measurement is of the
    /// encoding rather than of a disk read.
    pub sq8: bool,
}

impl CollectionSpec {
    /// An fp32 collection at the engines' default HNSW settings.
    pub fn new(dim: u64, metric: Metric, points: u64) -> Self {
        CollectionSpec {
            dim,
            metric,
            points,
            hnsw_m: None,
            hnsw_ef_construct: None,
            sq8: false,
        }
    }
}

/// How long `Engine::load` spent uploading and then waiting for green.
pub struct LoadTimes {
    pub upsert: std::time::Duration,
    pub green: std::time::Duration,
}

/// The numeric id of a point, `None` for a UUID or a missing one.
pub fn numeric_id(id: Option<&PointId>) -> Option<u64> {
    match id.and_then(|i| i.point_id_options.as_ref()) {
        Some(PointIdOptions::Num(n)) => Some(*n),
        Some(PointIdOptions::Uuid(_)) | None => None,
    }
}

impl Engine {
    /// Drop `name` if it exists and create it as `spec` says.
    pub async fn recreate(&self, name: &str, spec: CollectionSpec) -> anyhow::Result<()> {
        use qdrant_client::qdrant::{
            HnswConfigDiffBuilder, QuantizationType, ScalarQuantizationBuilder,
        };

        let _ = self
            .client
            .delete_collection(DeleteCollectionBuilder::new(name))
            .await;

        let mut b = CreateCollectionBuilder::new(name)
            .vectors_config(VectorParamsBuilder::new(spec.dim, to_distance(spec.metric)))
            .optimizers_config(one_graph_optimizers(spec.points, spec.dim));
        if spec.hnsw_m.is_some() || spec.hnsw_ef_construct.is_some() {
            let mut h = HnswConfigDiffBuilder::default();
            if let Some(v) = spec.hnsw_m {
                h = h.m(v);
            }
            if let Some(v) = spec.hnsw_ef_construct {
                h = h.ef_construct(v);
            }
            b = b.hnsw_config(h);
        }
        if spec.sq8 {
            b = b.quantization_config(
                ScalarQuantizationBuilder::default()
                    .r#type(QuantizationType::Int8 as i32)
                    .quantile(0.99)
                    .always_ram(true),
            );
        }
        self.client.create_collection(b).await?;
        Ok(())
    }

    /// Recreate `name` as `spec`, upsert `base` (every row in row order, or
    /// the rows `order` names in that order) and wait for green.
    pub async fn load(
        &self,
        name: &str,
        base: &crate::datasets::Vectors,
        spec: CollectionSpec,
        order: Option<&[u32]>,
        timeout_secs: u64,
    ) -> anyhow::Result<LoadTimes> {
        self.recreate(name, spec).await?;
        let t = std::time::Instant::now();
        match order {
            Some(o) => self.upsert_in_order(name, &base.data, base.dim, o).await?,
            None => self.upsert(name, &base.data, base.n, base.dim).await?,
        }
        let upsert = t.elapsed();
        let t = std::time::Instant::now();
        self.finish_index(name).await?;
        self.wait_green(name, timeout_secs).await?;
        Ok(LoadTimes {
            upsert,
            green: t.elapsed(),
        })
    }

    /// Page through `name`, `page` points per request, handing each page to
    /// `f`; `shape` sets what each request asks for besides its page. `f`
    /// returns whether to go on. Returns whether it stopped while pages
    /// remained.
    pub async fn scroll_each(
        &self,
        name: &str,
        page: u32,
        shape: impl Fn(ScrollPointsBuilder) -> ScrollPointsBuilder,
        mut f: impl FnMut(&[RetrievedPoint]) -> anyhow::Result<bool>,
    ) -> anyhow::Result<bool> {
        let mut cursor: Option<PointId> = None;
        loop {
            let mut b = shape(ScrollPointsBuilder::new(name).limit(page));
            if let Some(c) = cursor.take() {
                b = b.offset(c);
            }
            let resp = self.client.scroll(b).await?;
            let go_on = f(&resp.result)?;
            match resp.next_page_offset {
                Some(next) if go_on => cursor = Some(next),
                Some(_) => return Ok(true),
                None => return Ok(false),
            }
        }
    }

    /// One query's scored points as ids and scores, best first. §4.3: ids are
    /// row indices, so a point without a numeric id, or with one past `u32`,
    /// is refused rather than guessed at.
    fn to_returned(&self, points: Vec<ScoredPoint>) -> anyhow::Result<Returned> {
        let mut ids = Vec::with_capacity(points.len());
        let mut scores = Vec::with_capacity(points.len());
        for p in points {
            let Some(n) = numeric_id(p.id.as_ref()) else {
                anyhow::bail!(
                    "{}: a point without a numeric id; relevance runs require numeric ids (§4.3)",
                    self.label
                );
            };
            // Not `as u32`: that truncated an id past 2^32 to some other
            // row's id, and the tiers then judged the wrong point rather than
            // a wrong wire.
            ids.push(u32::try_from(n).map_err(|_| {
                anyhow::anyhow!(
                    "{}: point id {n} does not fit u32; §4.3 ids are row indices",
                    self.label
                )
            })?);
            scores.push(f64::from(p.score));
        }
        Ok(Returned { ids, scores })
    }

    /// A collection for the `text` query: a 4-dimension placeholder vector the
    /// query never reads (both engines need one), and `field` indexed as text
    /// with BM25 scoring and the tokenizer options in `params`
    /// (decisions.md, 2026-10-07).
    pub async fn recreate_text_collection(
        &self,
        name: &str,
        field: &str,
        params: crate::text::TextParams,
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
            let parity = crate::text::parity_of(i);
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
    /// `Query.text` with `k1` and `b` sent explicitly.
    pub async fn query_text(
        &self,
        name: &str,
        field: &str,
        queries: &[String],
        limit: u64,
        k1: f32,
        b: f32,
    ) -> anyhow::Result<Vec<Returned>> {
        self.query_text_filtered(name, field, queries, limit, k1, b, None)
            .await
    }

    /// `query_text` under `filter`, which narrows the candidates.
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
            for r in resp.result {
                out.push(self.to_returned(r.result)?);
            }
        }
        Ok(out)
    }

    /// The gRPC status code of one `text` query (0 when it is answered), for
    /// T0's refusal agreement: `using` absent, or naming a field with no
    /// scoring text index.
    pub async fn text_query_status(&self, name: &str, using: Option<&str>, query: &str) -> i32 {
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
            Ok(_) => 0,
            Err(e) => grpc_status_code(&e).unwrap_or(-1),
        }
    }

    /// Delete the points `ids` (row indices) and wait for it.
    pub async fn delete_points(&self, name: &str, ids: &[u64]) -> anyhow::Result<()> {
        use qdrant_client::qdrant::{DeletePointsBuilder, PointsIdsList};
        let list = PointsIdsList {
            ids: ids.iter().map(|&i| i.into()).collect(),
        };
        self.client
            .delete_points(DeletePointsBuilder::new(name).points(list).wait(true))
            .await?;
        Ok(())
    }

    /// Drop a scratch collection; a failure to drop is not a finding.
    pub async fn delete_collection(&self, name: &str) {
        let _ = self
            .client
            .delete_collection(DeleteCollectionBuilder::new(name))
            .await;
    }

    pub async fn upsert(
        &self,
        name: &str,
        base: &[f32],
        n: usize,
        dim: usize,
    ) -> anyhow::Result<()> {
        // §4.3: "point ID must equal row index". The harness enforces the
        // preconditions elsewhere; here it simply honours them.
        let order: Vec<u32> = (0..n as u32).collect();
        self.upsert_in_order(name, base, dim, &order).await
    }

    /// `upsert`, inserting the rows named by `order`, in that order.
    ///
    /// Ids stay equal to the row index (§4.3) whatever the order; only the
    /// sequence the engine sees them in changes. This is what §8.6's
    /// permutation invariance needs — "insertion order must not change
    /// exact-search results" — and it was not being tested: the check that
    /// carried the name permuted the *query batch*, which no engine has ever
    /// been observed to care about.
    pub async fn upsert_in_order(
        &self,
        name: &str,
        base: &[f32],
        dim: usize,
        order: &[u32],
    ) -> anyhow::Result<()> {
        let n = order.len();
        //
        // Chunked by **bytes**, not by point count. A fixed 512 points is 262 KB
        // at SIFT's d=128 and 3.1 MB at the headline tier's d=1536 — over any
        // reasonable per-stream request limit, and the failure arrives as a
        // transport error partway through an upload rather than as anything
        // legible. Sizing by payload keeps the request shape constant across
        // dimensions, which is also what makes ingest numbers comparable
        // between tiers.
        const TARGET_BYTES: usize = 256 * 1024;
        let per_point = dim * std::mem::size_of::<f32>() + 32; // + id and framing
        let chunk = (TARGET_BYTES / per_point).clamp(1, 1024);
        let mut start = 0usize;
        while start < n {
            let end = (start + chunk).min(n);
            let points: Vec<PointStruct> = order[start..end]
                .iter()
                .map(|&id| {
                    let i = id as usize;
                    let v: Vec<f32> = base[i * dim..(i + 1) * dim].to_vec();
                    // One key per point, so T0's payload round-trip has a
                    // payload to round-trip: with `Payload::new()` both
                    // engines returned nothing and "payload presence" was
                    // two `false`s agreeing.
                    let payload = qdrant_client::Payload::try_from(serde_json::json!({ "i": id }))
                        .expect("a one-key object is a payload");
                    PointStruct::new(u64::from(id), v, payload)
                })
                .collect();
            self.client
                .upsert_points(UpsertPointsBuilder::new(name, points).wait(true))
                .await?;
            start = end;
        }
        Ok(())
    }

    /// The second half of a load on Qdrant: lower `indexing_threshold` from
    /// `upload_indexing_threshold_kb` to Qdrant's default, which starts the
    /// one build. A caller waits for green after it. Nothing on strawmANN.
    pub async fn finish_index(&self, name: &str) -> anyhow::Result<()> {
        if self.kind().await? != EngineKind::Qdrant {
            return Ok(());
        }
        self.client
            .update_collection(
                qdrant_client::qdrant::UpdateCollectionBuilder::new(name).optimizers_config(
                    OptimizersConfigDiffBuilder::default()
                        .indexing_threshold(QDRANT_INDEXING_THRESHOLD_KB),
                ),
            )
            .await?;
        Ok(())
    }

    /// §2: "bfb polls `collection_info` once per second and requires
    /// `status == Green` **three consecutive times**." The harness does the
    /// same, so both engines are measured in the same state.
    pub async fn wait_green(&self, name: &str, timeout_secs: u64) -> anyhow::Result<()> {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(timeout_secs);
        let mut greens = 0;
        while std::time::Instant::now() < deadline {
            let info = self.client.collection_info(name).await?;
            let green = info.result.as_ref().map(|r| r.status == 1).unwrap_or(false);
            if green {
                greens += 1;
                if greens >= 3 {
                    return Ok(());
                }
            } else {
                greens = 0;
            }
            tokio::time::sleep(std::time::Duration::from_millis(300)).await;
        }
        anyhow::bail!(
            "{}: collection {name} did not reach Green three times in a row",
            self.label
        )
    }

    /// `points_count` from `CollectionInfo`.
    ///
    /// §8.6's idempotent-upsert property is "re-upserting identical points
    /// changes nothing observable", and the count is the first observable it
    /// would change: a re-upsert that appended instead of overwriting doubles
    /// it while leaving every query answer intact.
    pub async fn count(&self, name: &str) -> anyhow::Result<u64> {
        let info = self.client.collection_info(name).await?;
        Ok(info.result.and_then(|r| r.points_count).unwrap_or(0))
    }

    /// The segment count the engine actually built, for the pin above.
    ///
    /// "A pin nobody reads back is not a pin" (`main.rs`), and this is the pin
    /// the differ never read. Reported rather than asserted: Qdrant keeps an
    /// empty appendable segment alongside the populated one, so a count of 2
    /// can mean one graph, and the count is an upper bound on the graphs
    /// searched. A caller that sees more than one should say so loudly; it
    /// must not silently fail a run that is fine.
    pub async fn segments_count(&self, name: &str) -> anyhow::Result<u64> {
        let info = self.client.collection_info(name).await?;
        Ok(info.result.map(|r| r.segments_count).unwrap_or(0))
    }

    /// How many of those segments hold points, from Qdrant's REST telemetry.
    ///
    /// gRPC's `CollectionInfo` has no per-segment counts, so every run warned
    /// "2 segments after load" about one graph and the empty appendable beside
    /// it. `/telemetry` lists each segment's points; this is
    /// `fullrun.qdrant_segments`'s reading. `None` when the engine is not
    /// Qdrant, is not on its default gRPC port (the REST port beside another
    /// is unknown), or the REST one does not answer.
    pub async fn populated_segments(&self, name: &str) -> Option<usize> {
        if self.kind().await.ok()? != EngineKind::Qdrant {
            return None;
        }
        let doc = rest_get(&self.url, "/telemetry?details_level=10").ok()?;
        populated_segments(&doc, name)
    }

    /// What the engine says its collection actually is, not what it was asked
    /// for.
    ///
    /// §8.9 pins the comparison target and §4 stamps the collection settings
    /// the harness *sent*; neither checks what came back. `--segments 1` sets
    /// Qdrant's `default_segment_number`, which is a target its optimizer is
    /// free to miss, and the segment count is the single biggest confound in
    /// the `ef` comparison (`docs/comparison.md` §2: eight segments searched at
    /// the requested `ef` is roughly eight times the work of one). A pin nobody
    /// reads back is not a pin.
    pub async fn collection_config(&self, name: &str) -> anyhow::Result<serde_json::Value> {
        let info = self.client.collection_info(name).await?;
        let Some(r) = info.result else {
            anyhow::bail!("{name}: collection_info returned no result");
        };
        let cfg = r.config.as_ref();
        let params = cfg.and_then(|c| c.params.as_ref());
        // The first named vector, or the unnamed one: §4's collections have a
        // single vector field, and a config that grew a second is a difference
        // the reader should see rather than a field this quietly averages.
        let vp = params
            .and_then(|p| p.vectors_config.as_ref())
            .and_then(|v| {
                use qdrant_client::qdrant::vectors_config::Config;
                match v.config.as_ref()? {
                    Config::Params(p) => Some(*p),
                    Config::ParamsMap(m) => m.map.values().next().copied(),
                }
            });
        let hnsw = cfg.and_then(|c| c.hnsw_config.as_ref());
        let opt = cfg.and_then(|c| c.optimizer_config.as_ref());
        let quant = cfg.and_then(|c| c.quantization_config.as_ref()).map(|q| {
            use qdrant_client::qdrant::quantization_config::Quantization;
            match q.quantization.as_ref() {
                Some(Quantization::Scalar(_)) => "scalar",
                Some(Quantization::Product(_)) => "product",
                Some(Quantization::Binary(_)) => "binary",
                Some(Quantization::Turboquant(_)) => "turboquant",
                None => "unset",
            }
        });
        let mut payload_indexes: Vec<&str> = r.payload_schema.keys().map(String::as_str).collect();
        payload_indexes.sort_unstable();
        Ok(serde_json::json!({
            "collection": name,
            "status": match r.status { 1 => "green", 2 => "yellow", 3 => "red",
                                       4 => "grey", _ => "unknown" },
            "segments_count": r.segments_count,
            "points_count": r.points_count,
            "indexed_vectors_count": r.indexed_vectors_count,
            "shard_number": params.map(|p| p.shard_number),
            "vector_size": vp.as_ref().map(|v| v.size),
            // Names, not tags. A report showing `distance: 2` asks its reader
            // to know the protobuf enum by heart, which is a worse failure than
            // omitting the field.
            "distance": vp.as_ref().map(|v| match v.distance {
                1 => "cosine", 2 => "euclid", 3 => "dot", 4 => "manhattan", _ => "unknown",
            }),
            // §5.5's residency, and the field both engines already speak:
            // strawmANN writes `coll.config.placement` here and Qdrant its
            // `Memory`. Capturing it is what stops an I/O or RSS comparison
            // being read as architecture when it is a placement nobody chose —
            // strawmANN defaults to `pinned` (anonymous memory) and Qdrant to
            // `cached` (mmap), and `pinned` is not available to Qdrant for
            // dense vectors at all.
            "placement": vp.as_ref().and_then(|v| v.memory).map(|m| match m {
                1 => "cold", 2 => "cached", 3 => "pinned", _ => "unknown",
            }),
            "datatype": vp.as_ref().and_then(|v| v.datatype).map(|d| match d {
                0 => "default", 1 => "float32", 2 => "uint8", 3 => "float16",
                4 => "turbo4", _ => "unknown",
            }),
            // Which payload fields the engine says it *actually* indexed, not
            // which ones the run asked for. W12 is a filtered search, and
            // Qdrant picks its search path by filter cardinality rather than by
            // whether an index exists (`read_view/dispatch.rs`): with no
            // payload index a low-cardinality filter takes
            // `iter_filtered_points` and checks every point, per query. That is
            // a full scan wearing a filtered search's name, and until this
            // field existed the only record of it was a comment in
            // `workloads.py`. `compare.py` refuses the row when this is empty.
            "payload_indexes": payload_indexes,
            // Both deprecated in 1.19 (`on_disk_payload`, `VectorParams::on_disk`)
            // and not what this capture is for: the segment count is.
            "hnsw_m": hnsw.and_then(|h| h.m),
            "hnsw_ef_construct": hnsw.and_then(|h| h.ef_construct),
            "default_segment_number": opt.and_then(|o| o.default_segment_number),
            "quantization": quant,
        }))
    }

    /// Run a batch of queries and return the results in wire order.
    ///
    /// Every query knob is in `opts`; see `SearchOpts` for what each is for.
    /// A per-query filter list must cover every query.
    pub async fn query(
        &self,
        name: &str,
        queries: &[f32],
        n_queries: usize,
        dim: usize,
        limit: u64,
        opts: SearchOpts<'_>,
    ) -> anyhow::Result<Vec<Returned>> {
        if let Some(Filters::Each(filters)) = opts.filter {
            anyhow::ensure!(
                filters.len() >= n_queries,
                "{} filters for {n_queries} queries",
                filters.len()
            );
        }
        let SearchOpts {
            exact,
            hnsw_ef,
            offset,
            quant,
            oversampling,
            filter,
            acorn,
        } = opts;
        let mut out = Vec::with_capacity(n_queries);

        // Batched, because §2 notes bfb searches via QueryBatch rather than
        // Search and the two exercise different server paths.
        const BATCH: usize = 32;
        let mut start = 0usize;
        while start < n_queries {
            let end = (start + BATCH).min(n_queries);
            let mut batch = Vec::with_capacity(end - start);
            for qi in start..end {
                let v: Vec<f32> = queries[qi * dim..(qi + 1) * dim].to_vec();
                let mut params = SearchParamsBuilder::default();
                params = params.exact(exact);
                if let Some(ef) = hnsw_ef {
                    params = params.hnsw_ef(ef);
                }
                if let Some((ignore, rescore)) = quant.map(QuantSearch::wire) {
                    let mut qp = qdrant_client::qdrant::QuantizationSearchParamsBuilder::default();
                    qp = qp.ignore(ignore).rescore(rescore);
                    if let Some(ov) = oversampling {
                        qp = qp.oversampling(ov);
                    }
                    params = params.quantization(qp);
                }
                let this_filter = filter.and_then(|f| f.for_query(qi));
                // ACORN as bfb's `--acorn` asks for it: enabled, at Qdrant's
                // default `max_selectivity`. Only a filtered search carries it.
                if this_filter.is_some() && acorn {
                    params = params
                        .acorn(qdrant_client::qdrant::AcornSearchParamsBuilder::new(true).build());
                }
                let mut qb = QueryPointsBuilder::new(name)
                    .query(v)
                    .limit(limit)
                    .params(params);
                if offset > 0 {
                    qb = qb.offset(offset);
                }
                // W12: the same condition the ground truth was restricted to.
                // A search that does not carry it is answering a different
                // question from the one it is about to be scored against.
                if let Some(f) = this_filter {
                    qb = qb.filter(f.clone());
                }
                batch.push(qb.build());
            }

            let resp = self
                .client
                .query_batch(QueryBatchPointsBuilder::new(name, batch))
                .await?;

            for br in resp.result {
                out.push(self.to_returned(br.result)?);
            }
            start = end;
        }
        Ok(out)
    }

    /// §8.5 T0's probes, in `differ::T0_PROBES` order: `query` against
    /// `name`, then two requests each engine must refuse, so the status-code
    /// half of the tier compares something other than two `OK`s: `query` one
    /// component too long, and `query` against a collection that does not
    /// exist.
    pub async fn wire_probes(
        &self,
        name: &str,
        query: &[f32],
        limit: u64,
    ) -> anyhow::Result<Vec<WireShape>> {
        let mut longer = query.to_vec();
        longer.push(0.0);
        Ok(vec![
            self.wire_shape(name, query, limit).await?,
            self.wire_shape(name, &longer, limit).await?,
            self.wire_shape(&format!("{name}-absent"), query, limit)
                .await?,
        ])
    }

    /// §8.5 T0: capture the response *shape*, for structural comparison.
    ///
    /// A gRPC error is a shape too. §8.5 T0: "unsupported operations must
    /// produce the same gRPC status code as Qdrant, not a hang or a
    /// wrong-shaped success." The status was hard-coded to 0 and the error
    /// path returned `Err`, so `compare_shape`'s status comparison could only
    /// ever see two zeros; a run in which one engine refused the request and
    /// the other answered it aborted instead of recording the difference.
    pub async fn wire_shape(
        &self,
        name: &str,
        query: &[f32],
        limit: u64,
    ) -> anyhow::Result<WireShape> {
        let resp = match self
            .client
            .query_batch(QueryBatchPointsBuilder::new(
                name,
                // `with_payload`: T0 compares payload presence, and a probe
                // that asks for none compares two `false`s.
                vec![
                    QueryPointsBuilder::new(name)
                        .query(query.to_vec())
                        .limit(limit)
                        .with_payload(true)
                        .build(),
                ],
            ))
            .await
        {
            Ok(r) => r,
            Err(e) => {
                return match grpc_status_code(&e) {
                    Some(code) => Ok(WireShape {
                        result_count: 0,
                        id_variant: IdVariant::Absent,
                        has_time: false,
                        has_payload: false,
                        status_code: code,
                    }),
                    // Not a server verdict — a transport or client fault —
                    // so there is no shape to record.
                    None => Err(e.into()),
                };
            }
        };

        let first = resp.result.first();
        let points = first.map(|b| b.result.as_slice()).unwrap_or(&[]);

        let mut variant = IdVariant::Absent;
        for p in points {
            let v = match p.id.as_ref().and_then(|i| i.point_id_options.as_ref()) {
                Some(qdrant_client::qdrant::point_id::PointIdOptions::Num(_)) => IdVariant::Num,
                Some(qdrant_client::qdrant::point_id::PointIdOptions::Uuid(_)) => IdVariant::Uuid,
                None => IdVariant::Absent,
            };
            variant = match variant {
                IdVariant::Absent => v,
                existing if existing == v => existing,
                // Spelled out rather than `_`: this is our own enum, and a
                // variant added later must be decided here rather than
                // silently folded into `Mixed`.
                IdVariant::Num | IdVariant::Uuid | IdVariant::Mixed => IdVariant::Mixed,
            };
        }

        Ok(WireShape {
            result_count: points.len(),
            id_variant: variant,
            // §8.5 T0 checks *presence*; the value is on the ignore-list
            // because it differs by construction on every call.
            has_time: resp.time > 0.0,
            has_payload: points.iter().any(|p| !p.payload.is_empty()),
            // A successful reply carries `OK`, which is 0 in the gRPC numbering.
            status_code: GRPC_OK,
        })
    }
}

/// A response's *shape*, independent of its values.
///
/// §8.5 T0: "Structural comparison of response messages: field presence, ID
/// variant (`num` vs `uuid`), payload round-trip fidelity, `version`/
/// `operation_id` semantics, presence of `time`, and — importantly — **error
/// behaviour**: unsupported operations must produce the same gRPC status code
/// as Qdrant, not a hang or a wrong-shaped success."
///
/// `version` is not here. The tier's own verdict text says versions are on
/// the ignore-list, and they are: strawmann answers `version = 0` on every
/// point (a documented gap, `handlers.encodeOne`) where Qdrant counts
/// updates, so comparing presence would fail every run on a value §8.5 lists
/// beside timings as ignorable. The struct used to carry a `has_version` the
/// comparison never read, which described a check that was not made.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WireShape {
    pub result_count: usize,
    pub id_variant: IdVariant,
    pub has_time: bool,
    pub has_payload: bool,
    pub status_code: i32,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum IdVariant {
    Num,
    Uuid,
    Absent,
    Mixed,
}

/// `tonic::Code::Ok as i32`.
pub const GRPC_OK: i32 = 0;

/// The gRPC status code a client error carries, if the server sent one.
///
/// `tonic::Code`'s discriminants are the wire numbering (`Ok=0`,
/// `InvalidArgument=3`, `NotFound=5`, `Unimplemented=12`, ...), so `as i32`
/// is the value T0 compares.
pub fn grpc_status_code(e: &qdrant_client::QdrantError) -> Option<i32> {
    // `QdrantError` is theirs, not ours, and the two arms below are the only
    // ones that carry a gRPC status at all. Enumerating the rest — as
    // `wildcard_enum_match_arm` asks — would pin this file to their variant
    // list, so a new error in one of their patch releases would stop the
    // conformance binary compiling for a status code it does not have. The
    // lint is right about our own enums and wrong about this one.
    #[allow(clippy::wildcard_enum_match_arm)]
    match e {
        qdrant_client::QdrantError::ResponseError { status } => Some(status.code() as i32),
        qdrant_client::QdrantError::ResourceExhaustedError { status, .. } => {
            Some(status.code() as i32)
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_numeric_id_is_a_row_index() {
        let num = PointId::from(7u64);
        assert_eq!(numeric_id(Some(&num)), Some(7));
        let uuid = PointId::from("6f1c0a52-3a1e-4a6b-9a55-0b8f2d1c4e7a".to_string());
        assert_eq!(numeric_id(Some(&uuid)), None);
        assert_eq!(numeric_id(Some(&PointId::default())), None);
        assert_eq!(numeric_id(None), None);
    }

    #[test]
    fn only_the_differ_connection_checks_compatibility() {
        assert!(client_config("http://localhost:6334", true).check_compatibility);
        assert!(!client_config("http://localhost:6334", false).check_compatibility);
    }

    fn telemetry(points: &[u64]) -> serde_json::Value {
        let segs: Vec<_> = points
            .iter()
            .map(|n| serde_json::json!({"info": {"num_points": n, "segment_type": "plain"}}))
            .collect();
        serde_json::json!({"result": {"collections": {"collections": [
            {"id": "other", "shards": [{"local": {"segments": [{"info": {"num_points": 5}}]}}]},
            {"id": "conformance", "shards": [{"local": {"segments": segs}}]},
        ]}}})
    }

    #[test]
    fn an_empty_appendable_is_not_a_populated_segment() {
        // Every 0925 collection: one graph and the appendable Qdrant keeps
        // for writes, which the differ warned about as two segments.
        assert_eq!(
            populated_segments(&telemetry(&[0, 990_000]), "conformance"),
            Some(1)
        );
        // 0903's differ collection: four graphs and an empty one.
        assert_eq!(
            populated_segments(
                &telemetry(&[188_200, 208_600, 251_100, 342_100, 0]),
                "conformance"
            ),
            Some(4)
        );
        assert_eq!(populated_segments(&telemetry(&[]), "conformance"), Some(0));
        assert_eq!(populated_segments(&telemetry(&[1]), "missing"), None);
        assert_eq!(
            populated_segments(&serde_json::json!({}), "conformance"),
            None
        );
    }

    #[test]
    fn telemetry_is_only_asked_of_qdrants_grpc_port() {
        assert!(rest_get("http://127.0.0.1:6335", "/telemetry").is_err());
    }

    #[test]
    fn a_server_status_is_propagated_as_its_grpc_code_and_a_client_fault_is_not() {
        // §8.5 T0: the *code* is what must match between engines. Built from
        // the same tonic types the client hands back, so the mapping is the
        // one a live run exercises.
        let unimplemented = qdrant_client::QdrantError::ResponseError {
            status: tonic::Status::unimplemented("no such rpc"),
        };
        assert_eq!(grpc_status_code(&unimplemented), Some(12));
        let invalid = qdrant_client::QdrantError::ResponseError {
            status: tonic::Status::invalid_argument("dim mismatch"),
        };
        assert_eq!(grpc_status_code(&invalid), Some(3));
        assert_ne!(Some(GRPC_OK), grpc_status_code(&invalid));

        // A conversion error never reached the server; there is no status.
        let client_side = qdrant_client::QdrantError::ConversionError("bad vector".into());
        assert_eq!(grpc_status_code(&client_side), None);
    }

    #[test]
    fn the_segment_ceiling_clears_the_corpus_at_every_width_measured() {
        // The ceiling must exceed the corpus, or the optimizer cannot merge to
        // one graph however low `default_segment_number` is set. Checked at the
        // two widths that actually run, because the 1536 one is where the
        // engine default stopped clearing it and T3 failed.
        for &(points, dim) in &[(1_000_000u64, 128u64), (990_000, 1536)] {
            let corpus_kb = points * dim * 4 / 1024;
            assert!(
                max_segment_size_kb(points, dim) > corpus_kb,
                "ceiling must exceed the {points}x{dim} corpus of {corpus_kb} KB"
            );
        }
    }

    #[test]
    fn a_collection_loads_under_a_threshold_above_its_corpus() {
        // qdrant#11587: indexed while it loads, a collection settles at two
        // graphs about one build in three. Under the threshold it stays one
        // unindexed segment, and `finish_index` builds one graph from it.
        for &(points, dim) in &[(1_000_000u64, 128u64), (990_000, 1536)] {
            let corpus_kb = points * dim * 4 / 1024;
            let kb = upload_indexing_threshold_kb(points, dim);
            assert!(kb > corpus_kb, "{points}x{dim}: {kb} KB under the corpus");
            assert_eq!(kb, 2 * max_segment_size_kb(points, dim));
            let sent = one_graph_optimizers(points, dim).build();
            assert_eq!(sent.indexing_threshold, Some(kb));
        }
        // Never under the value `finish_index` lowers it to.
        assert_eq!(
            upload_indexing_threshold_kb(1, 1),
            QDRANT_INDEXING_THRESHOLD_KB
        );
    }

    #[test]
    fn quant_search_sends_qdrants_ignore_and_rescore() {
        assert_eq!(QuantSearch::Fp32.wire(), (true, false));
        assert_eq!(
            QuantSearch::Quantized { rescore: true }.wire(),
            (false, true)
        );
        assert_eq!(
            QuantSearch::Quantized { rescore: false }.wire(),
            (false, false)
        );
    }

    #[test]
    fn the_engine_is_named_by_its_health_check_title_not_its_port() {
        // strawmANN's `healthCheck` (src/api/handlers.zig) and Qdrant's
        // `VersionInfo` title.
        assert_eq!(
            EngineKind::from_title("strawmann").unwrap(),
            EngineKind::Strawmann
        );
        assert_eq!(
            EngineKind::from_title("qdrant - vector search engine").unwrap(),
            EngineKind::Qdrant
        );
        assert!(EngineKind::from_title("").is_err());
        assert!(EngineKind::from_title("milvus").is_err());
    }

    #[test]
    fn the_segment_ceiling_matches_what_the_measured_collections_get() {
        // `workloads.max_segment_size_kb` sends 29,700,000 KB for the
        // dbpedia-openai-1m capacity of 1,237,500 x 1536. The differ's
        // collections must be held to the same rule, or the two sides of the
        // same run are pinned differently -- which is the defect this replaces.
        assert_eq!(max_segment_size_kb(1_237_500, 1536), 29_700_000);
    }

    #[test]
    fn the_segment_ceiling_scales_with_the_corpus_rather_than_being_a_constant() {
        // A threshold that does not scale silently stops applying at the next
        // tier up. Twelve times the width must move it.
        let narrow = max_segment_size_kb(990_000, 128);
        let wide = max_segment_size_kb(990_000, 1536);
        assert_eq!(wide, narrow * 12);
        assert!(
            max_segment_size_kb(1, 1) >= 1,
            "never zero, whatever rounds down"
        );
    }
}

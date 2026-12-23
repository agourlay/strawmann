//! What an engine says its collection actually is.

use super::{Engine, EngineKind};
use qdrant_client::qdrant::{CollectionStatus, Datatype, Distance, Memory};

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
fn populated_segments(doc: &serde_json::Value, collection: &str) -> Option<usize> {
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

impl Engine {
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
    /// `phases.qdrant_segments`'s reading. `None` when the engine is not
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
    /// the `ef` comparison (eight segments searched at the requested `ef` is
    /// roughly eight times the work of one). A pin nobody
    /// reads back is not a pin.
    pub async fn collection_config(&self, name: &str) -> anyhow::Result<serde_json::Value> {
        let info = self.client.collection_info(name).await?;
        let Some(r) = info.result else {
            anyhow::bail!("{name}: collection_info returned no result");
        };
        let cfg = r.config.as_ref();
        let params = cfg.and_then(|c| c.params.as_ref());
        // The unnamed vector, or the first by name: §4's collections have a
        // single vector field, and with several the same one is always
        // reported.
        let vp = params
            .and_then(|p| p.vectors_config.as_ref())
            .and_then(|v| {
                use qdrant_client::qdrant::vectors_config::Config;
                match v.config.as_ref()? {
                    Config::Params(p) => Some(*p),
                    Config::ParamsMap(m) => first_named(&m.map).copied(),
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
            "status": status_name(r.status()),
            "segments_count": r.segments_count,
            "points_count": r.points_count,
            "indexed_vectors_count": r.indexed_vectors_count,
            "shard_number": params.map(|p| p.shard_number),
            "vector_size": vp.as_ref().map(|v| v.size),
            // Names, not tags. A report showing `distance: 2` asks its reader
            // to know the protobuf enum by heart, which is a worse failure than
            // omitting the field.
            "distance": vp.as_ref().map(|v| distance_name(v.distance())),
            // §5.5's residency, and the field both engines already speak:
            // strawmANN writes `coll.config.placement` here and Qdrant its
            // `Memory`. Capturing it is what stops an I/O or RSS comparison
            // being read as architecture when it is a placement nobody chose:
            // strawmANN defaults to `pinned` (anonymous memory) and Qdrant to
            // `cached` (mmap), and `pinned` is not available to Qdrant for
            // dense vectors at all.
            "placement": vp.as_ref().and_then(|v| v.memory).map(placement_name),
            "datatype": vp.as_ref().and_then(|v| v.datatype).map(datatype_name),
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
}

pub(super) fn status_name(status: CollectionStatus) -> &'static str {
    match status {
        CollectionStatus::Green => "green",
        CollectionStatus::Yellow => "yellow",
        CollectionStatus::Red => "red",
        CollectionStatus::Grey => "grey",
        CollectionStatus::UnknownCollectionStatus => "unknown",
    }
}

fn distance_name(distance: Distance) -> &'static str {
    match distance {
        Distance::Cosine => "cosine",
        Distance::Euclid => "euclid",
        Distance::Dot => "dot",
        Distance::Manhattan => "manhattan",
        Distance::UnknownDistance => "unknown",
    }
}

fn placement_name(memory: i32) -> &'static str {
    match Memory::try_from(memory) {
        Ok(Memory::Cold) => "cold",
        Ok(Memory::Cached) => "cached",
        Ok(Memory::Pinned) => "pinned",
        Ok(Memory::Unknown) | Err(_) => "unknown",
    }
}

fn datatype_name(datatype: i32) -> &'static str {
    match Datatype::try_from(datatype) {
        Ok(Datatype::Default) => "default",
        Ok(Datatype::Float32) => "float32",
        Ok(Datatype::Uint8) => "uint8",
        Ok(Datatype::Float16) => "float16",
        Ok(Datatype::Turbo4) => "turbo4",
        Ok(Datatype::Turbo8 | Datatype::Turbo16) | Err(_) => "unknown",
    }
}

/// The vector a report describes when a collection has several. Map order
/// changes from one process to the next, so take the first name.
fn first_named<V>(vectors: &std::collections::HashMap<String, V>) -> Option<&V> {
    vectors.iter().min_by_key(|(name, _)| *name).map(|(_, v)| v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use qdrant_client::qdrant::{CollectionInfo, VectorParams};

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
    fn a_report_names_every_value_the_client_knows() {
        // By wire number: the harness reads these strings back.
        let status = |status| {
            status_name(
                CollectionInfo {
                    status,
                    ..Default::default()
                }
                .status(),
            )
        };
        assert_eq!(
            [0, 1, 2, 3, 4, 9].map(status),
            ["unknown", "green", "yellow", "red", "grey", "unknown"]
        );
        let distance = |distance| {
            distance_name(
                VectorParams {
                    distance,
                    ..Default::default()
                }
                .distance(),
            )
        };
        assert_eq!(
            [0, 1, 2, 3, 4, 9].map(distance),
            ["unknown", "cosine", "euclid", "dot", "manhattan", "unknown"]
        );
        assert_eq!(
            [0, 1, 2, 3, 9].map(placement_name),
            ["unknown", "cold", "cached", "pinned", "unknown"]
        );
        assert_eq!(
            [0, 1, 2, 3, 4, 99].map(datatype_name),
            [
                "default", "float32", "uint8", "float16", "turbo4", "unknown"
            ]
        );
    }

    #[test]
    fn the_described_vector_does_not_depend_on_map_order() {
        // Each map has its own random order, so `values().next()` would
        // differ between some of them.
        for _ in 0..64 {
            let vectors = [("c", 3), ("a", 1), ("b", 2)]
                .map(|(name, size)| (name.to_owned(), size))
                .into();
            assert_eq!(first_named(&vectors), Some(&1));
        }
    }
}

//! Collection tooling against a running engine: `scroll-check`,
//! `collection-info` and `drop-collections`.

use crate::engine;
use std::path::Path;

/// A `--collections` list: comma-separated, each name trimmed, empty ones
/// skipped.
fn collection_names(list: &str) -> impl Iterator<Item = &str> {
    list.split(',').map(str::trim).filter(|s| !s.is_empty())
}

/// §8.9's argument, applied to the collection: a pin nobody reads back is not
/// a pin.
///
/// The harness stamps what it *sent* (`--segments 1`, `indexing_threshold`,
/// the quantization it asked for), and nothing has ever checked what the engine
/// built. For Qdrant `--segments` sets `default_segment_number`, which its
/// optimizer treats as a target; `docs/comparison.md` §2 records a run where it
/// produced eight, and eight segments searched at the requested `ef` is roughly
/// eight times the traversal of one. That is the difference between a
/// comparable knob and an incomparable one, and it was invisible.
// `multi_thread`, as every other subcommand here: the client keeps background
// tasks alive and a current-thread runtime simply never returns from the first
// call. Measured, not guessed: the smoke test timed out at 120 s.
#[tokio::main(flavor = "multi_thread")]
pub async fn run_collection_info(
    url: &str,
    label: &str,
    collections: &str,
    out: &Path,
) -> anyhow::Result<()> {
    let eng = engine::Engine::connect_quiet(label, url)?;
    let mut got = Vec::new();
    for name in collection_names(collections) {
        match eng.collection_config(name).await {
            Ok(v) => {
                println!("  {name}: {v}");
                got.push(v);
            }
            // A collection a run never created is absent, not a failure: the
            // row that would have built it may simply not have run.
            Err(e) if is_absent(&e) => println!("  {name}: absent ({e})"),
            Err(e) => return Err(e.context(format!("reading {name} back from {url}"))),
        }
    }
    let doc = serde_json::json!({ "label": label, "engine": url, "collections": got });
    crate::common::write_json(out, &doc)?;
    println!("wrote {}", out.display());
    Ok(())
}

/// The engine answered that there is no such collection. Any other error, an
/// engine that is not running included, says nothing about the collection.
fn is_absent(e: &anyhow::Error) -> bool {
    e.downcast_ref::<qdrant_client::QdrantError>()
        .and_then(engine::grpc_status_code)
        == Some(engine::GRPC_NOT_FOUND)
}

/// Delete each named collection, reporting what went and what was already gone.
#[tokio::main(flavor = "multi_thread")]
pub async fn run_drop_collections(url: &str, collections: &str) -> anyhow::Result<()> {
    let eng = engine::Engine::connect_quiet("drop", url)?;
    for name in collection_names(collections) {
        let before = eng.count(name).await.ok();
        eng.delete_collection(name).await?;
        match before {
            Some(n) => println!("  dropped {name} ({n} points)"),
            None => println!("  {name}: absent"),
        }
    }
    Ok(())
}

#[tokio::main(flavor = "multi_thread")]
pub async fn run_scroll_check(
    url: &str,
    collection: &str,
    page: u32,
    max_points: usize,
) -> anyhow::Result<()> {
    let eng = engine::Engine::connect_quiet("engine", url)?;
    let count = eng.count(collection).await?;
    let mut seen: usize = 0;
    let mut pages: usize = 0;
    let mut last: Option<u64> = None;
    let t = std::time::Instant::now();

    // prost decodes each response inside `scroll_each`. A `time` double
    // written at field 2 instead of 3 lands inside the repeated `result` list
    // and the call fails rather than returning a short page.
    let stopped = eng
        .scroll_each(
            collection,
            page,
            |b| b,
            |points| {
                pages += 1;
                for p in points {
                    let id = engine::numeric_id(p.id.as_ref())
                        .ok_or_else(|| anyhow::anyhow!("non-numeric point id"))?;
                    // Ids must come back strictly ascending, or pagination is
                    // repeating or skipping points.
                    if let Some(prev) = last {
                        anyhow::ensure!(id > prev, "scroll went backwards: {prev} then {id}");
                    }
                    last = Some(id);
                    seen += 1;
                }
                Ok(!(max_points > 0 && seen >= max_points))
            },
        )
        .await?;
    if stopped {
        println!("stopping early at {seen} points");
    }

    let secs = t.elapsed().as_secs_f64();
    println!(
        "scrolled {seen} points in {pages} pages ({page}/page) in {secs:.2}s = {:.0} points/s",
        seen as f64 / secs
    );
    check_walk(seen, count, stopped)?;
    println!("ids strictly ascending, prost decoded every page");
    Ok(())
}

/// A walk that was not `stopped` by `--max-points` must hand back every point:
/// an engine that answers an empty page, or drops `next_page_offset`, ends the
/// walk early with nothing else wrong.
fn check_walk(seen: usize, count: u64, stopped: bool) -> anyhow::Result<()> {
    anyhow::ensure!(seen > 0, "the walk returned no point");
    anyhow::ensure!(
        stopped || seen as u64 == count,
        "the walk returned {seen} points and the collection holds {count}"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_not_found_reads_as_an_absent_collection() {
        let server =
            |status| anyhow::Error::from(qdrant_client::QdrantError::ResponseError { status });
        assert!(is_absent(&server(tonic::Status::not_found(
            "no such collection"
        ))));
        assert!(!is_absent(&server(tonic::Status::unavailable(
            "connection refused"
        ))));
        assert!(!is_absent(&anyhow::anyhow!("no result")));
    }

    #[test]
    fn a_walk_that_misses_points_is_not_a_clean_scroll() {
        assert!(check_walk(1000, 1000, false).is_ok());
        assert!(check_walk(100, 1000, true).is_ok(), "--max-points");
        let e = check_walk(256, 1000, false).unwrap_err().to_string();
        assert!(e.contains("256") && e.contains("1000"), "{e}");
        assert!(check_walk(0, 0, false).is_err());
        assert!(check_walk(0, 1000, false).is_err());
    }
}

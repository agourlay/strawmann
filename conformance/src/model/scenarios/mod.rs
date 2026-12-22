//! Small, deterministic state machines for transitions outside the v1 trace
//! schema. Each case owns a fresh process or a set of disposable collections.
mod batch;
pub(super) mod fusion;
mod lifecycle;
mod payload;
mod queries;
pub(super) mod vectors;

use super::Args;
use super::artifacts::write_manifest;
use super::failure::status;
use super::rpc::completed;
use super::runner::{Session, Target};
use anyhow::{Context, Result, ensure};
use clap::ValueEnum;
use qdrant_client::{Qdrant, qdrant as q};
use std::collections::HashMap;
use std::fs;

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub(super) enum Case {
    All,
    Rebuild,
    SparseIdf,
    MixedBatch,
    PayloadArrays,
    Capacity,
    Numeric,
    Examples,
    GroupPrefetch,
    Fusion,
    Lookup,
    TextGeo,
    Strict,
    Concurrency,
}

pub(super) async fn run(args: &Args, selected: Case) -> Result<()> {
    let mut failures = Vec::new();
    for &case in Case::value_variants() {
        if case == Case::All || (selected != Case::All && case != selected) {
            continue;
        }
        let name = case.to_possible_value().unwrap();
        let name = name.get_name();
        let mut targets = vec![Target::Local(&args.binary)];
        if let Some(url) = &args.qdrant
            && case != Case::Capacity
        {
            targets.push(Target::Reference(url));
        }
        for target in targets {
            let label = target.label();
            let session = target
                .session(if case == Case::Capacity { 4 } else { 256 })
                .await?;
            let mut env = Fixture {
                session: &session,
                created: Vec::new(),
            };
            let result = env.exercise(case, matches!(target, Target::Local(_))).await;
            let cleanup = env.cleanup().await;
            let failed = result.is_err();
            if let Err(e) = result {
                let report = format!("{label} --scenario {name}: {e:#}");
                eprintln!("{report}");
                let dir = args.artifacts.join(format!(
                    "scenario-{name}-{label}-{:016x}",
                    rand::random::<u64>()
                ));
                fs::create_dir_all(&dir)?;
                fs::write(dir.join("error.txt"), &report)?;
                write_manifest(&dir, serde_json::json!({"scenario":name,"target":label}))?;
                failures.push(report);
            } else {
                println!("{label} --scenario {name} passed");
            }
            // A crashed server fails its cleanup too. The scenario is reported
            // already, and the next one gets a new server.
            match cleanup {
                Err(e) if failed => eprintln!("{label} --scenario {name} cleanup: {e:#}"),
                other => other?,
            }
        }
    }
    ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

struct Fixture<'a> {
    session: &'a Session,
    created: Vec<String>,
}

impl Fixture<'_> {
    fn client(&self) -> &Qdrant {
        &self.session.client
    }

    async fn exercise(&mut self, case: Case, local: bool) -> Result<()> {
        match case {
            Case::All => unreachable!(),
            Case::Rebuild => vectors::rebuild(self).await,
            Case::SparseIdf => vectors::idf(self).await,
            Case::MixedBatch => batch::check(self, local).await,
            Case::PayloadArrays => payload::arrays(self).await,
            Case::Capacity => lifecycle::capacity(self).await,
            Case::Numeric => vectors::numeric(self).await,
            Case::Examples => queries::examples(self).await,
            Case::Fusion => fusion::check(self).await,
            Case::GroupPrefetch => queries::groups(self).await,
            Case::Lookup => queries::lookup(self).await,
            Case::TextGeo => payload::text_geo(self).await,
            Case::Strict => lifecycle::strict(self).await,
            Case::Concurrency => lifecycle::concurrency(self).await,
        }
    }

    async fn create(
        &mut self,
        params: q::VectorParams,
        sparse: Option<q::SparseVectorParams>,
    ) -> Result<String> {
        let name = format!("model_{:032x}", rand::random::<u128>());
        let mut config = q::VectorsConfigBuilder::default();
        config.add_named_vector_params("main", params);
        let mut request = q::CreateCollectionBuilder::new(&name)
            .vectors_config(config)
            .hnsw_config(q::HnswConfigDiffBuilder::default().m(0));
        if let Some(params) = sparse {
            request = request.sparse_vectors_config(q::SparseVectorConfig {
                map: HashMap::from([("sparse".into(), params)]),
            });
        }
        ensure!(
            self.client().create_collection(request).await?.result,
            "create refused"
        );
        self.created.push(name.clone());
        Ok(name)
    }

    async fn dense(&mut self) -> Result<String> {
        self.create(
            q::VectorParamsBuilder::new(2, q::Distance::Dot).build(),
            None,
        )
        .await
    }

    async fn cleanup(&self) -> Result<()> {
        let mut errors = Vec::new();
        for name in &self.created {
            let result = self
                .client()
                .delete_collection(q::DeleteCollectionBuilder::new(name))
                .await;
            if !matches!(&result, Ok(r) if r.result) {
                errors.push(format!("{name}: {result:?}"));
            }
        }
        ensure!(errors.is_empty(), "cleanup failed: {errors:?}");
        Ok(())
    }
}

pub(super) fn point(id: u64, v: impl Into<q::Vector>) -> q::PointStruct {
    q::PointStruct {
        id: Some(id.into()),
        vectors: Some(HashMap::from([("main".to_string(), v.into())]).into()),
        ..Default::default()
    }
}

pub(super) fn dense(id: u64, v: [f32; 2]) -> q::PointStruct {
    point(id, q::Vector::new_dense(v))
}

async fn write(c: &Qdrant, name: &str, points: Vec<q::PointStruct>) -> Result<()> {
    let result = c
        .upsert_points(q::UpsertPointsBuilder::new(name, points).wait(true))
        .await?;
    ensure!(
        result.result.as_ref().is_some_and(completed),
        "incomplete upsert"
    );
    Ok(())
}

pub(super) fn query(name: &str, input: impl Into<q::Query>) -> q::QueryPointsBuilder {
    q::QueryPointsBuilder::new(name)
        .using("main")
        .query(input)
        .limit(16)
}

pub(super) fn num(id: Option<&q::PointId>) -> Result<u64> {
    match id.and_then(|id| id.point_id_options.as_ref()) {
        Some(q::point_id::PointIdOptions::Num(n)) => Ok(*n),
        other => anyhow::bail!("expected numeric ID, got {other:?}"),
    }
}

/// The components of the dense `main` vector in a reply.
pub(super) fn main_dense(vectors: Option<q::VectorsOutput>) -> Result<Vec<f32>> {
    let Some(q::vectors_output::VectorsOptions::Vectors(mut named)) =
        vectors.and_then(|v| v.vectors_options)
    else {
        anyhow::bail!("missing named vectors")
    };
    let main = named
        .vectors
        .remove("main")
        .context("missing main vector")?;
    let q::vector_output::Vector::Dense(v) = main.into_vector() else {
        anyhow::bail!("expected a dense vector")
    };
    Ok(v.data)
}

/// Whether the hits are these keywords with these counts, in any order.
pub(super) fn facets(hits: &[q::FacetHit], expected: &[(&str, u64)]) -> bool {
    hits.len() == expected.len()
        && expected.iter().all(|(value, count)| {
            let value = q::facet_value::Variant::StringValue((*value).into());
            hits.iter().any(|h| {
                h.count == *count
                    && h.value.as_ref().and_then(|v| v.variant.as_ref()) == Some(&value)
            })
        })
}

async fn records(
    c: &Qdrant,
    name: &str,
    filter: Option<q::Filter>,
) -> Result<Vec<q::RetrievedPoint>> {
    let mut request = q::ScrollPointsBuilder::new(name)
        .limit(2)
        .with_vectors(true)
        .with_payload(true);
    if let Some(filter) = filter {
        request = request.filter(filter);
    }
    let mut rows = Vec::new();
    // Two rows also fit the smallest strict-mode limit in this suite.
    for _ in 0..32 {
        let page = c.scroll(request.clone()).await?;
        rows.extend(page.result);
        let Some(cursor) = page.next_page_offset else {
            return Ok(rows);
        };
        request = request.offset(cursor);
    }
    anyhow::bail!("unexpectedly long scroll")
}

// Compare the full result, with a tolerance only for computed real scores.
// Equal scores may reorder but never substitute an unrelated ID.
pub(super) fn ranked(hits: &[q::ScoredPoint], expected: &[(u64, f64)]) -> Result<()> {
    ensure!(
        hits.len() == expected.len(),
        "expected {expected:?}, got {hits:?}"
    );
    let mut seen = std::collections::BTreeSet::new();
    for (hit, (_, score)) in hits.iter().zip(expected) {
        let id = num(hit.id.as_ref())?;
        let (_, own) = expected
            .iter()
            .find(|(k, _)| *k == id)
            .context("ineligible ID")?;
        ensure!(
            seen.insert(id)
                && (own - score).abs() < 1e-10
                && (f64::from(hit.score) - own).abs() <= 2e-6 * own.abs().max(1.0),
            "slot {id} score {}, expected {expected:?}",
            hit.score
        );
    }
    Ok(())
}

#[test]
fn ranking_allows_tie_permutations_but_checks_identity_and_scores() {
    let hit = |id: u64, score| q::ScoredPoint {
        id: Some(id.into()),
        score,
        ..Default::default()
    };
    let expected = [(1, 2.), (2, 2.), (3, 1.)];
    assert!(ranked(&[hit(2, 2.), hit(1, 2.), hit(3, 1.)], &expected).is_ok());
    for first in [hit(2, 2.), hit(4, 2.), hit(1, f32::NAN), hit(1, 1.)] {
        assert!(ranked(&[first, hit(2, 2.), hit(3, 1.)], &expected).is_err());
    }
    assert!(ranked(&[hit(3, 1.), hit(2, 2.), hit(1, 2.)], &expected).is_err());
}

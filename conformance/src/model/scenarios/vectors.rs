use super::{Fixture, dense, num, point, q, query, ranked, records, write};
use crate::model::{
    Trace,
    rpc::Collection,
    state::{Layout, Op, Predicate, Space},
};
use anyhow::{Context, Result, ensure};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

pub(super) async fn rebuild(env: &mut Fixture<'_>) -> Result<()> {
    for case in ["facet-last-value", "sparse-page"] {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("model-corpus")
            .join(format!("{case}.json"));
        let trace = Trace::load(&path)?;
        let params = q::VectorParamsBuilder::new(3, trace.metric.distance()).build();
        let sparse = (trace.layout == Layout::Hybrid).then(q::SparseVectorParams::default);
        let original = env.create(params, sparse).await?;

        let incremental = Collection {
            client: env.client(),
            name: &original,
            metric: trace.metric,
            layout: trace.layout,
            storage: trace.storage,
        };
        let mut state = trace.initial();
        let (trigger, prefix) = trace.ops.split_last().context("missing trigger")?;
        for op in prefix {
            state.apply(op);
            incremental.check(&state, op).await?;
        }
        let mut probes = vec![
            trigger.clone(),
            Op::Select {
                filter: Predicate::Tag("red".into()),
                page: 1,
            },
        ];
        if let Op::Search(search) = trigger {
            let mut full = search.clone();
            full.offset = 0;
            full.limit = 8;
            full.with_data = true;
            probes.push(Op::Search(full.clone()));
            full.query = crate::model::state::Input::Vector(crate::model::state::Vector::Sparse {
                indices: [3, 1000],
                values: [1, 1],
            });
            probes.push(Op::Search(full));
            probes.push(Op::Select {
                filter: Predicate::Has(Space::Sparse),
                page: 1,
            });
        }
        incremental
            .check_rebuild(&state, &probes)
            .await
            .context(case.to_owned())?;
    }
    Ok(())
}

pub(in crate::model) type Terms = BTreeMap<u32, i16>;

pub(in crate::model) fn sparse_point(key: u64, terms: &Terms) -> q::PointStruct {
    let v = q::Vector::new_sparse(
        terms.keys().copied().collect::<Vec<_>>(),
        terms.values().copied().map(f32::from).collect::<Vec<_>>(),
    );
    q::PointStruct {
        id: Some(key.into()),
        vectors: Some(HashMap::from([("sparse".to_owned(), v)]).into()),
        ..Default::default()
    }
}

pub(in crate::model) fn score_terms(
    rows: &BTreeMap<u64, Terms>,
    terms: &Terms,
    idf: bool,
) -> Vec<(u64, f64)> {
    score_with_corpus(rows, terms, idf.then_some(rows))
}

pub(in crate::model) fn score_with_corpus(
    rows: &BTreeMap<u64, Terms>,
    terms: &Terms,
    corpus: Option<&BTreeMap<u64, Terms>>,
) -> Vec<(u64, f64)> {
    let mut scores = Vec::new();
    for (&id, doc) in rows {
        let mut score = 0.;
        for (term, weight) in terms {
            if let Some(value) = doc.get(term) {
                let scale = if let Some(corpus) = corpus {
                    let df = corpus.values().filter(|d| d.contains_key(term)).count();
                    ((corpus.len() as f64 + 1.) / (df as f64 + 0.5)).ln()
                } else {
                    1.
                };
                score += f64::from(*weight) * f64::from(*value) * scale;
            }
        }
        if score != 0. {
            scores.push((id, score));
        }
    }
    scores.sort_by(|a, b| b.1.total_cmp(&a.1));
    scores
}

pub(super) async fn idf(env: &mut Fixture<'_>) -> Result<()> {
    for idf in [false, true] {
        let params = q::SparseVectorParams {
            modifier: idf.then_some(q::Modifier::Idf as i32),
            ..Default::default()
        };
        let name = env
            .create(
                q::VectorParamsBuilder::new(2, q::Distance::Dot).build(),
                Some(params),
            )
            .await?;
        let c = env.client();
        let mut rows = BTreeMap::new();
        let updates = [
            (1, Terms::from([(1, 2)])),
            (2, Terms::from([(1, 1), (3, -1)])),
            (3, Terms::from([(1, 3), (3, 2), (4, 1), (7, 1), (1024, 2)])),
            (4, Terms::new()),          // dense only
            (3, Terms::from([(3, 2)])), // last occurrence of 1024 removed
            (2, Terms::new()),          // remove one sparse vector, keep the point
            (1, Terms::from([(1, 1), (1024, 3)])),
        ];
        for (step, (key, doc)) in updates.into_iter().enumerate() {
            if doc.is_empty() {
                write(c, &name, vec![dense(key, [1., 0.])]).await?;
                rows.remove(&key);
            } else {
                write(c, &name, vec![sparse_point(key, &doc)]).await?;
                rows.insert(key, doc);
            }
            for terms in [
                Terms::from([(1024, 1)]),
                Terms::from([(1, 1), (3, 1)]),
                Terms::from([(1, -1), (7, 1), (1024, 3)]),
            ] {
                let input = q::VectorInput::new_sparse(
                    terms.keys().copied().collect::<Vec<_>>(),
                    terms.values().copied().map(f32::from).collect::<Vec<_>>(),
                );
                let hits = c.query(query(&name, input).using("sparse")).await?.result;
                ranked(&hits, &score_terms(&rows, &terms, idf))
                    .with_context(|| format!("idf={idf} step {step}, terms {terms:?}"))?;
            }
        }
    }
    Ok(())
}

pub(super) async fn numeric(env: &mut Fixture<'_>) -> Result<()> {
    for dim in [1, 7, 8] {
        for metric in [
            q::Distance::Cosine,
            q::Distance::Dot,
            q::Distance::Euclid,
            q::Distance::Manhattan,
        ] {
            let name = env
                .create(
                    q::VectorParamsBuilder::new(dim as u64, metric).build(),
                    None,
                )
                .await?;
            let c = env.client();
            let rows = [0_i16, 2, 2, -1];
            write(
                c,
                &name,
                rows.iter()
                    .enumerate()
                    .map(|(i, &v)| point(i as u64, vec![f32::from(v); dim]))
                    .collect(),
            )
            .await?;
            let n = dim as f64;
            let unit = 1. / n.sqrt();
            let mut expected = Vec::new();
            for (i, record) in records(c, &name, None).await?.into_iter().enumerate() {
                let id = num(record.id.as_ref())?;
                ensure!(
                    id == i as u64 && i < rows.len(),
                    "unexpected numeric ID {id} at {i}"
                );
                let x = f64::from(rows[i]);
                let normalized = if metric == q::Distance::Cosine && x != 0. {
                    x.signum() * unit
                } else {
                    x
                };
                let Some(q::vectors_output::VectorsOptions::Vectors(named)) =
                    record.vectors.and_then(|m| m.vectors_options)
                else {
                    anyhow::bail!("missing vectors")
                };
                let q::vector_output::Vector::Dense(got) = named
                    .vectors
                    .get("main")
                    .context("missing main vector")?
                    .clone()
                    .into_vector()
                else {
                    anyhow::bail!("wrong shape")
                };
                ensure!(
                    got.data.len() == dim
                        && got
                            .data
                            .iter()
                            .all(|v| (f64::from(*v) - normalized).abs() <= 1e-6),
                    "stored {metric:?} d={dim}: {got:?}"
                );
                let score = match metric {
                    q::Distance::Dot => n * x,
                    q::Distance::Cosine => normalized * n.sqrt(),
                    q::Distance::Euclid => n.sqrt() * (1. - x).abs(),
                    q::Distance::Manhattan => n * (1. - x).abs(),
                    q::Distance::UnknownDistance => unreachable!(),
                };
                expected.push((id, score));
            }
            ensure!(expected.len() == rows.len(), "missing numeric rows");
            expected.sort_by(|a, b| a.1.total_cmp(&b.1));
            if matches!(metric, q::Distance::Cosine | q::Distance::Dot) {
                expected.reverse();
            }
            let hits = c.query(query(&name, vec![1.; dim])).await?.result;
            ranked(&hits, &expected)?;
            if metric == q::Distance::Cosine {
                ranked(
                    &c.query(query(&name, vec![0.; dim])).await?.result,
                    &[(0, 0.), (1, 0.), (2, 0.), (3, 0.)],
                )?;
            }
        }
    }
    let multi = q::VectorParamsBuilder::new(2, q::Distance::Dot)
        .multivector_config(q::MultiVectorConfig {
            comparator: q::MultiVectorComparator::MaxSim as i32,
        })
        .build();
    let name = env.create(multi, None).await?;
    let docs = [
        vec![vec![2., 1.]],
        vec![vec![3., 0.], vec![0., 4.], vec![-1., -1.]],
    ];
    let qv = vec![vec![1., 0.], vec![0., 1.]];
    write(
        env.client(),
        &name,
        docs.into_iter()
            .enumerate()
            .map(|(id, v)| point(id as u64, q::Vector::new_multi(v)))
            .collect(),
    )
    .await?;
    ranked(
        &env.client()
            .query(query(&name, q::VectorInput::new_multi(qv)))
            .await?
            .result,
        &[(1, 7.), (0, 3.)],
    )
}

#[test]
fn sparse_scores_follow_live_documents_and_terms() {
    let a = Terms::from([(1, 1), (2, -1)]);
    let mut docs = BTreeMap::from([(1, a), (2, Terms::from([(3, 1)]))]);
    assert!(score_terms(&docs, &Terms::from([(1, 1), (2, 1)]), false).is_empty());
    let query = Terms::from([(1, 1)]);
    assert_eq!(score_terms(&docs, &query, true), [(1, 2_f64.ln())]);
    docs.remove(&2);
    assert_eq!(score_terms(&docs, &query, true), [(1, (4_f64 / 3.).ln())]);
    docs.get_mut(&1).unwrap().remove(&1);
    assert!(score_terms(&docs, &query, true).is_empty());
}

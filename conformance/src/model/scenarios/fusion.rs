//! Recompute ranks and sample variance from the live documents. Neither
//! branch uses a server response as the reference for the fused result.
use super::{Fixture, q, ranked, write};
use anyhow::{Context, Result};
use std::collections::{BTreeMap, HashMap};

type Scores = Vec<(u64, f64)>;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(in crate::model) enum Fusion {
    Reciprocal,
    Weighted,
    Distribution,
}

impl Fusion {
    pub(in crate::model) fn request(self, reversed: bool) -> q::Query {
        match self {
            Self::Reciprocal => q::Query::new_fusion(q::Fusion::Rrf),
            Self::Distribution => q::Query::new_fusion(q::Fusion::Dbsf),
            Self::Weighted => q::Query::new_rrf(q::Rrf {
                k: Some(4),
                weights: if reversed {
                    vec![0.5, 3.]
                } else {
                    vec![3., 0.5]
                },
            }),
        }
    }

    pub(in crate::model) fn scores(self, branches: &[Scores; 2]) -> Scores {
        let mut totals = BTreeMap::new();
        for (index, values) in branches.iter().enumerate() {
            if values.is_empty() {
                continue;
            }
            let n = values.len() as f64;
            let mean = values.iter().map(|(_, x)| x).sum::<f64>() / n;
            let spread = values.iter().map(|(_, x)| (x - mean).powi(2)).sum::<f64>();
            let deviation = (spread / (n - 1.).max(1.)).sqrt();
            for (position, &(id, x)) in values.iter().enumerate() {
                let rank = position as f64 + 1.;
                let score = match self {
                    Self::Reciprocal => 1. / (rank + 1.),
                    Self::Weighted => 1. / (rank / [3., 0.5][index] + 3.),
                    Self::Distribution if deviation == 0. => 0.5,
                    Self::Distribution => 0.5 + (x - mean) / (6. * deviation),
                };
                *totals.entry(id).or_insert(0.) += score;
            }
        }
        let mut result: Scores = totals.into_iter().collect();
        result.sort_by(|a, b| b.1.total_cmp(&a.1));
        result
    }
}

fn document(id: u64, values: [Option<i16>; 2]) -> q::PointStruct {
    let mut vectors = HashMap::<String, q::Vector>::new();
    if let Some(x) = values[0] {
        vectors.insert("main".into(), q::Vector::new_dense([f32::from(x), 1.]));
    }
    if let Some(y) = values[1] {
        vectors.insert(
            "sparse".into(),
            q::Vector::new_sparse([7, 42], [f32::from(y), 2.]),
        );
    }
    q::PointStruct {
        id: Some(id.into()),
        vectors: Some(vectors.into()),
        ..Default::default()
    }
}

pub(super) async fn check(env: &mut Fixture<'_>) -> Result<()> {
    let name = env
        .create(
            q::VectorParamsBuilder::new(2, q::Distance::Dot).build(),
            Some(q::SparseVectorParams::default()),
        )
        .await?;
    let mut docs = BTreeMap::new();
    let changes = [
        vec![
            (1, [Some(9), Some(1)]),
            (2, [Some(5), Some(7)]),
            (3, [None, Some(3)]),
            (4, [Some(-1), None]),
            (5, [Some(-3), Some(-4)]),
        ],
        vec![(2, [Some(6), None]), (3, [Some(8), Some(4)])],
        vec![(1, [Some(9), None]), (5, [Some(-3), None])],
        vec![(3, [Some(8), None])],
    ];
    for (step, updates) in changes.into_iter().enumerate() {
        write(
            env.client(),
            &name,
            updates.iter().map(|&(id, v)| document(id, v)).collect(),
        )
        .await?;
        docs.extend(updates);
        let branches = std::array::from_fn(|i| {
            let mut rows: Scores = docs
                .iter()
                .filter_map(|(&k, v)| Some((k, f64::from(v[i]?))))
                .collect();
            rows.sort_by(|a, b| b.1.total_cmp(&a.1));
            rows.truncate(3);
            rows
        });
        let stages = [
            ("main", q::VectorInput::new_dense([1., 0.])),
            ("sparse", q::VectorInput::new_sparse([7], [1.])),
        ]
        .map(|(space, vector)| q::PrefetchQuery {
            using: Some(space.into()),
            query: Some(q::Query::new_nearest(vector)),
            limit: Some(3),
            ..Default::default()
        });
        for strategy in [Fusion::Reciprocal, Fusion::Weighted, Fusion::Distribution] {
            let expected = strategy.scores(&branches);
            for reversed in [false, true] {
                let mut prefetch = stages.to_vec();
                if reversed {
                    prefetch.reverse();
                }
                let result = env
                    .client()
                    .query(q::QueryPoints {
                        collection_name: name.clone(),
                        prefetch,
                        query: Some(strategy.request(reversed)),
                        limit: Some(8),
                        ..Default::default()
                    })
                    .await?;
                ranked(&result.result, &expected).with_context(|| {
                    format!("{strategy:?} step {step}, reversed={reversed}, branches={branches:?}")
                })?;
            }
        }
    }
    Ok(())
}

#[test]
fn normalization_handles_equal_singleton_and_empty_sources() {
    assert_eq!(
        Fusion::Distribution.scores(&[vec![(2, 5.), (1, 5.)], vec![(2, -1.)]]),
        [(2, 1.), (1, 0.5)]
    );
    assert_eq!(
        Fusion::Reciprocal.scores(&[vec![], vec![(1, 9.), (2, 1.)]]),
        [(1, 0.5), (2, 1. / 3.)]
    );
}

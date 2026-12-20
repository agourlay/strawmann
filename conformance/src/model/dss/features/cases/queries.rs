use super::*;
use crate::model::scenarios::vectors::{Terms, score_terms, score_with_corpus, sparse_point};
use std::collections::{BTreeMap, BTreeSet};

fn sparse_input(terms: &Terms) -> q::VectorInput {
    q::VectorInput::new_sparse(
        terms.keys().copied().collect::<Vec<_>>(),
        terms.values().copied().map(f32::from).collect::<Vec<_>>(),
    )
}

fn mmr(p: &mut Plan, space: &str, v: q::VectorInput) {
    // Dot products are 10, 9 and 1. Point 2 is almost collinear with 1.
    // With equal relevance and diversity weights, the second choices
    // have utilities (9-90)/2 and (1-10)/2, but retain their raw scores.
    for (diversity, second) in [(0., (2, 9.)), (0.5, (3, 1.))] {
        let req = q::Query::new_nearest_with_mmr(
            v.clone(),
            q::Mmr {
                candidates_limit: Some(3),
                diversity: Some(diversity),
            },
        );
        p.search(
            query(NAME, req).using(space).limit(2).build(),
            vec![(1, 10.), second],
        );
    }
}

pub(super) fn sparse(p: &mut Plan, alternate: bool) {
    let high = if alternate { 1 << 24 } else { 1_000_003 };
    let mut docs = BTreeMap::from([
        (1, Terms::from([(1, 10)])),
        (2, Terms::from([(1, 9), (high, 2)])),
        (
            3,
            Terms::from([(1, 1), (3, 1), (7, 4), (1024, -2), (high, 1)]),
        ),
    ]);
    let input = Terms::from([(1, 1), (3, -1)]);
    p.create(vectors::hybrid(NAME, false));
    p.write(
        NAME,
        docs.iter()
            .map(|(&id, doc)| sparse_point(id, doc))
            .collect(),
    );
    mmr(p, "sparse", q::VectorInput::new_sparse([1], [1.]));
    p.search(
        query(NAME, sparse_input(&input)).using("sparse").build(),
        score_terms(&docs, &input, false),
    );
    p.drop_collection(NAME);
    p.create(vectors::hybrid(NAME, true));
    p.write(
        NAME,
        docs.iter()
            .map(|(&id, doc)| sparse_point(id, doc))
            .collect(),
    );
    let terms = Terms::from([(1, 1), (high, 3)]);
    let source = "lookup_source";
    p.create(vectors::hybrid(source, false));
    p.write(source, vec![sparse_point(3, &terms)]);
    // The filter defines the statistics population only. Other candidates
    // remain eligible, even after the last in-corpus occurrence disappears.
    for stage in 0..3 {
        if stage == 1 {
            let doc = Terms::from([(7, 1)]);
            p.write(NAME, vec![sparse_point(2, &doc)]);
            docs.insert(2, doc);
        } else if stage == 2 {
            p.delete(1);
            docs.remove(&1);
        }
        let corpus = docs.range(..=2).map(|(&id, d)| (id, d.clone())).collect();
        let mut req = query(NAME, sparse_input(&terms)).using("sparse").build();
        p.search(req.clone(), score_terms(&docs, &terms, true));
        req.params = Some(q::SearchParams {
            idf: Some(q::IdfParams {
                corpus: Some(q::Filter::must([q::Condition::has_id([1_u64, 2])])),
            }),
            ..Default::default()
        });
        let expected = score_with_corpus(&docs, &terms, Some(&corpus));
        p.search(req.clone(), expected.clone());
        // A foreign example supplies the query, not the document frequencies.
        // Its ID overlaps a destination point that must remain eligible.
        req.lookup_from = Some(q::LookupLocation {
            collection_name: source.into(),
            vector_name: Some("sparse".into()),
            ..Default::default()
        });
        req.query = Some(q::Query::new_nearest(q::VectorInput::new_id(
            q::PointId::from(3_u64),
        )));
        p.search(req, expected);
    }
}

pub(super) fn advanced(p: &mut Plan) {
    p.plain();
    let data = [(1, 10., 0., 0_i64), (2, 9., 0., 5), (3, 1., 5., 100)];
    p.write(
        NAME,
        data.iter()
            .map(|&(id, x, y, bonus)| {
                let mut r = dense(id, [x, y]);
                r.payload.insert("bonus".into(), q::Value::from(bonus));
                r
            })
            .collect(),
    );
    let x = q::VectorInput::new_dense([1., 0.]);
    let y = q::VectorInput::new_dense([0., 1.]);
    mmr(p, "main", x.clone());
    let context = q::ContextInput {
        pairs: vec![q::ContextInputPair {
            positive: Some(x.clone()),
            negative: Some(y.clone()),
        }],
    };
    p.search(
        query(NAME, q::Query::new_context(context)).build(),
        vec![(1, 0.), (2, 0.), (3, -0.8)],
    );
    for strategy in [
        q::RecommendStrategy::BestScore,
        q::RecommendStrategy::SumScores,
    ] {
        let input = q::RecommendInput {
            positive: vec![x.clone(), q::VectorInput::new_dense([0.5, 0.])],
            negative: vec![y.clone()],
            strategy: Some(strategy as i32),
        };
        let expected = if strategy == q::RecommendStrategy::SumScores {
            vec![(1, 15.), (2, 13.5), (3, -3.5)]
        } else {
            vec![(1, 10.5 / 11.), (2, 9.5 / 10.), (3, -5.5 / 6.)]
        };
        p.search(
            query(NAME, q::Query::new_recommend(input)).build(),
            expected,
        );
    }
    let var = |name: &str| q::Expression {
        variant: Some(q::expression::Variant::Variable(name.into())),
    };
    let sum = q::expression::Variant::Sum(q::SumExpression {
        sum: vec![var("$score"), var("bonus")],
    });
    let formula = q::Query::new_formula(q::Formula {
        expression: Some(q::Expression { variant: Some(sum) }),
        ..Default::default()
    });
    let stage = q::PrefetchQuery {
        query: Some(q::Query::new_nearest(x)),
        using: Some("main".into()),
        limit: Some(2),
        ..Default::default()
    };
    p.search(
        query(NAME, formula).add_prefetch(stage).build(),
        vec![(2, 14.), (1, 10.)],
    );
    for limit in [1, 2, 4] {
        let request = query(NAME, q::Query::new_sample(q::Sample::Random))
            .filter(q::Filter::must([q::Condition::has_id([1_u64, 3])]))
            .limit(limit)
            .build();
        p.add("query", request.encode_to_vec(), move |bytes| {
            let hits = q::QueryResponse::decode(bytes)?.result;
            let ids = hits
                .iter()
                .map(|r| num(r.id.as_ref()))
                .collect::<Result<BTreeSet<_>>>()?;
            ensure!(
                hits.len() == limit.min(2) as usize
                    && ids.len() == hits.len()
                    && ids.iter().all(|id| [1, 3].contains(id)),
                "ineligible or repeated sample {ids:?}"
            );
            Ok(())
        });
    }
}

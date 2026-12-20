use super::{Fixture, dense, q, query, ranked, write};
use anyhow::{Context, Result, ensure};

fn dot(a: [f32; 2], b: [f32; 2]) -> f64 {
    a.into_iter()
        .zip(b)
        .map(|(x, y)| f64::from(x) * f64::from(y))
        .sum()
}

pub(super) async fn examples(env: &mut Fixture<'_>) -> Result<()> {
    let name = env.dense().await?;
    let c = env.client();
    let docs = [(3, [3., 1.]), (4, [1., 4.]), (5, [-1., 0.]), (6, [0., -2.])];
    let negative = [0., 1.];
    write(
        c,
        &name,
        docs.iter()
            .map(|&(k, v)| dense(k, v))
            .chain([dense(2, negative)])
            .collect(),
    )
    .await?;
    for positive in [[1., 0.], [-1., 2.]] {
        write(c, &name, vec![dense(1, positive)]).await?;
        let literal = [1., 1.];
        let recommendation = q::Query::new_recommend(q::RecommendInput {
            positive: vec![
                q::VectorInput::new_id(1_u64),
                q::VectorInput::new_dense(literal),
            ],
            negative: vec![q::VectorInput::new_id(2_u64)],
            strategy: None,
        });
        // Twice the centroid of the two positives minus the negative.
        let centroid = std::array::from_fn(|i| positive[i] + literal[i] - negative[i]);
        let mut scores = docs.map(|(k, v)| (k, dot(centroid, v)));
        scores.sort_by(|a, b| b.1.total_cmp(&a.1));
        ranked(
            &c.query(query(&name, recommendation)).await?.result,
            &scores,
        )
        .context("recommend")?;

        let discovery = q::Query::new_discover(q::DiscoverInput {
            target: Some(q::VectorInput::new_dense(literal)),
            context: Some(q::ContextInput {
                pairs: vec![q::ContextInputPair {
                    positive: Some(q::VectorInput::new_id(1_u64)),
                    negative: Some(q::VectorInput::new_id(2_u64)),
                }],
            }),
        });
        let mut scores = docs.map(|(k, v)| {
            let rank = match dot(v, positive).partial_cmp(&dot(v, negative)).unwrap() {
                std::cmp::Ordering::Equal => 0,
                std::cmp::Ordering::Greater => 1,
                std::cmp::Ordering::Less => -1,
            };
            let target = dot(v, literal);
            (
                k,
                f64::from(rank) + 0.5 * (1. + target / (1. + target.abs())),
            )
        });
        scores.sort_by(|a, b| b.1.total_cmp(&a.1));
        ranked(&c.query(query(&name, discovery)).await?.result, &scores).context("discovery")?;
    }
    Ok(())
}

pub(super) async fn groups(env: &mut Fixture<'_>) -> Result<()> {
    let name = env.dense().await?;
    let c = env.client();
    // Row 6 wins by y but misses the first cut by x. Row 1 is removed by
    // the inner filter and row 2 misses the next cut by y.
    let rows = [
        (1, 6., 10., "a"),
        (2, 5., 1., "b"),
        (3, 4., 4., "a"),
        (4, 3., 3., "a"),
        (5, 2., 5., "b"),
        (6, 1., 11., "c"),
    ];
    let build = |k, x, y, group: &str| {
        let mut row = dense(k, [x, y]);
        row.payload.insert("team".into(), group.to_string().into());
        row
    };
    write(
        c,
        &name,
        rows.map(|(k, x, y, g)| build(k, x, y, g)).to_vec(),
    )
    .await?;
    for moved in [false, true] {
        if moved {
            write(c, &name, vec![build(3, 4., 4., "b")]).await?;
        }
        let stage = |v, limit| q::PrefetchQuery {
            query: Some(q::Query::new_nearest(q::VectorInput::new_dense(v))),
            using: Some("main".into()),
            limit: Some(limit),
            ..Default::default()
        };
        let mut second = stage([0., 1.], 3);
        second.prefetch.push(stage([1., 0.], 4));
        second.filter = Some(q::Filter::must_not([q::Condition::has_id([1_u64])]));
        let result = c
            .query(query(&name, vec![1., 0.]).add_prefetch(second.clone()))
            .await?;
        ranked(&result.result, &[(3, 4.), (4, 3.), (5, 2.)])?;
        let result = c
            .query_groups(q::QueryPointGroups {
                collection_name: name.clone(),
                prefetch: vec![second],
                query: Some(vec![1., 0.].into()),
                using: Some("main".into()),
                group_by: "team".into(),
                group_size: Some(1),
                limit: Some(2),
                ..Default::default()
            })
            .await?
            .result
            .context("missing groups")?
            .groups;
        // The first round returns rows 3 and 4. With both in team a, a
        // second pass excludes that team before the inner top-k. Row 2
        // then survives the y cutoff and wins the group ranking by x.
        let expected = if moved {
            [("b", vec![(3, 4.)]), ("a", vec![(4, 3.)])]
        } else {
            [("b", vec![(2, 5.)]), ("a", vec![(3, 4.)])]
        };
        ensure!(
            result.len() == expected.len(),
            "unexpected groups: {result:?}"
        );
        for (group, (key, hits)) in result.iter().zip(expected) {
            ensure!(
                group.id.as_ref().and_then(|id| id.kind.as_ref())
                    == Some(&q::group_id::Kind::StringValue(key.into())),
                "moved={moved}, expected team {key}, got {result:?}"
            );
            ranked(&group.hits, &hits)?;
        }
    }
    Ok(())
}

pub(super) async fn lookup(env: &mut Fixture<'_>) -> Result<()> {
    let source = env.dense().await?;
    let dest = env.dense().await?;
    let c = env.client();
    write(c, &dest, vec![dense(1, [2., 0.]), dense(2, [1., 4.])]).await?;
    let request = || {
        query(&dest, q::PointId::from(1_u64)).lookup_from(q::LookupLocation {
            collection_name: source.clone(),
            vector_name: Some("main".into()),
            ..Default::default()
        })
    };
    for (vector, expected) in [
        ([0., 1.], [(2, 4.), (1, 0.)]),
        ([1., 0.], [(1, 2.), (2, 1.)]),
    ] {
        write(c, &source, vec![dense(1, vector)]).await?;
        ranked(&c.query(request()).await?.result, &expected)?;
        ranked(
            &c.query(query(&dest, q::PointId::from(1_u64))).await?.result,
            &[(2, 2.)],
        )?;
    }
    c.delete_vectors(q::DeletePointVectors {
        collection_name: source.clone(),
        wait: Some(true),
        points_selector: Some(vec![q::PointId::from(1_u64)].into()),
        vectors: Some(q::VectorsSelector {
            names: vec!["main".into()],
        }),
        ..Default::default()
    })
    .await?;
    super::status(c.query(request()).await, 5)?;
    ranked(
        &c.query(query(&dest, vec![1., 0.])).await?.result,
        &[(1, 2.), (2, 1.)],
    )
}

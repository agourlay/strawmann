use super::{Fixture, dense, num, q, records, write};
use anyhow::{Result, ensure};
use q::Condition as C;
use qdrant_client::Qdrant;
use serde_json::{Value, json};

fn row(id: u64, data: Value) -> q::PointStruct {
    let mut row = dense(id, [1., 0.]);
    row.payload = data
        .as_object()
        .unwrap()
        .iter()
        .map(|(key, v)| (key.clone(), v.clone().into()))
        .collect();
    row
}

async fn index(c: &Qdrant, name: &str, key: &str, kind: q::FieldType) -> Result<()> {
    let result = c
        .create_field_index(q::CreateFieldIndexCollection {
            collection_name: name.into(),
            field_name: key.into(),
            field_type: Some(kind as i32),
            wait: Some(true),
            ..Default::default()
        })
        .await?;
    ensure!(
        result
            .result
            .is_some_and(|r| r.status() == q::UpdateStatus::Completed),
        "incomplete index {key}"
    );
    Ok(())
}

async fn members(c: &Qdrant, name: &str, filter: q::Filter, expected: &[u64]) -> Result<()> {
    let got = records(c, name, Some(filter.clone()))
        .await?
        .iter()
        .map(|r| num(r.id.as_ref()))
        .collect::<Result<Vec<_>>>()?;
    ensure!(
        got == expected,
        "{filter:?}: expected {expected:?}, got {got:?}"
    );
    let count = c
        .count(q::CountPointsBuilder::new(name).exact(true).filter(filter))
        .await?
        .result;
    ensure!(
        count.is_some_and(|r| r.count == expected.len() as u64),
        "filtered count disagrees"
    );
    Ok(())
}

pub(super) async fn arrays(env: &mut Fixture<'_>) -> Result<()> {
    let name = env.dense().await?;
    let c = env.client();
    write(c,&name,vec![
        row(1,json!({})),row(2,json!({"tags":null})),row(3,json!({"tags":[]})),
        row(4,json!({"tags":["x","x","y"],"offers":[{"shop":"a","price":8},{"shop":"b","price":1}]})),
        row(5,json!({"tags":["x"],"offers":[{"shop":"a","price":1}]})),
    ]).await?;
    for indexed in [false, true] {
        if indexed {
            index(c, &name, "tags", q::FieldType::Keyword).await?;
        }
        members(c, &name, q::Filter::must([C::is_empty("tags")]), &[1, 2, 3]).await?;
        members(c, &name, q::Filter::must([C::is_null("tags")]), &[2]).await?;
        members(
            c,
            &name,
            q::Filter::must([C::matches("tags", "x".to_string())]),
            &[4, 5],
        )
        .await?;
    }
    let nested = q::Filter::must([C::nested(
        "offers",
        q::Filter::must([
            C::matches("shop", "a".to_string()),
            C::matches("price", 1_i64),
        ]),
    )]);
    members(c, &name, nested.clone(), &[5]).await?;
    members(
        c,
        &name,
        q::Filter::must([
            C::matches("offers[].shop", "a".to_string()),
            C::matches("offers[].price", 1_i64),
        ]),
        &[4, 5],
    )
    .await?;
    for (i, expected) in [[("x", 2), ("y", 1)], [("x", 1), ("y", 1)]]
        .into_iter()
        .enumerate()
    {
        if i == 1 {
            write(
                c,
                &name,
                vec![row(
                    4,
                    json!({"tags":["y","y"],"offers":[{"shop":"a","price":1}]}),
                )],
            )
            .await?;
            members(c, &name, nested.clone(), &[4, 5]).await?;
            members(
                c,
                &name,
                q::Filter::must([C::matches("tags", "x".to_string())]),
                &[5],
            )
            .await?;
        }
        let hits = c
            .facet(q::FacetCounts {
                collection_name: name.clone(),
                key: "tags".into(),
                exact: Some(true),
                ..Default::default()
            })
            .await?
            .hits;
        ensure!(
            hits.len() == 2
                && expected
                    .iter()
                    .all(|(value, count)| hits.iter().any(|h| h.count == *count
                        && h.value.as_ref().and_then(|v| v.variant.as_ref())
                            == Some(&q::facet_value::Variant::StringValue((*value).into())))),
            "facet multiplicity: {hits:?}"
        );
    }
    Ok(())
}

pub(super) async fn text_geo(env: &mut Fixture<'_>) -> Result<()> {
    let name = env.dense().await?;
    let c = env.client();
    let data = |id, text: &str, lon: f64| row(id, json!({"text":text,"loc":{"lon":lon,"lat":2.0}}));
    write(
        c,
        &name,
        vec![
            data(1, "Red fox", 1.),
            data(2, "foxglove", 12.),
            data(4, "badger", 5.),
            data(3, "red fox", 3.),
        ],
    )
    .await?;
    index(c, &name, "text", q::FieldType::Text).await?;
    index(c, &name, "loc", q::FieldType::Geo).await?;
    let geo = C::geo_bounding_box(
        "loc",
        q::GeoBoundingBox {
            top_left: Some(q::GeoPoint { lon: 0., lat: 10. }),
            bottom_right: Some(q::GeoPoint { lon: 10., lat: 0. }),
        },
    );
    let text = C::matches_text("text", "fox");
    for (i, expected) in [[1, 3], [2, 3]].into_iter().enumerate() {
        if i == 1 {
            write(
                c,
                &name,
                vec![
                    data(1, "badger", 1.),
                    data(2, "fox", 2.),
                    data(4, "badger", 11.),
                ],
            )
            .await?;
        }
        members(c, &name, q::Filter::must([text.clone()]), &expected).await?;
        members(
            c,
            &name,
            q::Filter::must([geo.clone()]),
            if i == 0 { &[1, 3, 4] } else { &[1, 2, 3] },
        )
        .await?;
        members(
            c,
            &name,
            q::Filter::must([geo.clone(), C::matches_text("text", "red fox")]),
            if i == 0 { &[1, 3] } else { &[3] },
        )
        .await?;
    }
    Ok(())
}

use super::*;
use q::{Condition as C, Filter as F};

fn matches(p: &mut Plan, condition: C, ids: &[u64]) {
    p.members(NAME, F::must([condition]), ids);
}

// The pinned client predates KeywordIndexParams.nested. Append only the
// missing part of the index request using protobuf length-delimited fields.
fn nested_index(p: &mut Plan) {
    fn field(tag: u32, value: &[u8]) -> Vec<u8> {
        let mut bytes = Vec::new();
        prost::encoding::bytes::encode(tag, &value.to_vec(), &mut bytes);
        bytes
    }
    let mut bytes = q::CreateFieldIndexCollection {
        collection_name: NAME.into(),
        field_name: "offers[].shop".into(),
        field_type: Some(q::FieldType::Keyword as i32),
        wait: Some(true),
        ..Default::default()
    }
    .encode_to_vec();
    bytes.extend(field(5, &field(3, &field(6, b"offers[]"))));
    p.add("create_index", bytes, completed);
}
pub(super) fn arrays(p: &mut Plan) {
    p.plain();
    let split = json!({
        "tags": ["x", "x", "y"],
        "offers": [{"shop": "a", "price": 8}, {"shop": "b", "price": 1}]
    });
    let same = json!({"tags": ["x"], "offers": [{"shop": "a", "price": 1}]});
    p.write(
        NAME,
        vec![
            row(1, json!({})),
            row(2, json!({"tags":null})),
            row(3, json!({"tags":[]})),
            row(4, split),
            row(5, same),
            row(6, json!({"tags":[true,12,"y"]})),
        ],
    );
    let nested = C::nested(
        "offers",
        F::must([
            C::matches("shop", "a".to_owned()),
            C::matches("price", 1_i64),
        ]),
    );
    for indexed in [false, true] {
        if indexed {
            p.index(NAME, "tags", q::FieldType::Keyword);
            nested_index(p);
        }
        matches(p, C::is_empty("tags"), &[1, 2, 3]);
        matches(p, C::is_null("tags"), &[2]);
        matches(p, C::matches("tags", "x".to_owned()), &[4, 5]);
        matches(p, C::matches("tags", 12_i64), &[6]);
        matches(p, nested.clone(), &[5]);
    }
    p.facets(NAME, "tags", vec![("x", 2), ("y", 2)]);
    p.write(
        NAME,
        vec![
            row(4, json!({"offers":[{"shop":"a","price":1}]})),
            row(5, json!({"tags":["y","y"]})),
        ],
    );
    matches(p, nested, &[4]);
    p.facets(NAME, "tags", vec![("y", 2)]);
}

pub(super) fn geo(p: &mut Plan) {
    let pt = |lon, lat| q::GeoPoint { lon, lat };
    let bounds = C::geo_bounding_box(
        "loc",
        q::GeoBoundingBox {
            top_left: Some(pt(-3., 3.)),
            bottom_right: Some(pt(3., -3.)),
        },
    );
    let radius = C::geo_radius(
        "loc",
        q::GeoRadius {
            center: Some(pt(0., 0.)),
            radius: 160000.,
        },
    );
    let area = C::geo_polygon(
        "loc",
        q::GeoPolygon {
            exterior: Some(q::GeoLineString {
                points: vec![
                    pt(-1., -1.),
                    pt(4., -1.),
                    pt(4., 1.),
                    pt(-1., 1.),
                    pt(-1., -1.),
                ],
            }),
            interiors: vec![],
        },
    );
    let at = |id, lon, lat| row(id, json!({"loc":{"lon":lon,"lat":lat}}));
    p.plain();
    p.write(
        NAME,
        vec![at(1, 1., 0.), at(2, 2., 2.), at(3, 3.5, 0.), at(4, 8., 8.)],
    );
    for indexed in [false, true] {
        if indexed {
            p.index(NAME, "loc", q::FieldType::Geo);
        }
        matches(p, bounds.clone(), &[1, 2]);
        matches(p, radius.clone(), &[1]);
        matches(p, area.clone(), &[1, 3]);
    }
    p.write(NAME, vec![at(1, -5., 2.), at(4, -0.5, 0.)]);
    p.delete(3);
    matches(p, bounds, &[2, 4]);
    matches(p, radius, &[4]);
    matches(p, area, &[4]);
}

pub(super) fn filters(p: &mut Plan) {
    p.plain();
    p.write(
        NAME,
        (1..=12)
            .map(|id| row(id, json!({"rank":id,"vals":vec![1;id as usize%4]})))
            .collect(),
    );
    // Independent SipHash-2-4 reference partitions of little-endian numeric IDs.
    for (i, ids) in [[5, 8, 9, 11], [3, 6, 7, 10], [1, 2, 4, 12]]
        .into_iter()
        .enumerate()
    {
        matches(p, C::slice(3, i as u32), &ids);
    }
    p.refused(
        "count",
        q::CountPointsBuilder::new(NAME)
            .filter(F::must([C::from(q::SliceCondition { total: 3, index: 3 })]))
            .build(),
        3,
    );
    let count = C::values_count(
        "vals",
        q::ValuesCount {
            gte: Some(2),
            lt: Some(3),
            ..Default::default()
        },
    );
    matches(p, count.clone(), &[2, 6, 10]);
    let between = C::range(
        "rank",
        q::Range {
            gt: Some(2.),
            lte: Some(10.),
            ..Default::default()
        },
    );
    let expr = F::must([
        between.clone(),
        F::min_should(
            2,
            [
                C::has_vector("main"),
                count,
                F::must_not([C::has_id([3_u64, 4, 5, 7, 8, 10])]).into(),
            ],
        )
        .into(),
    ]);
    for indexed in [false, true] {
        if indexed {
            p.index(NAME, "rank", q::FieldType::Integer);
        }
        matches(p, between.clone(), &[3, 4, 5, 6, 7, 8, 9, 10]);
        p.members(NAME, expr.clone(), &[6, 9, 10]);
    }
}

fn text_index(p: &mut Plan, key: &str, options: q::TextIndexParams) {
    let params = q::payload_index_params::IndexParams::TextIndexParams(options);
    p.add(
        "create_index",
        q::CreateFieldIndexCollection {
            collection_name: NAME.into(),
            field_name: key.into(),
            wait: Some(true),
            field_type: Some(q::FieldType::Text as i32),
            field_index_params: Some(q::PayloadIndexParams {
                index_params: Some(params),
            }),
            ..Default::default()
        }
        .encode_to_vec(),
        completed,
    );
}
pub(super) fn text(p: &mut Plan) {
    p.plain();
    let data = |id, s: &str| row(id, json!({"body":s,"prefix":s,"space":s,"code":"blue_fox"}));
    p.write(
        NAME,
        vec![
            data(1, "Red fox fox the x skip overlong"),
            data(2, "green-fox"),
            data(3, "badger"),
        ],
    );
    text_index(
        p,
        "body",
        q::TextIndexParams {
            tokenizer: q::TokenizerType::Word as i32,
            lowercase: Some(true),
            min_token_len: Some(3),
            max_token_len: Some(6),
            stopwords: Some(q::StopwordsSet {
                languages: vec!["english".into()],
                custom: vec!["skip".into()],
            }),
            scoring: Some(q::TextScoringParams {
                r#type: q::TextScoringType::Bm25 as i32,
            }),
            ..Default::default()
        },
    );
    // Code (5) was added after the client's pinned TokenizerType.
    for (key, t) in [
        ("space", q::TokenizerType::Whitespace as i32),
        ("prefix", q::TokenizerType::Prefix as i32),
        ("code", 5),
    ] {
        text_index(
            p,
            key,
            q::TextIndexParams {
                tokenizer: t,
                ..Default::default()
            },
        );
    }
    matches(p, C::matches_text("space", "fox"), &[1]);
    matches(p, C::matches_text("prefix", "bad"), &[3]);
    matches(p, C::matches_text("code", "fox"), &[1, 2, 3]);
    matches(p, C::matches_substring("body", "een-f"), &[2]);
    for word in ["the", "skip", "x", "overlong"] {
        matches(p, C::matches_text("body", word), &[]);
    }
    let search = q::Query::new_text(q::TextQuery {
        query: "Fox".into(),
        scoring: Some(q::text_query::Scoring::Bm25(q::Bm25Params {
            k: Some(1.2),
            b: Some(0.75),
        })),
    });
    let mut req = query(NAME, search).using("body").build();
    matches(p, C::matches_text("body", "fox"), &[1, 2]);
    // Three nonempty documents, lengths 3, 2 and 1 after token filtering.
    let idf = (4_f64 / 2.5).ln();
    let a = idf * 2. * 2.2 / (2. + 1.2 * (0.25 + 0.75 * 1.5));
    p.search(req.clone(), vec![(1, a), (2, idf)]);
    req.prefetch = vec![q::PrefetchQuery {
        query: Some(q::Query::new_nearest(vec![1., 0.])),
        using: Some("main".into()),
        limit: Some(2),
        ..Default::default()
    }];
    p.search(req.clone(), vec![(2, idf)]);
    p.write(NAME, vec![data(2, "green"), data(3, "fox")]);
    matches(p, C::matches_text("body", "fox"), &[1, 3]);
    p.search(
        req,
        vec![(3, idf * 2.2 / (1. + 1.2 * (0.25 + 0.75 * 3. / 5.)))],
    );
}

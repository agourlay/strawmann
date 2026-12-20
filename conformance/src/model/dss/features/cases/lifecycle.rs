use super::*;
use q::create_vector_name_request::VectorConfig;

fn admin(p: &mut Plan, present: bool) {
    p.add(
        "exists",
        q::CollectionExistsRequest {
            collection_name: NAME.into(),
        }
        .encode_to_vec(),
        move |bytes| {
            ensure!(
                q::CollectionExistsResponse::decode(bytes)?
                    .result
                    .context("missing exists")?
                    .exists
                    == present,
                "wrong existence"
            );
            Ok(())
        },
    );
    p.add("list", vec![], move |bytes| {
        let mut names = q::ListCollectionsResponse::decode(bytes)?
            .collections
            .into_iter()
            .map(|c| c.name)
            .collect::<Vec<_>>();
        names.sort();
        let mut expected = vec!["corpus", "dss", "hybrid"];
        if present {
            expected.push(NAME);
        }
        ensure!(
            names == expected,
            "registry {names:?} expected {expected:?}"
        );
        Ok(())
    });
}
pub(super) fn vectorless(p: &mut Plan) {
    p.add("health", vec![], |bytes| {
        let h = q::HealthCheckReply::decode(bytes)?;
        ensure!(
            h.title == "strawmann" && !h.version.is_empty(),
            "health {h:?}"
        );
        Ok(())
    });
    admin(p, false);
    p.create(
        q::CreateCollectionBuilder::new(NAME)
            .vectors_config(q::VectorsConfigBuilder::default())
            .build(),
    );
    admin(p, true);
    let mut r = row(1, json!({"tag":"blue"}));
    r.vectors = Some(HashMap::<String, q::Vector>::new().into());
    p.write(NAME, vec![r]);
    p.index(NAME, "tag", q::FieldType::Keyword);
    p.members(NAME, tag(), &[1]);
    p.facets(NAME, "tag", vec![("blue", 1)]);
    p.search(query(NAME, vec![1., 0.]).build(), vec![]);
    p.reject(3);
    p.delete(1);
    p.members(NAME, tag(), &[]);
    p.drop_collection(NAME);
    admin(p, false);
}
fn tag() -> q::Filter {
    q::Filter::must([q::Condition::matches("tag", "blue".to_owned())])
}

pub(super) fn capacity(p: &mut Plan, alternate: bool) {
    // Engine.default_capacity is 64. A tombstone reserves its original ID.
    let retired = if alternate { 64 } else { 2 };
    p.plain();
    let mut rows: Vec<_> = (1..=64).map(|id| (id, vec![id as f32, 0.])).collect();
    p.write(
        NAME,
        rows.iter().map(|(id, v)| point(*id, v.clone())).collect(),
    );
    for delete in [false, true] {
        if delete {
            p.delete(retired);
            rows.retain(|(id, _)| *id != retired);
        }
        p.write(NAME, vec![dense(1, [99., 0.]), dense(65, [65., 0.])]);
        p.reject(8);
        vectors::stored(p, rows.clone());
    }
    p.write(NAME, vec![dense(retired, [88., 0.])]);
    rows.push((retired, vec![88., 0.]));
    rows.sort_by_key(|r| r.0);
    vectors::stored(p, rows);
    p.search(
        query(NAME, vec![1., 0.]).limit(1).build(),
        vec![(retired, 88.)],
    );
}

fn patch(p: &mut Plan, limits: q::StrictModeConfig) {
    p.add(
        "limit",
        q::UpdateCollection {
            collection_name: NAME.into(),
            strict_mode_config: Some(limits),
            ..Default::default()
        }
        .encode_to_vec(),
        changed,
    );
}
pub(super) fn strict(p: &mut Plan) {
    p.plain();
    p.write(
        NAME,
        (1..=3).map(|id| row(id, json!({"tag":"blue"}))).collect(),
    );
    let top = query(NAME, vec![1., 0.]).limit(3).build();
    let scores = vec![(3, 3.), (2, 2.), (1, 1.)];
    for limit in [2, 3] {
        patch(
            p,
            q::StrictModeConfig {
                enabled: Some(true),
                max_query_limit: Some(limit),
                upsert_max_batchsize: Some(limit.into()),
                search_max_batchsize: Some(limit.into()),
                ..Default::default()
            },
        );
        p.schema(NAME, move |r| {
            let cfg = r
                .config
                .and_then(|c| c.strict_mode_config)
                .context("strict missing")?;
            ensure!(
                cfg.enabled == Some(true)
                    && cfg.max_query_limit == Some(limit)
                    && cfg.upsert_max_batchsize == Some(limit.into()),
                "wrong strict config {cfg:?}"
            );
            Ok(())
        });
        if limit == 2 {
            let small = query(NAME, vec![1., 0.]).limit(1).build();
            p.refused(
                "query_batch",
                q::QueryBatchPoints {
                    collection_name: NAME.into(),
                    query_points: vec![small; 3],
                    ..Default::default()
                },
                3,
            );
        }
        p.search(top.clone(), scores.clone());
        if limit == 2 {
            p.reject(3);
        }
        p.write(
            NAME,
            (1..=3)
                .map(|id| {
                    let mut r = row(id, json!({"tag":"blue"}));
                    r.vectors = dense(id, [id as f32 + 3., 0.]).vectors;
                    r
                })
                .collect(),
        );
        if limit == 2 {
            p.reject(3);
        }
    }
    let after = vec![(3, 6.), (2, 5.), (1, 4.)];
    p.search(top.clone(), after.clone());
    patch(
        p,
        q::StrictModeConfig {
            unindexed_filtering_retrieve: Some(false),
            unindexed_filtering_update: Some(false),
            max_collection_vector_size_bytes: Some(24),
            ..Default::default()
        },
    );
    let filtered = query(NAME, vec![1., 0.]).limit(3).filter(tag()).build();
    p.search(filtered.clone(), vec![]);
    p.reject(3);
    p.add(
        "delete",
        q::DeletePoints {
            collection_name: NAME.into(),
            wait: Some(true),
            points: Some(tag().into()),
            ..Default::default()
        }
        .encode_to_vec(),
        completed,
    );
    p.reject(3);
    p.index(NAME, "tag", q::FieldType::Keyword);
    p.search(filtered.clone(), after.clone());
    p.add(
        "drop_index",
        q::DeleteFieldIndexCollection {
            collection_name: NAME.into(),
            field_name: "tag".into(),
            wait: Some(true),
            ..Default::default()
        }
        .encode_to_vec(),
        completed,
    );
    p.search(filtered, vec![]);
    p.reject(3);
    p.write(NAME, vec![dense(4, [8., 0.])]);
    p.reject(3);
    patch(
        p,
        q::StrictModeConfig {
            max_collection_vector_size_bytes: Some(128),
            max_collection_payload_size_bytes: Some(1),
            ..Default::default()
        },
    );
    p.write(NAME, vec![dense(4, [8., 0.])]);
    p.reject(3);
    p.search(top.clone(), after);
    patch(
        p,
        q::StrictModeConfig {
            enabled: Some(false),
            ..Default::default()
        },
    );
    p.write(NAME, vec![dense(4, [8., 0.])]);
    p.search(top, vec![(4, 8.), (3, 6.), (2, 5.)]);
}

fn column(p: &mut Plan, key: &str, config: Option<VectorConfig>) {
    let name = NAME.to_owned();
    if let Some(cfg) = config {
        p.add(
            "create_vector",
            q::CreateVectorNameRequest {
                collection_name: name,
                vector_name: key.into(),
                wait: Some(true),
                vector_config: Some(cfg),
                ..Default::default()
            }
            .encode_to_vec(),
            completed,
        );
    } else {
        p.add(
            "drop_vector",
            q::DeleteVectorNameRequest {
                collection_name: name,
                vector_name: key.into(),
                wait: Some(true),
                ..Default::default()
            }
            .encode_to_vec(),
            completed,
        );
    }
}
pub(super) fn management(p: &mut Plan) {
    p.plain();
    for (key, value) in [("team", "alpha"), ("kind", "data"), ("team", "beta")] {
        p.add(
            "limit",
            q::UpdateCollection {
                collection_name: NAME.into(),
                metadata: HashMap::from([(key.into(), q::Value::from(value))]),
                ..Default::default()
            }
            .encode_to_vec(),
            changed,
        );
    }
    p.schema(NAME, |r| {
        let metadata = r.config.context("config")?.metadata;
        ensure!(
            metadata.get("team") == Some(&q::Value::from("beta"))
                && metadata.get("kind") == Some(&q::Value::from("data")),
            "metadata {metadata:?}"
        );
        Ok(())
    });
    let sparse = Some(VectorConfig::SparseConfig(Default::default()));
    column(p, "terms", sparse);
    let mut r = dense(1, [2., 3.]);
    r.vectors = Some(
        HashMap::from([
            ("main".to_owned(), q::Vector::new_dense([2., 3.])),
            ("terms".to_owned(), q::Vector::new_sparse([9], [4.])),
        ])
        .into(),
    );
    p.write(NAME, vec![r]);
    let terms = query(NAME, q::VectorInput::new_sparse([9], [2.]))
        .using("terms")
        .build();
    p.search(terms.clone(), vec![(1, 8.)]);
    column(p, "main", None);
    p.search(terms.clone(), vec![(1, 8.)]);
    p.search(query(NAME, vec![1., 0.]).build(), vec![]);
    p.reject(3);
    column(
        p,
        "main",
        Some(VectorConfig::DenseConfig(q::DenseVectorCreationConfig {
            size: 3,
            distance: q::Distance::Dot as i32,
            ..Default::default()
        })),
    );
    p.search(query(NAME, vec![1., 0., 0.]).build(), vec![]);
    column(p, "terms", None);
    p.search(terms.clone(), vec![]);
    p.reject(3);
    column(p, "terms", sparse);
    p.search(terms, vec![]);
    p.write(NAME, vec![point(1, vec![5., 0., 1.])]);
    p.search(query(NAME, vec![1., 0., 0.]).build(), vec![(1, 5.)]);
}

use super::*;
use q::Distance;

pub(super) fn stored(p: &mut Plan, rows: Vec<(u64, Vec<f32>)>) {
    let req = q::ScrollPointsBuilder::new(NAME)
        .with_vectors(true)
        .limit(64)
        .build();
    p.add("scroll", req.encode_to_vec(), move |bytes| {
        let got = q::ScrollResponse::decode(bytes)?;
        ensure!(
            got.next_page_offset.is_none() && got.result.len() == rows.len(),
            "wrong stored count"
        );
        for (r, (id, expected)) in got.result.into_iter().zip(&rows) {
            ensure!(num(r.id.as_ref())? == *id, "unexpected stored ID");
            let Some(q::vectors_output::VectorsOptions::Vectors(mut named)) =
                r.vectors.and_then(|m| m.vectors_options)
            else {
                anyhow::bail!("missing stored vectors")
            };
            let q::vector_output::Vector::Dense(v) = named
                .vectors
                .remove("main")
                .context("missing main")?
                .into_vector()
            else {
                anyhow::bail!("expected dense vector")
            };
            ensure!(
                v.data.len() == expected.len()
                    && v.data
                        .iter()
                        .zip(expected)
                        .all(|(a, b)| (a - b).abs() <= 1e-6),
                "stored {id}: {:?} expected {expected:?}",
                v.data
            );
        }
        Ok(())
    });
}

pub(super) fn numeric(p: &mut Plan, distance: Distance, alternate: bool) {
    let d = if alternate { 7 } else { 8 };
    p.create(create(
        NAME,
        q::VectorParamsBuilder::new(d as u64, distance).build(),
    ));
    let mut rows = [
        (1, vec![0.; d]),
        (2, vec![-2.; d]),
        (3, vec![1.; d]),
        (4, vec![1.; d]),
    ];
    rows[2].1[0] = 3.;
    for change in [false, true] {
        if change {
            rows[1].1.fill(0.);
            rows[0].1[0] = -1.;
        }
        p.write(
            NAME,
            rows.iter()
                .take(if change { 2 } else { 4 })
                .map(|(id, v)| point(*id, v.clone()))
                .collect(),
        );
        let norm = |v: &[f32]| v.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt();
        let normalized = |v: &[f32]| {
            let n = norm(v);
            v.iter()
                .map(|&x| if n == 0. { 0. } else { f64::from(x) / n })
                .collect::<Vec<_>>()
        };
        stored(
            p,
            rows.iter()
                .map(|(id, v)| {
                    (
                        *id,
                        if distance == Distance::Cosine {
                            normalized(v).into_iter().map(|x| x as f32).collect()
                        } else {
                            v.clone()
                        },
                    )
                })
                .collect(),
        );
        for v in [vec![1.; d], vec![0.; d]] {
            let mut scores = rows
                .iter()
                .map(|(id, r)| {
                    let diff = r.iter().zip(&v).map(|(x, y)| f64::from(x - y));
                    let score = match distance {
                        Distance::Manhattan => diff.map(f64::abs).sum(),
                        Distance::Euclid => diff.map(|x| x * x).sum::<f64>().sqrt(),
                        Distance::Cosine => normalized(r)
                            .iter()
                            .zip(normalized(&v))
                            .map(|(a, b)| a * b)
                            .sum(),
                        Distance::UnknownDistance | Distance::Dot => unreachable!(),
                    };
                    (*id, score)
                })
                .collect::<Scores>();
            scores.sort_by(|a, b| a.1.total_cmp(&b.1));
            if distance == Distance::Cosine {
                scores.reverse();
            }
            p.search(query(NAME, v).build(), scores);
        }
    }
}

pub(super) fn multi(p: &mut Plan) {
    let mut config = params(2);
    config.multivector_config = Some(q::MultiVectorConfig {
        comparator: q::MultiVectorComparator::MaxSim as i32,
    });
    p.create(create(NAME, config));
    let input = q::VectorInput::new_multi(vec![vec![1., 0.], vec![0., 1.]]);
    for (second, score) in [
        (vec![vec![3., 0.], vec![0., 4.], vec![-1., -1.]], 7.),
        (vec![vec![1., -1.]], 0.),
    ] {
        p.write(
            NAME,
            vec![
                point(1, q::Vector::new_multi(vec![vec![2., 1.]])),
                point(2, q::Vector::new_multi(second)),
            ],
        );
        p.search(
            query(NAME, input.clone()).build(),
            sorted(vec![(1, 3.), (2, score)]),
        );
    }
}

pub(super) fn storage(p: &mut Plan) {
    // Include half-way fp16 rounding, byte truncation and saturation.
    for (ty, raw, want) in [
        (
            q::Datatype::Float16,
            vec![1.0004883, 1.0008, -2.5, 65504.],
            vec![1., 1.0009766, -2.5, 65504.],
        ),
        (
            q::Datatype::Uint8,
            vec![-2., 0.9, 254.99, 300.],
            vec![0., 0., 254., 255.],
        ),
    ] {
        let mut cfg = params(4);
        cfg.datatype = Some(ty as i32);
        p.create(create(NAME, cfg));
        p.write(NAME, vec![point(1, raw)]);
        stored(p, vec![(1, want.clone())]);
        p.search(
            query(NAME, vec![0., 1., 1., 0.]).build(),
            vec![(1, f64::from(want[1] + want[2]))],
        );
        p.drop_collection(NAME);
    }
    let mut c = create(NAME, params(8));
    c.hnsw_config = Some(
        q::HnswConfigDiffBuilder::default()
            .m(16)
            .full_scan_threshold(0)
            .build(),
    );
    c.quantization_config = Some(q::QuantizationConfig {
        quantization: Some(q::quantization_config::Quantization::Scalar(
            q::ScalarQuantization {
                r#type: q::QuantizationType::Int8 as i32,
                ..Default::default()
            },
        )),
    });
    p.create(c.clone());
    p.write(
        NAME,
        (1..=16).map(|id| point(id, vec![id as f32; 8])).collect(),
    );
    let mut search = query(NAME, vec![1.; 8]).limit(3).build();
    search.params = Some(q::SearchParams {
        hnsw_ef: Some(64),
        quantization: Some(q::QuantizationSearchParams {
            ignore: Some(false),
            rescore: Some(true),
            oversampling: Some(3.),
        }),
        ..Default::default()
    });
    // First request triggers the build. The next one uses the published codes.
    for _ in 0..2 {
        p.search(search.clone(), vec![(16, 128.), (15, 120.), (14, 112.)]);
    }
    p.write(NAME, vec![point(16, vec![-1.; 8])]);
    p.search(search.clone(), vec![(15, 120.), (14, 112.), (13, 104.)]);
    p.drop_collection(NAME);

    // One-bit dot scores are observably different from fp32. Toggling
    // rescore and ignore cannot silently fall back to a full scan.
    c.quantization_config = Some(q::QuantizationConfig {
        quantization: Some(q::quantization_config::Quantization::Binary(
            Default::default(),
        )),
    });
    p.create(c);
    p.write(
        NAME,
        (1..=8)
            .map(|id| {
                let mut v = vec![-2.; 8];
                v[..id as usize].fill(2.);
                point(id, v)
            })
            .collect(),
    );
    let full = vec![(8, 16.), (7, 12.), (6, 8.)];
    p.search(search.clone(), full.clone());
    p.schema(NAME, |r| {
        ensure!(
            r.indexed_vectors_count == Some(8)
                && matches!(
                    r.config
                        .and_then(|c| c.quantization_config)
                        .and_then(|q| q.quantization),
                    Some(q::quantization_config::Quantization::Binary(_))
                ),
            "binary graph missing"
        );
        Ok(())
    });
    for (ignore, rescore, expected) in [
        (false, false, vec![(8, 8.), (7, 6.), (6, 4.)]),
        (true, false, full.clone()),
        (false, true, full),
    ] {
        let qp = search
            .params
            .as_mut()
            .unwrap()
            .quantization
            .as_mut()
            .unwrap();
        qp.ignore = Some(ignore);
        qp.rescore = Some(rescore);
        p.search(search.clone(), expected);
    }
}

pub(super) fn hybrid(name: &str, idf: bool) -> q::CreateCollection {
    let mut c = create(name, params(2));
    c.sparse_vectors_config = Some(q::SparseVectorConfig {
        map: HashMap::from([(
            "sparse".into(),
            q::SparseVectorParams {
                modifier: idf.then_some(q::Modifier::Idf as i32),
                ..Default::default()
            },
        )]),
    });
    c
}

pub(super) fn rebuild(p: &mut Plan, alternate: bool) {
    let make = |(id, tag, x): (u64, &str, i16)| {
        let mut r = row(id, json!({"tag":tag}));
        let v = q::Vector::new_sparse([1, 1024], [f32::from(x), 1.]);
        r.vectors = Some(
            HashMap::from([
                ("main".to_owned(), q::Vector::new_dense([f32::from(x), 1.])),
                ("sparse".to_owned(), v),
            ])
            .into(),
        );
        r
    };
    let other = "rebuilt";
    p.create(hybrid(NAME, false));
    p.index(NAME, "tag", q::FieldType::Keyword);
    let mut live = vec![(1, "old", 3), (2, "blue", 5), (3, "red", 1)];
    p.write(NAME, live.iter().copied().map(make).collect());
    for stage in 0..3 {
        match stage {
            0 => {
                live[0] = (1, "red", if alternate { 9 } else { 7 });
                p.write(NAME, vec![make(live[0])]);
            }
            1 => {
                p.delete(2);
                live.remove(1);
            }
            _ => {
                live.push((2, "blue", -4));
                p.write(NAME, vec![make(*live.last().unwrap())]);
            }
        }
        p.create(hybrid(other, false));
        p.write(other, live.iter().copied().map(make).collect());
        p.index(other, "tag", q::FieldType::Keyword);
        for name in [NAME, other] {
            let n = live.len() as u64;
            p.schema(name, move |r| {
                ensure!(
                    r.points_count == Some(n)
                        && r.payload_schema.get("tag").and_then(|i| i.points) == Some(n),
                    "stale keyword index"
                );
                Ok(())
            });
            p.facets(
                name,
                "tag",
                if stage == 1 {
                    vec![("red", 2)]
                } else {
                    vec![("red", 2), ("blue", 1)]
                },
            );
            for (tag, ids) in [("red", vec![1, 3]), ("old", vec![])] {
                p.members(
                    name,
                    q::Filter::must([q::Condition::matches("tag", tag.to_string())]),
                    &ids,
                );
            }
            p.search(
                query(name, vec![1., 0.]).build(),
                sorted(live.iter().map(|(id, _, x)| (*id, f64::from(*x))).collect()),
            );
            p.search(
                query(name, q::VectorInput::new_sparse([1, 1024], [1., 1.]))
                    .using("sparse")
                    .build(),
                sorted(
                    live.iter()
                        .map(|(id, _, x)| (*id, f64::from(*x) + 1.))
                        .collect(),
                ),
            );
        }
        p.drop_collection(other);
    }
}

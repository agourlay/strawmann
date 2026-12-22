//! A collection small enough to check whole, taken through every way a graph
//! goes stale: vacuums, extensions, drained tails, a full reservation and
//! codes that must follow an overwrite. `ef` covers every row, so a search
//! that misses one found it unreachable. The simulator audits the graph and
//! the codes themselves after each step (`src/sim/checks.zig`).
use super::*;
use q::Distance;

/// `Engine.default_capacity` in the simulator.
const CAPACITY: u64 = 64;

fn config(distance: Distance) -> q::CreateCollection {
    let mut c = create(NAME, q::VectorParamsBuilder::new(2, distance).build());
    c.hnsw_config = Some(
        q::HnswConfigDiffBuilder::default()
            .m(4)
            .ef_construct(32)
            .full_scan_threshold(0)
            .build(),
    );
    c.optimizers_config = Some(
        q::OptimizersConfigDiffBuilder::default()
            .deleted_threshold(0.0)
            .vacuum_min_vector_number(4)
            .build(),
    );
    c
}

struct Rows<'a> {
    plan: &'a mut Plan,
    live: Vec<(u64, [f32; 2])>,
}

impl Rows<'_> {
    /// Spread over a plane, so that a node's links lead in every direction.
    fn upsert(&mut self, ids: impl IntoIterator<Item = u64>, shift: f32) {
        let rows: Vec<_> = ids
            .into_iter()
            .map(|id| (id, [(id * 37 % 61) as f32 + shift, (id * 23 % 59) as f32]))
            .collect();
        self.live.retain(|(id, _)| rows.iter().all(|r| r.0 != *id));
        self.live.extend(&rows);
        let points = rows.into_iter().map(|(id, v)| dense(id, v)).collect();
        self.plan.write(NAME, points);
    }
    fn delete(&mut self, ids: impl IntoIterator<Item = u64>) {
        let ids: Vec<_> = ids.into_iter().collect();
        self.live.retain(|(id, _)| !ids.contains(id));
        self.plan.delete_all(ids);
    }
    /// One request, so that no drain runs between the two.
    fn write_and_delete(&mut self, id: u64) {
        use q::points_update_operation::{DeletePoints, Operation, PointStructList};
        let operations = [
            Operation::Upsert(PointStructList {
                points: vec![dense(id, [1., 1.])],
                ..Default::default()
            }),
            Operation::DeletePoints(DeletePoints {
                points: Some(vec![q::PointId::from(id)].into()),
                ..Default::default()
            }),
        ];
        let request = q::UpdateBatchPoints {
            collection_name: NAME.into(),
            operations: operations
                .map(|op| q::PointsUpdateOperation {
                    operation: Some(op),
                })
                .into(),
            wait: Some(true),
            ..Default::default()
        };
        let bytes = Shape::Batch.encode(request);
        self.plan.add("update_batch", bytes, |bytes| {
            let done = q::UpdateBatchResponse::decode(bytes)?.result;
            ensure!(
                done.len() == 2 && done.iter().all(rpc::completed),
                "incomplete batch {done:?}"
            );
            Ok(())
        });
    }
    /// Three searches: the first starts the build or the drain that is due,
    /// which may publish before or after it, and a drain can leave a vacuum
    /// for the second to start.
    fn settle(&mut self) {
        self.settle_revived(&[]);
    }
    /// `revived` points had no tail to join. They are missing until the
    /// rebuild they make due (docs/decisions.md), which the first search starts.
    fn settle_revived(&mut self, revived: &'static [u64]) {
        for (at, late) in [
            ([0.25, 0.5], revived),
            ([30.25, 29.5], &[]),
            ([60.25, 1.5], &[]),
        ] {
            let mut scores: Scores = self
                .live
                .iter()
                .map(|(id, v)| {
                    let [x, y] = [0, 1].map(|i| f64::from(v[i] - at[i]));
                    (*id, x.hypot(y))
                })
                .collect();
            scores.sort_by(|a, b| a.1.total_cmp(&b.1));
            let request = query(NAME, at.to_vec())
                .limit(CAPACITY)
                .params(q::SearchParamsBuilder::default().hnsw_ef(CAPACITY))
                .build();
            self.plan
                .add("query", request.encode_to_vec(), move |bytes| {
                    let hits = q::QueryResponse::decode(bytes)?.result;
                    let found = |id| hits.iter().any(|h| h.id == Some(q::PointId::from(id)));
                    let mut expected = scores.clone();
                    expected.retain(|(id, _)| !late.contains(id) || found(*id));
                    ranked(&hits, &expected)
                });
        }
    }
}

pub(super) fn vacuum(p: &mut Plan) {
    p.create(config(Distance::Euclid));
    let mut r = Rows {
        plan: p,
        live: Vec::new(),
    };
    r.upsert(1..=32, 0.0);
    r.settle();
    // More dead points than a node has links: relinked, they would fill one.
    r.delete(1..=12);
    r.settle();
    // Enough appends at once for a build, with nothing overwritten: it
    // extends the vacuumed graph.
    r.upsert(33..=40, 0.0);
    r.settle();
    // The write starts a drain, which links a point already deleted.
    r.write_and_delete(41);
    r.settle();
    // A vacuumed point rejoins through the tail.
    r.upsert([1, 2], 0.5);
    r.settle();
    // Offsets are 41 and 2 moves: fill the reservation, vacuum once more and
    // revive points where no tail is left to take them.
    r.upsert(42..=62, 0.0);
    r.settle();
    r.delete([20, 45, 62]);
    r.settle();
    r.upsert([45], 0.5);
    r.settle_revived(&[45]);
    r.upsert([20, 62], 0.0);
    r.delete([20]);
    r.settle_revived(&[62]);
}

/// uint8 storage truncates what the client sent, and the codes of an
/// overwritten row must come from what is stored.
pub(super) fn codes(p: &mut Plan) {
    let mut c = config(Distance::Dot);
    let mut params = params(2);
    params.datatype = Some(q::Datatype::Uint8 as i32);
    let mut vectors = q::VectorsConfigBuilder::default();
    vectors.add_named_vector_params("main", params);
    c.vectors_config = Some(vectors.into());
    c.quantization_config = Some(q::QuantizationConfig {
        quantization: Some(q::quantization_config::Quantization::Scalar(
            q::ScalarQuantization {
                r#type: q::QuantizationType::Int8 as i32,
                ..Default::default()
            },
        )),
    });
    p.create(c);
    let mut request = query(NAME, vec![1., 0.]).limit(CAPACITY).build();
    request.params = Some(q::SearchParams {
        hnsw_ef: Some(CAPACITY),
        quantization: Some(q::QuantizationSearchParams {
            ignore: Some(false),
            rescore: Some(true),
            oversampling: None,
        }),
        ..Default::default()
    });
    let mut stored: Scores = (1..=16).map(|id| (id, id as f64)).collect();
    let sent = |id: u64, x: f64| dense(id, [x as f32 + 0.75, 1.75]);
    p.write(NAME, stored.iter().map(|&(id, x)| sent(id, x)).collect());
    for overwritten in [None, Some(3), Some(16)] {
        if let Some(id) = overwritten {
            let x = &mut stored.iter_mut().find(|r| r.0 == id).unwrap().1;
            *x += 4.;
            p.write(NAME, vec![sent(id, *x)]);
        }
        for _ in 0..2 {
            p.search(request.clone(), sorted(stored.clone()));
        }
    }
}

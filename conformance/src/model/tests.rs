use super::state::{Change, Mode, Op, Payload, Predicate, Row, Search, Space, State, Target};
use super::{generate, reduce, trace::Trace};
use std::path::Path;

fn corpus(name: &str) -> Trace {
    Trace::load(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("model-corpus")
            .join(name),
    )
    .unwrap()
}

#[test]
fn generation_is_repeatable_and_round_trips_without_rng_state() {
    for seed in 0..14 {
        let trace = generate::trace(seed, 200, false);
        assert!(trace.valid());
        assert!(matches!(&trace.ops[64], Op::Rebuild { .. }));
        assert!(super::coverage::summarize(&trace).rebuild_probes > 0);
        let json = serde_json::to_string(&trace).unwrap();
        assert_eq!(
            json,
            serde_json::to_string(&generate::trace(seed, 200, false)).unwrap()
        );
        assert_eq!(trace, serde_json::from_str(&json).unwrap());
    }
}

#[test]
fn malformed_or_impossible_traces_are_refused() {
    let mut trace = corpus("vector-reuse.json");
    trace.ops.remove(0);
    assert!(!trace.valid());
    trace.ops = vec![Op::Select {
        filter: Predicate::MissingTag,
        page: 0,
    }];
    assert!(!trace.valid());
    trace.ops.clear();
    assert!(!trace.valid());
    assert!(serde_json::from_str::<Op>(r#"{"op":"index","enabled":false,"extra":true}"#).is_err());
}

#[test]
fn conditions_read_the_old_row_and_do_not_gate_inserts() {
    let mut model = State::default();
    let row = |id, rank| Row {
        id,
        payload: Payload {
            rank: Some(rank),
            ..Payload::default()
        },
        vectors: Default::default(),
    };
    model.apply(&Op::Write {
        mode: Mode::Upsert,
        rows: vec![row(0, 0), row(1, 1)],
    });
    model.apply(&Op::Write {
        mode: Mode::If(Predicate::AtLeast(1)),
        rows: vec![row(0, 8), row(1, 9), row(2, 0)],
    });
    assert_eq!(model.rows[&0], row(0, 0));
    assert_eq!(model.rows[&1], row(1, 9));
    assert_eq!(model.rows[&2], row(2, 0));
    model.apply(&Op::Modify {
        target: Target::Filter(Predicate::AtLeast(1)),
        change: Change::Delete,
    });
    assert_eq!(model.rows.keys().copied().collect::<Vec<_>>(), [0, 2]);
}

#[test]
fn reuse_does_not_restore_stale_vectors() {
    let trace = corpus("vector-reuse.json");
    let mut model = State::default();
    for op in &trace.ops {
        model.apply(op);
        if matches!(op, Op::Select { .. }) {
            assert_eq!(model.rows[&1].vectors.len(), 1);
            assert_eq!(
                model.rows[&1].vectors[&Space::Main],
                super::state::Vector::Dense([2, 1, 0])
            );
            assert_eq!(model.rows[&1].payload.rank, Some(2));
        }
    }
    assert_eq!(
        model.rows[&1].vectors[&Space::Aux],
        super::state::Vector::Dense([-1, 0, 1])
    );
}

#[tokio::test]
async fn reduction_preserves_trigger_and_dependencies() {
    let trace = corpus("vector-reuse.json");
    let reduced = reduce::shrink(&trace, 64, async |trial: &Trace| {
        assert!(trial.valid());
        assert_eq!(trial.ops.last(), trace.ops.last());
        Ok(trial.ops.iter().any(|op| matches!(op, Op::Vector { .. })))
    })
    .await
    .unwrap();
    assert!(matches!(
        reduced.ops.as_slice(),
        [
            Op::Aux { enabled: true },
            Op::Batch { .. },
            Op::Vector { .. },
            Op::Search(_)
        ]
    ));
}

#[tokio::test]
async fn reduction_drops_every_kind_of_read_at_once() {
    // Three estimates of the failure, then the first candidate, which must already
    // hold no observation.
    let mut trace = corpus("vector-reuse.json");
    let trigger = trace.ops.pop().unwrap();
    let Op::Search(search) = &trigger else {
        panic!()
    };
    trace.ops.push(Op::Approximate(Search {
        offset: 0,
        ..search.clone()
    }));
    trace.ops.push(trigger);
    assert!(trace.valid());
    let mut first = None;
    let mut calls = 0;
    reduce::shrink(&trace, 64, async |trial: &Trace| {
        calls += 1;
        if calls == 4 {
            first = Some(trial.clone());
        }
        Ok(true)
    })
    .await
    .unwrap();
    let first = first.unwrap();
    assert!(
        !first.ops.iter().any(|op| matches!(op, Op::Approximate(_))),
        "{first:?}"
    );
}

#[tokio::test]
async fn reduction_of_a_race_retries_each_candidate() {
    // The cause (the vector edit) reproduces two times in three, as a race
    // with Qdrant's optimizer does. One trial per candidate would drop it.
    let trace = corpus("vector-reuse.json");
    let mut calls = 0u32;
    let reduced = reduce::shrink(&trace, 64, async |trial: &Trace| {
        calls += 1;
        Ok(!calls.is_multiple_of(3) && trial.ops.iter().any(|op| matches!(op, Op::Vector { .. })))
    })
    .await
    .unwrap();
    assert!(calls <= 64);
    assert!(matches!(
        reduced.ops.as_slice(),
        [
            Op::Aux { enabled: true },
            Op::Batch { .. },
            Op::Vector { .. },
            Op::Search(_)
        ]
    ));
    assert_eq!(
        (reduce::retries(3), reduce::retries(2), reduce::retries(1)),
        (1, 3, 6)
    );
}

#[tokio::test]
async fn reduction_drops_the_writes_of_a_race_that_do_not_matter() {
    let mut trace = super::races::trace(0, false);
    trace.ops.truncate(7);
    let Some(Op::Race(race)) = trace.ops.last() else {
        panic!("{:?}", trace.ops.last())
    };
    let cause = race.clients[1][3].clone();
    let keeps = |trial: &Trace| matches!(trial.ops.last(), Some(Op::Race(race)) if race.clients[1].contains(&cause));
    let reduced = reduce::shrink(&trace, 64, async |trial: &Trace| {
        assert!(trial.valid());
        Ok(keeps(trial))
    })
    .await
    .unwrap();
    let Some(Op::Race(race)) = reduced.ops.last() else {
        panic!()
    };
    assert!(keeps(&reduced));
    assert!(race.clients.iter().all(|c| c.len() == 1), "{race:?}");
}

#[tokio::test]
async fn reduction_respects_budget_and_refuses_a_flaky_failure() {
    let trace = corpus("rejected-write.json");
    let mut runs = 0;
    // Three trials measure the failure, one tries a candidate, one confirms.
    let result = reduce::shrink(&trace, 5, async |_: &Trace| {
        runs += 1;
        Ok(true)
    })
    .await
    .unwrap();
    assert_eq!(runs, 5);
    assert_eq!(result.ops.len(), 1);
    let flaky = reduce::shrink(&trace, 12, async |_: &Trace| Ok(false))
        .await
        .unwrap();
    assert_eq!(flaky, trace);
}

#[test]
fn fixed_histories_reach_the_intended_branches() {
    let stats = |name| super::coverage::summarize(&corpus(name));
    assert_eq!(stats("stale-index.json").resurrected, 1);
    assert_eq!(stats("conditional-mixed.json").skipped_rows, 3);
    assert_eq!(stats("rejected-batch.json").rejection_checks, 1);
    assert!(!corpus("rejected-batch.json").portable());
    let seeds = 0..u64::from(super::DEFAULT_SEEDS);
    let trace = |seed, portable| generate::trace(seed, super::DEFAULT_STEPS, portable);
    assert!(seeds.clone().any(|seed| !trace(seed, false).portable()));
    assert!(seeds.clone().all(|seed| trace(seed, true).portable()));
    assert_eq!(stats("nested-offers.json").filter_hits, 2);
    assert_eq!(stats("cursor-tie.json").filter_hits, 4);
    for name in [
        "rejected-batch.json",
        "conditional-mixed.json",
        "stale-index.json",
        "cursor-tie.json",
        "sparse-overlap.json",
        "nested-offers.json",
        "maxsim.json",
        "query-window.json",
        "facet-transitions.json",
        "mixed-query-batch.json",
        "vectorless-transition.json",
        "batch-vector-lifecycle.json",
        "ordered-batch.json",
        "rerank.json",
        "facet-clear-rebuild.json",
        "facet-last-value.json",
        "sparse-page.json",
        "sparse-replacement.json",
        "sparse-filtered-replacement.json",
        "float16-by-id-cosine.json",
    ] {
        let t = corpus(name);
        assert!(t.ops.len() <= 12);
        let mut state = t.initial();
        for op in &t.ops {
            state.apply(op);
            assert!(state.rows.len() <= 4);
        }
    }
}

#[test]
fn vector_shapes_and_search_scores() {
    use super::state::{Layout, Metric, Vector};
    let mut trace = corpus("sparse-overlap.json");
    trace.layout = Layout::Dense;
    assert!(!trace.valid());
    trace.layout = Layout::Hybrid;
    let Op::Search(search) = &mut trace.ops[1] else {
        panic!()
    };
    search.query = super::state::Input::Vector(Vector::Sparse {
        indices: [3, 3],
        values: [1, 1],
    });
    assert!(!trace.valid());
    let sparse = |indices, values| Vector::Sparse { indices, values };
    let q = sparse([1, 100], [2, 1]);
    assert_eq!(q.score(sparse([1, 100], [1, -2]), Metric::Dot), Some(0.));
    assert_eq!(q.score(sparse([2, 101], [1, -2]), Metric::Dot), None);
    let query = Vector::Multi([[1, 0, 0], [0, 1, 0]]);
    let stored = Vector::Multi([[2, 3, 0], [-1, -1, 0]]);
    assert_eq!(query.score(stored, Metric::Dot), Some(5.));
    assert_eq!(stored.score(query, Metric::Dot), Some(2.));
    let dense = Vector::Dense([3, 4, 0]);
    assert_eq!(
        dense.score(Vector::Dense([0, 0, 0]), Metric::Cosine),
        Some(0.)
    );
    assert_eq!(
        dense.score(Vector::Dense([1, 0, 0]), Metric::Cosine),
        Some(0.6)
    );
}

#[test]
fn reduction_distinguishes_target_operation_phase_and_invariant() {
    use super::failure::{Failure, Phase, Violation};
    let op = Op::Index { enabled: true };
    let classify = |op: &Op, stage: Phase, field: &'static str, target: &'static str, slot: u8| {
        let e = anyhow::anyhow!("slot {slot}")
            .context(Violation(field))
            .context(stage);
        Failure::new(target, 0, op, &e).class
    };
    let original = classify(&op, Phase::PostWrite, "rank", "local", 0);
    assert_eq!(
        original,
        classify(&op, Phase::PostWrite, "rank", "local", 3)
    );
    assert_ne!(original, classify(&op, Phase::PostWrite, "tag", "local", 0));
    assert_ne!(original, classify(&op, Phase::Mutation, "rank", "local", 0));
    assert_ne!(
        original,
        classify(&op, Phase::PostWrite, "rank", "reference", 0)
    );
    assert_ne!(
        original,
        classify(
            &Op::Aux { enabled: true },
            Phase::PostWrite,
            "rank",
            "local",
            0
        )
    );
}

#[test]
fn a_refused_request_is_classified_by_its_code() {
    use super::failure::{Failure, Phase};
    let failure = |status| {
        let refused = qdrant_client::QdrantError::ResponseError { status };
        let e = anyhow::Error::new(refused).context(Phase::QueryBatch);
        Failure::new("qdrant", 0, &Op::Optimize, &e)
    };
    let first = failure(tonic::Status::internal("shard 1 of model_ab failed"));
    let second = failure(tonic::Status::internal("shard 2 of model_cd failed"));
    assert_eq!(first.class, second.class);
    assert_eq!(first.violation().as_deref(), Some("rpc Internal"));
    assert_ne!(first.class, failure(tonic::Status::aborted("x")).class);
}

#[test]
fn reduction_preserves_checkpoint_side_probe_and_nested_phase() {
    use super::failure::{Checkpoint, Failure, Phase, Violation};
    let trace = corpus("aux-recreation.json");
    let op = trace.ops.last().unwrap();
    let classify = |checkpoint, phase, field| {
        let e = anyhow::anyhow!("bad response")
            .context(Violation(field))
            .context(phase)
            .context(checkpoint);
        Failure::new("local", 0, op, &e).class
    };
    let side = Checkpoint::Rebuilt(2);
    let slot = Phase::BatchItem(1);
    let original = classify(side, slot, "query score");
    assert_ne!(original, classify(side, Phase::BatchItem(2), "query score"));
    assert_ne!(
        original,
        classify(Checkpoint::Incremental(2), slot, "query score")
    );
    assert_ne!(
        original,
        classify(Checkpoint::Rebuilt(1), slot, "query score")
    );
    assert_ne!(original, classify(side, slot, "query length"));
}

#[tokio::test]
async fn reduced_failure_must_repeat_before_promotion() {
    let trace = corpus("rejected-write.json");
    let mut attempts = 0;
    let result = reduce::shrink(&trace, 5, async |_: &Trace| {
        attempts += 1;
        Ok(attempts <= 4)
    })
    .await
    .unwrap();
    assert_eq!(attempts, 5);
    assert_eq!(result, trace);
}

#[test]
fn default_campaign_exercises_each_profile_and_observation() {
    use super::state::{Layout, Metric, Storage};
    let mut profiles = Vec::new();
    let mut stats = Vec::new();
    for seed in 0..u64::from(super::DEFAULT_SEEDS) {
        let t = generate::trace(seed, super::DEFAULT_STEPS, false);
        assert!(t.valid());
        assert_eq!(t.ops.len(), super::DEFAULT_STEPS as usize);
        assert_eq!(t.graph, matches!(seed, 1 | 4));
        profiles.push((t.layout, t.metric, t.storage));
        stats.push(super::coverage::summarize(&t));
    }
    assert_eq!(
        profiles,
        [
            (Layout::Dense, Metric::Dot, Storage::Float32),
            (Layout::Dense, Metric::Manhattan, Storage::Float16),
            (Layout::Dense, Metric::Euclid, Storage::Uint8),
            (Layout::Dense, Metric::Cosine, Storage::Scalar),
            (Layout::Hybrid, Metric::Dot, Storage::Binary),
            (Layout::Multi, Metric::Dot, Storage::Float32),
            (Layout::Vectorless, Metric::Dot, Storage::Float32),
        ]
    );
    // Every typed field, with and without its index.
    let typed: std::collections::BTreeSet<_> = stats.iter().flat_map(|c| &c.typed).collect();
    assert_eq!(
        typed.len(),
        2 * super::fields::Field::ALL.len(),
        "{typed:?}"
    );
    assert!(stats.iter().map(|c| c.two_part_hits).sum::<usize>() > 7);
    assert!(stats.iter().map(|c| c.element_filters).sum::<usize>() > 2);
    assert!(stats.iter().any(|c| c.split_ties > 0));
    assert!(stats.iter().any(|c| c.dependent_batches > 0));
    assert!(stats.iter().any(|c| c.batch_errors > 0));
    assert!(
        stats
            .iter()
            .any(|c| c.reranked_hits > 0 && c.excluded_candidates > 0)
    );
    assert!(stats.iter().any(|c| c.peak_rows > 32));
    assert!(stats.iter().any(|c| c.default_groups > 0));
    assert!(stats.iter().any(|c| c.formula_hits > 0));
    assert!(stats.iter().any(|c| c.recommended > 0));
    assert!(stats.iter().all(|c| c.raw_requests > 0));
    assert!(stats.iter().any(|c| c.peak_rows <= 16));
    assert!(stats.iter().all(|c| c.compound_filters > 0));
    assert!(stats.iter().any(|c| c.nonempty_facets > 0));
    assert!(stats.iter().any(|c| c.text_hits > 0));
    assert!(stats.iter().any(|c| c.by_id > 0 && c.paged_hits > 0));
    assert!(
        stats
            .iter()
            .any(|c| c.threshold_queries > 0 && c.batched_queries > 0)
    );
    assert!(
        stats
            .iter()
            .any(|c| c.skipped_rows > 0 && c.resurrected > 0 && c.rejection_checks > 0)
    );
}

#[test]
fn nested_conditions_distinguish_absent_fields_and_validate_all_branches() {
    let trace = corpus("facet-transitions.json");
    let mut state = trace.initial();
    state.apply(&trace.ops[0]);
    let except = Predicate::Except(vec!["red".into()]);
    assert!(!except.matches(&state.rows[&3], &state.field_indexes));
    let not_red = Predicate::Not(Box::new(Predicate::Tag("red".into())));
    assert!(not_red.matches(&state.rows[&3], &state.field_indexes));
    let select = |minimum, space| Op::Select {
        filter: Predicate::MinShould {
            minimum,
            conditions: vec![
                Predicate::Ids(vec![0, 3]),
                Predicate::Not(Box::new(Predicate::Has(space))),
            ],
        },
        page: 1,
    };
    assert!(!state.valid(&select(0, Space::Main)));
    assert!(!state.valid(&select(3, Space::Main)));
    assert!(!state.valid(&select(1, Space::Aux)));
    assert!(state.valid(&select(2, Space::Main)));
    state.apply(&trace.ops[4]);
    assert_eq!(state.rows[&0].payload.tag.as_deref(), Some("red"));
    for key in [1, 2, 3] {
        assert_eq!(state.rows[&key].payload.tag.as_deref(), Some("blue"));
    }
}

#[test]
fn reads_require_live_vector_and_index_dependencies_even_inside_batches() {
    let mut t = corpus("mixed-query-batch.json");
    t.ops.swap(2, 3);
    assert!(!t.valid());
    let mut t = corpus("query-window.json");
    let Op::Write { rows, .. } = &mut t.ops[0] else {
        panic!()
    };
    rows[1].vectors.clear();
    t.ops.remove(1);
    assert!(!t.valid());
    let mut t = corpus("facet-transitions.json");
    t.ops.remove(1);
    assert!(!t.valid());
    let mut t = corpus("vectorless-transition.json");
    t.ops.swap(4, 5);
    assert!(!t.valid());
}

#[test]
fn score_windows_exclude_source_and_apply_strict_metric_thresholds() {
    use super::state::Metric;
    let trace = corpus("query-window.json");
    let mut state = trace.initial();
    state.apply(&trace.ops[0]);
    let Op::Search(search) = &trace.ops[1] else {
        panic!()
    };
    assert_eq!(search.scores(&state, Metric::Euclid), [(2, 3.0), (3, 3.0)]);
    let trace = corpus("sparse-page.json");
    let mut state = trace.initial();
    for op in &trace.ops[..3] {
        state.apply(op);
    }
    let Op::Search(search) = &trace.ops[3] else {
        panic!()
    };
    assert_eq!(search.scores(&state, Metric::Dot), [(5, -2.0), (9, 2.0)]);
    let trace = corpus("mixed-query-batch.json");
    let mut state = trace.initial();
    for op in &trace.ops[..2] {
        state.apply(op);
    }
    let Op::QueryBatch { searches, .. } = &trace.ops[2] else {
        panic!()
    };
    assert_eq!(searches[0].scores(&state, Metric::Dot), [(1, 6.0)]);
    assert_eq!(searches[1].scores(&state, Metric::Dot), [(1, -2.0)]);
}

#[tokio::test]
async fn reduction_removes_irrelevant_rows_without_changing_trigger_or_capacity() {
    let mut trace = generate::trace(0, 1, false);
    trace.ops.push(Op::Select {
        filter: Predicate::Ids(vec![202]),
        page: 1,
    });
    let mut trials = 0;
    let reduced = reduce::shrink(&trace, 32, async |t: &Trace| {
        trials += 1;
        assert!(t.valid());
        assert_eq!(trace.capacity, t.capacity);
        assert_eq!(t.ops.last(), trace.ops.last());
        Ok(matches!(&t.ops[0], Op::Write { rows, .. } if rows.iter().any(|r| r.id == 202)))
    })
    .await
    .unwrap();
    assert!(trials <= 32);
    assert_eq!(reduced.write_rows(), 1);
    assert_eq!(trace.write_rows(), 40);
}

#[test]
fn rebuild_replay_only_accepts_bounded_valid_reads() {
    let state = State::default();
    let read = Op::Select {
        filter: Predicate::MissingTag,
        page: 1,
    };
    let checkpoint = |probes| Op::Rebuild { probes };
    assert!(state.valid(&checkpoint(vec![read.clone(); 8])));
    assert!(!state.valid(&checkpoint(vec![])));
    assert!(!state.valid(&checkpoint(vec![read.clone(); 9])));
    assert!(!state.valid(&checkpoint(vec![Op::Index { enabled: true }])));
    assert!(!state.valid(&checkpoint(vec![Op::Select {
        filter: Predicate::MissingTag,
        page: 0
    }])));
    assert!(!state.valid(&checkpoint(vec![checkpoint(vec![read])])));
}

#[test]
fn filters_inside_a_batch_see_prior_writes_and_preexisting_matches() {
    let trace = corpus("ordered-batch.json");
    let mut state = trace.initial();
    for op in &trace.ops[..5] {
        state.apply(op);
    }
    // Slot 1 was written then marked, slot 4 matched the rank filter and
    // slot 2 already had the marker before the batch.
    for id in [1, 2, 4] {
        assert_eq!(state.rows[&id].payload.tag.as_deref(), Some("red"));
        assert_eq!(state.rows[&id].payload.rank, None);
    }
    let Op::Order(order) = &trace.ops[5] else {
        panic!()
    };
    assert_eq!(order.expected(&state), [(3, -1)]);
    let stats = super::coverage::summarize(&trace);
    assert_eq!(stats.split_ties, 2);
    assert_eq!(stats.ordered_rows, 5);
}

#[test]
fn reranking_loses_ineligible_hits_and_refuses_ambiguous_cutoffs() {
    use super::state::{Space, Vector};
    let mut trace = corpus("rerank.json");
    let mut state = trace.initial();
    state.apply(&trace.ops[0]);
    let Op::Rerank { prefetch, rescore } = &trace.ops[1] else {
        panic!()
    };
    assert_eq!(
        prefetch.reranked(&state, trace.metric, rescore),
        [(1, 1.), (2, 5.)]
    );
    state.apply(&trace.ops[2]);
    assert_eq!(prefetch.reranked(&state, trace.metric, rescore), [(1, 1.)]);
    let Op::Write { rows, .. } = &mut trace.ops[0] else {
        panic!()
    };
    rows[2].vectors.insert(
        Space::Sparse,
        Vector::Sparse {
            indices: [1, 2],
            values: [3, 1],
        },
    );
    assert!(
        !trace.valid(),
        "a tie spanning the cutoff has no unique candidate set"
    );
}

#[test]
fn batch_reduction_preserves_the_error_category_and_slot() {
    let mut trace = corpus("batch-vector-lifecycle.json");
    trace.ops.truncate(3);
    let Op::QueryBatch {
        missing: Some(m), ..
    } = &mut trace.ops[2]
    else {
        panic!()
    };
    m.slot = 3;
    assert!(!trace.valid());
    let mut trace = corpus("batch-vector-lifecycle.json");
    trace.ops.truncate(3);
    trace.ops.remove(1);
    assert!(!trace.valid(), "the vector exists");
    let Op::Write { rows, .. } = &mut trace.ops[0] else {
        panic!()
    };
    rows.remove(0);
    assert!(
        !trace.valid(),
        "a missing point cannot stand in for a missing vector"
    );
}

#[test]
fn longer_histories_keep_rebuilding_through_index_transitions() {
    for seed in 0..14 {
        let trace = generate::trace(seed, 350, false);
        assert!(trace.valid());
        assert_eq!(
            trace
                .ops
                .iter()
                .filter(|op| matches!(op, Op::Rebuild { .. }))
                .count(),
            3
        );
    }
}

#[test]
fn schedules_round_trip_and_explore_distinct_interleavings() {
    use super::simulation;
    let mut orders = std::collections::BTreeSet::new();
    let mut outcomes = std::collections::BTreeSet::new();
    for seed in 0..64 {
        let trace = simulation::trace(seed);
        assert!(trace.valid());
        let json = serde_json::to_vec(&trace).unwrap();
        assert_eq!(json, serde_json::to_vec(&simulation::trace(seed)).unwrap());
        let loaded: Trace = serde_json::from_slice(&json).unwrap();
        assert_eq!(loaded, trace);
        let mut state = loaded.initial();
        let mut order = Vec::new();
        for op in &loaded.ops {
            if let Op::Dispatch(event) = op {
                order.push(event.client);
            }
            state.apply(op);
        }
        orders.insert(order);
        outcomes.insert(
            state
                .rows
                .values()
                .map(|r| (r.id, r.payload.rank))
                .collect::<Vec<_>>(),
        );
        let counts = super::coverage::summarize(&loaded);
        assert_eq!(
            (counts.dropped_requests, counts.lost_replies, counts.retries),
            (2, 2, 4)
        );
    }
    assert!(orders.len() >= 16);
    assert!(outcomes.len() >= 3);
}

#[test]
fn retry_rechecks_filtered_delete_after_a_peer_insert() {
    let trace = corpus("retry-delete.json");
    let mut state = trace.initial();
    let mut observed = vec![];
    for op in &trace.ops {
        state.apply(op);
        observed.push(state.rows.get(&1).map(|row| row.vectors[&Space::Main]));
    }
    use super::state::Vector::Dense;
    assert_eq!(
        observed,
        [
            None,
            None,
            Some(Dense([2, 0, 0])),
            None,
            Some(Dense([1, 0, 0])),
            None,
            None
        ]
    );
    let counts = super::coverage::summarize(&trace);
    assert_eq!(counts.filter_hits, 2);
    assert_eq!(counts.resurrected, 1);
    assert_eq!(trace.write_rows(), 2);
}

#[test]
fn reject_invalid_schedules_but_allow_incomplete_failure_prefixes() {
    use super::state::{Client, Delivery, Dispatch};
    let original = corpus("retry-delete.json");
    for len in 1..=original.ops.len() {
        let mut prefix = original.clone();
        prefix.ops.truncate(len);
        assert!(prefix.valid());
    }
    let reject = |i: usize, edit: fn(&mut Dispatch)| {
        let mut trace = original.clone();
        let Op::Dispatch(event) = &mut trace.ops[i] else {
            panic!()
        };
        edit(event);
        assert!(!trace.valid(), "accepted invalid event at {i}");
    };
    reject(2, |e| e.tick = 0);
    reject(3, |e| e.request = 1);
    reject(4, |e| e.client = Client::Right);
    reject(4, |e| e.request = 2);
    reject(4, |e| e.delivery = Delivery::Deliver);
    reject(4, |e| {
        *e.action = Op::Modify {
            target: Target::Id(1),
            change: Change::Delete,
        }
    });
    reject(2, |e| *e.action = Op::Index { enabled: false });
    reject(2, |e| *e.action = Op::Dispatch(e.clone()));
    let mut orphan = original;
    orphan.ops.remove(1);
    assert!(!orphan.valid());
}

#[tokio::test]
async fn reduction_keeps_the_timeout_that_caused_a_retry() {
    let mut trace = corpus("retry-delete.json");
    trace.ops.truncate(6);
    let reduced = reduce::shrink(&trace, 64, async |trial: &Trace| {
        assert!(trial.valid());
        Ok(true)
    })
    .await
    .unwrap();
    assert_eq!(reduced.ops, [trace.ops[3].clone(), trace.ops[5].clone()]);
}

#[test]
fn offline_schedule_requires_a_seed_and_excludes_live_modes() {
    use clap::Parser;
    let parse = |args: &[&str]| {
        crate::Cli::try_parse_from(
            ["conformance", "model"]
                .into_iter()
                .chain(args.iter().copied()),
        )
    };
    assert!(parse(&["--simulate", "0", "--print-trace"]).is_ok());
    assert!(parse(&["--print-trace"]).is_err());
    for flag in [
        "--seed",
        "--steps",
        "--seeds",
        "--replay",
        "--qdrant",
        "--qdrant-binary",
    ] {
        assert!(parse(&["--simulate", "0", "--print-trace", flag, "1"]).is_err());
    }
    assert!(parse(&["--simulate", "0", "--scenario", "all"]).is_err());
}

fn model_args(args: &[&str]) -> super::Args {
    use clap::Parser;
    let argv = ["conformance", "model"]
        .into_iter()
        .chain(args.iter().copied());
    let crate::Command::Model(args) = crate::Cli::try_parse_from(argv).unwrap().command else {
        unreachable!()
    };
    args
}

#[test]
fn the_replay_command_names_the_reference_that_failed() {
    use super::runner::Target;
    let file = Path::new("t.json");
    let owned = model_args(&["--qdrant-binary", "/opt/qdrant"]);
    let url = Target::Reference("http://127.0.0.1:1");
    let command = owned.replay_command(&url, file);
    assert!(
        command.contains("--qdrant-binary \"/opt/qdrant\" "),
        "{command}"
    );
    // The private server's port dies with the run.
    assert!(!command.contains("http://"), "{command}");
    let external = model_args(&["--qdrant", "http://127.0.0.1:1"]);
    let command = external.replay_command(&url, file);
    assert!(
        command.contains("--qdrant http://127.0.0.1:1 "),
        "{command}"
    );
    let local = owned.replay_command(&Target::Local(Path::new("s")), file);
    assert!(!local.contains("qdrant"), "{local}");
}

#[test]
fn a_file_that_cannot_be_loaded_is_named() {
    let missing = Path::new("no-such-trace.json");
    let error = format!("{:#}", Trace::load(missing).unwrap_err());
    assert!(error.contains("no-such-trace.json"), "{error}");
    let wrong = Path::new(env!("CARGO_MANIFEST_DIR")).join("model-divergences.json");
    let error = format!("{:#}", Trace::load(&wrong).unwrap_err());
    assert!(error.contains("model-divergences.json"), "{error}");
}

#[test]
fn an_existing_schedule_file_is_refused_before_simulating() {
    let taken = concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml");
    // The simulator does not exist, so reaching it would be another error.
    let args = model_args(&["--dss", "no-such-simulator", "--save-dss", taken]);
    let error = super::dss::run(&args, Path::new("no-such-simulator")).unwrap_err();
    assert!(error.to_string().contains("already exists"), "{error:#}");
}

#[test]
fn budget_extends_fixed_seeds_until_deadline_or_first_mismatch() {
    use super::campaign::another_seed;
    use std::time::Duration;
    let at = Duration::from_secs;
    assert!(another_seed(6, 7, at(999), None, true));
    assert!(!another_seed(7, 7, at(0), None, false));
    assert!(another_seed(7, 7, at(539), Some(540), false));
    assert!(!another_seed(7, 7, at(540), Some(540), false));
    assert!(!another_seed(7, 7, at(10), Some(540), true));
    assert!(another_seed(3, 7, at(600), Some(540), true));
}

#[test]
fn storage_keeps_what_the_datatype_holds_and_scores_it() {
    use super::state::{Layout, Metric, Storage, Vector};
    let v = Vector::Dense([-3, 0, 4]);
    assert_eq!(Storage::Uint8.kept(v), Vector::Dense([0, 0, 4]));
    assert_eq!(
        Storage::Uint8.kept(Vector::Multi([[-1, 2, 3], [4, -4, 0]])),
        Vector::Multi([[0, 2, 3], [4, 0, 0]])
    );
    for storage in [
        Storage::Float32,
        Storage::Float16,
        Storage::Scalar,
        Storage::Binary,
        Storage::Turbo,
    ] {
        assert_eq!(storage.kept(v), v);
    }
    // Float16 rounds the cosine unit vector: 1/3 is not a float16.
    let third = Storage::Float16.components(Metric::Cosine, [1, 2, 2]);
    assert_eq!(third[0], half::f16::from_f32(1.0 / 3.0).to_f32());
    assert_ne!(third[0], 1.0 / 3.0);
    // Small integers are exact, so only cosine changes the score.
    let (a, b) = (Vector::Dense([1, 2, 2]), Vector::Dense([2, 1, 2]));
    assert_eq!(Storage::Float16.score(a, false, b, Metric::Dot), Some(8.0));
    let cosine = Storage::Float16.score(a, false, b, Metric::Cosine).unwrap();
    assert!((cosine - 8.0 / 9.0).abs() < 1e-3);
    assert_ne!(
        Some(cosine),
        Storage::Float32.score(a, false, b, Metric::Cosine)
    );
    // A by-id query is the stored float16 row, normalised and rounded again
    // (seed 115: both engines return 0.9270165 for this pair).
    let (stored, query) = (Vector::Dense([-4, -4, -4]), Vector::Dense([-1, -3, -3]));
    assert_eq!(
        Storage::Float16.score(query, true, stored, Metric::Cosine),
        Some(0.9270165)
    );
    assert_eq!(
        Storage::Float16.score(query, false, stored, Metric::Cosine),
        Some(0.92708695)
    );

    // Every allowed pairing appears among 70 seeds; none breaks the stated
    // exclusions.
    let mut seen = std::collections::BTreeSet::new();
    for seed in 0..70 {
        let trace = generate::trace(seed, 1, false);
        let storage = generate::storage(seed, trace.layout, trace.metric);
        assert_eq!(trace.storage, storage);
        assert!(trace.layout != Layout::Vectorless || storage == Storage::Float32);
        assert!(trace.metric != Metric::Cosine || storage != Storage::Uint8);
        assert!(trace.layout != Layout::Multi || !storage.quantized());
        seen.insert(format!("{:?} {:?} {storage:?}", trace.layout, trace.metric));
    }
    // Three profiles keep all six storages, Manhattan loses TurboQuant, cosine
    // uint8, multivectors every quantization, and vectorless has only the default.
    assert_eq!(seen.len(), 3 * 6 + 5 + 5 + 3 + 1, "{seen:?}");
}

#[test]
fn generation_never_samples_an_empty_collection() {
    for seed in 0..400 {
        generate::trace(seed, 250, false);
    }
}

#[test]
fn quantize_rotates_float32_vectors_and_is_scheduled() {
    use super::state::{Layout, Metric, Op, State, Storage};
    let mut state = State {
        layout: Layout::Dense,
        ..State::default()
    };
    for expected in [
        Storage::Scalar,
        Storage::Binary,
        Storage::Turbo,
        Storage::Float32,
    ] {
        let op = Op::Quantize {
            storage: state.storage.requantized(Metric::Dot),
        };
        assert!(state.valid(&op));
        state.apply(&op);
        assert_eq!(state.storage, expected);
    }
    let turbo = Op::Quantize {
        storage: Storage::Turbo,
    };
    assert!(turbo.unambiguous(&state, Metric::Dot));
    assert!(!turbo.unambiguous(&state, Metric::Manhattan));
    assert_eq!(
        Storage::Binary.requantized(Metric::Manhattan),
        Storage::Float32
    );
    let to_scalar = Op::Quantize {
        storage: Storage::Scalar,
    };
    for (layout, storage) in [
        (Layout::Multi, Storage::Float32),
        (Layout::Vectorless, Storage::Float32),
        (Layout::Dense, Storage::Float16),
        (Layout::Dense, Storage::Uint8),
    ] {
        let state = State {
            layout,
            storage,
            ..State::default()
        };
        assert!(!state.valid(&to_scalar), "{layout:?} {storage:?}");
    }
    let quantized = (0..35)
        .map(|seed| generate::trace(seed, 128, false))
        .filter(|t| t.ops.iter().any(|op| matches!(op, Op::Quantize { .. })))
        .count();
    assert!(quantized >= 10, "{quantized} of 35 histories quantize");
}

#[test]
fn no_restart_after_deleting_a_vector_name_that_held_data() {
    use super::generate::Wal;
    use super::state::{Op, Space};
    let mut wal = Wal::default();
    wal.observe(&Op::Aux { enabled: true });
    wal.observe(&Op::Aux { enabled: false });
    assert!(wal.restartable(), "an empty vector name is safe to delete");
    let written = corpus("aux-recreation.json")
        .ops
        .into_iter()
        .find(|op| {
            matches!(op, Op::Write { rows, .. }
                if rows.iter().any(|r| r.vectors.contains_key(&Space::Aux)))
        })
        .expect("corpus writes aux");
    wal.observe(&written);
    assert!(wal.restartable());
    wal.observe(&Op::Aux { enabled: false });
    assert!(!wal.restartable());

    // Seeds 101 and 112 crashed on qdrant#11079; neither restarts after the
    // deletion now, while most histories still restart.
    for seed in [101, 112] {
        let ops = generate::trace(seed, 250, false).ops;
        let mut wal = Wal::default();
        for op in &ops {
            assert!(
                wal.restartable() || !matches!(op, Op::Restart),
                "seed {seed}"
            );
            wal.observe(op);
        }
    }
    let restarting = (0..35)
        .filter(|&seed| {
            generate::trace(seed, 250, false)
                .ops
                .iter()
                .any(|op| matches!(op, Op::Restart))
        })
        .count();
    assert!(restarting >= 25, "{restarting} of 35 histories restart");
}

#[test]
fn reported_storage_must_match_the_model() {
    use super::response::reports_storage;
    use super::state::Storage;
    use q::quantization_config::Quantization;
    use qdrant_client::qdrant as q;
    let params =
        |datatype: Option<q::Datatype>, quantization: Option<Quantization>| q::VectorParams {
            datatype: datatype.map(|d| d as i32),
            quantization_config: quantization.map(|q| q::QuantizationConfig {
                quantization: Some(q),
            }),
            ..Default::default()
        };
    let scalar = Quantization::Scalar(q::ScalarQuantization::default());
    let binary = Quantization::Binary(q::BinaryQuantization::default());
    for plain in [None, Some(q::Datatype::Default), Some(q::Datatype::Float32)] {
        assert!(reports_storage(&params(plain, None), Storage::Float32));
        assert!(reports_storage(
            &params(plain, Some(scalar)),
            Storage::Scalar
        ));
    }
    assert!(reports_storage(
        &params(None, Some(binary)),
        Storage::Binary
    ));
    assert!(reports_storage(
        &params(Some(q::Datatype::Float16), None),
        Storage::Float16
    ));
    assert!(reports_storage(
        &params(Some(q::Datatype::Uint8), None),
        Storage::Uint8
    ));
    // A Quantize that was ignored, or a Disabled that left the config behind.
    assert!(!reports_storage(&params(None, None), Storage::Scalar));
    assert!(!reports_storage(
        &params(None, Some(scalar)),
        Storage::Float32
    ));
    assert!(!reports_storage(
        &params(None, Some(scalar)),
        Storage::Binary
    ));
    assert!(!reports_storage(&params(None, None), Storage::Float16));
}

#[test]
fn a_stale_index_does_not_hide_wrong_vector_storage() {
    use super::response::check_schema;
    use super::state::{Layout, Metric, Storage};
    use super::{failure::Violation, rpc::Requests};
    use qdrant_client::qdrant as q;
    let state = State::default();
    let info = |storage| {
        let create = Requests {
            name: "x",
            metric: Metric::Dot,
            layout: Layout::Dense,
            storage,
            graph: None,
        }
        .create();
        q::CollectionInfo {
            config: Some(q::CollectionConfig {
                params: Some(q::CollectionParams {
                    vectors_config: create.vectors_config,
                    ..Default::default()
                }),
                ..Default::default()
            }),
            // Dropped in the model, still listed by the engine.
            payload_schema: [(
                "rank".to_owned(),
                q::PayloadSchemaInfo {
                    data_type: q::PayloadSchemaType::Integer as i32,
                    ..Default::default()
                },
            )]
            .into(),
            ..Default::default()
        }
    };
    let violation = |storage| {
        *check_schema(Metric::Dot, &state, info(storage))
            .unwrap_err()
            .downcast_ref::<Violation>()
            .unwrap()
    };
    assert_eq!(violation(Storage::Float32), Violation("index schema"));
    assert_eq!(violation(Storage::Scalar), Violation("vector storage"));
}

#[test]
fn a_restart_follows_each_quantization_change_on_indexed_segments() {
    // Quantize returns before the segments are rebuilt, so a restart at the
    // next step crashes Qdrant mid-optimization.
    let mut crashed = 0;
    for seed in 0..70 {
        let ops = generate::trace(seed, 128, false).ops;
        let quantized = matches!(ops.get(88), Some(Op::Quantize { .. }));
        if quantized {
            assert!(
                matches!(ops.get(89), Some(Op::Restart)) || !restartable_before(&ops, 89),
                "seed {seed}"
            );
            crashed += usize::from(matches!(ops.get(89), Some(Op::Restart)));
        } else {
            assert!(!matches!(ops.get(89), Some(Op::Restart)), "seed {seed}");
        }
    }
    assert!(crashed >= 10, "only {crashed} mid-optimization restarts");
}

fn restartable_before(ops: &[Op], at: usize) -> bool {
    let mut wal = super::generate::Wal::default();
    ops[..at].iter().for_each(|op| wal.observe(op));
    wal.restartable()
}

#[test]
fn most_graph_histories_never_hold_a_row_without_a_main_vector() {
    let races = |seed, _, portable| super::races::trace(seed, portable);
    for make in [generate::trace, races] {
        for seed in (0..35).filter(|seed| generate::keeps_main(&generate::profile(*seed))) {
            let trace = make(seed, 250, false);
            let mut state = trace.initial();
            for op in &trace.ops {
                state.apply(op);
                let bare = |r: &&Row| !r.vectors.contains_key(&Space::Main);
                let sent = |r: &Row| r.vectors.contains_key(&Space::Main);
                assert_eq!(state.rows.values().find(bare), None, "seed {seed} {op:?}");
                if let Op::Race(race) = op {
                    for op in race.clients.iter().flatten() {
                        assert!(!matches!(op, Op::Write { rows, .. } if !rows.iter().all(sent)));
                        let drops = |c: &Change| *c == Change::DropVector(Space::Main);
                        assert!(!matches!(op, Op::Modify { change, .. } if drops(change)));
                    }
                }
            }
        }
    }
}

#[test]
fn a_text_query_returns_each_matching_row_once_and_best_first() {
    use super::response::check_words;
    let hit = |key: u8, score| qdrant_client::qdrant::ScoredPoint {
        id: Some(super::rpc::id(key)),
        score,
        ..Default::default()
    };
    let expected = [1, 2].into();
    let fails = |hits: &[_]| {
        let e = check_words(&expected, hits).unwrap_err();
        e.downcast_ref::<super::failure::Violation>().unwrap().0
    };
    check_words(&expected, &[hit(2, 1.5), hit(1, 0.5)]).unwrap();
    assert_eq!(fails(&[hit(2, 1.5)]), "text hits");
    assert_eq!(fails(&[hit(2, 1.5), hit(3, 0.5)]), "text surplus");
    assert_eq!(fails(&[hit(2, 1.5), hit(2, 0.5)]), "text surplus");
    assert_eq!(fails(&[hit(2, 0.5), hit(1, 1.5)]), "text rank");
}

#[test]
fn only_an_elements_index_asks_to_keep_list_elements_apart() {
    use super::fields::{Field, IndexKind};
    use qdrant_client::qdrant::{IntegerIndexParams, payload_index_params::IndexParams};
    let requests = super::rpc::Requests {
        name: "c",
        metric: super::state::Metric::Dot,
        layout: super::state::Layout::Dense,
        storage: super::state::Storage::Float32,
        graph: None,
    };
    for (kind, apart) in [(IndexKind::Integer, false), (IndexKind::Elements, true)] {
        let create = Op::FieldIndex {
            field: Field::Items,
            kind: Some(kind),
        };
        let super::rpc::Mutation::CreateIndex(request) = requests.mutation(&create) else {
            panic!("not an index");
        };
        let params = request.field_index_params.and_then(|p| p.index_params);
        let expected = apart.then(|| {
            IndexParams::IntegerIndexParams(IntegerIndexParams {
                nested: Some(Field::Items.name().into()),
                ..Default::default()
            })
        });
        assert_eq!(params, expected);
    }
}

#[test]
fn only_a_ranked_text_index_asks_for_bm25_and_allows_its_queries() {
    use super::fields::{Field, IndexKind};
    let requests = super::rpc::Requests {
        name: "c",
        metric: super::state::Metric::Dot,
        layout: super::state::Layout::Dense,
        storage: super::state::Storage::Float32,
        graph: None,
    };
    let query = Op::Text {
        query: "rose".into(),
        filter: None,
    };
    for (kind, ranked) in [(IndexKind::Text, false), (IndexKind::Ranked, true)] {
        let create = Op::FieldIndex {
            field: Field::Text,
            kind: Some(kind),
        };
        let super::rpc::Mutation::CreateIndex(request) = requests.mutation(&create) else {
            panic!("not an index");
        };
        assert_eq!(request.field_index_params.is_some(), ranked);
        let mut state = State::default();
        state.apply(&create);
        assert_eq!(state.valid(&query), ranked);
    }
}

//! Check decoded replies against the model, whoever sent the request: the live
//! runner and the server simulation share these. Pages are compared completely
//! and top-k exactly, without requiring any particular order among points tied
//! at the cutoff.
use super::failure::{Violation, invariant};
use super::fields::Field;
use super::rpc::{Graph, id};
use super::state::{Id, Layout, Metric, Predicate, Row, Search, Space, State, Storage, Vector};
use anyhow::{Context, Result};
use qdrant_client::qdrant as q;
use std::collections::{BTreeSet, HashMap};

// Integer dot products and sparse values are exact. Allow rounding only
// where the metric requires normalization or a square root.
pub(super) fn close(metric: Metric, a: f32, b: f32) -> bool {
    let tolerance = match metric {
        Metric::Dot | Metric::Manhattan => 0.0,
        Metric::Euclid => f32::EPSILON,
        Metric::Cosine => 4.0 * f32::EPSILON,
    };
    a.is_finite() && b.is_finite() && (a - b).abs() <= tolerance * a.abs().max(1.0)
}

fn check_vector(
    expected: Vector,
    got: q::vector_output::Vector,
    metric: Metric,
    storage: Storage,
) -> bool {
    use q::vector_output::Vector as Output;
    let dense = |v, data: &[f32]| {
        data.len() == 3
            && storage
                .components(metric, v)
                .into_iter()
                .zip(data)
                .all(|(e, a)| close(metric, e, *a))
    };
    match (expected, got) {
        (Vector::Dense(v), Output::Dense(d)) => dense(v, &d.data),
        (Vector::Sparse { indices, values }, Output::Sparse(s)) => {
            s.indices == indices && s.values == values.map(f32::from)
        }
        (Vector::Multi(rows), Output::MultiDense(m)) => {
            m.vectors.len() == rows.len()
                && rows
                    .into_iter()
                    .zip(m.vectors)
                    .all(|(row, d)| dense(row, &d.data))
        }
        _ => false,
    }
}

// Decode responses without calling the write-side point or payload encoders.
pub(super) fn check_payload(row: &Row, mut fields: HashMap<String, q::Value>) -> Result<()> {
    let key = row.id;
    let take = |v: Option<q::Value>| v.map(|v| v.kind);
    let tag = take(fields.remove("tag"));
    invariant!(
        "tag",
        tag == row
            .payload
            .tag
            .as_ref()
            .map(|t| Some(q::value::Kind::StringValue(t.clone()))),
        "payload tag: slot {key} expected {:?}, got {tag:?}",
        row.payload.tag
    );
    let rank = take(fields.remove("rank"));
    invariant!(
        "rank",
        rank == row
            .payload
            .rank
            .map(|n| Some(q::value::Kind::IntegerValue(n))),
        "payload rank: slot {key} expected {:?}, got {rank:?}",
        row.payload.rank
    );
    let meta = fields.remove("meta").map(q::Value::into_json);
    invariant!(
        "offers",
        meta == row
            .payload
            .offers
            .as_ref()
            .map(|offers| serde_json::json!({"offers":offers})),
        "payload offers: slot {key} got {meta:?}"
    );
    for (field, value) in &row.payload.fields {
        let stored = fields.remove(field.name()).map(q::Value::into_json);
        invariant!(
            "typed field",
            stored.as_ref() == Some(value),
            "slot {key} {field:?} expected {value}, got {stored:?}"
        );
    }
    invariant!(
        "extra payload",
        fields.is_empty(),
        "slot {key} got {fields:?}"
    );
    Ok(())
}

pub(super) fn check_row(
    row: &Row,
    got: q::RetrievedPoint,
    metric: Metric,
    storage: Storage,
) -> Result<()> {
    let key = row.id;
    check_payload(row, got.payload)?;
    let mut vectors = match got.vectors.and_then(|v| v.vectors_options) {
        Some(q::vectors_output::VectorsOptions::Vectors(m)) => m.vectors,
        None if row.vectors.is_empty() => return Ok(()),
        other => {
            return Err(
                anyhow::anyhow!("slot {key} expected named vectors, got {other:?}")
                    .context(Violation("vector shape")),
            );
        }
    };
    for (space, value) in &row.vectors {
        let v = vectors
            .remove(space.name())
            .with_context(|| format!("slot {key} {space:?}"))
            .context(Violation("missing vector"))?;
        let got = v.into_vector();
        invariant!(
            "vector value",
            check_vector(
                *value,
                got.clone(),
                metric,
                if *space == Space::Main {
                    storage
                } else {
                    Storage::Float32
                }
            ),
            "slot {key} {space:?} expected {value:?}, got {got:?}"
        );
    }
    invariant!(
        "extra vector",
        vectors.is_empty(),
        "slot {key} got {vectors:?}"
    );
    Ok(())
}

/// The rows these hits name, each with the score the model gives it. Whatever a
/// read missed, it returns no row that is not a candidate, none twice and none
/// with another score.
pub(super) fn matched(
    metric: Metric,
    scores: &[(Id, f32)],
    got: &[q::ScoredPoint],
) -> Result<Vec<(Id, f32)>> {
    let mut seen = BTreeSet::new();
    let mut rows = Vec::with_capacity(got.len());
    for (place, hit) in got.iter().enumerate() {
        let (key, score) = scores
            .iter()
            .find(|(k, _)| Some(id(*k)) == hit.id)
            .with_context(|| format!("hit {place} is {:?}", hit.id))
            .context(Violation("ineligible hit"))?;
        invariant!("duplicate hit", seen.insert(*key), "slot {key}");
        invariant!(
            "query score",
            close(metric, *score, hit.score),
            "slot {key} expected {score}, got {}",
            hit.score
        );
        rows.push((*key, *score));
    }
    Ok(rows)
}

pub(super) fn best_first(metric: Metric, scores: impl IntoIterator<Item = f32>) -> bool {
    scores.into_iter().is_sorted_by(|a, b| {
        if metric.higher_is_better() {
            a >= b
        } else {
            a <= b
        }
    })
}

/// A row the answer misses has other names, here and in the checks below, than
/// one it should not hold or puts in the wrong place. The ledger lists the
/// misses of Qdrant's races, which must not excuse the rest.
pub(super) fn check_top(
    metric: Metric,
    mut scores: Vec<(Id, f32)>,
    offset: usize,
    limit: usize,
    got: &[q::ScoredPoint],
) -> Result<Vec<Id>> {
    metric.best_first(&mut scores);
    let rows = matched(metric, &scores, got)?;
    let count = scores.len().saturating_sub(offset).min(limit);
    invariant!(
        "query surplus",
        got.len() <= count,
        "expected {count}, got {}",
        got.len()
    );
    // Before the length, which may be short as well.
    let place = |(rank, (_, score)): (usize, &(Id, f32))| {
        let expected = scores[rank + offset].1;
        *score == expected || (metric == Metric::Cosine && close(metric, *score, expected))
    };
    let misplaced = rows.iter().enumerate().position(|row| !place(row));
    invariant!(
        "query order",
        misplaced.is_none() || best_first(metric, rows.iter().map(|r| r.1)),
        "scores out of order: {got:?}"
    );
    invariant!(
        "query length",
        got.len() == count,
        "expected {count}, got {}",
        got.len()
    );
    if let Some(rank) = misplaced {
        let (key, score) = rows[rank];
        let expected = scores[rank + offset].1;
        let rank = rank + offset;
        return Err(anyhow::anyhow!(
            "rank {rank} expected {expected}, got slot {key} with {score}"
        )
        .context(Violation("query rank")));
    }
    Ok(rows.into_iter().map(|(key, _)| key).collect())
}

/// An approximate search as wide as the collection. Strawmann's walk meets
/// every row a graph links: it goes through the rows a filter rejects, a
/// two-hop walk that ends short is walked again that way, and all of them are
/// rescored. So it owes the exact answer, filtered, quantized or not. Qdrant
/// scans, but with codes that can be older than the vectors.
pub(super) fn check_wide(
    metric: Metric,
    graph: Option<Graph>,
    scores: Vec<(Id, f32)>,
    search: &Search,
    got: &[q::ScoredPoint],
) -> Result<()> {
    if matches!(graph, Some(Graph::Strawmann)) {
        check_top(metric, scores, 0, search.limit.into(), got).map(drop)
    } else {
        check_approximate(metric, scores, search, got)
    }
}

/// Approximate results may prefer the wrong eligible rows, but whatever they
/// return must be eligible (live, matching filter and threshold), carry the
/// model's score, appear once and come in score order. Nothing hides a
/// candidate, so only a threshold, which applies to them, may shorten the page.
fn check_approximate(
    metric: Metric,
    scores: Vec<(Id, f32)>,
    search: &Search,
    got: &[q::ScoredPoint],
) -> Result<()> {
    let page = scores.len().min(search.limit.into());
    matched(metric, &scores, got)?;
    invariant!(
        "query surplus",
        got.len() <= page,
        "expected {page}, got {}",
        got.len()
    );
    invariant!(
        "query order",
        best_first(metric, got.iter().map(|h| h.score)),
        "scores out of order: {got:?}"
    );
    invariant!(
        "query length",
        got.len() == page || search.threshold.is_some(),
        "expected {page}, got {}",
        got.len()
    );
    Ok(())
}

/// Every row that holds a word of the query is a hit, best score first.
pub(super) fn check_words(expected: &BTreeSet<Id>, hits: &[q::ScoredPoint]) -> Result<()> {
    let found = |key: &Id| hits.iter().filter(|h| h.id == Some(id(*key))).count();
    let got: Vec<_> = hits.iter().map(|h| &h.id).collect();
    let once = expected.iter().filter(|key| found(key) == 1).count();
    invariant!(
        "text surplus",
        hits.len() == once,
        "expected {expected:?} once each, got {got:?}"
    );
    invariant!(
        "text rank",
        hits.is_sorted_by(|a, b| a.score >= b.score),
        "scores out of order: {hits:?}"
    );
    invariant!(
        "text hits",
        once == expected.len(),
        "expected {expected:?} once each, got {got:?}"
    );
    Ok(())
}

pub(super) fn check_facets(
    state: &State,
    pred: Option<&Predicate>,
    limit: u8,
    hits: &[q::FacetHit],
) -> Result<()> {
    let mut expected = state.facets(pred);
    let mut counts: Vec<_> = expected.values().copied().collect();
    counts.sort_unstable_by(|a, b| b.cmp(a));
    counts.truncate(limit.into());
    let mut found = Vec::new();
    for hit in hits {
        let Some(q::facet_value::Variant::StringValue(tag)) =
            hit.value.as_ref().and_then(|v| v.variant.as_ref())
        else {
            return Err(
                anyhow::anyhow!("expected keyword, got {hit:?}").context(Violation("facet type"))
            );
        };
        let holds = expected.remove(tag.as_str());
        invariant!(
            "facet surplus",
            holds.is_some_and(|n| hit.count <= n),
            "at most {holds:?} points hold this tag, once: {hits:?}"
        );
        found.push(holds);
    }
    invariant!(
        "facet surplus",
        hits.len() <= counts.len(),
        "expected {counts:?}, got {hits:?}"
    );
    invariant!(
        "facet order",
        hits.is_sorted_by(|a, b| a.count >= b.count),
        "expected {counts:?}, got {hits:?}"
    );
    invariant!(
        "facet length",
        hits.len() == counts.len(),
        "expected {counts:?}, got {hits:?}"
    );
    for ((hit, holds), count) in hits.iter().zip(found).zip(counts) {
        invariant!(
            "facet count",
            hit.count == count && holds == Some(count),
            "expected a tag with {count} points, got {hit:?}"
        );
    }
    Ok(())
}

pub(super) fn check_schema(metric: Metric, state: &State, info: q::CollectionInfo) -> Result<()> {
    let params = info
        .config
        .and_then(|c| c.params)
        .context("missing collection params")?;
    let sparse = params.sparse_vectors_config.unwrap_or_default().map;
    invariant!(
        "sparse schema",
        sparse.len() == usize::from(state.active(Space::Sparse))
            && sparse.contains_key("sparse") == state.active(Space::Sparse),
        "unexpected names"
    );
    let Some(q::vectors_config::Config::ParamsMap(m)) =
        params.vectors_config.and_then(|c| c.config)
    else {
        anyhow::bail!("missing vector map")
    };
    invariant!(
        "schema size",
        m.map.len() == usize::from(state.active(Space::Main)) + usize::from(state.aux),
        "{:?}",
        m.map.keys()
    );
    for s in [Space::Main, Space::Aux] {
        let config = m.map.get(s.name());
        invariant!(
            "vector name",
            config.is_some() == state.active(s),
            "schema: unexpected presence for {s:?}"
        );
        if let Some(c) = config {
            let multi = s == Space::Main && state.layout == Layout::Multi;
            invariant!(
                "vector params",
                c.size == 3
                    && c.distance == metric.distance() as i32
                    && c.multivector_config.map(|v| v.comparator)
                        == multi.then_some(q::MultiVectorComparator::MaxSim as i32),
                "unexpected {s:?} config {c:?}"
            );
            let storage = if s == Space::Main {
                state.storage
            } else {
                Storage::Float32
            };
            invariant!(
                "vector storage",
                reports_storage(c, storage),
                "{s:?} expected {storage:?}, got datatype {:?} quantization {:?}",
                c.datatype,
                c.quantization_config
            );
        }
    }
    // Last: the ledger can excuse a stale index, and must not hide a wrong
    // vector config behind it.
    let typed = Field::ALL
        .into_iter()
        .map(|field| (field.path(), state.field_indexes.get(&field)));
    let typed = typed.map(|(path, kind)| (path, kind.map(|k| k.schema())));
    let schema = [
        (
            "tag",
            state.indexed.then_some(q::PayloadSchemaType::Keyword),
        ),
        (
            "rank",
            state.rank_index.then_some(q::PayloadSchemaType::Integer),
        ),
    ];
    for (field, kind) in schema.into_iter().chain(typed) {
        invariant!(
            "index schema",
            info.payload_schema.get(field).map(|p| p.data_type) == kind.map(|k| k as i32),
            "expected {field} {kind:?}, got {:?}",
            info.payload_schema
        );
    }
    invariant!(
        "extra indexes",
        info.payload_schema.len()
            == usize::from(state.indexed)
                + usize::from(state.rank_index)
                + state.field_indexes.len(),
        "got {:?}",
        info.payload_schema
    );
    Ok(())
}

/// Once settled, a graph history has a graph. Without one its searches would
/// scan, and pass.
pub(super) fn check_graph(state: &State, info: &q::CollectionInfo) -> Result<()> {
    let main = |r: &&Row| r.vectors.contains_key(&Space::Main);
    let rows = state.rows.values().filter(main).count();
    invariant!(
        "graph",
        rows < 100 || info.indexed_vectors_count.is_some_and(|n| n > 0),
        "{rows} vectors, {:?} in the graph",
        info.indexed_vectors_count
    );
    Ok(())
}

/// Whether a vector's reported datatype and quantization are `storage`:
/// float32 may be reported as absent or default, and a runtime `Quantize`
/// to float32 must remove the quantization config.
pub(super) fn reports_storage(params: &q::VectorParams, storage: Storage) -> bool {
    use q::quantization_config::Quantization;
    let datatype = params
        .datatype
        .and_then(|d| q::Datatype::try_from(d).ok())
        .unwrap_or(q::Datatype::Default);
    let quantization = params
        .quantization_config
        .as_ref()
        .and_then(|c| c.quantization.as_ref());
    let float32 = matches!(datatype, q::Datatype::Default | q::Datatype::Float32);
    match storage {
        Storage::Float32 => float32 && quantization.is_none(),
        Storage::Float16 => datatype == q::Datatype::Float16 && quantization.is_none(),
        Storage::Uint8 => datatype == q::Datatype::Uint8 && quantization.is_none(),
        Storage::Scalar => float32 && matches!(quantization, Some(Quantization::Scalar(_))),
        Storage::Binary => float32 && matches!(quantization, Some(Quantization::Binary(_))),
        Storage::Turbo => float32 && matches!(quantization, Some(Quantization::Turboquant(_))),
    }
}

pub(super) fn check_hits(
    metric: Metric,
    state: &State,
    search: &Search,
    scores: Vec<(Id, f32)>,
    hits: Vec<q::ScoredPoint>,
) -> Result<()> {
    let keys = check_top(
        metric,
        scores,
        search.offset.into(),
        search.limit.into(),
        &hits,
    )?;
    for (key, hit) in keys.into_iter().zip(hits) {
        if search.with_data {
            check_row(
                &state.rows[&key],
                q::RetrievedPoint {
                    payload: hit.payload,
                    vectors: hit.vectors,
                    ..Default::default()
                },
                metric,
                state.storage,
            )?;
        } else {
            invariant!(
                "unexpected query data",
                hit.payload.is_empty() && hit.vectors.is_none(),
                "slot {key}"
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn response_checks_reject_wrong_types_shapes_and_unrequested_fields() {
        let row = Row {
            id: 0,
            vectors: Default::default(),
            payload: super::super::state::Payload {
                rank: Some(1),
                ..Default::default()
            },
        };
        let mut reply = q::RetrievedPoint::default();
        reply.payload.insert("rank".into(), 1.0_f64.into());
        assert!(check_row(&row, reply.clone(), Metric::Dot, Storage::Float32).is_err());
        reply.payload.insert("rank".into(), 1_i64.into());
        assert!(check_row(&row, reply.clone(), Metric::Dot, Storage::Float32).is_ok());
        reply.payload.insert("extra".into(), true.into());
        assert!(check_row(&row, reply, Metric::Dot, Storage::Float32).is_err());
        let dense = Vector::Dense([3, 4, 0]);
        for (data, ok) in [
            (vec![0.6, 0.8, 0.0], true),
            (vec![0.6, 0.8], false),
            (vec![3., 4., 0.], false),
        ] {
            let got = q::vector_output::Vector::Dense(q::DenseVector { data });
            assert_eq!(
                check_vector(dense, got, Metric::Cosine, Storage::Float32),
                ok
            );
        }
    }
    fn hit(key: Id, score: f32) -> q::ScoredPoint {
        q::ScoredPoint {
            id: Some(id(key)),
            score,
            ..Default::default()
        }
    }
    #[test]
    fn ties_allow_alternatives_but_not_duplicates_or_forged_scores() {
        let check = |got: [q::ScoredPoint; 2]| {
            check_top(
                Metric::Dot,
                vec![(0, 2.), (1, 2.), (2, 2.), (3, 1.)],
                0,
                2,
                &got,
            )
        };
        assert!(check([hit(2, 2.), hit(0, 2.)]).is_ok());
        assert!(check([hit(0, 2.), hit(0, 2.)]).is_err());
        assert!(check([hit(0, 2.), hit(3, 2.)]).is_err());
        assert!(check([hit(0, 2.), hit(1, f32::NAN)]).is_err());
    }

    #[test]
    fn approximate_pages_are_full_unless_a_threshold_cuts_them() {
        let judge = |graph, filter, threshold, got: &[q::ScoredPoint]| {
            let search = Search {
                space: Space::Main,
                query: super::super::state::Input::Vector(Vector::Dense([1, 0, 0])),
                limit: 2,
                offset: 0,
                threshold,
                filter,
                with_data: false,
            };
            let scores = vec![(0, 3.), (1, 2.), (2, 1.)];
            check_wide(Metric::Dot, graph, scores, &search, got).is_ok()
        };
        let check = |threshold, got: &[q::ScoredPoint]| judge(None, None, threshold, got);
        assert!(check(None, &[hit(1, 2.), hit(2, 1.)]), "a wrong neighbour");
        assert!(!check(None, &[]));
        assert!(!check(None, &[hit(0, 3.)]));
        assert!(!check(None, &[hit(0, 3.), hit(1, 2.), hit(2, 1.)]));
        assert!(check(Some(1), &[]));
        assert!(check(Some(1), &[hit(0, 3.)]));
        // A filter excuses neither engine, and Strawmann's walk is exact.
        let red = || Some(Predicate::Tag("red".into()));
        let (best, near) = ([hit(0, 3.), hit(1, 2.)], [hit(1, 2.), hit(2, 1.)]);
        for graph in [Graph::Strawmann, Graph::Qdrant] {
            assert!(!judge(Some(graph), red(), None, &[]));
            assert!(judge(Some(graph), red(), None, &best));
            let exact = matches!(graph, Graph::Strawmann);
            assert_eq!(judge(Some(graph), red(), None, &near), !exact);
        }
    }

    fn broken<T: std::fmt::Debug>(checked: Result<T>) -> &'static str {
        checked.unwrap_err().downcast_ref::<Violation>().unwrap().0
    }

    #[test]
    fn a_missed_row_has_another_name_than_a_surplus_or_misplaced_one() {
        let scores = || vec![(0, 3.), (1, 2.), (2, 1.)];
        let top = |got: &[q::ScoredPoint]| broken(check_top(Metric::Dot, scores(), 0, 2, got));
        let search = Search {
            space: Space::Main,
            query: super::super::state::Input::Vector(Vector::Dense([1, 0, 0])),
            limit: 2,
            offset: 0,
            threshold: None,
            filter: None,
            with_data: false,
        };
        let wide =
            |got: &[q::ScoredPoint]| broken(check_approximate(Metric::Dot, scores(), &search, got));
        let [a, b, c, gone] = [hit(0, 3.), hit(1, 2.), hit(2, 1.), hit(9, 3.)];
        assert_eq!(top(&[a.clone(), c.clone()]), "query rank");
        for check in [&top as &dyn Fn(&[q::ScoredPoint]) -> &'static str, &wide] {
            assert_eq!(check(std::slice::from_ref(&a)), "query length");
            assert_eq!(check(&[a.clone(), b.clone(), c.clone()]), "query surplus");
            assert_eq!(check(&[b.clone(), a.clone()]), "query order");
            // A short answer does not hide a row that should not be in it.
            assert_eq!(check(std::slice::from_ref(&gone)), "ineligible hit");
            assert_eq!(check(&[a.clone(), a.clone()]), "duplicate hit");
        }
    }

    #[test]
    fn a_large_graph_history_must_report_a_graph() {
        let mut state = State::default();
        let check = |state: &State, indexed_vectors_count| {
            let info = q::CollectionInfo {
                indexed_vectors_count,
                ..Default::default()
            };
            check_graph(state, &info).is_ok()
        };
        assert!(check(&state, None));
        for id in 0..100 {
            let vectors = [(Space::Main, Vector::Dense([1, 0, 0]))].into();
            let payload = Default::default();
            state.rows.insert(
                id,
                Row {
                    id,
                    vectors,
                    payload,
                },
            );
        }
        assert!(check(&state, Some(1)));
        assert!(!check(&state, Some(0)) && !check(&state, None));
    }

    #[test]
    fn offset_ties_allow_either_id_but_reject_rows_outside_the_window() {
        let check = |got| {
            check_top(
                Metric::Dot,
                vec![(0, 3.), (1, 2.), (2, 2.), (3, 1.)],
                2,
                1,
                &[got],
            )
        };
        assert!(check(hit(1, 2.)).is_ok());
        assert!(check(hit(2, 2.)).is_ok());
        assert!(check(hit(0, 3.)).is_err());
        assert!(check(hit(3, 1.)).is_err());
    }

    #[test]
    fn facets_reject_stale_zero_buckets_duplicates_and_forged_counts() {
        let mut state = State::default();
        for (key, tag) in ["a", "a", "b", "c"].into_iter().enumerate() {
            let id = key as Id;
            state.rows.insert(
                id,
                Row {
                    id,
                    vectors: Default::default(),
                    payload: super::super::state::Payload {
                        tag: Some(tag.into()),
                        ..Default::default()
                    },
                },
            );
        }
        let facet = |tag: &str, count| q::FacetHit {
            value: Some(q::FacetValue {
                variant: Some(q::facet_value::Variant::StringValue(tag.into())),
            }),
            count,
        };
        let check = |a, b| check_facets(&state, None, 2, &[a, b]);
        let fails = |limit, got: &[_]| broken(check_facets(&state, None, limit, got));
        assert_eq!(fails(4, &[facet("a", 2), facet("b", 1)]), "facet length");
        assert_eq!(fails(2, &[facet("a", 1), facet("b", 1)]), "facet count");
        assert_eq!(fails(4, &[facet("b", 1), facet("a", 2)]), "facet order");
        assert_eq!(fails(4, &[facet("a", 3)]), "facet surplus");
        assert_eq!(fails(4, &[facet("gone", 1)]), "facet surplus");
        assert_eq!(fails(4, &[facet("a", 1), facet("a", 1)]), "facet surplus");
        assert_eq!(fails(1, &[facet("a", 2), facet("b", 1)]), "facet surplus");
        assert!(check(facet("a", 2), facet("c", 1)).is_ok());
        assert!(check(facet("b", 2), facet("a", 1)).is_err());
        assert!(check(facet("a", 2), facet("a", 1)).is_err());
        assert!(check(facet("c", 1), facet("a", 2)).is_err());
        assert!(
            check_facets(
                &state,
                None,
                4,
                &[
                    facet("a", 2),
                    facet("c", 1),
                    facet("b", 1),
                    facet("gone", 0)
                ]
            )
            .is_err()
        );
    }
}

//! Random values and conditions for the typed payload fields. The pools are
//! small, so conditions hit, and mix in what an index must skip or round.
use super::fields::{Bounds, Field, INSTANTS, IndexKind, Part, Point};
use super::state::{Op, Payload, Predicate, State};
use rand::RngExt;
use rand_chacha::ChaCha8Rng;
use serde_json::{Value, json};

/// The first integer an `f64` cannot hold is one past this.
const EXACT: i64 = 1 << 53;
const UUIDS: [&str; 4] = [
    "5c4704cd-9098-4c78-a401-ac7d3f26735f",
    "5C4704CD90984C78A401AC7D3F26735F",
    "{5c4704cd-9098-4c78-a401-ac7d3f26735f}",
    "00000000-0000-4000-8000-000000000001",
];

fn pick<T: Clone>(rng: &mut ChaCha8Rng, from: &[T]) -> T {
    from[rng.random_range(0..from.len())].clone()
}

fn big(rng: &mut ChaCha8Rng) -> i64 {
    pick(rng, &[EXACT, EXACT + 1, -EXACT - 1, i64::MAX, i64::MIN])
}

/// Qdrant rounds an integer `start_from` to an `f64` (a TODO in `OrderBy`),
/// so a rank past 2^53 can miss its own page there. These cannot: the largest
/// rounds up and saturates back to itself, the others are exact.
fn big_rank(rng: &mut ChaCha8Rng) -> i64 {
    pick(rng, &[EXACT, -EXACT, i64::MAX, i64::MIN])
}

/// A start past 2^53, a stored rank's own when there is one: only then can
/// rounding the start or the rank lose a row.
pub fn far_start(rng: &mut ChaCha8Rng, state: &State) -> i64 {
    let ranks = state.rows.values().filter_map(|r| r.payload.rank);
    let far: Vec<i64> = ranks.filter(|n| n.unsigned_abs() >= 1 << 53).collect();
    if far.is_empty() {
        big_rank(rng)
    } else {
        pick(rng, &far)
    }
}

fn word(rng: &mut ChaCha8Rng) -> String {
    // Longer than any inline or length-prefixed form in one byte.
    pick(rng, &["red", "RED", "rose", "绿", "", &"r".repeat(300)]).into()
}

fn text(rng: &mut ChaCha8Rng) -> String {
    let long = format!("rose {}", "x".repeat(300));
    let pool = [
        "Red rose",
        "red-blue",
        "ROSE, blue",
        "绿茶 rose",
        "naïve Café",
        "...",
        &long,
    ];
    pick(rng, &pool).into()
}

fn number(rng: &mut ChaCha8Rng) -> Value {
    match rng.random_range(0..10) {
        0 => big(rng).into(),
        1 => json!(1.0),
        2 => json!(-1.5),
        3 => json!("1"),
        _ => json!(rng.random_range(-2..=3)),
    }
}

fn typed(rng: &mut ChaCha8Rng, field: Field) -> Value {
    match field {
        Field::Num => number(rng),
        Field::Word => word(rng).into(),
        Field::Text => text(rng).into(),
        Field::When => pick(rng, &INSTANTS).0.into(),
        Field::Uid => pick(rng, &[UUIDS.as_slice(), &["red"]].concat()).into(),
        Field::Place => pick(
            rng,
            &[
                json!({"lon": 0.0, "lat": 0.0}),
                json!({"lon": 1, "lat": 1}),
                json!({"lon": 2.0, "lat": 0.0}),
                json!({"lon": 179.0, "lat": 0.0}),
                json!({"lon": -179.0, "lat": 0.0}),
                json!({"lon": 1.0}),
            ],
        ),
        Field::Flag => json!(rng.random::<bool>()),
        Field::Items => (0..rng.random_range(0..4))
            .map(|_| match rng.random_range(0..5) {
                0 => json!({}),
                1 => json!({"n": null}),
                _ => json!({"n": number(rng)}),
            })
            .collect(),
    }
}

/// The type a field's stray values have, and the second part of a condition on
/// it, so that such a part has something to match.
fn stray(field: Field) -> Field {
    match field {
        Field::Num => Field::Word,
        Field::Word => Field::Num,
        Field::Place => Field::Text,
        Field::Text | Field::When | Field::Uid | Field::Flag | Field::Items => Field::Place,
    }
}

pub fn value(rng: &mut ChaCha8Rng, field: Field) -> Value {
    if field == Field::Items {
        return typed(rng, field);
    }
    match rng.random_range(0..12) {
        0 => Value::Null,
        1 => json!([]),
        2 => json!([typed(rng, field), typed(rng, field)]),
        3 => json!([null, typed(rng, field)]),
        4 => json!([[typed(rng, field)]]),
        5 => json!(true),
        6 | 7 => typed(rng, stray(field)),
        _ => typed(rng, field),
    }
}

/// Up to two typed fields, so a row stays readable in a failure.
pub fn fill(rng: &mut ChaCha8Rng, payload: &mut Payload) {
    for _ in 0..rng.random_range(0..=2) {
        let field = pick(rng, &Field::ALL);
        payload.fields.insert(field, value(rng, field));
    }
    if payload.rank.is_some() && rng.random_ratio(1, 8) {
        payload.rank = Some(big_rank(rng));
    }
}

/// A field to delete, half of the time.
pub fn removed(rng: &mut ChaCha8Rng) -> Option<Field> {
    let field = pick(rng, &Field::ALL);
    rng.random::<bool>().then_some(field)
}

fn bounds<T: Copy + PartialOrd>(rng: &mut ChaCha8Rng, a: T, b: T) -> Bounds<T> {
    let (low, high) = if a < b { (a, b) } else { (b, a) };
    let mut out = Bounds {
        gt: None,
        gte: None,
        lt: None,
        lte: None,
    };
    let sides = rng.random_range(1..=3);
    if sides & 1 != 0 {
        *(if rng.random() {
            &mut out.gt
        } else {
            &mut out.gte
        }) = Some(low);
    }
    if sides & 2 != 0 {
        *(if rng.random() {
            &mut out.lt
        } else {
            &mut out.lte
        }) = Some(high);
    }
    out
}

fn range(rng: &mut ChaCha8Rng) -> Part {
    let mut end = || match rng.random_range(0..6) {
        0 => 2 * EXACT,
        _ => rng.random_range(-4..=6),
    };
    let (a, b) = (end(), end());
    Part::Range(bounds(rng, a, b))
}

fn geo(rng: &mut ChaCha8Rng) -> [Part; 2] {
    // Whole-degree points lie 111, 157 or 222 km apart, or much further.
    let center = pick(rng, &[(0, 0), (2, 2), (358, 0), (-358, 0)]);
    let (west, east) = pick(rng, &[(-1, 3), (1, 5), (357, -357), (-359, 359)]);
    [
        Part::Radius {
            center: Point {
                lon: center.0,
                lat: center.1,
            },
            km: pick(rng, &[60, 130, 180, 300]),
        },
        Part::Box {
            top_left: Point { lon: west, lat: 3 },
            bottom_right: Point {
                lon: east,
                lat: pick(rng, &[-1, 1]),
            },
        },
    ]
}

/// A part of the field's own type.
fn own(rng: &mut ChaCha8Rng, field: Field) -> Part {
    let way = rng.random_range(0..4);
    match field {
        Field::Num | Field::Items => {
            let mut n = || match rng.random_range(0..6) {
                0 => big(rng),
                _ => rng.random_range(-2..=3),
            };
            match way {
                0 => Part::IsInt(n()),
                1 => Part::AnyInt(vec![n(), n()]),
                2 => Part::ExceptInt(vec![n(), n()]),
                _ => range(rng),
            }
        }
        Field::Word => match rng.random_range(0..5) {
            0 => Part::Is(word(rng)),
            1 => Part::Any(vec![word(rng), word(rng)]),
            2 => Part::Except(vec![word(rng), word(rng)]),
            3 => Part::Prefix(pick(rng, &["r", "re", "绿"]).into()),
            _ => Part::Substring(pick(rng, &["o", "E", "rrr"]).into()),
        },
        Field::Uid => match way {
            0 => Part::Any(vec![pick(rng, &UUIDS).into(), "red".into()]),
            1 => Part::Any(vec![pick(rng, &UUIDS).into()]),
            2 => Part::Except(vec![pick(rng, &UUIDS).into()]),
            _ => Part::Is(pick(rng, &UUIDS).into()),
        },
        Field::Flag => Part::IsBool(rng.random()),
        Field::Text if rng.random() => Part::TextAny(text(rng)),
        Field::Text => Part::Text(if rng.random() {
            text(rng)
        } else {
            pick(rng, &["rose", "RED", "blue red", "caf", "绿茶"]).into()
        }),
        Field::When => {
            let mut second = || pick(rng, &[-1, 1_704_067_200, 1_704_067_201, 1_709_208_000]);
            let (a, b) = (second(), second());
            Part::During(bounds(rng, a, b))
        }
        Field::Place => {
            let areas = geo(rng);
            pick(rng, &areas)
        }
    }
}

fn whole(rng: &mut ChaCha8Rng) -> Part {
    match rng.random_range(0..3) {
        0 => {
            let (a, b) = (rng.random_range(0..=2), rng.random_range(0..=2));
            Part::Count(bounds(rng, a, b))
        }
        1 => Part::Empty(rng.random()),
        _ => Part::Null(rng.random()),
    }
}

/// A condition on what the list's elements hold, or on one of them.
fn on_items(rng: &mut ChaCha8Rng, state: &State) -> Predicate {
    let field = Field::Items;
    loop {
        let one = own(rng, field);
        let drawn = match rng.random_range(0..6) {
            way @ 0..=2 => Predicate::Field {
                field,
                parts: vec![if way == 0 { one } else { whole(rng) }],
            },
            3 => Predicate::Element(vec![one]),
            4 => Predicate::Element(vec![one, own(rng, field)]),
            _ => Predicate::Element(vec![one, whole(rng)]),
        };
        if drawn.valid(state, 0) {
            return drawn;
        }
    }
}

/// A condition on a field some live row holds when there is one.
pub fn condition(rng: &mut ChaCha8Rng, state: &State) -> Predicate {
    let live: Vec<Field> = state
        .rows
        .values()
        .flat_map(|r| r.payload.fields.keys().copied())
        .collect();
    let indexed: Vec<Field> = state.field_indexes.keys().copied().collect();
    let way = rng.random_range(0..5);
    let field = match way {
        0 | 1 if !indexed.is_empty() => pick(rng, &indexed),
        1..=3 if !live.is_empty() => pick(rng, &live),
        _ => pick(rng, &Field::ALL),
    };
    if field == Field::Items {
        return on_items(rng, state);
    }
    let mut parts = match rng.random_range(0..5) {
        0 => vec![whole(rng)],
        _ => vec![own(rng, field)],
    };
    let second = own(rng, stray(field));
    let single = state.portable && state.field_indexes.contains_key(&field);
    if rng.random_ratio(2, 5) {
        parts.push(second);
        if !super::fields::valid(field, &parts, single) {
            parts.pop();
        }
    }
    Predicate::Field { field, parts }
}

/// A condition that some rows meet and others do not, if a few draws find one.
/// Half the time on an index of elements when there is one.
pub fn telling(rng: &mut ChaCha8Rng, state: &State) -> Predicate {
    let apart = state.field_indexes.get(&Field::Items) == Some(&IndexKind::Elements);
    let items = apart && rng.random();
    let mut draw = || {
        if items {
            on_items(rng, state)
        } else {
            condition(rng, state)
        }
    };
    let mut last = draw();
    for _ in 0..16 {
        let hits = state.selected(Some(&last)).len();
        if hits > 0 && hits < state.rows.len() {
            break;
        }
        last = draw();
    }
    last
}

/// Create an index twice as often as dropping one. Only the items have a kind
/// of their own, so it comes back soon.
pub fn index(rng: &mut ChaCha8Rng, state: &State) -> Op {
    if !state.field_indexes.contains_key(&Field::Items) && rng.random_ratio(1, 4) {
        return Op::FieldIndex {
            field: Field::Items,
            kind: Some(IndexKind::Elements),
        };
    }
    let mut field = pick(rng, &Field::ALL);
    if state.field_indexes.contains_key(&field) && rng.random() {
        field = pick(rng, &Field::ALL);
    }
    let kind: Option<IndexKind> =
        (!state.field_indexes.contains_key(&field)).then(|| pick(rng, field.kinds()));
    Op::FieldIndex { field, kind }
}

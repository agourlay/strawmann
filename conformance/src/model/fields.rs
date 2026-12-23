//! Payload fields of every indexable type, and the conditions on them.
//! These semantics restate Qdrant's payload checker and what each of its
//! indexes stores. They are written from Qdrant, never from Strawmann.
//!
//! An index is allowed to change an answer: it only holds the values it can
//! decode, so `1.0` matches the integer 1 once the field has an integer index.
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Field {
    Num,
    Word,
    Text,
    When,
    Place,
    Uid,
    Flag,
    /// A list of `{"n": number}`, read at `items[].n`.
    Items,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IndexKind {
    Integer,
    /// An integer index that keeps each element of the list apart, which the
    /// protocol calls nested.
    Elements,
    Float,
    Keyword,
    Text,
    /// A text index with the statistics that BM25 queries need.
    Ranked,
    Datetime,
    Geo,
    Uuid,
    Bool,
}

impl Field {
    pub const ALL: [Self; 8] = [
        Self::Num,
        Self::Word,
        Self::Text,
        Self::When,
        Self::Place,
        Self::Uid,
        Self::Flag,
        Self::Items,
    ];

    /// The top-level payload key.
    pub fn name(self) -> &'static str {
        match self {
            Self::Num => "num",
            Self::Word => "word",
            Self::Text => "text",
            Self::When => "when",
            Self::Place => "place",
            Self::Uid => "uid",
            Self::Flag => "flag",
            Self::Items => "items",
        }
    }

    /// The path conditions and indexes name.
    pub fn path(self) -> &'static str {
        match self {
            Self::Items => "items[].n",
            Self::Num
            | Self::Word
            | Self::Text
            | Self::When
            | Self::Place
            | Self::Uid
            | Self::Flag => self.name(),
        }
    }

    pub fn kinds(self) -> &'static [IndexKind] {
        match self {
            Self::Num => &[IndexKind::Integer, IndexKind::Float],
            Self::Word => &[IndexKind::Keyword],
            Self::Text => &[IndexKind::Text, IndexKind::Ranked],
            Self::When => &[IndexKind::Datetime],
            Self::Place => &[IndexKind::Geo],
            Self::Uid => &[IndexKind::Uuid],
            Self::Flag => &[IndexKind::Bool],
            Self::Items => &[IndexKind::Integer, IndexKind::Elements],
        }
    }
}

/// A range bound in halves, so that every bound is exact in an `f64`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Bounds<T> {
    #[serde(default = "none", skip_serializing_if = "Option::is_none")]
    pub gt: Option<T>,
    #[serde(default = "none", skip_serializing_if = "Option::is_none")]
    pub gte: Option<T>,
    #[serde(default = "none", skip_serializing_if = "Option::is_none")]
    pub lt: Option<T>,
    #[serde(default = "none", skip_serializing_if = "Option::is_none")]
    pub lte: Option<T>,
}

fn none<T>() -> Option<T> {
    None
}

impl<T: Copy> Bounds<T> {
    pub fn each<U>(self, f: impl Fn(T) -> U) -> Bounds<U> {
        Bounds {
            gt: self.gt.map(&f),
            gte: self.gte.map(&f),
            lt: self.lt.map(&f),
            lte: self.lte.map(&f),
        }
    }
}

impl<T: PartialOrd> Bounds<T> {
    fn contains(&self, v: &T) -> bool {
        self.gt.as_ref().is_none_or(|b| v > b)
            && self.gte.as_ref().is_none_or(|b| v >= b)
            && self.lt.as_ref().is_none_or(|b| v < b)
            && self.lte.as_ref().is_none_or(|b| v <= b)
    }

    fn is_empty(&self) -> bool {
        self.gt.is_none() && self.gte.is_none() && self.lt.is_none() && self.lte.is_none()
    }
}

/// Whole and half degrees, so no generated point sits on a boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Point {
    /// In half degrees.
    pub lon: i16,
    /// In half degrees.
    pub lat: i16,
}

impl Point {
    pub fn degrees(self) -> (f64, f64) {
        (f64::from(self.lon) / 2.0, f64::from(self.lat) / 2.0)
    }
}

/// One part of a field condition. Parts of one condition are ORed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Part {
    Is(String),
    Any(Vec<String>),
    Except(Vec<String>),
    IsInt(i64),
    AnyInt(Vec<i64>),
    ExceptInt(Vec<i64>),
    IsBool(bool),
    Prefix(String),
    Substring(String),
    Text(String),
    TextAny(String),
    /// Bounds in halves.
    Range(Bounds<i64>),
    /// Bounds in seconds since 1970.
    During(Bounds<i64>),
    Radius {
        center: Point,
        km: u16,
    },
    Box {
        top_left: Point,
        bottom_right: Point,
    },
    Count(Bounds<u8>),
    Empty(bool),
    Null(bool),
}

/// The slot of Qdrant's `FieldCondition` a part occupies.
#[derive(PartialEq, Eq)]
enum Slot {
    Match,
    Range,
    Radius,
    Box,
    /// Read before every other part, which it makes meaningless.
    Whole,
}

impl Part {
    fn slot(&self) -> Slot {
        match self {
            Self::Is(_)
            | Self::Any(_)
            | Self::Except(_)
            | Self::IsInt(_)
            | Self::AnyInt(_)
            | Self::ExceptInt(_)
            | Self::IsBool(_)
            | Self::Prefix(_)
            | Self::Substring(_)
            | Self::Text(_)
            | Self::TextAny(_) => Slot::Match,
            Self::Range(_) | Self::During(_) => Slot::Range,
            Self::Radius { .. } => Slot::Radius,
            Self::Box { .. } => Slot::Box,
            Self::Count(_) | Self::Empty(_) | Self::Null(_) => Slot::Whole,
        }
    }

    fn valid(&self) -> bool {
        match self {
            Self::Any(v) | Self::Except(v) => !v.is_empty(),
            Self::AnyInt(v) | Self::ExceptInt(v) => !v.is_empty(),
            Self::Range(b) | Self::During(b) => !b.is_empty(),
            Self::Count(b) => !b.is_empty(),
            Self::Is(_)
            | Self::IsInt(_)
            | Self::IsBool(_)
            | Self::Prefix(_)
            | Self::Substring(_)
            | Self::Text(_)
            | Self::TextAny(_)
            | Self::Radius { .. }
            | Self::Box { .. }
            | Self::Empty(_)
            | Self::Null(_) => true,
        }
    }

    /// The strings a value is compared with whole.
    fn strings(&self) -> Option<&[String]> {
        if let Self::Is(s) = self {
            Some(std::slice::from_ref(s))
        } else if let Self::Any(list) | Self::Except(list) = self {
            Some(list)
        } else {
            None
        }
    }

    /// Whether an index of this kind answers the part. Any other part of an
    /// indexed field is still read from the payload.
    fn served(&self, kind: IndexKind) -> bool {
        match kind {
            IndexKind::Keyword => matches!(
                self,
                Self::Is(_) | Self::Any(_) | Self::Except(_) | Self::Prefix(_) | Self::Substring(_)
            ),
            IndexKind::Integer | IndexKind::Elements => matches!(
                self,
                Self::IsInt(_) | Self::AnyInt(_) | Self::ExceptInt(_) | Self::Range(_)
            ),
            IndexKind::Float => matches!(self, Self::Range(_)),
            IndexKind::Bool => matches!(self, Self::IsBool(_)),
            IndexKind::Text | IndexKind::Ranked => {
                matches!(self, Self::Text(_) | Self::TextAny(_))
            }
            IndexKind::Datetime => matches!(self, Self::During(_)),
            IndexKind::Geo => matches!(self, Self::Radius { .. } | Self::Box { .. }),
            // One string that is no UUID sends the whole list to the payload.
            IndexKind::Uuid => self
                .strings()
                .is_some_and(|list| list.iter().all(|s| uuid(s).is_some())),
        }
    }

    /// The part on one scalar (or object, or list within a list), as Qdrant's
    /// payload checker answers it without an index.
    fn holds(&self, v: &Value) -> bool {
        let string = |f: &dyn Fn(&str) -> bool| v.as_str().is_some_and(f);
        match self {
            Self::Is(s) => string(&|t| t == s),
            Self::Any(list) => string(&|t| list.iter().any(|s| s == t)),
            Self::Except(list) => !v.is_null() && !string(&|t| list.iter().any(|s| s == t)),
            Self::IsInt(n) => v.as_i64() == Some(*n),
            Self::AnyInt(list) => v.as_i64().is_some_and(|n| list.contains(&n)),
            Self::ExceptInt(list) => !v.is_null() && !v.as_i64().is_some_and(|n| list.contains(&n)),
            Self::IsBool(b) => v.as_bool() == Some(*b),
            Self::Prefix(s) => string(&|t| t.starts_with(s)),
            Self::Substring(s) => string(&|t| t.contains(s)),
            Self::Text(q) => string(&|t| {
                let (tokens, wanted) = (tokens(t), tokens(q));
                !wanted.is_empty() && wanted.iter().all(|w| tokens.contains(w))
            }),
            Self::TextAny(q) => string(&|t| {
                let tokens = tokens(t);
                self::tokens(q).iter().any(|w| tokens.contains(w))
            }),
            Self::Range(b) => v.as_f64().is_some_and(|n| b.each(half).contains(&n)),
            Self::During(b) => {
                string(&|t| instant(t).is_some_and(|us| b.each(|s| s * 1_000_000).contains(&us)))
            }
            Self::Radius { center, km } => {
                place(v).is_some_and(|p| distance_km(center.degrees(), p) <= f64::from(*km))
            }
            Self::Box {
                top_left,
                bottom_right,
            } => place(v).is_some_and(|(lon, lat)| {
                let ((west, north), (east, south)) = (top_left.degrees(), bottom_right.degrees());
                let within = if west > east {
                    lon > west || lon < east // over the date line
                } else {
                    lon > west && lon < east
                };
                within && lat > south && lat < north
            }),
            Self::Count(_) | Self::Empty(_) | Self::Null(_) => {
                unreachable!("reads the whole value")
            }
        }
    }

    /// The part on one value as an index of this kind stores it, false for a
    /// value it does not hold.
    fn indexed(&self, kind: IndexKind, v: &Value) -> bool {
        match kind {
            IndexKind::Integer | IndexKind::Elements => integer(v).is_some_and(|n| {
                if let Self::Range(b) = self {
                    // Both sides doubled: exact, where an f64 would round.
                    b.each(i128::from).contains(&(2 * i128::from(n)))
                } else {
                    self.holds(&n.into())
                }
            }),
            IndexKind::Uuid => v.as_str().and_then(uuid).is_some_and(|own| {
                let listed = self.strings().into_iter().flatten();
                listed.into_iter().any(|s| uuid(s) == Some(own)) != matches!(self, Self::Except(_))
            }),
            IndexKind::Keyword => v.is_string() && self.holds(v),
            IndexKind::Float
            | IndexKind::Text
            | IndexKind::Ranked
            | IndexKind::Datetime
            | IndexKind::Geo
            | IndexKind::Bool => self.holds(v),
        }
    }

    /// The part on what one path resolves to, `None` for an absent key.
    fn on(&self, kind: Option<IndexKind>, v: Option<&Value>) -> bool {
        let list = v.and_then(Value::as_array);
        let null = v.is_none_or(Value::is_null);
        if let Self::Count(b) = self {
            let n = if null { 0 } else { list.map_or(1, Vec::len) };
            b.each(usize::from).contains(&n)
        } else if let Self::Empty(want) = self {
            (null || list.is_some_and(Vec::is_empty)) == *want
        } else if let Self::Null(want) = self {
            // An absent key holds no null.
            let any = list.is_some_and(|l| l.iter().any(Value::is_null));
            (v.is_some() && null || any) == *want
        } else {
            let values = list.map_or(v.map_or(&[][..], std::slice::from_ref), Vec::as_slice);
            let kind = kind.filter(|k| self.served(*k));
            values
                .iter()
                .any(|v| kind.map_or_else(|| self.holds(v), |k| self.indexed(k, v)))
        }
    }
}

/// `single` refuses a second part: at the pin an index that serves one part
/// answers for the whole condition, where Strawmann reads the other part too.
pub fn valid(field: Field, parts: &[Part], single: bool) -> bool {
    let once = |(i, p): (usize, &Part)| !parts[..i].iter().any(|q| q.slot() == p.slot());
    !parts.is_empty()
        && parts.iter().all(Part::valid)
        && parts.iter().enumerate().all(once)
        && (parts.len() == 1
            || (!single && field != Field::Items && parts.iter().all(|p| p.slot() != Slot::Whole)))
}

fn elements(value: Option<&Value>) -> impl Iterator<Item = &Value> {
    value.and_then(Value::as_array).into_iter().flatten()
}

/// Whether one element of the items meets every part. Only an index that keeps
/// elements apart can answer, and it counts no values: a count sends every part
/// beside it to the payload.
pub fn one_element(kind: Option<IndexKind>, parts: &[Part], value: Option<&Value>) -> bool {
    let kind = kind.filter(|k| serves_together(*k, parts));
    elements(value).any(|e| parts.iter().all(|p| p.on(kind, e.get("n"))))
}

fn serves_together(kind: IndexKind, parts: &[Part]) -> bool {
    kind == IndexKind::Elements && !parts.iter().any(|p| matches!(p, Part::Count(_)))
}

/// `one_element` takes conditions of one part each. Qdrant can draw the
/// candidates of a filter from an index that does not serve it whole, and loses
/// the points it lacks for these three: it answers them, and their negation,
/// without the same points. `beside` is that index, when Qdrant is compared.
pub fn valid_together(beside: Option<IndexKind>, parts: &[Part]) -> bool {
    let loses = |p: &Part| matches!(p, Part::Range(_) | Part::Empty(true) | Part::Null(false));
    !parts.is_empty()
        && parts.iter().all(Part::valid)
        && (beside.is_none_or(|k| serves_together(k, parts)) || !parts.iter().any(loses))
}

/// Whether a payload value satisfies the condition, given the field's index.
pub fn matches(
    field: Field,
    kind: Option<IndexKind>,
    parts: &[Part],
    value: Option<&Value>,
) -> bool {
    let found: Vec<&Value> = match field {
        Field::Items => elements(value).filter_map(|v| v.get("n")).collect(),
        Field::Num
        | Field::Word
        | Field::Text
        | Field::When
        | Field::Place
        | Field::Uid
        | Field::Flag => value.into_iter().collect(),
    };
    let each = |p: &Part| found.iter().any(|v| p.on(kind, Some(v)));
    parts.iter().any(|p| {
        // Each element has a value or not, a null or not. No element, neither.
        if let (Part::Empty(_) | Part::Null(_), Some(IndexKind::Elements)) = (p, kind) {
            return elements(value).any(|e| p.on(None, e.get("n")));
        }
        if found.is_empty() {
            return p.on(None, None);
        }
        // Beside any index, a second one records whether the path holds a
        // value and whether it holds a null, each over all it reaches.
        if let (Part::Empty(want), Some(_)) = (p, kind) {
            return each(&Part::Empty(false)) != *want;
        }
        if let (Part::Null(want), Some(_)) = (p, kind) {
            return each(&Part::Null(true)) == *want;
        }
        // A text index holds the strings of an array as one document.
        if let (Part::Text(_), Some(IndexKind::Text | IndexKind::Ranked)) = (p, kind) {
            let scalars = found.iter().flat_map(|v| match v.as_array() {
                Some(list) => list.iter().collect(),
                None => vec![*v],
            });
            let text: Vec<_> = scalars.filter_map(Value::as_str).collect();
            return p.holds(&text.join(" ").into());
        }
        each(p)
    })
}

fn half(n: i64) -> f64 {
    n as f64 / 2.0
}

fn integer(v: &Value) -> Option<i64> {
    let whole = |f: f64| (f.fract() == 0.0 && f.abs() < 9.0e18).then_some(f as i64);
    v.as_i64().or_else(|| v.as_f64().and_then(whole))
}

/// The word tokenizer with lowercasing, the default with and without an index.
fn tokens(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .map(str::to_lowercase)
        .collect()
}

/// Hex digits with or without dashes, braces or the URN prefix.
fn uuid(s: &str) -> Option<u128> {
    let bare = s.strip_prefix("urn:uuid:").unwrap_or(s);
    let bare = bare
        .strip_prefix('{')
        .and_then(|s| s.strip_suffix('}'))
        .unwrap_or(bare);
    let hex: String = bare.chars().filter(|c| *c != '-').collect();
    (hex.len() == 32).then(|| u128::from_str_radix(&hex, 16).ok())?
}

fn place(v: &Value) -> Option<(f64, f64)> {
    Some((v.get("lon")?.as_f64()?, v.get("lat")?.as_f64()?))
}

fn distance_km(a: (f64, f64), b: (f64, f64)) -> f64 {
    let (lat_a, lat_b) = (a.1.to_radians(), b.1.to_radians());
    let half_lon = ((b.0 - a.0).to_radians() / 2.0).sin();
    let half_lat = ((lat_b - lat_a) / 2.0).sin();
    let h = half_lat * half_lat + lat_a.cos() * lat_b.cos() * half_lon * half_lon;
    2.0 * 6371.0 * h.sqrt().asin()
}

/// Every datetime spelling the generator writes, with its instant in
/// microseconds. A table, not a parser: a parser here could share a bug with
/// the ones it checks.
pub const INSTANTS: [(&str, Option<i64>); 10] = [
    ("2024-01-01T00:00:00Z", Some(1_704_067_200_000_000)),
    ("2024-01-01", Some(1_704_067_200_000_000)),
    ("2024-01-01 01:00", Some(1_704_070_800_000_000)),
    ("2024-01-01T01:00:00+01:00", Some(1_704_067_200_000_000)),
    ("2023-12-31T23:30:00-0030", Some(1_704_067_200_000_000)),
    ("2024-01-01T00:00:00.5", Some(1_704_067_200_500_000)),
    ("2024-02-29 12:00:00", Some(1_709_208_000_000_000)),
    ("1969-12-31T23:59:59Z", Some(-1_000_000)),
    ("2023-02-29", None),
    ("yesterday", None),
];

fn instant(s: &str) -> Option<i64> {
    INSTANTS.iter().find(|(t, _)| *t == s)?.1
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn on(field: Field, kind: Option<IndexKind>, part: &Part, v: &Value) -> bool {
        matches(field, kind, std::slice::from_ref(part), Some(v))
    }

    #[test]
    fn an_index_answers_only_from_the_values_it_holds() {
        let is = |n| Part::IsInt(n);
        assert!(!on(Field::Num, None, &is(1), &json!(1.0)));
        assert!(on(
            Field::Num,
            Some(IndexKind::Integer),
            &is(1),
            &json!(1.0)
        ));
        let not_red = Part::Except(vec!["red".into()]);
        for (value, bare, keyword) in [
            (json!(true), true, false),
            (json!([["red"]]), true, false),
            (json!(["red", "blue"]), true, true),
            (json!(["red", null]), false, false),
            (json!(null), false, false),
        ] {
            assert_eq!(on(Field::Word, None, &not_red, &value), bare, "{value}");
            let indexed = on(Field::Word, Some(IndexKind::Keyword), &not_red, &value);
            assert_eq!(indexed, keyword, "{value}");
        }
        let past = Part::Range(Bounds {
            gt: Some(1 << 54),
            ..Default::default()
        });
        let next = json!((1_i64 << 53) + 1);
        assert!(!on(Field::Num, None, &past, &next));
        assert!(on(Field::Num, Some(IndexKind::Integer), &past, &next));
    }

    #[test]
    fn a_text_index_reads_an_array_as_one_document() {
        let both = json!(["ROSE, blue", "Red rose"]);
        let query = Part::Text("red-blue".into());
        assert!(!on(Field::Text, None, &query, &both));
        assert!(on(Field::Text, Some(IndexKind::Text), &query, &both));
        assert!(!on(
            Field::Text,
            Some(IndexKind::Text),
            &query,
            &json!(["red"])
        ));
    }

    #[test]
    fn below_an_array_an_index_reads_all_values_at_once_but_does_not_count() {
        let none = Part::Count(Bounds {
            lt: Some(1),
            ..Default::default()
        });
        let values = [
            json!([{"n": 1}, {}]),
            json!([{"n": 1}, {"n": null}]),
            json!([]),
        ];
        for (part, bare, indexed) in [
            (Part::Empty(true), [false, true, true], [false, false, true]),
            (Part::Null(false), [true, true, true], [true, false, true]),
            (none, [false, true, true], [false, true, true]),
        ] {
            for (i, v) in values.iter().enumerate() {
                assert_eq!(on(Field::Items, None, &part, v), bare[i], "{part:?} {v}");
                let got = on(Field::Items, Some(IndexKind::Integer), &part, v);
                assert_eq!(got, indexed[i], "{part:?} {v} indexed");
            }
        }
    }

    #[test]
    fn an_index_of_elements_answers_for_each_but_does_not_count() {
        let none = Part::Count(Bounds {
            lt: Some(1),
            ..Default::default()
        });
        let values = [
            json!([{"n": 1}, {}]),
            json!([{"n": 1.0}, {"n": null}]),
            json!([{}]),
            json!([]),
        ];
        let kind = Some(IndexKind::Elements);
        for (part, want) in [
            (Part::Empty(true), [true, true, true, false]),
            (Part::Empty(false), [true, true, false, false]),
            (Part::Null(true), [false, true, false, false]),
            (Part::Null(false), [true, true, true, false]),
            (none.clone(), [false, true, true, true]),
            (Part::IsInt(1), [true, true, false, false]),
        ] {
            for (v, want) in values.iter().zip(want) {
                assert_eq!(on(Field::Items, kind, &part, v), want, "{part:?} {v}");
            }
        }
        let one = Part::IsInt(1);
        let filled = Part::Empty(false);
        let few = Part::Count(Bounds {
            lte: Some(1),
            ..Default::default()
        });
        let together = |kind, parts: &[&Part], v| {
            let parts: Vec<_> = parts.iter().copied().cloned().collect();
            one_element(kind, &parts, Some(v))
        };
        // Not on two elements at once.
        assert!(!together(kind, &[&one, &none], &values[0]));
        assert!(together(kind, &[&one, &filled], &values[1]));
        // Without the index, or beside a count, 1.0 is not the integer 1.
        assert!(!together(
            Some(IndexKind::Integer),
            &[&one, &filled],
            &values[1]
        ));
        assert!(!together(kind, &[&one, &few], &values[1]));
    }

    #[test]
    fn a_comparison_leaves_out_what_qdrant_answers_by_its_plan() {
        let missing = [Part::Empty(true)];
        let counted = [
            Part::Empty(true),
            Part::Count(Bounds {
                lt: Some(2),
                ..Default::default()
            }),
        ];
        assert!(valid_together(None, &counted));
        assert!(valid_together(Some(IndexKind::Elements), &missing));
        assert!(!valid_together(Some(IndexKind::Elements), &counted));
        assert!(!valid_together(Some(IndexKind::Integer), &missing));
        assert!(valid_together(Some(IndexKind::Integer), &[Part::IsInt(1)]));
    }

    #[test]
    fn two_parts_are_ored_and_refused_beside_an_index() {
        let parts = [
            Part::Text("rose".into()),
            Part::Radius {
                center: Point { lon: 0, lat: 0 },
                km: 60,
            },
        ];
        for (value, want) in [
            (json!("a Rose"), true),
            (json!({"lon": 0.0, "lat": 0}), true),
            (json!({"lon": 1.0, "lat": 0}), false),
            (json!("rosebud"), false),
        ] {
            assert_eq!(matches(Field::Place, None, &parts, Some(&value)), want);
        }
        assert!(valid(Field::Place, &parts, false));
        assert!(!valid(Field::Place, &parts, true));
        let twice = [Part::IsInt(1), Part::Is("a".into())];
        assert!(!valid(Field::Num, &twice, false));
    }

    #[test]
    fn a_boolean_matches_in_a_list_but_not_as_a_word() {
        let part = Part::IsBool(true);
        for kind in [None, Some(IndexKind::Bool)] {
            for (value, want) in [
                (json!(true), true),
                (json!([false, true]), true),
                (json!([[true]]), false),
                (json!(false), false),
                (json!("true"), false),
                (json!(1), false),
            ] {
                assert_eq!(on(Field::Flag, kind, &part, &value), want, "{value}");
            }
        }
    }

    #[test]
    fn uuids_compare_by_value_only_under_their_index() {
        let part = Part::Is("{5C4704CD-9098-4C78-A401-AC7D3F26735F}".into());
        let value = json!("5c4704cd-9098-4c78-a401-ac7d3f26735f");
        assert!(!on(Field::Uid, None, &part, &value));
        assert!(on(Field::Uid, Some(IndexKind::Uuid), &part, &value));
        assert_eq!(uuid("red"), None);
    }

    #[test]
    fn boxes_and_circles_cross_the_date_line() {
        let near = json!({"lon": -179.0, "lat": 0.0});
        let area = Part::Box {
            top_left: Point { lon: 357, lat: 3 },
            bottom_right: Point { lon: -357, lat: -3 },
        };
        let circle = Part::Radius {
            center: Point { lon: 358, lat: 0 },
            km: 300,
        };
        for part in [area, circle] {
            assert!(on(Field::Place, None, &part, &near));
            assert!(!on(
                Field::Place,
                None,
                &part,
                &json!({"lon": 0.0, "lat": 0.0})
            ));
        }
    }
}

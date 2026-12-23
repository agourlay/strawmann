//! Filters and field conditions, as the protocol writes them.
use super::id;
use crate::model::fields::{Bounds, Field, Part, Point};
use crate::model::state::Predicate;
use qdrant_client::qdrant as q;

pub fn filter(f: &Predicate) -> q::Filter {
    use q::Condition as C;
    let tag = |s: &String| C::matches("tag", s.clone());
    let rank = |n: i16| {
        C::range(
            "rank",
            q::Range {
                gte: Some(n.into()),
                ..Default::default()
            },
        )
    };
    q::Filter::must(match f {
        Predicate::Offer(shop, price) => vec![C::nested(
            "meta.offers",
            q::Filter::must([
                C::matches("shop", shop.clone()),
                C::range(
                    "price",
                    q::Range {
                        lte: Some((*price).into()),
                        ..Default::default()
                    },
                ),
            ]),
        )],
        Predicate::Field { field, parts } => vec![field_condition(field.path(), parts).into()],
        Predicate::Element(parts) => {
            let each = |p| field_condition("n", std::slice::from_ref(p)).into();
            let all: Vec<C> = parts.iter().map(each).collect();
            vec![C::nested(Field::Items.name(), q::Filter::must(all))]
        }
        Predicate::Ids(ids) => vec![C::has_id(ids.iter().copied().map(id))],
        Predicate::Except(tags) => vec![C::matches(
            "tag",
            q::r#match::MatchValue::ExceptKeywords(q::RepeatedStrings {
                strings: tags.clone(),
            }),
        )],
        Predicate::Not(condition) => return q::Filter::must_not([filter(condition).into()]),
        Predicate::MinShould {
            minimum,
            conditions,
        } => {
            return q::Filter::min_should(
                u64::from(*minimum),
                conditions.iter().map(|c| filter(c).into()),
            );
        }
        Predicate::Tag(t) => vec![tag(t)],
        Predicate::AtLeast(n) => vec![rank(*n)],
        Predicate::Both(t, n) => vec![tag(t), rank(*n)],
        Predicate::Has(s) => vec![C::has_vector(s.name())],
        Predicate::MissingTag => vec![C::is_empty("tag")],
        Predicate::Prefix(s) => vec![C::matches_prefix("tag", s.clone())],
    })
}

fn field_condition(key: &str, parts: &[Part]) -> q::FieldCondition {
    use q::r#match::MatchValue;
    let mut out = q::FieldCondition {
        key: key.into(),
        ..Default::default()
    };
    let point = |p: Point| {
        let (lon, lat) = p.degrees();
        Some(q::GeoPoint { lon, lat })
    };
    let strings = |s: &[String]| q::RepeatedStrings {
        strings: s.to_vec(),
    };
    let integers = |n: &[i64]| q::RepeatedIntegers {
        integers: n.to_vec(),
    };
    for part in parts {
        let matched = match part {
            Part::Is(s) => MatchValue::Keyword(s.clone()),
            Part::Any(list) => MatchValue::Keywords(strings(list)),
            Part::Except(list) => MatchValue::ExceptKeywords(strings(list)),
            Part::IsInt(n) => MatchValue::Integer(*n),
            Part::AnyInt(list) => MatchValue::Integers(integers(list)),
            Part::ExceptInt(list) => MatchValue::ExceptIntegers(integers(list)),
            Part::IsBool(b) => MatchValue::Boolean(*b),
            Part::Prefix(s) => MatchValue::Prefix(s.clone()),
            Part::Substring(s) => MatchValue::Substring(s.clone()),
            Part::Text(s) => MatchValue::Text(s.clone()),
            Part::TextAny(s) => MatchValue::TextAny(s.clone()),
            Part::Range(b) => {
                let Bounds { gt, gte, lt, lte } = b.each(|n| n as f64 / 2.0);
                out.range = Some(q::Range { gt, gte, lt, lte });
                continue;
            }
            Part::During(b) => {
                let Bounds { gt, gte, lt, lte } =
                    b.each(|seconds| q::Timestamp { seconds, nanos: 0 });
                out.datetime_range = Some(q::DatetimeRange { gt, gte, lt, lte });
                continue;
            }
            Part::Radius { center, km } => {
                out.geo_radius = Some(q::GeoRadius {
                    center: point(*center),
                    radius: f32::from(*km) * 1000.0,
                });
                continue;
            }
            Part::Box {
                top_left,
                bottom_right,
            } => {
                out.geo_bounding_box = Some(q::GeoBoundingBox {
                    top_left: point(*top_left),
                    bottom_right: point(*bottom_right),
                });
                continue;
            }
            Part::Count(b) => {
                let Bounds { gt, gte, lt, lte } = b.each(u64::from);
                out.values_count = Some(q::ValuesCount { gt, gte, lt, lte });
                continue;
            }
            Part::Empty(want) => {
                out.is_empty = Some(*want);
                continue;
            }
            Part::Null(want) => {
                out.is_null = Some(*want);
                continue;
            }
        };
        out.r#match = Some(q::Match {
            match_value: Some(matched),
        });
    }
    out
}

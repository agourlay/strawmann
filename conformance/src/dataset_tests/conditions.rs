//! The condition grammar: parsed, turned into the Qdrant filter a query is sent
//! with, and matched against a payload.

use super::*;

/// One `match` value, typed the way Qdrant's `MatchValue` is.
#[derive(Clone, Debug, PartialEq)]
pub enum Exact {
    Keyword(String),
    Integer(i64),
    Boolean(bool),
}

/// A `match_any` list: Qdrant has keyword and integer lists, nothing mixed.
#[derive(Clone, Debug, PartialEq)]
pub enum AnyOf {
    Keywords(Vec<String>),
    Integers(Vec<i64>),
}

/// One field condition of the grammar.
#[derive(Clone, Debug, PartialEq)]
pub enum Cond {
    Match {
        key: String,
        value: Exact,
    },
    MatchAny {
        key: String,
        any: AnyOf,
    },
    Range {
        key: String,
        lt: Option<f64>,
        gt: Option<f64>,
        lte: Option<f64>,
        gte: Option<f64>,
    },
}

/// A record's `conditions`: `and` as `must`, `or` as `should`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Conditions {
    pub must: Vec<Cond>,
    pub should: Vec<Cond>,
}

/// Parse a record's `conditions`. `Ok(None)` is an unconditioned query: the
/// field absent, `null`, `{}`, or clauses that hold no entries.
pub fn parse_conditions(v: Option<&Value>) -> Result<Option<Conditions>, String> {
    let obj = match v {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::Object(o)) => o,
        Some(other) => return Err(format!("conditions is not an object: {other}")),
    };
    let mut c = Conditions::default();
    for (clause, entries) in obj {
        let out = match clause.as_str() {
            "and" => &mut c.must,
            "or" => &mut c.should,
            other => {
                return Err(format!(
                    "clause `{other}` is not part of the grammar (only `and` and `or`)"
                ));
            }
        };
        let entries = entries
            .as_array()
            .ok_or_else(|| format!("`{clause}` is not an array"))?;
        for entry in entries {
            let entry = entry
                .as_object()
                .ok_or_else(|| format!("an `{clause}` entry is not an object: {entry}"))?;
            for (field, spec) in entry {
                let spec = spec
                    .as_object()
                    .ok_or_else(|| format!("`{field}`: condition is not an object: {spec}"))?;
                for (kind, criteria) in spec {
                    out.push(parse_one(field, kind, criteria)?);
                }
            }
        }
    }
    if c.must.is_empty() && c.should.is_empty() {
        return Ok(None);
    }
    Ok(Some(c))
}

fn parse_one(field: &str, kind: &str, criteria: &Value) -> Result<Cond, String> {
    let key = field.to_string();
    match kind {
        "match" => {
            let v = criteria
                .get("value")
                .ok_or_else(|| format!("`{field}`: match has no `value`: {criteria}"))?;
            let value = match v {
                Value::String(s) => Exact::Keyword(s.clone()),
                Value::Bool(b) => Exact::Boolean(*b),
                Value::Number(n) if n.is_i64() || n.is_u64() => Exact::Integer(
                    n.as_i64()
                        .ok_or_else(|| format!("`{field}`: match value {n} does not fit an i64"))?,
                ),
                other @ (Value::Null | Value::Number(_) | Value::Array(_) | Value::Object(_)) => {
                    return Err(format!(
                        "`{field}`: match on {other} is refused: Qdrant matches keywords, \
                         integers and booleans, and has no exact float match"
                    ));
                }
            };
            Ok(Cond::Match { key, value })
        }
        "match_any" => {
            let any = criteria
                .get("any")
                .and_then(Value::as_array)
                .ok_or_else(|| format!("`{field}`: match_any has no `any` array: {criteria}"))?;
            let any = if any.iter().all(Value::is_string) {
                AnyOf::Keywords(
                    any.iter()
                        .map(|v| v.as_str().expect("checked").to_string())
                        .collect(),
                )
            } else if any.iter().all(Value::is_i64) {
                AnyOf::Integers(any.iter().map(|v| v.as_i64().expect("checked")).collect())
            } else {
                return Err(format!(
                    "`{field}`: match_any over {criteria} is refused: Qdrant takes a list \
                     of keywords or a list of integers, not a mix"
                ));
            };
            Ok(Cond::MatchAny { key, any })
        }
        "range" => {
            let bounds = criteria
                .as_object()
                .ok_or_else(|| format!("`{field}`: range is not an object: {criteria}"))?;
            let (mut lt, mut gt, mut lte, mut gte) = (None, None, None, None);
            for (b, v) in bounds {
                let slot = match b.as_str() {
                    "lt" => &mut lt,
                    "gt" => &mut gt,
                    "lte" => &mut lte,
                    "gte" => &mut gte,
                    other => return Err(format!("`{field}`: range bound `{other}` is unknown")),
                };
                *slot = match v {
                    Value::Null => None,
                    Value::Number(n) => n.as_f64(),
                    // parser.py reads a string bound as a datetime, which is a
                    // `datetime_range` in Qdrant, not a numeric `range`.
                    Value::String(s) => {
                        return Err(format!(
                            "`{field}`: range bound `{b}` is the string {s:?}, a datetime \
                             range, which this reader refuses"
                        ));
                    }
                    other @ (Value::Bool(_) | Value::Array(_) | Value::Object(_)) => {
                        return Err(format!("`{field}`: range bound `{b}` is {other}"));
                    }
                };
            }
            Ok(Cond::Range {
                key,
                lt,
                gt,
                lte,
                gte,
            })
        }
        "match_text" => Err(format!(
            "`{field}`: match_text is refused: a full-text match is a tokenizer \
             question, and neither the oracle nor this sweep models one"
        )),
        "geo" => Err(format!(
            "`{field}`: geo conditions are refused: no benchmark payload carries one \
             and the oracle has no geo semantics"
        )),
        other => Err(format!("`{field}`: condition type `{other}` is unknown")),
    }
}

impl Cond {
    /// The Qdrant condition. Keywords go out as `Keyword` explicitly:
    /// qdrant-client's `From<String> for MatchValue` turns any value holding
    /// whitespace into a full-text match, the defect findings 55 records in
    /// bfb ("Light Orange", 4,255 of h-and-m's 10,000 queries).
    fn to_condition(&self) -> Condition {
        match self {
            Cond::Match { key, value } => Condition::matches(
                key.clone(),
                match value {
                    Exact::Keyword(s) => MatchValue::Keyword(s.clone()),
                    Exact::Integer(i) => MatchValue::Integer(*i),
                    Exact::Boolean(b) => MatchValue::Boolean(*b),
                },
            ),
            Cond::MatchAny { key, any } => Condition::matches(
                key.clone(),
                match any {
                    AnyOf::Keywords(v) => MatchValue::from(v.clone()),
                    AnyOf::Integers(v) => MatchValue::from(v.clone()),
                },
            ),
            Cond::Range {
                key,
                lt,
                gt,
                lte,
                gte,
            } => Condition::range(
                key.clone(),
                Range {
                    lt: *lt,
                    gt: *gt,
                    lte: *lte,
                    gte: *gte,
                },
            ),
        }
    }

    /// Whether a payload satisfies this condition, as Qdrant decides it: an
    /// array value matches when any element does, a missing key never does.
    fn holds(&self, payload: &Value) -> bool {
        let key = match self {
            Cond::Match { key, .. } | Cond::MatchAny { key, .. } | Cond::Range { key, .. } => key,
        };
        let Some(v) = payload.get(key) else {
            return false;
        };
        match v {
            Value::Array(items) => items.iter().any(|x| self.holds_scalar(x)),
            Value::Null
            | Value::Bool(_)
            | Value::Number(_)
            | Value::String(_)
            | Value::Object(_) => self.holds_scalar(v),
        }
    }

    fn holds_scalar(&self, x: &Value) -> bool {
        match self {
            Cond::Match { value, .. } => match value {
                Exact::Keyword(s) => x.as_str() == Some(s.as_str()),
                Exact::Integer(i) => x.as_i64() == Some(*i),
                Exact::Boolean(b) => x.as_bool() == Some(*b),
            },
            Cond::MatchAny { any, .. } => match any {
                AnyOf::Keywords(v) => x.as_str().is_some_and(|s| v.iter().any(|k| k == s)),
                AnyOf::Integers(v) => x.as_i64().is_some_and(|i| v.contains(&i)),
            },
            Cond::Range {
                lt, gt, lte, gte, ..
            } => {
                let Some(f) = x.as_f64() else {
                    return false;
                };
                lt.is_none_or(|b| f < b)
                    && gt.is_none_or(|b| f > b)
                    && lte.is_none_or(|b| f <= b)
                    && gte.is_none_or(|b| f >= b)
            }
        }
    }
}

impl Conditions {
    pub fn to_filter(&self) -> Filter {
        Filter {
            must: self.must.iter().map(Cond::to_condition).collect(),
            should: self.should.iter().map(Cond::to_condition).collect(),
            ..Default::default()
        }
    }

    /// Qdrant's reading: every `must`, and at least one `should` when there
    /// are any.
    pub fn matches(&self, payload: &Value) -> bool {
        self.must.iter().all(|c| c.holds(payload))
            && (self.should.is_empty() || self.should.iter().any(|c| c.holds(payload)))
    }
}

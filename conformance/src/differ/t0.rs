//! §8.5 T0: wire conformance.

use super::*;

/// §8.5 T0: "Compare as proto trees with an explicit ignore-list (timings,
/// versions, commit hashes)."
///
/// The ignore-list is the whole reason this is a struct comparison rather than
/// a byte comparison: `time` differs by construction on every call, and
/// comparing it would make T0 fail always and therefore mean nothing.
pub fn compare_shape(ours: &WireShape, theirs: &WireShape) -> TierResult {
    let mut problems: Vec<String> = Vec::new();

    if ours.result_count != theirs.result_count {
        problems.push(format!(
            "result count {} vs {}",
            ours.result_count, theirs.result_count
        ));
    }
    if ours.id_variant != theirs.id_variant {
        problems.push(format!(
            "id variant {:?} vs {:?}",
            ours.id_variant, theirs.id_variant
        ));
    }
    // `time` must be *present*; its value is on the ignore-list. §2: bfb reads
    // it as the server-side timing, so an absent field silently zeroes the
    // "server_timings" histogram.
    if ours.has_time != theirs.has_time {
        problems.push(format!(
            "time presence {} vs {}",
            ours.has_time, theirs.has_time
        ));
    }
    if ours.has_payload != theirs.has_payload {
        problems.push(format!(
            "payload presence {} vs {}",
            ours.has_payload, theirs.has_payload
        ));
    }
    if ours.status_code != theirs.status_code {
        problems.push(format!(
            "gRPC status {} vs {}",
            ours.status_code, theirs.status_code
        ));
    }

    TierResult {
        advisory: false,
        tier: Tier::T0Wire,
        passed: problems.is_empty(),
        detail: if problems.is_empty() {
            "shapes identical (timings and versions on the ignore-list)".into()
        } else {
            problems.join("; ")
        },
        distribution: None,
    }
}

/// What `Engine::wire_probes` sends, in its order: a valid query, and two
/// each engine must refuse with the same status.
pub const T0_PROBES: [&str; 3] = ["valid query", "wrong dimension", "missing collection"];

/// What the valid query's answer must hold, beyond the two engines agreeing:
/// two refusals, or two empty answers, agree too.
fn unanswered(s: &WireShape) -> Option<String> {
    if s.status_code != crate::engine::GRPC_OK {
        Some(format!("refused by both engines (gRPC {})", s.status_code))
    } else if s.result_count == 0 {
        Some("answered with no point by both engines".into())
    } else if s.id_variant != IdVariant::Num || !s.has_payload {
        Some("answered without numeric ids or payloads by both engines".into())
    } else {
        None
    }
}

/// T0 over every probe: each pair of shapes as `compare_shape` judges it, the
/// problems named by probe. The first must be answered in full. Every probe
/// after the first must be refused by both engines, as text T0 requires: two
/// engines that both answer a wrong-dimension query agree, and are both wrong.
pub fn compare_probes(ours: &[WireShape], theirs: &[WireShape]) -> TierResult {
    let mut problems = Vec::new();
    for (i, ((probe, a), b)) in T0_PROBES.iter().zip(ours).zip(theirs).enumerate() {
        let r = compare_shape(a, b);
        if !r.passed {
            problems.push(format!("{probe}: {}", r.detail));
        } else if i == 0 {
            problems.extend(unanswered(a).map(|why| format!("{probe}: {why}")));
        } else if a.status_code == crate::engine::GRPC_OK {
            problems.push(format!("{probe}: answered by both engines, not refused"));
        }
    }
    if ours.len() != T0_PROBES.len() || theirs.len() != T0_PROBES.len() {
        problems.push(format!(
            "{} and {} probe answers for {} probes",
            ours.len(),
            theirs.len(),
            T0_PROBES.len()
        ));
    }
    TierResult {
        advisory: false,
        tier: Tier::T0Wire,
        passed: problems.is_empty(),
        detail: if problems.is_empty() {
            format!(
                "shapes identical over {} (timings and versions on the ignore-list)",
                T0_PROBES.join(", ")
            )
        } else {
            problems.join("; ")
        },
        distribution: None,
    }
}

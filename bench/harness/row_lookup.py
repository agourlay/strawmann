"""What §4's tables say about a row, by its id: its name, its collection, and
the rules the join applies to it."""

from __future__ import annotations

import contextlib
import re


def _table() -> list:
    """§4's rows from `workloads.table`, imported here rather than at the top
    with the rest, or [] where `workloads` cannot be imported at all."""
    try:
        from workloads import table
    except ImportError:  # pragma: no cover - only if run from outside bench/harness
        return []
    return table()


def recall_required_of() -> dict[str, bool]:
    """Which rows §7.4's rule applies to, from §4's table.

    A ratio needs equal recall wherever recall is defined: an approximate
    search of the dataset's queries. Exempt, and saying why: W0 (d=4 random
    plumbing floor, no relevance), exact rows (recall 1.0 by construction on
    both sides), scroll (no ranking). A row not in the table is not exempt.
    """
    out = {}
    for w in _table():
        if w.upload_only:
            continue
        # W16 searches through bfb's config file, which spells no `--search`.
        # Filed as "not a search", it skipped the equal-recall rule, and laion
        # 1112 printed 1.17x at recall 0.9551 against 0.9710.
        searches = "--search" in w.args or w.dataset_tests == "search"
        exempt = (w.id == "W0" or "--search-exact" in w.args or "--scroll" in w.args
                  or not searches)
        out[w.id] = not exempt
    return out


def collection_of() -> dict[str, str]:
    """Which collection each row searches, from §4's one definition."""
    rows = _table()
    if not rows:
        return {}
    from workloads import collection_of as _coll
    out = {}
    for w in rows:
        c = _coll(w)
        if c:
            out[w.id] = c
    return out


def recall_joinable_of() -> dict[str, bool]:
    return {w.id: w.recall_joinable for w in _table()}


def needs_payload_index_of() -> dict[str, bool]:
    """`Workload.needs_payload_index` per row, for rows measured before it was
    recorded — the same fallback `ratio_policy_of` exists for, and for the same
    reason: the check must cover the results already on disk."""
    return {w.id: w.needs_payload_index for w in _table() if w.needs_payload_index}


def payload_index_suppressed_of() -> dict[str, bool]:
    """`payload_index_suppressed` per row, the same fallback for rows on disk."""
    rows = _table()
    if not rows:
        return {}
    from workloads import payload_index_suppressed
    return {w.id: True for w in rows if payload_index_suppressed(w)}


def ratio_policy_of() -> dict[str, str]:
    """`Workload.ratio_policy` per row, for rows measured before it was recorded."""
    return {w.id: w.ratio_policy for w in _table() if w.ratio_policy}


#: Rows §4's table no longer carries, and what they were. A result set is an
#: archive: `W4-rps500` was a real row measured at a constant 500/s before the
#: arms became §4's fractions of measured saturation, and a table rendered over
#: that archive must still name it. Without this the regenerated block printed
#: those three rows with an empty description, which reads as a row nobody
#: bothered to describe rather than a row the table has moved on from.
RETIRED_PURPOSES = {
    "W4-rps500": "search, fixed 500/s (open loop, pre-§4 constant rate)",
    "W4-rps1000": "search, fixed 1000/s (open loop, pre-§4 constant rate)",
    "W4-rps2000": "search, fixed 2000/s (open loop, pre-§4 constant rate)",
}

#: A harness collection name (`bench2`, `bench12`, `bench14t1`) in prose.
_COLLECTION_NAME = re.compile(r"\bbench\w+\b")


def reader_purpose(text: str) -> str:
    """§4's purpose as a reader gets it: "~1% of bench12" and "search bench2
    while" named a harness collection the page never introduces. The
    collection table keeps the names, where they are the subject."""
    return _COLLECTION_NAME.sub("the collection", text)


def purpose_of() -> dict[str, str]:
    """§4's own name for each row, read from the one definition of the table,
    plus the retired ids an archived result set may still contain, as a
    reader gets it (`reader_purpose`)."""
    return {k: reader_purpose(v)
            for k, v in {**RETIRED_PURPOSES, **{w.id: w.purpose for w in _table()}}.items()}


#: The upload rows of §4's own table, which every host can name: the floor
#: `_upload_rows` adds to, so a host that cannot build a table loses nothing.
_BASE_UPLOAD_ROWS = ("W0-upload", "W1", "W2", "W6-upload", "W7-upload", "W7-2bit-upload",
                     "W7-1p5bit-upload", "W8-upload", "W14-1bit-upload", "W14-1p5bit-upload",
                     "W14-2bit-upload", "W14-4bit-upload", "W12-upload", "W15-upload",
                     "W16-upload")


def _all_workloads() -> list:
    """The rows of every table, `FEATURES` or not, the run's own table first.

    A table that cannot be built here (a feature table under a text corpus,
    which has no vector file to name) is skipped: its rows cannot be on a
    page this process renders.
    """
    import workloads
    out = []
    for t in (workloads.table, workloads.text_table, *workloads.FEATURE_TABLES.values()):
        with contextlib.suppress(SystemExit, OSError, ValueError):
            out += t()
    return out


def _upload_rows() -> tuple[str, ...]:
    """Every row `Workload.upload_only` marks, in table order.

    A hand list stopped at W16-upload, so W17 to W28's upload rows (and
    W23-delete) printed as throughput rows reading "ok" and missed the ingest
    table and the noise coverage. Read from the tables instead: the corpus
    table, the BM25 table, and every feature table whatever `FEATURES` says.
    """
    ids = list(_BASE_UPLOAD_ROWS)
    ids += [w.id for w in _all_workloads() if w.upload_only and w.id not in ids]
    return tuple(ids)


#: Upload and index rows: a duration, not a query rate.
UPLOAD_ROWS = _upload_rows()

_PURPOSES = None

#: Variant rows carry their own description where inheriting the base row's
#: would be wrong. `W4-rps500` inherited "search, saturating (closed loop)" from
#: W4 and so described itself as the exact opposite of what it measures.
#:
#: The `W4-rps*` ids are the pre-§4 arms, at a constant 500/1000/2000 per
#: second. They are kept so a report over an archived run still names its rows;
#: `W4-sat*` are the arms §4 actually specifies, at a fraction of the engine's
#: own measured saturation, and the fraction is in the name because the rate is
#: not the same number on the two engines.
VARIANTS = {
    "W4-sat50": "search, fixed rate at 50% of saturation (open loop)",
    "W4-sat70": "search, fixed rate at 70% of saturation (open loop)",
    "W4-sat90": "search, fixed rate at 90% of saturation (open loop)",
    "W4-rps500": "search, fixed 500/s (open loop, pre-§4 constant rate)",
    "W4-rps1000": "search, fixed 1000/s (open loop, pre-§4 constant rate)",
    "W4-rps2000": "search, fixed 2000/s (open loop, pre-§4 constant rate)",
    "W10-ef32": "recall/latency frontier, ef=32",
    "W10-ef64": "recall/latency frontier, ef=64",
    "W10-ef128": "recall/latency frontier, ef=128",
    "W10-ef256": "recall/latency frontier, ef=256",
    "W10-ef512": "recall/latency frontier, ef=512",
}

#: Fallback descriptions, used only for a row §4's table does not name. The
#: table itself is `workloads.py`, and reading it is what stops this file from
#: calling W0 "smoke, d=4" while every other artifact calls it "d=4 floor".
DESCRIPTIONS = {
    "W0": "d=4 floor: graph traversal with the distance taken out",
    "W1": "ingest throughput (no index wait)",
    "W2": "index build, time to Green",
    "W3": "search, fp32, single query",
    "W4": "search, saturating (closed loop)",
    "W5": "search, batched 16",
    "W6": "search, SQ8 scalar quantization",
    "W7": "search, binary quantization",
    "W7-2bit": "search, binary quantization, 2 bits",
    "W7-1p5bit": "search, binary quantization, 1.5 bits",
    "W14-1bit": "search, TurboQuant, 1 bit",
    "W14-1p5bit": "search, TurboQuant, 1.5 bits",
    "W14-2bit": "search, TurboQuant, 2 bits",
    "W14-4bit": "search, TurboQuant, 4 bits",
    "W8": "search, product quantization",
    "W9": "exact search (brute force)",
    "W10": "recall/latency frontier",
    "W11": "mixed read/write",
    "W11-steady": "mixed read/write, below the rebuild threshold",
    "W12-sel1": "filtered search (payload), 1% selectivity",
    "W12-sel10": "filtered search (payload), 10% selectivity",
    "W13": "scroll, id-ordered pagination",
    "W16": "filtered search under the dataset's own conditions",
}


def purposes() -> dict[str, str]:
    """§4's own name for each row, from the tables that define them. The first
    table to name a row wins: `workloads.table` alone left W17 onwards bare
    unless the rendering shell had set `FEATURES`."""
    out: dict[str, str] = {}
    for w in _all_workloads():
        out.setdefault(w.id, reader_purpose(w.purpose))
    return out


def describe(wid: str) -> str:
    global _PURPOSES
    if _PURPOSES is None:
        _PURPOSES = purposes()
    return (_PURPOSES.get(wid) or VARIANTS.get(wid) or DESCRIPTIONS.get(wid)
            or DESCRIPTIONS.get(wid.split("-", maxsplit=1)[0], ""))

#!/usr/bin/env python3
"""§4.1's other half: recall for every collection a search row measures.

bfb generates load and knows nothing about relevance; the conformance binary
measures relevance and its request rate is a smoke test rather than a
benchmark. They meet on `ef`, and the join is only sound when both halves
describe the *same collection* and the *same queries*.

Names lining up is not the whole of it: `corpus_disagreement` reads the
violation counters the binary already computes, so a sweep that scored a
collection against ground truth from a *different* corpus is refused rather
than joined. Nothing here read them until 2026-09-01.

That was true for exactly one row before this script existed. The fp32 sweep
covered `bench2`, so W3/W4/W5/W10 could be joined; W6, W7 and W8 search
quantized collections with no sweep at all, so their rows carried a qps and no
recall. §7.4 calls that number meaningless, and the §8 sink refuses it, which
is the machinery working correctly against an incomplete measurement rather
than a wrong one.

Sweeping a quantized collection needs no new engine code: the collections bfb
built are already there, with the same points at the same ids, so `relevance
--skip-upload` scores them against the same fp64 ground truth. What comes back
is the recall the encoding actually delivers, per `ef`, next to the throughput
it delivers it at.

A sweep speaks for a row only if it searched the way the row did. W7 sends
`--quantization-oversampling 4 --quantization-rescore true`; a sweep of
`bench7` that sent neither measured a different search, and the join used to
accept it. The sweep now sends each collection's own quantization parameters
(from §4's table, or `--oversampling`/`--rescore`), records them in the JSON,
and the readers join only where they match the row's.

Usage:
    recall.py <label> [--engine http://localhost:6334] [--collections bench2,bench6]
    recall.py <label> --collections bench7 --oversampling 4 --rescore true
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths
import regression
from identity import COLLECTIONS

ROOT = paths.checkout_root()
CONF = ROOT / "conformance"


#: The `ef` values W10 sweeps, plus the 128 every other search row pins. A
#: sweep speaks for a row only at an `ef` the row searched, so this list is the
#: benchmark's definition and not a preference. `--ef` overrides it for
#: exploration: asking "what recall can this engine reach at all", which W10
#: does not answer because it stops where its throughput rows stop.
EF = [32, 64, 128, 256, 512]

#: `bench12`'s payload field, and the values each W12 grade's sweep fixes.
#:
#: Deterministic and lowest-numbered, so the condition a published recall was
#: measured at is the same on every run and legible in the file name. The row
#: itself draws its keyword *per query* (bfb's config path has no way to fix
#: one), so the sweep and the row agree on the selectivity *grade* rather than
#: on the condition. `n_matching` in the sweep records what this particular
#: condition selected, which is what keeps the grade a measurement rather than
#: an assumption.
FILTER_FIELD = os.environ.get("FILTER_FIELD", "a")
FILTER_GRADES: dict[str, list[str]] = {
    "sel1": ["keyword_0"],
    "sel10": [f"keyword_{i}" for i in range(10)],
}

#: The collection the filtered grades search, and the rows they speak for.
FILTERED_COLLECTION = "bench12"

#: W16's collection, and the grade its sweep is written and joined under.
#: A grade because it is one, of a kind `FILTER_GRADES` does not hold: the
#: condition is per query, the dataset's own (`tests.jsonl`), so the file name
#: has to keep it apart from an unfiltered sweep of the same collection, and
#: the join holds it to the rows' ACORN as it does W12's grades.
TESTS_COLLECTION = "bench16"
TESTS_GRADE = "tests"

#: The dataset every sweep here scores against, and the metric its ground truth
#: was computed under. `headline.py` sweeps another one and writes it under its
#: own name; see `recall_path`.
#:
#: From the environment, so `fullrun.py --dataset` reaches this the same way
#: `--data-dir` does, and the metric is derived from it rather than written
#: out, because a sweep sent the wrong `--metric` scores a correct collection
#: against truth from a different geometry and still returns a plausible number.
DATASET = os.environ.get("STRAWMANN_DATASET", "sift1m")
METRIC = paths.metric(DATASET)

#: Held-out queries the sweep scores per `ef`.
#:
#: 2,000 until 2026-08-22, which is not enough to read the top of the frontier.
#: recall@10 is a proportion, and at 2,000 queries its 95% interval is about
#: ±0.003 wide, wider than the whole distance between the two engines above
#: `ef` 256. The sift1m sweep put strawmANN at 0.9965 and Qdrant at
#: 0.9994 there, a gap of 0.0029 inside an interval of ±0.003, and the
#: matched-recall table turned that unresolved difference into a printed
#: `0.96x`, the low end of the report's headline range, and an artefact of the
#: query count rather than a property of either engine. Every query the dataset
#: ships takes the interval to about ±0.0013 on sift1m, which resolves it.
#:
#: Costs seconds: the sweep is one client at `QueryBatch` 32, and its own
#: `smoke_qps` is thousands per second.
RECALL_QUERIES = int(os.environ.get("RECALL_QUERIES", 0)) or paths.n_queries(
    DATASET)


#: The `limit` every sweep sends unless told otherwise, and the one the W10
#: latency rows are joined at. `recall_path` leaves this one unsuffixed so the
#: files every existing reader opens keep their names.
DEFAULT_LIMIT = 10


def _params_suffix(oversampling: float | None, rescore: bool | None) -> str:
    """The quantization parameters, as a file-name component.

    Empty when neither was sent, so a sweep that asked for nothing keeps the
    name every existing reader opens.
    """
    parts = []
    if oversampling is not None:
        parts.append(f"ov{oversampling:g}")
    if rescore is not None:
        parts.append("rs1" if rescore else "rs0")
    return ("." + ".".join(parts)) if parts else ""


def recall_path(label: str, dataset: str, collection: str,
                limit: int = DEFAULT_LIMIT,
                oversampling: float | None = None,
                rescore: bool | None = None,
                grade: str | None = None) -> Path:
    """Where a sweep of `collection` on `dataset` at `limit` lives for `label`.

    Keyed by all five, because `load_recall_json` joins on all five (the
    limit given as its `limit` argument): a sweep whose parameters differ from
    the row's is skipped. Any key left out of the
    path lets two sweeps collide, and the survivor is joined onto rows it did
    not measure.

    `limit` is not cosmetic: the engines search at `max(ef, limit)` (Qdrant's
    `graph_layers.rs`, our `plan.effectiveEf`), so a sweep at `limit 100`
    and nominal `ef=32` searched at 100 and its `recall_at_10` is recall at
    ef=100. A standard `fullrun` never collides, since §4 gives each collection
    one parameter set; repeating a sweep at a second setting does.
    """
    suffix = "" if limit == DEFAULT_LIMIT else f".k{limit}"
    suffix += _params_suffix(oversampling, rescore)
    # The condition too, for the reason every other key is here: two grades
    # sweep one collection, and a name that omits which would let the second
    # overwrite the first and be joined onto the rows of both.
    if grade:
        suffix += f".{grade}"
    return ROOT / "bench/results" / label / f"recall.{dataset}.{collection}{suffix}.json"


def corpus_disagreement(sweep_json: dict) -> str | None:
    """Why this sweep's ground truth and the collection it scored disagree,
    or why the engine's answers cannot be scored at all.

    The join this module exists to make sound pairs recall measured by
    `relevance --skip-upload` with throughput measured by bfb, on the strength
    of both halves describing the same collection and the same queries. `stamp`
    checks the *names* line up. These counters check the *contents* do:

    - `impossible_scores`: the returned point's score, recomputed in fp64
      from the base vectors by `Rescorer` rather than taken from the engine,
      beats the k-th truth while the truth does not hold its id. The
      exhaustive scan would have listed it. `judge_at` calls this "a
      ground-truth defect rather than an engine one".
    - `unknown_ids`: the returned id is not a row of the base file at all
      (§4.3 makes ids row indices). The loudest form of the same fault.

    Either of those non-zero means the collection was built from a different corpus
    than the ground truth describes, or the ground truth is stale. Recall
    joined from such a sweep is a number about two different datasets. Both
    are already counted as misses, so recall is understated rather than
    flattered, but understated by an unknown amount, which is not a result.

    - `malformed_lists`: the answer named a point twice, or its ids and scores
      do not pair up. An engine defect rather than a corpus one, and the same
      verdict: T3 refuses such a list, and a recall over it is not one.
    - `excess`: a returned point that an exhaustive truth does not list, so the
      condition excludes it. Recall reads such a truth only to its own depth and
      never sees it. Files written before 2026-12-23 do not carry the counter.

    Returns None when the sweep is clean, which is every sweep that has not
    gone wrong.
    """
    impossible = 0
    unknown = 0
    malformed = 0
    excess = 0
    for pt in sweep_json.get("points", []):
        if not isinstance(pt, dict):
            continue
        impossible += int(pt.get("impossible_scores") or 0)
        unknown += int(pt.get("unknown_ids") or 0)
        malformed += int(pt.get("malformed_lists") or 0)
        excess += int(pt.get("excess") or 0)
    parts = []
    if impossible:
        parts.append(f"impossible_scores={impossible} (points the fp64 oracle "
                     f"scores better than the k-th truth, absent from it)")
    if unknown:
        parts.append(f"unknown_ids={unknown} (returned ids that are not rows "
                     f"of the base file)")
    if malformed:
        parts.append(f"malformed_lists={malformed} (answers with a repeated id, "
                     f"or ids and scores that do not pair up)")
    if excess:
        parts.append(f"excess={excess} (returned points the condition excludes, "
                     f"by an exhaustive truth)")
    return "; ".join(parts) if parts else None


def stamp(path: Path, dataset: str, collection: str, metric: str,
          oversampling: float | None = None, rescore: bool | None = None,
          limit: int = DEFAULT_LIMIT, grade: str | None = None,
          extra: dict | None = None) -> bool:
    """Record inside the JSON what the sweep was of, and refuse a mismatch.

    The conformance binary writes `collection`, `metric` and `base_checksum`;
    `dataset` is added here so a reader can check the join key against the
    row it is joining to instead of trusting the file name. If the binary's
    own record of the collection disagrees with what was asked for, the file
    is renamed aside rather than left where a reader would join it.
    """
    try:
        d = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    got = d.get("collection")
    if got is not None and got != collection:
        aside = path.with_suffix(".mismatch.json")
        path.rename(aside)
        print(f"  !! sweep says collection {got!r}, asked for {collection!r}; "
              f"moved to {aside.name} so nothing joins it", file=sys.stderr)
        return False
    bad = corpus_disagreement(d)
    if bad is not None:
        aside = path.with_suffix(".mismatch.json")
        path.rename(aside)
        print(f"  !! sweep of {collection} does not score against its ground "
              f"truth: {bad}; moved to {aside.name} so nothing joins it",
              file=sys.stderr)
        return False
    d.setdefault("collection", collection)
    d["dataset"] = dataset
    d.setdefault("metric", metric)
    # The quantization search parameters this sweep sent, part of the join
    # key beside dataset and collection. None means "none sent".
    d["oversampling"] = oversampling
    d["rescore"] = rescore
    # The binary records `limit` itself; setting it here too means a reader
    # that opens the file by name still learns the width the search really ran
    # at without having to know the naming convention.
    d.setdefault("limit", limit)
    # Which selectivity grade this is, beside the `condition` the binary
    # records. The condition is the exact expression; the grade is the name the
    # row carries, and a reader joins on the second.
    d["grade"] = grade
    # What only this kind of sweep knows about itself (W16's tests file and
    # its counts); the binary's own record of the same key wins.
    for k, v in (extra or {}).items():
        d.setdefault(k, v)
    path.write_text(json.dumps(d, indent=2) + "\n")
    return True


def load_recall_json(label: str, dataset: str, collection: str,
                     oversampling: float | None = None,
                     rescore: bool | None = None,
                     grade: str | None = None,
                     acorn: bool | None = None,
                     limit: int = DEFAULT_LIMIT) -> dict:
    """The sweep file for (`dataset`, `collection`) at `limit`, whole, or `{}`.

    Only a file whose own `dataset` and `collection` fields say what the
    caller asked for, and whose contents do not contradict them
    (`corpus_disagreement`). The legacy names (`recall.json`,
    `recall.<coll>.json`) are read as well, on the same condition: the file name is where to look
    and the fields inside are the join key, so a `recall.json` from a sweep of
    the differ's own `relevance` collection does not speak for `bench2`, and a
    dbpedia cosine sweep under the old name does not speak for SIFT.
    """
    d = ROOT / "bench/results" / label
    # The parameterised name first, then the names sweeps used before it
    # existed. Every candidate is checked against its own fields below, so a
    # legacy file only answers for the parameters it actually recorded.
    if limit != DEFAULT_LIMIT:
        # Only the `.k<limit>` name: every legacy name is a limit-10 sweep.
        candidates = [recall_path(label, dataset, collection, limit=limit,
                                  oversampling=oversampling, rescore=rescore, grade=grade)]
    elif grade is not None:
        # Only the graded name. The legacy names predate conditions entirely,
        # and an unfiltered sweep of `bench12` answers a different question
        # from a filtered row, the whole point of W12 point 3.
        candidates = [recall_path(label, dataset, collection, oversampling=oversampling,
                                  rescore=rescore, grade=grade)]
    else:
        candidates = [recall_path(label, dataset, collection,
                                  oversampling=oversampling, rescore=rescore),
                      recall_path(label, dataset, collection),
                      d / (f"recall.{collection}.json" if collection != "bench2"
                           else "recall.json")]
    for path in candidates:
        if not path.exists():
            continue
        try:
            sweep_json = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(sweep_json, dict):
            continue
        if sweep_json.get("collection") != collection:
            continue
        if sweep_json.get("dataset", dataset) != dataset:
            continue
        # The width the search ran at: the engines search at `max(ef, limit)`,
        # so a limit-100 sweep is not a limit-10 one. A file from before the
        # field was recorded is a limit-10 sweep.
        if sweep_json.get("limit", DEFAULT_LIMIT) != limit:
            continue
        # The grade too, in both directions: a sweep of another condition, or
        # an unfiltered one, does not speak for a filtered row and a filtered
        # sweep does not speak for an unfiltered one.
        if sweep_json.get("grade") != grade:
            continue
        # ACORN as well, for a filtered row: laion 1007's rows searched with it
        # and the sweep without, and the page published the recall of the
        # search the rows did not run (Qdrant 0.09 at `ef` 32 against 0.96).
        # A file from before the binary recorded it sent none.
        if grade is not None and not acorn_matches(label, sweep_json, acorn):
            continue
        # A sweep that sent other quantization parameters than the row did
        # (or none, where the row sent some) measured a different search.
        got = sweep_quant_params(sweep_json)
        if got is None or got != (oversampling, rescore):
            continue
        # `stamp` moves such a file aside at sweep time, so this catches the
        # ones it never saw: the legacy names among the candidates above, and
        # any file written before the check existed.
        if corpus_disagreement(sweep_json) is not None:
            continue
        return sweep_json
    return {}


@functools.lru_cache(maxsize=256)
def _run_meta(path: str, mtime_ns: int) -> dict:
    """A label's `run.json`, parsed once per version of the file: the join
    asks for it once per graded lookup, and a report makes dozens."""
    try:
        run = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    return run if isinstance(run, dict) else {}


def run_meta(label: str) -> dict:
    path = ROOT / "bench/results" / label / "run.json"
    try:
        mtime = path.stat().st_mtime_ns
    except OSError:
        return {}
    return _run_meta(str(path), mtime)


def label_acorn(label: str) -> bool | None:
    """Whether `label`'s W12 rows sent `--acorn`, from its `run.json` stamp,
    or None when the label has no stamp to say.

    The stamp's `w12_acorn` (`workloads.collection_settings`) is the fallback
    for rows recorded before they carried `acorn` themselves.
    """
    run = run_meta(label)
    if not run:
        return None
    setting = ((run.get("harness") or {}).get("collection") or {}).get("w12_acorn")
    return None if setting is None else str(setting).startswith("on")


def acorn_applies(label: str) -> bool:
    """Whether ACORN decides what a filtered search of `label` measured, so
    a sweep speaks for its rows only under the same setting. The one rule for
    every reader of graded sweeps: the join (`acorn_matches`) and the fold
    (`aggregate.fold_recall`).

    strawmANN's decoder skips `params.acorn` (`src/proto/messages.zig`) and
    takes its own ACORN-1 walk, so a sweep of it with or without the flag
    measured the search its rows ran; holding it to the flag refused laion and
    sift 1007's strawmANN recall for nothing. Unknown engines are held to it.
    """
    engine = regression.engine_of(ROOT / "bench/results" / label) or ""
    return not str(engine).startswith("strawmann")


def acorn_matches(label: str, sweep_json: dict, row_acorn: bool | None) -> bool:
    """Whether a filtered sweep searched with the ACORN setting the row did.

    The row's own `acorn` first; a row recorded before the field existed
    falls back to the label's stamp, and a label stamped before that ran
    without ACORN. A sweep that does not record `acorn` sent none.
    """
    if not acorn_applies(label):
        return True
    want = row_acorn
    if want is None:
        want = bool(label_acorn(label))
    return bool(sweep_json.get("acorn")) == want


def sweep_acorn(label: str) -> bool:
    """Whether a filtered sweep of `label` should send `--acorn`: what its
    rows ran with, from its stamp, and the harness's own `W12_ACORN` for a
    label not stamped yet, which during a run is the setting its rows are
    measured under. A failed `import workloads` raises rather than sending
    none: a sweep sent the wrong way is one the join then refuses, with
    nothing on the page to say why."""
    stamped = label_acorn(label)
    if stamped is not None:
        return stamped
    import workloads
    return workloads.W12_ACORN


class QuantParams(NamedTuple):
    """The two knobs that decide whether a sweep speaks for a search row.

    §6.7's join key: a sweep of `bench7` that sent no oversampling measured a
    different search than the row that sent `--quantization-oversampling 4`,
    and the join used to accept it. Named because the pair travelled unlabelled
    through four functions, and `(None, None)` says nothing about which knob is
    which.
    """

    oversampling: float | None = None
    rescore: bool | None = None


def sweep_quant_params(sweep_json: dict) -> QuantParams | None:
    """The quantization search parameters a sweep file says it sent.

    The binary writes its own `quantization_oversampling` /
    `quantization_rescore`; `stamp` adds `oversampling` / `rescore` from what
    the harness asked for. The binary's word is what was sent, so it wins,
    the stamp is the fallback for a file written before the binary recorded
    them, and a file where the two disagree is refused (None): a sweep whose
    own record contradicts its stamp speaks for no row.
    """
    own = ("quantization_oversampling" in sweep_json or "quantization_rescore" in sweep_json)
    stamped = ("oversampling" in sweep_json or "rescore" in sweep_json)
    if own:
        got = QuantParams(sweep_json.get("quantization_oversampling"),
                          sweep_json.get("quantization_rescore"))
        if stamped and got != (sweep_json.get("oversampling"), sweep_json.get("rescore")):
            return None
        return got
    return QuantParams(sweep_json.get("oversampling"), sweep_json.get("rescore"))


def load_recall(label: str, dataset: str, collection: str,
                oversampling: float | None = None,
                rescore: bool | None = None,
                grade: str | None = None,
                acorn: bool | None = None) -> dict[int, dict]:
    """The sweep for (`dataset`, `collection`, quantization params, `grade`,
    the row's ACORN), keyed by `ef`, or `{}`."""
    out = {}
    for pt in load_recall_json(label, dataset, collection, oversampling,
                               rescore, grade, acorn).get("points", []):
        if pt.get("ef") is not None and not pt.get("exact"):
            out[int(pt["ef"])] = pt
    return out


#: W15's recall, one `text-relevance` run per variant the text table searches
#: (`workloads.text_variants`), written by `fullrun.run_text_recall`.
TEXT_RECALL_FILE = "text_recall.json"


def text_recall_path(label: str) -> Path:
    return ROOT / "bench/results" / label / TEXT_RECALL_FILE


def load_text_recall(label: str, dataset: str, row_id: str) -> dict | None:
    """A W15 search row's recall@10 (and nDCG@10, MRR@10 on a judged corpus),
    from the run of the variant it searched, or None.

    Only from a file that names `dataset`, and only from a run whose own `k1`,
    `b` and filter are the row's: the file name is where to look, the fields
    are the join key, as for the vector sweeps."""
    import workloads
    w = {x.id: x for x in workloads.text_table()}.get(row_id)
    v = workloads.text_variant(w) if w is not None else None
    if v is None:
        return None
    try:
        doc = json.loads(text_recall_path(label).read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if doc.get("dataset") != dataset:
        return None
    pt = (doc.get("variants") or {}).get(v.key)
    if not pt or (pt.get("k1"), pt.get("b"), pt.get("parity")) != (v.k1, v.b, v.parity):
        return None
    if pt.get("limit") != 10:
        return None
    # What `corpus_disagreement` refuses in a vector sweep: a filtered query
    # with a short truth scores 1.0 whatever else the engine returned. `excess`
    # is absent from files written before 2026-12-23.
    if bad := {k: pt[k] for k in ("non_matching", "excess") if pt.get(k)}:
        print(f"  !! {label} {row_id}: the engine returned points outside the answer "
              f"({', '.join(f'{k} {n}' for k, n in bad.items())}); its recall is not used",
              file=sys.stderr)
        return None
    sem = pt.get("semantic") or {}
    return {"recall_at_10": pt.get("recall"), "ndcg_at_10": sem.get("ndcg_at_10"),
            "mrr_at_10": sem.get("mrr_at_10")}


def quant_params_of(collection: str) -> QuantParams:
    """The quantization parameters §4's search row for `collection` sends."""
    try:
        import workloads
    except ImportError:  # pragma: no cover
        return QuantParams()
    for w in workloads.table():
        if w.upload_only or workloads.collection_of(w) != collection:
            continue
        q = workloads.quant_of(w)
        return QuantParams(q["quantization_oversampling"], q["quantization_rescore"])
    return QuantParams()


def default_collections() -> list[str]:
    """The collections this dataset's table searches, in `COLLECTIONS` order.

    The binary-encoding collections are swept in their own phase, after this
    one (`workloads.isolated_groups`), and a sweep of a collection that does
    not exist yet only fails.
    """
    try:
        import workloads
    except ImportError:  # pragma: no cover
        return list(COLLECTIONS)
    queried = {w.query_collection for w in workloads.table() if w.query_collection}
    # Swept in their own phase, each right after its rows (`isolated_groups`).
    queried -= workloads.isolated_collections()
    return [c for c in COLLECTIONS if c in queried]


def quant_sweeps_of(collection: str) -> list[tuple[QuantParams, list[int] | None]]:
    """Each distinct parameter set §4's rows send to `collection`, with the
    `ef` values the rows that send it search.

    One set is the ordinary case, and its sweep keeps §4's own `ef` list
    (`None`). Under the `pool` oversampling policy every row sends `ef /
    limit`, so bench6's five rows are five sets, each swept at its own `ef`
    only: the join stays exact on the parameters, and every row finds a file
    that measured the search it ran.
    """
    try:
        import workloads
    except ImportError:  # pragma: no cover
        return [(QuantParams(), None)]
    sets: dict[QuantParams, list[int]] = {}
    for w in workloads.table():
        if w.upload_only or workloads.collection_of(w) != collection:
            continue
        q = workloads.quant_of(w)
        key = QuantParams(q["quantization_oversampling"], q["quantization_rescore"])
        ef = workloads.ef_of(w)
        sets.setdefault(key, [])
        if ef is not None and ef not in sets[key]:
            sets[key].append(ef)
    # Under `pool` the oversampling is a function of `ef`, so a sweep at an
    # `ef` no row searches would rescore a pool no row asked for (`ef` 32 at
    # 12.8 is 128 candidates): each set is swept at its rows' `ef` only.
    only = next(iter(sets), QuantParams())
    if len(sets) <= 1 and (only.oversampling is None or workloads.OVERSAMPLING_POLICY
                           is not workloads.OversamplingPolicy.pool):
        return [(only, None)]
    return [(k, sorted(v)) for k, v in sets.items()]


def load_recall_points(label: str, dataset: str, collection: str) -> dict:
    """Every sweep of `collection` §4's rows join to, as one document.

    The first set's document, with the points of every set merged in, each
    set's taken only at the `ef` values its rows search. A reader that wants
    the whole curve of a collection (the recall-vs-ef chart, the SQ8
    matched-recall table) reads this; a row's own join still reads
    `load_recall_json` with the row's own parameters.
    """
    merged: dict = {}
    points: list[dict] = []
    for (ov, rs), efs in quant_sweeps_of(collection):
        doc = load_recall_json(label, dataset, collection, ov, rs)
        if not doc:
            continue
        merged = merged or dict(doc)
        points += [p for p in doc.get("points") or [] if efs is None or p.get("ef") in efs]
    if not merged:
        return {}
    merged["points"] = sorted(points, key=lambda p: p.get("ef") or 0)
    return merged


class EfSplit(NamedTuple):
    """The `ef` values that mean what they say at this `limit`, and the rest.

    Two lists of the same type returned in a fixed order; naming them is the
    difference between sweeping the usable values and sweeping the skipped
    ones."""

    usable: list[int]
    skipped: list[int]


def usable_ef(ef: list[int], limit: int) -> EfSplit:
    """`ef` values that mean what they say at `limit`, and the ones that don't.

    Both engines resolve a query's traversal width as `max(ef, limit)`,
    Qdrant in `graph_layers.rs`, strawmANN in `plan.effectiveEf`, written
    against that source. So at `limit 100` a nominal `ef=32` searches at 100,
    and a sweep that recorded it as `ef=32` would be publishing a point that
    was never measured: same width as ef=64, same width as ef=100, three rows
    of one measurement wearing three labels.

    Dropped rather than silently relabelled, because a recall curve whose low
    end is flat is exactly what an engine with a broken `ef` would also look
    like, and the two must not be indistinguishable.
    """
    return EfSplit(usable=[e for e in ef if e >= limit],
                   skipped=[e for e in ef if e < limit])


def grade_of(wid: str) -> str | None:
    """The selectivity grade a row id names, or `None` for an unfiltered row.

    `W12-sel1` searches under `FILTER_GRADES["sel1"]`, and its sweep is written
    to a file named by the same grade, so the row id *is* the join key, and no
    table mapping rows to conditions has to be kept in step by hand.
    """
    _, _, suffix = wid.partition("-")
    # An `ef` ladder's rows carry the grade *and* the width (`W12-sel10-ef128`
    # is the sel10 condition at ef=128), and both are join keys: the grade
    # picks which sweep, the `ef` picks the point in it. Without stripping the
    # width every ladder row read as unfiltered, found no sweep, and would have
    # been refused for the recall it does have.
    suffix = re.sub(r"-ef\d+$", "", suffix)
    # W16's rows are all one grade, the dataset's tests, at five widths.
    if wid.startswith("W16-") and not wid.endswith("-upload"):
        return TESTS_GRADE
    return suffix if suffix in FILTER_GRADES else None


def filtered_truth_path(label: str, dataset: str, collection: str, grade: str) -> Path:
    """Where this run's restricted ground truth for one grade lives.

    Under the *label*, not beside the dataset's shipped truth, because it is
    not cacheable across runs: bfb assigns keyword payloads from an unseeded
    RNG at every upload, so which ids satisfy `a in {keyword_0}` is a property
    of this run's `bench12` and no other. A file cached by (dataset, metric, k,
    condition) alone would be read back next run against a collection whose
    keywords had been redrawn.
    """
    return (ROOT / "bench/results" / label
            / f"gt.{dataset}.{collection}.{grade}.json")


def build_filtered_truth(engine: str, label: str, collection: str, grade: str,
                         values: list[str], base_n: int,
                         limit: int = DEFAULT_LIMIT) -> Path | None:
    """fp64 truth over the points this run's `collection` matches for `grade`.

    docs/workloads.md W12 point 3. Asks the engine which ids satisfy the
    condition (the only place that knows) then scores the corpus prefix the
    collection was built from.
    """
    out = filtered_truth_path(label, DATASET, collection, grade)
    out.parent.mkdir(parents=True, exist_ok=True)
    base, queries_file, _ = paths.dataset(DATASET)
    cmd = paths.conformance_argv(
        "filtered-truth",
        "--engine", engine,
        "--collection", collection,
        "--field", FILTER_FIELD,
        "--values", ",".join(values),
        "--base", str(base),
        "--queries", str(queries_file),
        "--metric", METRIC,
        "--k", str(max(limit, 100)),
        # The collection holds a *prefix* of the corpus, so the truth must be
        # over that prefix: scored against all 1M, every neighbour outside the
        # first 200k is a point the collection never held.
        "--limit", str(base_n),
        # No query cap: `relevance` checks the truth's `query_checksum` against
        # the whole query file and caps afterwards, so a truth over a truncated
        # query set is refused by §4.3 however right it otherwise is.
        "--out", str(out),
        # No `--cache-dir`. bfb draws the keyword payloads unseeded at every
        # upload, so the matching ids differ every pass and a truth keyed by
        # them never hits: laion 1003 wrote twelve, read none, and said
        # nothing. A cache is for conditions whose matching set repeats, as
        # the datasets' shipped filters would (findings 55).
    )
    print(f"\n=== {collection} filtered truth, {grade}: "
          f"{FILTER_FIELD} in {{{','.join(values)}}} ===", flush=True)
    r = subprocess.run(cmd, cwd=CONF)
    if r.returncode != 0:
        print(f"  !! could not build the {grade} ground truth; its rows will "
              f"carry no recall", file=sys.stderr)
        return None
    return out


def sweep(engine: str, label: str, collection: str, queries: int,
          oversampling: float | None = None, rescore: bool | None = None,
          ef: list[int] | None = None, limit: int = DEFAULT_LIMIT,
          grade: str | None = None, base_n: int | None = None) -> int:
    """One collection's recall curve, written where the report will find it.

    `--skip-upload` is what makes this measure the collection the benchmark
    measured, rather than a fresh one built with different parameters. The
    ground truth is keyed to the corpus checksum, so a collection built from a
    different file fails the assertion inside the binary rather than producing
    a plausible curve.
    """
    want = list(ef or EF)
    want, dropped = usable_ef(want, limit)
    if dropped:
        print(f"  ef {', '.join(str(e) for e in dropped)} dropped: at limit "
              f"{limit} the engines search at max(ef, limit), so these would "
              f"be recorded at a width they did not run", file=sys.stderr)
    if not want:
        print(f"  !! no ef >= limit {limit}; nothing to sweep", file=sys.stderr)
        return 1
    ef = want
    out = recall_path(label, DATASET, collection, limit,
                      oversampling=oversampling, rescore=rescore, grade=grade)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Read here rather than at import: `--data-dir` moves the root, and a
    # constant bound at import would still name the old one.
    base, queries_file, gt = paths.dataset(DATASET)
    # A filtered grade scores against a truth restricted to its own condition,
    # built from this run's collection. `relevance` refuses the mismatch in
    # both directions, so a mistake here fails loudly rather than producing a
    # recall against the wrong question.
    values: list[str] = []
    if grade is not None and not base_n:
        print(f"  !! {collection} {grade}: no --filtered-base-n, so the "
              f"restricted truth would cover the whole corpus while the "
              f"collection holds a prefix of it: every neighbour outside "
              f"that prefix would read as a miss. Skipping.", file=sys.stderr)
        return 1
    # A sweep that fails, the restricted truth's build included, must not leave
    # an earlier curve to join.
    out.unlink(missing_ok=True)
    if grade is not None:
        values = FILTER_GRADES[grade]
        built = build_filtered_truth(engine, label, collection, grade, values,
                                     base_n or 0, limit)
        if built is None:
            return 1
        gt = built
    cmd = paths.conformance_argv(
        "relevance",
        "--engine", engine,
        "--label", label,
        "--base", str(base),
        "--queries", str(queries_file),
        "--ground-truth", str(gt),
        "--metric", METRIC,
        "--limit", str(limit),
        "--limit-queries", str(queries),
        "--collection", collection,
        "--skip-upload",
        "--json", str(out),
        "--ef", *[str(e) for e in ef],
    )
    if grade is not None:
        cmd += ["--filter-field", FILTER_FIELD, "--filter-values", ",".join(values)]
        # The collection is a prefix of the corpus, and the truth was built
        # over that prefix; the sweep has to read the same one or the checksum
        # guard inside the binary refuses the pair.
        if base_n:
            cmd += ["--limit-base", str(base_n)]
        # The rows' ACORN, so the sweep searches the way they did.
        if sweep_acorn(label):
            cmd += ["--acorn"]
    if oversampling is not None:
        cmd += ["--quantization-oversampling", str(oversampling)]
    if rescore is not None:
        cmd += ["--quantization-rescore", "true" if rescore else "false"]
    what = COLLECTIONS.get(collection, "unknown")
    if grade is not None:
        what += f", {grade}: {FILTER_FIELD} in {{{','.join(values)}}}"
    print(f"\n=== {collection} ({what})"
          f" oversampling={oversampling} rescore={rescore} ===", flush=True)
    r = subprocess.run(cmd, cwd=CONF)
    if r.returncode != 0:
        print(f"  !! sweep failed for {collection}; its rows will carry no recall",
              file=sys.stderr)
        return 1
    if not stamp(out, DATASET, collection, METRIC, oversampling, rescore, limit,
                 grade):
        return 1
    print(f"  wrote {out}")
    return 0


class TestsCounts(NamedTuple):
    """How many of the tests a sweep scored carry a condition, and how many
    do not: laion's 5,000 are 2,530 and 2,470, so its recall is a blend of a
    filtered and an unfiltered search, and the file says in what proportion."""

    conditioned: int
    unconditioned: int


def tests_counts(tests: Path, n: int | None = None) -> TestsCounts:
    """Count `tests.jsonl`'s queries with and without `conditions`, over the
    first `n` (the sweep's `--limit-queries`) or all of them."""
    cond = uncond = 0
    with tests.open() as f:
        for i, line in enumerate(f):
            if n is not None and i >= n:
                break
            if not line.strip():
                continue
            if json.loads(line).get("conditions"):
                cond += 1
            else:
                uncond += 1
    return TestsCounts(cond, uncond)


def tests_relevance_argv(engine: str, label: str, tests: Path, metric: str, limit: int,
                         queries: int, ef: list[int], out: Path, acorn: bool) -> list[str]:
    """The conformance binary's `relevance` over a dataset's own filtered tests.

    No `--queries`, `--ground-truth` or `--filter-*`: the queries, each one's
    condition and its neighbours under that condition all come from
    `--dataset-tests`, and the binary scores against the shipped `closest_ids`
    with the ε-tie rule. `--skip-upload`, as every sweep: W16's rows left
    `bench16` behind and this measures that collection. `--acorn` as W12's
    sweeps send it, when the rows did.
    """
    return paths.conformance_argv(
        "relevance",
        "--engine", engine,
        "--label", label,
        "--collection", TESTS_COLLECTION,
        "--skip-upload",
        "--dataset-tests", str(tests),
        "--metric", metric,
        "--limit", str(limit),
        "--limit-queries", str(queries),
        "--json", str(out),
        "--ef", *[str(e) for e in ef],
        *(["--acorn"] if acorn else []))


def sweep_tests(engine: str, label: str, queries: int, ef: list[int] | None = None) -> int:
    """W16's recall: `bench16` under each of the dataset's own tests, per `ef`.

    Written as every other sweep is (`recall_path` under `TESTS_GRADE`) and
    stamped the same way, plus the tests file and its conditioned count, so
    `compare.py`, the report and the sink join it on (dataset, collection,
    ef) and the grade, as they join W12's.
    """
    import workloads
    if paths.filtered_tests(DATASET) is None:
        print(f"  !! {DATASET} has no filtered tests W16 runs on; nothing to sweep",
              file=sys.stderr)
        return 1
    limit = workloads.w16_limit()
    want = usable_ef(list(ef or workloads.W16_EF), limit).usable
    tests = paths.tests_dir(DATASET) / "tests.jsonl"
    queries = min(queries, paths.n_queries(DATASET))
    out = recall_path(label, DATASET, TESTS_COLLECTION, limit, grade=TESTS_GRADE)
    out.parent.mkdir(parents=True, exist_ok=True)
    # W16's own ACORN, not W12's (`sweep_acorn`): its rows send `--acorn` only
    # when `workloads.W16_ACORN` says so, and the join matches on it.
    cmd = tests_relevance_argv(engine, label, tests, METRIC, limit, queries, want, out,
                               workloads.W16_ACORN)
    print(f"\n=== {TESTS_COLLECTION} ({COLLECTIONS[TESTS_COLLECTION]}): {tests} ===",
          flush=True)
    out.unlink(missing_ok=True)  # a failed sweep must not leave an earlier curve to join
    r = subprocess.run(cmd, cwd=CONF)
    if r.returncode != 0:
        print(f"  !! sweep failed for {TESTS_COLLECTION}; W16's rows will carry no recall",
              file=sys.stderr)
        return 1
    counts = tests_counts(tests, queries)
    if not stamp(out, DATASET, TESTS_COLLECTION, METRIC, limit=limit, grade=TESTS_GRADE,
                 extra={"dataset_tests": str(tests), **counts._asdict()}):
        return 1
    print(f"  wrote {out}")
    return 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("label", help="result directory the sweeps belong to")
    ap.add_argument("--engine", default="http://localhost:6334")
    ap.add_argument("--collections", default=",".join(default_collections()))
    ap.add_argument("--queries", type=int, default=RECALL_QUERIES,
                    help=f"held-out queries per ef (§4.2's split); default is "
                         f"every query {DATASET} ships ({RECALL_QUERIES:,})")
    ap.add_argument("--oversampling", type=float, default=None,
                    help="quantization oversampling to send (default: what §4's "
                         "row for each collection sends)")
    ap.add_argument("--rescore", choices=["true", "false"], default=None,
                    help="quantization rescore to send (default: as above)")
    ap.add_argument("--ef", default=None,
                    help="comma-separated ef values to sweep instead of §4's "
                         "list; for exploration, since a sweep only speaks for "
                         "a throughput row at an ef that row searched")
    ap.add_argument("--limit", type=int, default=DEFAULT_LIMIT,
                    help=f"results per query (default {DEFAULT_LIMIT}). §8.9 lists "
                         f"recall@100, which needs 100. A non-default limit writes "
                         f"to its own `.k<limit>` file so the sweep the W10 rows "
                         f"join is not replaced, and ef values below the limit are "
                         f"dropped: the engines search at max(ef, limit)")
    ap.add_argument("--filtered-base-n", type=int, default=None,
                    help=f"how many corpus rows {FILTERED_COLLECTION} holds, so a "
                         f"filtered grade's ground truth is over the same prefix. "
                         f"`fullrun.py` passes `workloads.w12_n()`; without it a "
                         f"filtered sweep is skipped rather than scored against "
                         f"the whole corpus")
    paths.add_data_argument(ap)
    args = ap.parse_args(argv[1:])
    collections = [c.strip() for c in args.collections.split(",")]
    # These two sweeps search as their rows do and read none of these: a sweep
    # asked for at another setting ran at the rows' and said nothing.
    quant = args.oversampling is not None or args.rescore is not None
    if quant and {FILTERED_COLLECTION, TESTS_COLLECTION} & set(collections):
        ap.error(f"--oversampling/--rescore do not apply to {FILTERED_COLLECTION} or "
                 f"{TESTS_COLLECTION}: name the others with --collections")
    if args.limit != DEFAULT_LIMIT and TESTS_COLLECTION in collections:
        ap.error(f"--limit does not apply to {TESTS_COLLECTION}, whose tests set it: "
                 f"name the others with --collections")
    paths.use_data_dir(args.data_dir)

    for f in paths.dataset(DATASET):
        if not f.exists():
            print(paths.missing_file_message(f, DATASET), file=sys.stderr)
            return 1

    rc = 0
    for c in collections:
        if c == TESTS_COLLECTION:
            rc |= sweep_tests(args.engine, args.label, args.queries,
                              [int(x) for x in args.ef.split(",")] if args.ef else None)
            continue
        if c == FILTERED_COLLECTION:
            # One collection, one sweep per grade: W12's two rows differ only
            # in selectivity, so they search the same `bench12` under different
            # conditions and each needs its own restricted truth.
            ov, rs = quant_params_of(c)
            efs = [int(x) for x in args.ef.split(",")] if args.ef else None
            for grade in FILTER_GRADES:
                rc |= sweep(args.engine, args.label, c, args.queries, ov, rs, efs,
                            args.limit, grade=grade, base_n=args.filtered_base_n)
            continue
        # One sweep per parameter set the rows send (`quant_sweeps_of`). Each
        # flag overrides its own parameter only, and either override collapses
        # the sets to one: a hand-run sweep asks for one search.
        sets = quant_sweeps_of(c)
        if args.oversampling is not None or args.rescore is not None:
            sets = sets[:1]
        for (row_ov, row_rs), row_efs in sets:
            ov = args.oversampling if args.oversampling is not None else row_ov
            rs = args.rescore == "true" if args.rescore is not None else row_rs
            efs = [int(x) for x in args.ef.split(",")] if args.ef else row_efs
            rc |= sweep(args.engine, args.label, c, args.queries, ov, rs, efs, args.limit)

    print("\nrecall written next to the throughput rows; `compare.py` and the HTML "
          "report join them on (dataset, collection, ef).")
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv))

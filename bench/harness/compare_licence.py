#!/usr/bin/env python3
"""Whether two result sets may be compared at all: the §7.1 gate, staleness,
the build identity, the §8 conformance licence and the environment match.

The leaf of the `compare` modules: `compare_row` joins rows under the rules
here, and `compare_markdown` and `compare_landing` render what both say.
"""

from __future__ import annotations

import os
import re
import shlex
from enum import StrEnum
from pathlib import Path

import results_io

import regression
from workloads import BUILD_KEYS, STAMP_KEYS, Gate

ROOT = Path(os.environ.get("STRAWMANN_ROOT", Path(__file__).resolve().parents[2]))


def load(label: str, required: bool = True) -> dict[str, dict]:
    path = ROOT / "bench/results" / label / "rows.json"
    if (rows := results_io.rows_of(path)) is None:
        if not required:
            return {}
        raise SystemExit(f"no results for {label!r} at {path}\n"
                         f"run: bench/harness/workloads.py run <uri> {label}")
    return {r["id"]: r for r in rows}


def read_json(label: str, name: str) -> dict:
    return results_io.read_json(ROOT / "bench/results" / label / name)


def gate_of_rows(rows, env: str = "") -> str:
    """The §7.1 verdict a set of rows was measured under. One definition.

    From the rows first: each carries the gate at its own measurement time
    (`Result.gate`), and `env.txt` is written per `workloads.py` invocation
    while `fullrun` calls it more than once per arm, so the file describes the
    last few rows rather than the table. Rows that disagree read `mixed`.

    Both halves of that were learned the hard way. A later single-row run on a
    gated host used to re-vouch for a table measured under `--lax`; and an arm
    whose search rows were stamped `FAIL` was reported as
    `pass`, because `report.py` had its own copy of this rule that read the
    file. It no longer has one. `rows` is a sequence of row dicts or the
    mapping `load()` returns.
    """
    values = rows.values() if hasattr(rows, "values") else rows
    gates = {r.get("gate") for r in values if r.get("gate")}
    if len(gates) > 1:
        return Gate.mixed
    if gates:
        # Coerced, because rows come back from JSON as plain strings and a
        # caller should not have to care which side of the round trip it is on.
        # A value this enum does not know is returned as it is rather than
        # raising: an old row is a thing to report, not to crash the report.
        got = gates.pop()
        try:
            return Gate(got)
        except ValueError:
            return got
    # Rows measured before the field existed: the file is all there is, and
    # since it is appended per invocation, the *last* verdict in it is the one
    # that describes the most recent rows. "checks passed" anywhere used to do,
    # which reads a pass out of a file whose first block failed.
    ok, bad = env.rfind("checks passed"), env.rfind("check(s) failed")
    if ok < 0 and bad < 0:
        return Gate.failed
    return Gate.passed if ok > bad else Gate.failed


def gate_of(label: str) -> str:
    """`gate_of_rows` for a result label on disk."""
    env_p = ROOT / "bench/results" / label / "env.txt"
    env = env_p.read_text() if env_p.exists() else ""
    return gate_of_rows(load(label, required=False), env)


def build_identities(rows: dict[str, dict]) -> dict[tuple, list[str]]:
    """The distinct build identities the rows carry, each with its row ids.

    Rows without one (measured before `BUILD_KEYS` were stamped) are not an
    identity: unknown is already refused per row by the harness stamp, and
    counting it as a second build would refuse every label with one legacy
    row for a reason that is not the real one.
    """
    out: dict[tuple, list[str]] = {}
    for wid, r in rows.items():
        ident = tuple(r.get(k) for k in BUILD_KEYS)
        if any(v is not None for v in ident):
            out.setdefault(ident, []).append(wid)
    return out


def mixed_build_reasons(label: str, rows: dict[str, dict] | None = None) -> list[str]:
    """Why a label's rows are not one measurement, or `[]`.

    `rows.json` merges in place and `run.json` is rewritten whole, so a
    single-row re-run on a rebuilt binary leaves a file whose label-level
    record describes the new build and whose rows were mostly served by the
    old one. Rows carrying more than one build identity is that file, and no
    ratio from it is a claim about either build.
    """
    if rows is None:
        rows = load(label, required=False)
    idents = build_identities(rows)
    if len(idents) <= 1:
        return []
    parts = []
    for ident, wids in idents.items():
        named = ", ".join(f"{k}={v}" for k, v in zip(BUILD_KEYS, ident, strict=True) if v is not None)
        parts.append(f"{', '.join(wids[:4])}{'...' if len(wids) > 4 else ''}: {named}")
    if commit_label_only(idents):
        # Identical binary, identical ISA/optimize/profile: one build served
        # every row, and what differs is the repository commit the tree was at
        # when each was written. A commit touching only the harness or the docs
        # produces a byte-identical engine, and a run long enough to span one
        # is not a mixed build. Refusing it printed "a subset re-run on a
        # rebuilt binary" over rows whose `engine_binary` agreed to the sha256,
        # which is a false diagnosis rather than a strict one.
        #
        # Not silent: `commit_drift` reports it, and the report prints it in
        # the provenance table. The binary is the identity; the commit is a
        # label on it, and both belong in the record.
        return []
    return [f"{label}: rows were measured on {len(idents)} different builds "
            f"(a subset re-run on a rebuilt binary) -- " + "; ".join(parts)]


def commit_label_only(idents: dict) -> bool:
    """Whether these build identities differ *only* in the commit label.

    True when every group names the same non-null `engine_binary` and agrees on
    every other key. A build identity with no binary hash cannot answer this and
    is never treated as equal: unknown is not a match.
    """
    if len(idents) <= 1:
        return True
    keys = list(BUILD_KEYS)
    try:
        i_build, i_binary = keys.index("engine_build"), keys.index("engine_binary")
    except ValueError:                                  # pragma: no cover
        return False
    binaries = {ident[i_binary] for ident in idents}
    if len(binaries) != 1 or None in binaries:
        return False
    rest = {tuple(v for k, v in enumerate(ident) if k not in (i_build, i_binary))
            for ident in idents}
    return len(rest) == 1


def commit_drift(label: str, rows: dict[str, dict] | None = None) -> str:
    """The repository commits a label's rows were written across, or "".

    One binary, more than one commit label: the run outlasted a commit to the
    tree. Worth printing beside the provenance and not worth refusing, because
    the engine that served every row is the same one — see `mixed_build_reasons`.
    """
    if rows is None:
        rows = load(label, required=False)
    idents = build_identities(rows)
    if len(idents) <= 1 or not commit_label_only(idents):
        return ""
    i_build = list(BUILD_KEYS).index("engine_build")
    seen = list(dict.fromkeys(ident[i_build] for ident in idents))
    return (f"measured across {len(seen)} repository commits "
            f"({', '.join(str(c) for c in seen)}); one binary served every row")


#: `STAMP_KEYS` (the `run.json` fields two labels have to agree on) lives in
#: `workloads`, beside the stamp and the per-row hash of it.


def stale_reasons(a_label: str, b_label: str) -> list[str]:
    """Why the two labels cannot be ratioed, or `[]`.

    A missing stamp is a reason, not a pass: the published result sets predate
    the stamp, the Euclid default and the dataset queries, and their tables
    carried ratios for weeks with nothing on the page saying so. Refusing on
    "unknown" is the only rule that catches that.
    """
    out = []
    ma, mb = read_json(a_label, "run.json"), read_json(b_label, "run.json")
    for lbl, m in ((a_label, ma), (b_label, mb)):
        if not m:
            out.append(f"{lbl}: no run.json")
        elif not m.get("harness"):
            out.append(f"{lbl}: run.json has no harness stamp (measured before the "
                       f"harness recorded metric, query source and collection settings)")
    if out:
        return out
    ha, hb = ma["harness"], mb["harness"]
    for k in STAMP_KEYS:
        if ha.get(k) != hb.get(k):
            va, vb = ha.get(k), hb.get(k)
            if isinstance(va, dict) and isinstance(vb, dict):
                diff = sorted(set(va) ^ set(vb) | {x for x in va if x in vb and va[x] != vb[x]})
                out.append(f"harness.{k} differs on {', '.join(diff[:6])}")
            else:
                out.append(f"harness.{k}: {a_label}={va!r} {b_label}={vb!r}")
    da = (ma.get("dataset") or {}).get("name")
    db = (mb.get("dataset") or {}).get("name")
    if da != db:
        out.append(f"dataset: {a_label}={da!r} {b_label}={db!r}")
    for lbl in (a_label, b_label):
        out += mixed_build_reasons(lbl)
        out += orphaned_row_reasons(lbl)
    return out


def orphaned_row_reasons(label: str) -> list[str]:
    """Rows this label's `run.json` cannot be describing, because they predate it.

    `run.json` is rewritten wholesale at the start of an arm and `rows.json` merges
    in place, so an arm that starts and dies leaves the *metadata* of the new run —
    gate verdict, host, stamp, timestamps — over the *rows* of the old:
    `qd-dbp100k` once held 26 rows measured 05:00-06:00Z under a `run.json`
    saying the run started at 17:43Z and passed its gate.

    `foreign_dataset` does not catch it: both runs measured the same corpus, which
    is exactly when the merge is silent. That rule protects against two corpora
    under one label; this protects against two runs. Refused rather than bannered,
    for the same reason: there is no reading of a row whose gate verdict belongs to
    a different measurement.
    """
    meta = read_json(label, "run.json")
    session = meta.get("session")
    if not session:
        # Result sets written before `--session` existed carry no id, and every
        # row in them is equally unvouched-for. Refusing on "unknown" here
        # would refuse every published table retroactively, and unlike the
        # harness stamp there is a cheap forward fix: the next run stamps.
        return []
    path = ROOT / "bench/results" / label / "rows.json"
    try:
        rows = results_io.rows_of(path) or []
    except (OSError, ValueError) as exc:
        return [f"{label} has unreadable rows.json ({exc})"]
    stale = sorted({r["id"] for r in rows
                    if isinstance(r, dict) and r.get("id")
                    and r.get("session") != session})
    if not stale:
        return []
    shown = ", ".join(stale[:6]) + ("…" if len(stale) > 6 else "")
    return [(f"{label}: {len(stale)} row(s) were not measured by the run their "
            f"run.json describes ({shown}); the arm was re-run and these rows "
            f"are an earlier run's, carrying this run's gate verdict and host. "
            f"Preserve the existing results and re-run the arm whole under a fresh label.")]


def conformance_recovery(a_label: str, b_label: str) -> str:
    """How to license rows that are already measured.

    §8's differ runs last, so a run stopped early loses the licence for data that
    is otherwise complete — which is what happened. The rows
    survived; the row that permits quoting them did not.

    It is recoverable: the conformance phase starts its own engines and ignores
    `--skip strawmann`/`--skip qdrant`, so it can run on its own against labels
    already on disk. Half an hour against nine hours of rows, and the only reason
    it was not done is that nothing said it could be.

    **The Qdrant source has to be carried over.** `--qdrant-binary` defaults to the
    pinned image, and the first version of this command omitted it — so rows from a
    source-built Qdrant would have been licensed by a conformance row taken against
    `qdrant/qdrant:v1.19.0`. §8 asks for the same build, and nothing downstream
    compares the two version strings, so the substitution would have been silent
    and this banner would have caused it. The flag is emitted from `run.json`.
    """
    if feature_pair(a_label, b_label):
        return " " + FEATURE_DETAIL
    if a_label == b_label:
        return " Run the differ with both engine labels and the original builds."
    argv = ["python3", "bench/harness/fullrun.py"]
    builds = []
    datasets = set()
    binary = ""
    for label in (a_label, b_label):
        meta = read_json(label, "run.json")
        if name := (meta.get("dataset") or {}).get("name"):
            datasets.add(name)
        binary = binary or (meta.get("qdrant") or {}).get("binary")
        if commit := (meta.get("strawmann") or {}).get("commit"):
            builds.append(f"strawmANN {commit}")
        if version := (meta.get("qdrant") or {}).get("version"):
            builds.append(f"Qdrant {version}")
    if len(datasets) > 1 or any(orphaned_row_reasons(label) for label in (a_label, b_label)):
        return " Repeat both arms under fresh labels on the same dataset before running the differ."
    if datasets:
        argv.extend(["--dataset", next(iter(datasets))])
    if binary:
        argv.extend(["--qdrant-binary", binary])
    argv.extend(["--skip", "build", "--skip", "strawmann", "--skip", "qdrant",
                 "--strawmann-label", a_label, "--qdrant-label", b_label])
    out = f" Run the differ on its own with `{shlex.join(argv)}`."
    if binary:
        out += (" Without `--qdrant-binary` that command runs the pinned image "
                "instead, and would license these rows with a conformance row "
                "from a different Qdrant.")
    if builds:
        # Neither the flag nor `--skip build` can guarantee this: the differ
        # records the commit the *checkout* is on, not the one that built the
        # binary in `zig-out`. §8 asks for a green row from the same build, so
        # the operator is told which one that is rather than left to assume
        # the harness arranged it.
        out += (f" These rows were measured at {' and '.join(builds)}; §8 wants "
                f"the row from those builds, so check the checkout before "
                f"trusting the one it writes.")
    return out


def tier_passed(t: dict) -> bool:
    """A tier line's verdict: `passed`, or `pass` in a text differ row written
    before it was renamed to match the vector differ's."""
    return bool(t.get("passed", t.get("pass")))


def conformance_row(a_label: str, b_label: str) -> tuple[dict, bool]:
    """The conformance row a pair is licensed by, and whether the two labels
    carry different rows (one comparison needs one row). Either arm's when
    only one has it. `licence` and the report's card both read it here."""
    ca, cb = read_json(a_label, "conformance.json"), read_json(b_label, "conformance.json")
    return ca or cb, bool(ca and cb and ca.get("hash") != cb.get("hash"))


FEATURE_DETAIL = ("Feature-only workloads skip the §8 differ by design. "
                  "These measurements are development observations. "
                  "Use a standard benchmark run for a licensed comparison.")


def feature_pair(a_label: str, b_label: str) -> bool:
    rows = [row for label in dict.fromkeys((a_label, b_label))
            for row in load(label, required=False).values()]
    return results_io.feature_rows(rows)


class LicenceState(StrEnum):
    FEATURE_ONLY = "feature_only"
    MISSING = "missing"
    MISMATCH = "mismatch"
    FAILED = "failed"
    PERFORMANCE = "performance"
    COMPARATIVE = "comparative"


def licence_state(a_label: str, b_label: str, conf: dict, mismatch: bool) -> LicenceState:
    if feature_pair(a_label, b_label):
        return LicenceState.FEATURE_ONLY
    if not conf:
        return LicenceState.MISSING
    if mismatch:
        return LicenceState.MISMATCH
    if conf.get("licenses_comparative"):
        return LicenceState.COMPARATIVE
    return LicenceState.PERFORMANCE if conf.get("licenses_perf") else LicenceState.FAILED


def licence(a_label: str, b_label: str) -> dict:
    """What §8 says these numbers may be used for.

    Read from the differ's `conformance.json`, which `fullrun.py` copies to
    both labels. `licenses_perf` (T1) says a number may be published;
    `licenses_comparative` (T3) says the two engines are at equal recall and a
    ratio between them means something. The tables printed ratios on
    `licenses_perf` alone, which is the first half of §8's sentence.
    """
    conf, mismatch = conformance_row(a_label, b_label)
    state = licence_state(a_label, b_label, conf, mismatch)
    out = {"state": state, "present": bool(conf), "perf": bool(conf.get("licenses_perf")),
           "comparative": bool(conf.get("licenses_comparative")),
           "tier": conf.get("tier_reached"), "hash": conf.get("hash"),
           "banner": "", "caveat": "", "scores_agree": False}
    if state == LicenceState.FEATURE_ONLY:
        out.update(perf=False, comparative=False, tier=None, hash=None,
                   banner="UNLICENSED: " + FEATURE_DETAIL)
        return out
    if state == LicenceState.MISSING:
        out["banner"] = ("UNLICENSED: no conformance row (bench/results/<label>/"
                         "conformance.json). §8: no performance number is publishable "
                         "without one, and none of these is a comparative claim."
                         + conformance_recovery(a_label, b_label))
    elif state == LicenceState.MISMATCH:
        out["perf"] = False
        cb = read_json(b_label, "conformance.json")
        out["banner"] = (f"UNLICENSED: the two labels carry different conformance rows "
                         f"({conf.get('hash')} vs {cb.get('hash')}); one comparison needs one row.")
        out["comparative"] = False
    elif state in (LicenceState.FAILED, LicenceState.PERFORMANCE):
        out["banner"] = (f"NOT A LICENSED COMPARATIVE CLAIM: the differ reached "
                         f"{out['tier'] or 'an unknown tier'} and set licenses_comparative="
                         f"false, so the engines are not at verified equal recall (§8.5 T3). "
                         f"The numbers may be quoted per engine"
                         + ("" if out["perf"] else " -- and not even that: licenses_perf is false")
                         + "; the ratios between them are not a result."
                         + segment_confound(a_label, b_label))

    # T1 and T2 passing is a different statement from T3 passing, and the
    # matched-recall table turns on the difference. T1 is exact-search value
    # equality and T2 is rank agreement under ties: together they say the two
    # engines compute and order the same scores. T3 says their *ANN recall* at
    # one `ef` is equal, which is the thing matched recall constructs rather
    # than assumes. So a pair that fails only T3 is one the frontier can still
    # compare, and a pair that fails T1 or T2 is not.
    #
    # Computed after the chain above and never touching `banner`: an earlier
    # version made this a second `if` and overwrote the "no conformance row"
    # and hash-mismatch banners with a T3 message describing neither.
    #
    # A conformance row with no `tiers` list predates the differ recording them
    # and cannot claim T1 and T2 passed, so it keeps the conservative refusal.
    # A text row lists T1 and T2 once per engine and marks report-only lines
    # `skipped`: a tier has passed when every line that gates did. An
    # `advisory` line is reported and does not gate either.
    passed: dict[str, bool] = {}
    for t in conf.get("tiers") or []:
        if not t.get("tier") or t.get("skipped") or t.get("advisory"):
            continue
        k = t["tier"].split()[0]
        passed[k] = passed.get(k, True) and tier_passed(t)
    out["scores_agree"] = (bool(conf) and not mismatch
                           and bool(passed.get("T1")) and bool(passed.get("T2")))
    if out["scores_agree"] and not out["comparative"]:
        out["caveat"] = (
            f"NOT A LICENSED COMPARATIVE CLAIM, and shown anyway: the differ "
            f"reached {out['tier'] or 'an unknown tier'} and set "
            f"licenses_comparative=false, so the two engines are not at verified "
            f"equal recall at a fixed ef (§8.5 T3). T1 and T2 did pass, so they "
            f"compute and order the same scores, and this table does not assume "
            f"equal recall: it constructs it, at each recall one engine actually "
            f"reached. Read it as the comparison §7.4 asks for on a pair §8 has "
            f"not licensed, which is why no generated table in README.md or the "
            f"comparison documents carries it.")
    return out


def segment_confound(a_label: str, b_label: str) -> str:
    """The measured segment counts, when T3 was refused and they differ.

    "Not at verified equal recall" is a true refusal and a useless one: it names
    the tier that failed, not the reason. On the dbpedia-openai-1m pair the reason
    was in `collections.json` in the same report — strawmANN held the one segment
    the run asked for and Qdrant held four.

    Qdrant searches every *populated* segment at the full `ef` and merges, so N
    segments explore N graphs where strawmANN explores one, and its recall at a
    fixed `ef` rises accordingly. The count alone overstates it, though: at
    200,000 x 128 the two segments are one `hnsw` holding every point plus an
    empty appendable, so there is no second graph. At 990,000 x 1536 the five are
    four populated graphs (188,200/208,600/251,100/342,100) and one empty — a real
    four-to-one.

    Said only when the counts differ, so a run that does reach equal segments gets
    the plain refusal.
    """
    counts, populated = {}, {}
    for label in (a_label, b_label):
        doc = read_json(label, "collections.json")
        for c in doc.get("collections") or []:
            if c.get("collection") == "bench2" and c.get("segments_count"):
                counts[label] = int(c["segments_count"])
                if c.get("populated_segments_count") is not None:
                    populated[label] = int(c["populated_segments_count"])
    if len(counts) < 2 or len(set(counts.values())) < 2:
        return ""
    # Graphs, where the per-segment read-back says how many: a pair whose
    # extra segments are all empty searched the same number of graphs, and
    # the sentence below would be a caveat about nothing.
    graphs = {k: populated.get(k, v) for k, v in counts.items()}
    if (all(k in populated for k, v in counts.items() if v > 1)
            and len(set(graphs.values())) == 1):
        return ""
    said = ", ".join(
        f"{k} held {v} segment{'' if v == 1 else 's'}"
        + (f" ({populated[k]} populated)" if k in populated and v > 1 else "")
        for k, v in counts.items())
    if populated:
        why = ("the populated counts are read back per segment, so they are the "
               "graphs each engine searched.")
    else:
        why = ("one of its segments is an empty appendable that contributes nothing, "
               "so the count is an upper bound on the graphs.")
    return (f" The two engines did not search the same number of graphs: {said}. "
            f"Qdrant searches every populated segment at the full ef and merges, so "
            f"more segments explore more graphs and its recall at a fixed ef rises; "
            f"{why} Set --max-segment-size above "
            f"the corpus and its optimizer merges to one, which is what the harness "
            f"now asks for.")


def env_mismatch(a_label: str, b_label: str) -> list[str]:
    """Where the two runs' environments disagree, as notes.

    Not the harness stamp (that is `stale_reasons` and refuses); this is the
    rest of `run.json` and `env.txt`: host, gate, sizes. A mismatch here is
    printed beside the table rather than blocking it, because §7.1 already
    stamps every row development-grade on a failing gate.
    """
    ma, mb = read_json(a_label, "run.json"), read_json(b_label, "run.json")
    out = []
    for key, get in (("host", lambda m: (m.get("host") or {}).get("hostname")),
                     ("cpu", lambda m: (m.get("host") or {}).get("cpu")),
                     ("dataset", lambda m: (m.get("dataset") or {}).get("name")),
                     ("upload_n", lambda m: m.get("upload_n")),
                     ("queries", lambda m: m.get("queries")),
                     ("gate", lambda m: m.get("gate"))):
        va, vb = get(ma), get(mb)
        if va != vb:
            out.append(f"{key}: {a_label}={va!r} {b_label}={vb!r}")
    ga, gb = gate_of(a_label), gate_of(b_label)
    if ga != gb:
        out.append(f"env.txt gate: {a_label}={ga} {b_label}={gb}")
    return out


#: The collection the differ's T3 measures recall on: the fp32 one.
T3_COLLECTION = "bench2"
_T3_SPLIT = re.compile(r"at the shared ef (\d+) they did not overlap: "
                       r"strawmann ([\d.]+) \[[^\]]*\] qdrant ([\d.]+)")
_T3_MATCHED = re.compile(r"strawmann ef (\d+) .*?\| qdrant ef (\d+) ")


def t3_split(conf: dict) -> dict | None:
    """Where T3 found the two recalls apart at the ef both engines searched.

    T3 can pass on a matched pair of widths (h-and-m 1102: strawmANN ef 128
    against Qdrant ef 256) while at the shared ef 128 the intervals do not
    overlap, 0.9988 against 0.9969. `RECALL_TOL` lets that ratio print, and it
    read as strawmANN 0.82x slower with no word that it was also returning
    the better answers. Read off the tier's detail, the only place the
    differ writes it, so every conformance row recorded so far is covered.
    """
    for t in conf.get("tiers") or ():
        if not str(t.get("tier", "")).startswith("T3"):
            continue
        detail = t.get("detail") or ""
        if not (m := _T3_SPLIT.search(detail)):
            return None
        out = {"ef": int(m.group(1)), "strawmann": float(m.group(2)),
               "qdrant": float(m.group(3)), "matched": None}
        if mm := _T3_MATCHED.search(detail):
            out["matched"] = (int(mm.group(1)), int(mm.group(2)))
        return out
    return None


def dataset_of(label: str) -> str | None:
    return ((read_json(label, "run.json").get("dataset") or {}).get("name"))


def dataset_spec_of(a_label: str, b_label: str) -> dict:
    """The measured dataset's name, dimension and metric, from either arm."""
    for label in (a_label, b_label):
        spec = read_json(label, "run.json").get("dataset") or {}
        if spec.get("name"):
            return spec
    return {}


def floor_dataset_mismatch(meta: dict, a_label: str, b_label: str) -> str | None:
    """The rows' datasets when the floor is stamped with another than either
    arm's, else None. Both arms, as `regression.floor_refusals` asks: reading
    the first alone banded a pair whose second arm ran another corpus."""
    floor_ds = meta.get("dataset")
    rows_ds = {dataset_of(a_label), dataset_of(b_label)} - {None}
    if not floor_ds or not rows_ds or rows_ds == {floor_ds}:
        return None
    return ", ".join(sorted(rows_ds))


def floor_refused(meta: dict, a_label: str, b_label: str) -> str | None:
    """Why this floor may not band these labels' ratios: `dataset`, `env` or
    `engine`, else None. The one gate: `parity_band` and the report's noise
    verdicts (`report_noise`) both ask it, where each kept its own copy."""
    if floor_dataset_mismatch(meta, a_label, b_label):
        return "dataset"
    if not env_matches(meta, a_label, b_label):
        return "env"
    if floor_covers(meta, a_label, b_label) is not True:
        return "engine"
    return None


def env_hash_of(label: str) -> str | None:
    """The §7.1 environment hash a label was measured under, from `run.json`."""
    return read_json(label, "run.json").get("env_hash")


def env_matches(meta: dict, a_label: str, b_label: str) -> bool:
    """Was this floor measured in the environment it would be banding?

    The same rule as the dataset one above, for the same reason and against a
    mistake that has already been made. `bench/setup.py`'s hash covers SMT,
    the governor, isolation and the rest of §7.1's body, and those move
    throughput: Qdrant's saturating row read 10,313 against a
    twelve-run aggregate of 14,716 and was taken for a 30% regression, when
    the aggregate had been measured with SMT off and the run with it on.
    strawmANN's own figure moved 1.5% across the same change, so the two
    engines are not even affected alike and no correction factor exists.

    Permissive where it cannot know, like the dataset rule: a floor with no
    `env_hash` predates this stamp and stays usable, and a run whose own hash
    is missing cannot contradict anything. Only a *disagreement* refuses, which
    is the case that produced a wrong number.
    """
    floor_env = meta.get("env_hash")
    if not floor_env:
        return True
    return not any(h and h != floor_env
                   for h in (env_hash_of(a_label), env_hash_of(b_label)))


def engine_comm_of(label: str) -> str | None:
    """The process name (`engine_comm`) a label's `run.json` recorded, which
    is how a noise floor names its arms. `engine_kind` is the engine."""
    return read_json(label, "run.json").get("engine_comm")


def floor_covers(meta: dict, a_label: str, b_label: str) -> bool | None:
    """Was this floor measured on both engines whose ratio it would band?

    `True` yes, `False` no, `None` the floor does not say.

    Unlike the dataset rule above, an unattributed floor is refused rather than
    used-and-labelled. The cases are not alike. A floor with no `dataset` might
    have been measured on this corpus; a floor with no `arms` cannot have been
    measured on both engines, because `measure_noise` reads the repetition
    directories of *one* label. "Which engine" is unknown; "one engine" is not.

    Findings 38: `bench/results/noise.json` here is six passes of strawmANN
    giving W3 an RSD of 0.46%, and it banded the strawmANN-vs-
    Qdrant ratio on a row where Qdrant's own run-to-run spread is 13.16% over
    twelve runs — 934 to 1,806 qps. The single-query row read 1.11x and
    then 1.26x with nothing having changed but the draw.
    """
    arms = meta.get("arms")
    if not arms:
        return None
    want = {engine_comm_of(a_label) or a_label, engine_comm_of(b_label) or b_label}
    return want.issubset(set(arms))


def read_noise_meta(*labels: str) -> dict:
    """The floor that describes these labels, whole, or `{}`.

    `regression.floor_for` prefers a `--reps N` run's own folded spread over
    the global `bench/results/noise.json`, which is one corpus's and one
    engine's. With no labels it is the global file.
    """
    return regression.floor_for([lbl for lbl in labels if lbl])


def engine_kind(meta: dict) -> str | None:
    """`strawmann`, `qdrant` or `None`, from a `run.json`: the one rule.

    The process name first (normalised: a renamed Qdrant build is Qdrant),
    then the block the run carries for its engine. Three rules (the process
    name here, the block in `report_data`, the label itself in a
    since removed `display_name`) disagreed on a label that was neither name.
    """
    comm = str(meta.get("engine_comm") or "")
    for name in ("qdrant", "strawmann"):
        if comm.startswith(name):
            return name
    return next((n for n in ("strawmann", "qdrant") if meta.get(n)), None)


def conformance_tier(a_label: str, b_label: str) -> str | None:
    """The highest tier the pair's conformance row reached (`T4`), or None."""
    if feature_pair(a_label, b_label):
        return None
    reached = str(conformance_row(a_label, b_label)[0].get("tier_reached") or "")
    return reached.split(maxsplit=1)[0] if reached else None

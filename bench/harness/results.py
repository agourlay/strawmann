#!/usr/bin/env python3
"""§7.3 / §8.9, the results sink.

§7.3: "`bfb --json` output plus server-side counters merged into a single row
per run, stored in SQLite, with a small script producing the comparison tables."

§8 states the rule this file exists to enforce:

    "no performance number is publishable unless the same build, on the same
     data, has a green conformance row. This is enforced by the harness, not by
     convention, the results sink rejects a perf row whose conformance hash
     doesn't match a passing run."

So `insert_perf` is not a writer with a validation helper beside it. It refuses.
A perf row without a matching green conformance row does not enter the database,
because a number that exists in the results table is a number someone will
eventually put in a chart.

§8.9 fixes the row shape:

    workload · dataset name + base/query/GT checksums · qdrant version ·
    strawmann commit · ISA build · conformance tier reached ·
    max|Δscore| · p99|Δscore| · recall@1/10/100 · mean rel. distance error ·
    nDCG@10 (where qrels exist) · QPS · p50/p99 latency ·
    effective frequency · %-of-roofline
"""

import argparse
import json
import math
import os
import re
import sqlite3
import sys
from contextlib import closing
from enum import StrEnum
from pathlib import Path
from typing import NamedTuple

import perfstat

import paths
from identity import stamp_hash
from row_schema import Gate, LoadMode, Status

SCHEMA = """
CREATE TABLE IF NOT EXISTS conformance (
    hash              TEXT PRIMARY KEY,
    dataset           TEXT NOT NULL,
    metric            TEXT NOT NULL,
    dim               INTEGER NOT NULL,
    qdrant_version    TEXT NOT NULL,
    strawmann_commit  TEXT NOT NULL,
    isa_build         TEXT NOT NULL,
    tier_reached      TEXT NOT NULL,
    licenses_perf     INTEGER NOT NULL,
    -- §8.5 T3: the engines are at equal recall, so a ratio between them is a
    -- claim. `compare` prints one only when this is set.
    licenses_comparative INTEGER NOT NULL DEFAULT 0,
    base_checksum     TEXT NOT NULL,
    query_checksum    TEXT NOT NULL,
    max_delta         REAL,
    p99_delta         REAL,
    detail            TEXT,
    created_at        TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS perf (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    workload          TEXT NOT NULL,
    engine            TEXT NOT NULL,
    dataset           TEXT NOT NULL,
    isa_build         TEXT NOT NULL,
    -- §7.1: "Every result row carries a hash of the environment description.
    -- Results from different environments never share a chart."
    env_hash          TEXT NOT NULL,
    -- §8: the gate. A row cannot exist without a green conformance row.
    conformance_hash  TEXT NOT NULL REFERENCES conformance(hash),

    qps               REAL,
    p50_us            REAL,
    p95_us            REAL,
    p99_us            REAL,
    p999_us           REAL,
    -- §7.4: "a single QPS number without its recall is meaningless and this
    -- project should never emit one."
    recall_at_1       REAL,
    recall_at_10      REAL,
    recall_at_100     REAL,
    mrde              REAL,
    ndcg_at_10        REAL,

    -- §7.5: "A cycles/vector win presented without its frequency is not a result."
    effective_freq    REAL,
    pct_of_roofline   REAL,
    -- §7.4: "--rps (fixed rate) and --parallel (closed loop) measure different
    -- things. Use --rps for latency claims and closed-loop for saturation
    -- throughput. Never quote a closed-loop p99 as a latency result."
    load_mode         TEXT NOT NULL,
    notes             TEXT,
    -- The measurement's own timestamp (`rows.json` `when`), so a re-ingest of
    -- the same run is the same row and not a second one. `created_at` is when
    -- the sink saw it, which is a different fact.
    session           TEXT NOT NULL DEFAULT '',
    harness_hash      TEXT NOT NULL DEFAULT '',
    refusal           TEXT NOT NULL DEFAULT 'legacy measurement',
    measured_at       TEXT NOT NULL DEFAULT '',
    created_at        TEXT DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (workload, engine, isa_build, env_hash, conformance_hash, measured_at,
            load_mode, session, harness_hash)
);

CREATE INDEX IF NOT EXISTS perf_by_workload ON perf(workload, engine, isa_build);
"""


def _migrate(db):
    """Upgrade the conformance licence and the performance comparison identity.

    `CREATE TABLE IF NOT EXISTS` leaves an existing table alone, so a sink
    created before this schema would keep taking duplicate rows and would have
    no `licenses_comparative` to gate on. Columns are added in place; the
    UNIQUE constraint cannot be added to a live SQLite table, so the perf table
    is rebuilt with duplicates collapsed to their latest row.
    """
    cols = {r[1] for r in db.execute("PRAGMA table_info(conformance)")}
    if "licenses_comparative" not in cols:
        db.execute("ALTER TABLE conformance ADD COLUMN licenses_comparative "
                   "INTEGER NOT NULL DEFAULT 0")
    pcols = {r[1] for r in db.execute("PRAGMA table_info(perf)")}
    if "measured_at" not in pcols:
        db.execute("ALTER TABLE perf ADD COLUMN measured_at TEXT NOT NULL DEFAULT ''")
    if "refusal" not in pcols:
        # Keep legacy measurements visible, without pairing rows whose
        # provenance was never recorded. SQLite needs a table rebuild to
        # extend a UNIQUE constraint. Keep all DDL and copying atomic.
        with db:
            if not db.in_transaction:
                db.execute("BEGIN")
            db.execute("ALTER TABLE perf RENAME TO perf_old")
            db.execute("DROP INDEX IF EXISTS perf_by_workload")
            for statement in SCHEMA.split(";"):
                if statement.strip():
                    db.execute(statement)
            cols = [r[1] for r in db.execute("PRAGMA table_info(perf)")
                    if r[1] not in {"session", "harness_hash", "refusal"}]
            names = ", ".join(cols)
            db.execute(f"INSERT OR REPLACE INTO perf ({names}) SELECT {names} FROM perf_old ORDER BY id")
            db.execute("DROP TABLE perf_old")
    db.commit()


class RejectedRow(Exception):
    """§8's gate, as an exception rather than a return code.

    A caller that ignores a return code writes the row anyway; a caller that
    ignores an exception does not exist.
    """


def connect(path):
    db = sqlite3.connect(path)
    try:
        db.execute("PRAGMA foreign_keys = ON")
        db.executescript(SCHEMA)
        _migrate(db)
    except BaseException:
        db.close()
        raise
    return db


def qdrant_identity(qd: dict) -> str | None:
    """Qdrant as §8 names a build: its version, and the binary's sha256 when it
    ran natively. `1.20.1-dev` alone is three pinned builds (0beaf512a,
    e5fa1f3ce, b4ebd966f), so one's differ licensed another's perf rows. The
    same spelling reaches the differ (`fullrun.conformance_qdrant`) and the
    perf rows (`ingest_run`), so `insert_perf` compares like with like."""
    version, sha = qd.get("version"), qd.get("binary_sha256")
    return f"{version}+sha256:{sha}" if version and sha else version


def same_qdrant(row: str, conf: str) -> bool:
    """A conformance row recorded before the sha names Qdrant by version
    only, and still matches on it, so older runs re-ingest as they did."""
    return row == conf if "+" in conf else row.partition("+")[0] == conf


def insert_conformance(db, row):
    """`tier_reached` is null in `conformance.json` when not even T0 passed;
    the column records that as `none`, the differ's own spelling for it, so
    the row ingests as the unlicensed row it is."""
    db.execute(
        """INSERT OR REPLACE INTO conformance
           (hash, dataset, metric, dim, qdrant_version, strawmann_commit, isa_build,
            tier_reached, licenses_perf, licenses_comparative, base_checksum, query_checksum,
            max_delta, p99_delta, detail)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            row["hash"], row["dataset"], row["metric"], row["dim"],
            row["qdrant_version"], row["strawmann_commit"], row["isa_build"],
            row["tier_reached"] or "none", int(row["licenses_perf"]),
            int(bool(row.get("licenses_comparative", False))),
            row["base_checksum"], row["query_checksum"],
            row.get("max_delta"), row.get("p99_delta"), row.get("detail", ""),
        ),
    )
    db.commit()


def comparison_refusal(row: dict) -> str:
    """Raw rows are retained even when they cannot support a comparison."""
    if reason := row.get("refusal"):
        return reason
    if row.get("foreign"):
        return "foreign load"
    if row.get("status") != Status.ok:
        return "measurement did not succeed"
    if row.get("gate") != Gate.passed:
        return "host gate failed or missing"
    if not row.get("session") or not row.get("harness_hash") or row.get("env_hash") in ("", "unknown", None):
        return "incomplete measurement identity"
    if row.get("load_mode") != LoadMode.closed_loop:
        return "only closed-loop throughput supports a speed ratio"
    if row.get("ratio_policy"):
        return row["ratio_policy"]
    return ""


def insert_perf(db, row):
    """§8: reject rather than flag."""
    h = row.get("conformance_hash")
    if not h:
        raise RejectedRow(
            "perf row carries no conformance hash. §8: no performance number is "
            "publishable unless the same build, on the same data, has a green "
            "conformance row."
        )

    got = db.execute(
        "SELECT tier_reached, licenses_perf, isa_build, dataset, strawmann_commit, "
        "qdrant_version FROM conformance WHERE hash = ?",
        (h,),
    ).fetchone()
    if got is None:
        raise RejectedRow(
            f"conformance hash {h} matches no recorded run. §8: the results sink "
            "rejects a perf row whose conformance hash doesn't match a passing run."
        )

    tier, licenses, c_isa, c_dataset, c_commit, c_qdrant = got
    if not licenses:
        raise RejectedRow(
            f"conformance run {h} reached {tier}, which does not license a "
            "performance claim. §8.5: T1 (exact-search value equality) is the tier "
            "that does."
        )

    # §7.1: results from different environments never share a chart. The same
    # argument applies within a row: a perf number measured on one ISA build
    # cannot be licensed by a conformance run from another.
    if row["isa_build"] != c_isa:
        raise RejectedRow(
            f"perf row is from ISA build '{row['isa_build']}' but its conformance "
            f"run is from '{c_isa}'. §7.1: results from different environments "
            "never share a chart."
        )
    if row["dataset"] != c_dataset:
        raise RejectedRow(
            f"perf row is on dataset '{row['dataset']}' but its conformance run "
            f"is on '{c_dataset}'. §8 requires the same build *on the same data*."
        )
    # "The same build": the ISA build above is a third of it. The strawmann
    # commit and the Qdrant version are the other two, and a row that names
    # neither cannot be shown to be from the build the conformance run tested.
    sm_commit, qd_version = row.get("strawmann_commit"), row.get("qdrant_version")
    if sm_commit is None and qd_version is None:
        raise RejectedRow(
            "perf row carries no build identity (strawmann_commit / qdrant_version). "
            "§8: no performance number is publishable unless *the same build* has "
            "a green conformance row, and an unnamed build cannot be the same one."
        )
    if sm_commit is not None and sm_commit != c_commit:
        raise RejectedRow(
            f"perf row is from strawmann commit '{sm_commit}' but its conformance "
            f"run is from '{c_commit}'. §8 requires the same build."
        )
    if qd_version is not None and not same_qdrant(qd_version, c_qdrant):
        raise RejectedRow(
            f"perf row is from Qdrant '{qd_version}' but its conformance run "
            f"is from '{c_qdrant}'. §8 requires the same build."
        )

    # §7.4: a QPS number without its recall is not publishable. Exempt by name
    # rather than by omission: W0-W2 are plumbing and ingest, and W13 is
    # `--scroll`, which walks ids in order and returns no ranking: there is no
    # recall to have, as opposed to one that went unmeasured. W12 is deliberately
    # not here either, and now for the opposite reason: it is a filtered
    # *search*, its recall exists, and since 2026-09-08 it is measured, per
    # condition, by `recall.py`'s two grades against a restricted ground truth.
    # A W12 row reaching this refusal now means the sweep did not run or its
    # condition did not match the row's, which is a fault to fix rather than a
    # state to exempt.
    plumbing = row["workload"] in ("W0", "W1", "W2", "W13")
    if not plumbing and row.get("qps") is not None and row.get("recall_at_10") is None:
        raise RejectedRow(
            f"{row['workload']}: QPS given without recall@10. §7.4: 'a single QPS "
            "number without its recall is meaningless and this project should never "
            "emit one.'"
        )

    # An upsert on the measurement's identity: ingesting the same run twice
    # used to add a second identical row, and `compare` then read whichever
    # came first. The UNIQUE constraint makes the re-ingest a replace.
    db.execute(
        """INSERT OR REPLACE INTO perf
           (workload, engine, dataset, isa_build, env_hash, conformance_hash,
            qps, p50_us, p95_us, p99_us, p999_us,
            recall_at_1, recall_at_10, recall_at_100, mrde, ndcg_at_10,
            effective_freq, pct_of_roofline, load_mode, notes, measured_at,
            session, harness_hash, refusal)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            row["workload"], row["engine"], row["dataset"], row["isa_build"],
            row["env_hash"], h,
            row.get("qps"), row.get("p50_us"), row.get("p95_us"),
            row.get("p99_us"), row.get("p999_us"),
            row.get("recall_at_1"), row.get("recall_at_10"), row.get("recall_at_100"),
            row.get("mrde"), row.get("ndcg_at_10"),
            row.get("effective_freq"), row.get("pct_of_roofline"),
            row.get("load_mode") or LoadMode.unset, row.get("notes", ""),
            row.get("measured_at") or "",
            row.get("session") or "", row.get("harness_hash") or "", comparison_refusal(row),
        ),
    )
    db.commit()


def compare(db, workload):
    """§7.4: "Compare at equal recall. Publish QPS-vs-recall curves."

    The table deliberately puts recall next to QPS in every row, and refuses to
    compute a ratio when the recalls differ, §7.4 again: "QPS is compared at
    equal recall, never at equal `ef`."
    """
    rows = db.execute(
        """SELECT p.engine, p.isa_build, p.qps, p.recall_at_10, p.p50_us, p.p99_us,
                  p.effective_freq, p.pct_of_roofline, p.load_mode,
                  p.id, p.measured_at, p.conformance_hash, c.licenses_comparative,
                  c.tier_reached, p.env_hash, p.session, p.harness_hash, p.refusal
           FROM perf p JOIN conformance c ON c.hash = p.conformance_hash
           WHERE p.workload = ? ORDER BY p.engine, p.isa_build, p.measured_at, p.id""",
        (workload,),
    ).fetchall()
    if not rows:
        print(f"no rows for {workload}")
        return

    print(f"# {workload}\n")
    print(f"{'engine':<12} {'isa':<14} {'QPS':>10} {'recall@10':>10} "
          f"{'p50 us':>9} {'p99 us':>9} {'eff.freq':>9} {'%roofline':>10}  load")
    for r in rows:
        eng, isa, qps, rec, p50, p99, ef, roof, load, *_ = r
        fmt = lambda v, p=1: "-" if v is None else f"{v:.{p}f}"
        print(f"{eng:<12} {isa:<14} {fmt(qps,0):>10} {fmt(rec,4):>10} "
              f"{fmt(p50):>9} {fmt(p99):>9} {fmt(ef,3):>9} {fmt(roof,1):>10}  {load}")

    # Match the entire measurement identity before picking the latest pair.
    latest = {}
    refusals = set()
    for (eng, isa, qps, rec, _, _, _, _, mode, rowid, when, chash, comparative,
         tier, env, session, harness, refusal) in rows:
        if refusal:
            refusals.add(refusal)
            continue
        if qps is None or rec is None or not math.isfinite(qps) or not 0 <= rec <= 1:
            refusals.add("missing or invalid throughput or recall")
            continue
        key = (chash, isa, env, session, harness, mode)
        by_engine = latest.setdefault(key, {})
        cur = by_engine.get(eng)
        if cur is None or (when or "", rowid) > (cur[2], cur[3]):
            by_engine[eng] = (rec, qps, when or "", rowid, comparative, tier)
    from compare import RECALL_FLOOR, RECALL_TOL
    pairs = [(key, d) for key, d in latest.items() if "strawmann" in d and "qdrant" in d]
    if not pairs:
        reason = ", ".join(sorted(refusals)) or "environment, session, harness, load or build mismatch"
        print(f"NOT COMPARABLE: {reason}.")
    else:
        key, d = max(pairs, key=lambda pair: max(pair[1][engine][2:4]
                                               for engine in ("strawmann", "qdrant")))
        h = key[0]
        s_rec, s_qps, _, _, comparative, tier = d["strawmann"]
        q_rec, q_qps, *_ = d["qdrant"]
        print()
        if not comparative:
            print(f"NOT COMPARABLE: conformance run {h} reached {tier} and does not "
                  f"license a comparative claim (§8.5 T3, licenses_comparative=false).")
            print("Per-engine numbers above may be quoted; no ratio between them may.")
        elif max(s_rec, q_rec) < RECALL_FLOOR:
            # `compare.RECALL_FLOOR`, which this table claimed to share: two
            # engines equal at 0.027 recall are equally wrong, not comparable.
            print(f"NOT COMPARABLE: recall@10 below {RECALL_FLOOR:.2f} on both engines "
                  f"({s_rec:.4f} vs {q_rec:.4f}).")
        elif abs(s_rec - q_rec) > RECALL_TOL:
            print(f"NOT COMPARABLE: recall@10 differs ({s_rec:.4f} vs {q_rec:.4f}).")
            print("§7.4: QPS is compared at equal recall, never at equal ef.")
        elif not (s_qps > 0 and q_qps > 0):
            # A row that served nothing is not a measurement, and the pair is
            # still the latest one: substituting an older row here would
            # compare a fresh arm against a stale one, which is the bug the
            # `latest` selection above exists to prevent. Refused by name
            # rather than divided by zero.
            print(f"NOT COMPARABLE: a zero QPS row is not a measurement "
                  f"(strawmann {s_qps:,.0f}, qdrant {q_qps:,.0f}, conformance {h}).")
        else:
            print(f"at matched recall@10 ~= {s_rec:.4f}: strawmann {s_qps/q_qps:.2f}x qdrant"
                  f"  (conformance {h}, latest matched pair)")

    # By name. The same rows are unpacked by name above, and this used to be
    # `r[8]`: adding a column to the SELECT would have silently changed which
    # field this reads.
    # `load_mode` is the ninth SELECT column; `*_, load` bound the *last* one
    # (`tier_reached`), so this note never printed.
    if any(load == "closed-loop" for (_e, _i, _q, _r, _p50, _p99, _f, _pr, load, *_rest) in rows):
        print()
        print("NOTE: closed-loop rows present. §7.4: 'Never quote a closed-loop p99")
        print("as a latency result.' Use --rps rows for latency claims.")


class RecallJoin(StrEnum):
    """Whether a recall sweep can speak for a row, which decides how its
    refusal is reported."""
    joinable = "joinable"
    #: It writes to the collection it searches, so no sweep describes it.
    mutates = "mutates"
    #: Its `ratio_policy` says it has none (the feature rows, run without a
    #: sweep). The 1211 night headlined 15 of them and sent readers after
    #: sweeps that cannot exist.
    by_policy = "by_policy"


class RefusedRow(NamedTuple):
    """One row §8 kept out of the sink."""
    id: str
    collection: str
    why: str
    join: RecallJoin
    policy: str

    @property
    def brief(self) -> str:
        return f"{self.id}: {self.why.split('. ')[0]}"

    @property
    def place(self) -> str:
        return f"{self.id} on {self.collection or '?'}"


def _refused_row(r: dict, why: str) -> RefusedRow:
    from compare_recall import recall_key_of
    collection, _, joinable = recall_key_of(r, r["id"])
    policy = r.get("ratio_policy") or ""
    join = (RecallJoin.mutates if not joinable else
            RecallJoin.by_policy if policy else RecallJoin.joinable)
    return RefusedRow(r["id"], collection or "", why, join, policy)


def _perf_row(r: dict, rec: dict, run: dict, refusal: str) -> dict:
    """`r` as `insert_perf` takes it: the measured row, its recall, and the
    columns every row of the run shares."""
    lat = r.get("latency") or {}
    return {
        **run,
        "workload": r["id"], "refusal": refusal,
        "session": r.get("session"), "harness_hash": r.get("harness_hash"),
        "foreign": r.get("foreign"), "gate": r.get("gate"), "status": r.get("status"),
        "ratio_policy": r.get("ratio_policy"),
        # The row's own build stamp where it has one; the label-level
        # value only for rows measured before rows were stamped.
        "isa_build": r.get("isa_build") or run["isa_build"],
        "qps": r.get("qps"),
        "p50_us": lat.get("client_p50_us"), "p95_us": lat.get("client_p95_us"),
        "p99_us": lat.get("client_p99_us"), "p999_us": lat.get("client_p999_us"),
        "recall_at_1": rec.get("recall_at_1"),
        "recall_at_10": rec.get("recall_at_10"),
        "recall_at_100": rec.get("recall_at_100"),
        "mrde": rec.get("mean_relative_distance_error"),
        # Against the corpus's relevance judgements, where it has them:
        # W15 on a BEIR corpus (`recall.load_text_recall`). A column since
        # §8.9's schema, empty until now.
        "ndcg_at_10": rec.get("ndcg_at_10"),
        # GHz the busy cores ran at. `pct_of_roofline` beside it has no
        # source: §5.1's roofline is the bandwidth kernel's, not a row's.
        "effective_freq": perfstat.derive(r).get("ghz"),
        "load_mode": r.get("load_mode") or LoadMode.unset,
        "notes": "; ".join(x for x in (r.get("foreign", ""), r.get("notes", "")) if x),
        "measured_at": r.get("when", ""),
    }


def _report_refused(label: str, refused: list[RefusedRow], licensed: bool) -> None:
    """Every refused row by name, then what each kind of refusal needs."""
    for row in refused:
        print(f"  refused {row.brief}", file=sys.stderr)
    if not licensed:
        print(f"  run the differ with --json bench/results/{label}/conformance.json to "
              "produce the green row these need", file=sys.stderr)
    without = {join: [row for row in refused if row.join is join and "without recall" in row.why]
               for join in RecallJoin}
    # Split by the join: naming a row that mutates its collection among those
    # whose sweep is "not on disk" sent readers of three nights looking for a
    # file that exists (bench2's sweep is on disk; W11 wrote over bench2).
    if mutates := without[RecallJoin.mutates]:
        print("  refused by design: " + ", ".join(row.place for row in mutates)
              + (" mutate the collections they search, so no sweep can speak "
                 "for them." if len(mutates) > 1 else
                 " mutates the collection it searches, so no sweep can speak for it."),
              file=sys.stderr)
    if by_policy := without[RecallJoin.by_policy]:
        print("  no recall join by design: "
              + ", ".join(f"{row.place} ({row.policy})" for row in by_policy), file=sys.stderr)
    if missing := without[RecallJoin.joinable]:
        # The hint used to send the operator to sweep a collection that
        # W11 had just mutated, or W12's that nothing swept. `bench12` is
        # swept per grade since 2026-09-08.
        print("  a refused search row needs a recall sweep of the collection it "
              f"searched (bench/harness/recall.py {label}, "
              "recall.<dataset>.<collection>.json); none is on disk for "
              + ", ".join(row.place for row in missing)
              + ". A filtered row needs the sweep of its own grade "
              "(recall.<dataset>.bench12.<grade>.json), which "
              "`--filtered-base-n` is required for.", file=sys.stderr)


def ingest_run(db, label: str, root: Path) -> int:
    """Record a completed run, from the files the harness already writes.

    This is the step that was missing. §8's rule, "the results sink rejects a
    perf row whose conformance hash doesn't match a passing run", was
    implemented here and enforced by nothing, because nothing ever called it:
    the perf rows lived in `rows.json`, the conformance hash was printed to a
    terminal by the Rust differ, and no code path joined them. A gate that is
    never invoked is a comment.

    So this reads what a run leaves on disk and does the join:

      `run.json`          which engine, which dataset, which host
      `conformance.json`  the differ's row, including the hash §8 checks
      `rows.json`         the measured workloads
      `recall.*.json`     §7.4's other half, joined on (dataset, collection, ef)

    A missing conformance file is reported as the refusal it is, not as a
    warning: without it there is no green row to license anything, which is the
    project's actual state today and worth saying out loud on every run.
    """
    d = root / "bench/results" / label

    def load(name: str) -> dict | list | None:
        p = d / name
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text())
        except json.JSONDecodeError:
            print(f"  !! {p} is unreadable; skipping", file=sys.stderr)
            return None

    rows = load("rows.json") or []
    meta = load("run.json") or {}
    conf = load("conformance.json")

    if conf:
        insert_conformance(db, conf)
        print(f"{label}: recorded conformance {conf['hash']} "
              f"(tier {conf.get('tier_reached')}, "
              f"{'licenses' if conf.get('licenses_perf') else 'does NOT license'} perf)")

    env = (d / "env.txt")
    env_hash = meta.get("env_hash") or "unknown"
    if env.exists():
        m = re.search(r"environment hash: ([0-9a-f]+)", env.read_text())
        if m and env_hash == "unknown":
            env_hash = m.group(1)

    sm = meta.get("strawmann") or {}
    qd = meta.get("qdrant") or {}
    # No default. `native` was the exact failure `provenance.isa_build`'s
    # docstring names: an ISA-sweep arm whose run never said which build it
    # was ingested as the native one. Unknown stays None and the gate's
    # "never share a chart" refusal applies. A Qdrant arm has no ISA build of
    # its own; the differ's row is one comparison of one pair of builds, and
    # copying it to the Qdrant label is what licenses that arm, so its rows
    # file under the build the row names.
    isa = meta.get("isa_build") or (((conf or {}).get("isa_build")) if qd and not sm else None)
    dataset = (meta.get("dataset") or {}).get("name", "unknown")
    # The engine, not the label: `compare` pairs on "strawmann" and "qdrant",
    # and a label like `sm-sift-perf-1109` never paired with anything.
    # Normalised as `compare.engine_name` does, so a Qdrant build copied under
    # its own name (`qdrant-dev-bfc0eab31`) is still Qdrant.
    engine = meta.get("engine_comm") or label
    engine = "qdrant" if engine.startswith("qdrant") else engine

    # A file whose rows were served by more than one build is not a run:
    # `rows.json` merges in place, and a subset re-run on a rebuilt binary
    # would otherwise ingest under whichever identity `run.json` now carries.
    import compare
    mixed = compare.mixed_build_reasons(label, {r["id"]: r for r in rows if "id" in r})
    if mixed:
        print(f"REJECTED, and this is the gate working: {mixed[0]}", file=sys.stderr)
        return 1

    # The recall the sweep measured at each `ef` *of the collection the row
    # searched* (§7.4). It used to read `recall.json`, bench2's fp32 sweep,
    # and join it onto every row by `ef` alone, so W6/W7/W8's quantized
    # searches carried fp32's recall. Now the key is (dataset, collection, ef),
    # read through `recall.load_recall`, which also checks the fields inside
    # the file; a row whose collection has no sweep gets NULL, and the sink's
    # qps-without-recall rule then applies to it.
    import compare_recall
    compare_recall._RECALL_CACHE.clear()

    def recall_for(r: dict) -> dict | None:
        # Exact rows have no ef. Conformance checked them against the oracle.
        if r.get("exact"):
            return {"recall_at_1": 1.0, "recall_at_10": 1.0}
        return compare_recall.recall_point(label, dataset, r, r.get("id", ""))

    expected_stamp = stamp_hash(meta["harness"]) if meta.get("harness") else None
    run = {
        "engine": engine, "dataset": dataset, "isa_build": isa, "env_hash": env_hash,
        "conformance_hash": (conf or {}).get("hash"),
        "version": sm.get("commit") or qd.get("version"),
        # As the differ spells them (`fullrun.build_identity`): the short
        # commit with `-dirty` when the tree was, and Qdrant's version with
        # its binary's sha256 (`qdrant_identity`).
        "strawmann_commit": (sm["commit"] + ("-dirty" if sm.get("dirty") else "")
                             if sm.get("commit") else None),
        "qdrant_version": qdrant_identity(qd),
    }
    accepted = 0
    #: Every refused row, not the first: the sink refused 2 + 3
    #: rows and named one per label, so the other three had to be found by
    #: elimination.
    refused: list[RefusedRow] = []
    for r in rows:
        if r.get("qps") is None:
            continue
        ours = r.get("session") == meta.get("session") and r.get("harness_hash") == expected_stamp
        row = _perf_row(r, recall_for(r) or {}, run,
                        "" if ours else "row does not match run metadata")
        try:
            insert_perf(db, row)
            accepted += 1
        except RejectedRow as e:
            refused.append(_refused_row(r, str(e)))

    # The headline is for a refusal the gate caught, not for rows that can
    # never carry recall and say so below ("refused by design").
    if caught := [row for row in refused if row.join is RecallJoin.joinable]:
        print(f"{label}: REJECTED, and this is the gate working: "
              + "; ".join(row.brief for row in caught), file=sys.stderr)
    print(f"{label}: {accepted} perf row(s) recorded, {len(refused)} refused by §8")
    if refused:
        _report_refused(label, refused, licensed=bool(conf))
    return 0 if accepted or not rows else 1


def db_path(arg: str, root: Path) -> str:
    """`--db` against the repository root, so `results.py ingest x` from
    `bench/` and from the root write the same file. `:memory:` and absolute
    paths pass through."""
    if arg == ":memory:" or os.path.isabs(arg):
        return arg
    return str(root / arg)


def main():
    ap = argparse.ArgumentParser(description="strawmann results sink (§7.3, §8)")
    ap.add_argument("--db", default="bench/results.sqlite",
                    help="relative paths resolve against the repository root, not the cwd")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("conformance", help="record a conformance run")
    p.add_argument("--json", required=True, help="JSON file, or - for stdin")

    p = sub.add_parser("perf", help="record a performance run (gated by §8)")
    p.add_argument("--json", required=True)

    p = sub.add_parser("compare", help="print the comparison table for a workload")
    p.add_argument("workload")

    p = sub.add_parser("ingest", help="record a completed run from bench/results/<label>")
    p.add_argument("label")
    p.add_argument("--root", default=None)

    args = ap.parse_args()
    root = Path(args.root) if getattr(args, "root", None) else \
        paths.checkout_root()
    with closing(connect(db_path(args.db, root))) as db:
        return _dispatch(db, args, root)


def _dispatch(db, args, root):

    if args.cmd == "compare":
        compare(db, args.workload)
        return 0

    if args.cmd == "ingest":
        return ingest_run(db, args.label, root)

    text = sys.stdin.read() if args.json == "-" else Path(args.json).read_text()
    row = json.loads(text)

    if args.cmd == "conformance":
        insert_conformance(db, row)
        print(f"recorded conformance {row['hash']} (tier {row['tier_reached']})")
        return 0

    try:
        insert_perf(db, row)
    except RejectedRow as e:
        print(f"REJECTED: {e}", file=sys.stderr)
        return 1
    print(f"recorded perf row for {row['workload']} / {row['engine']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

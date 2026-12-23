"""What decides whether a run's tables may reach the front page, and the
render that records, reports and splices them.

Split out of `fullrun.py`, which keeps `main` and re-exports these.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import results_io
from phases import pass_labels, placement_mismatch, readback_of
from run_common import RESULTS, ROOT, say, sh

import workloads


class Refusal(str):
    """One reason a label's rows may not be spliced into the front page.

    `by_design` splits the two kinds, because `render` turns this list into an exit
    code. A single pass is the refusal the caller *asked for* (`smoke-test.sh`
    fixes `--reps 1` precisely so a fast run cannot reach README.md), so it fires
    on every smoke run and has not failed anything. Every other refusal here names
    a defect in the measurement and still fails the run.

    A `str` subclass rather than a pair, so callers that only read the message are
    unchanged.
    """

    by_design = False

    def __new__(cls, text: str, by_design: bool = False) -> Refusal:
        r = super().__new__(cls, text)
        r.by_design = by_design
        return r


def is_defect(reason: str) -> bool:
    """Whether a refusal should fail the run, for reasons from any source.

    `render` mixes `publish_refusals`' output with its own plain strings, and
    those -- a refused sink, `--lax`, an unlicensed differ -- are all defects.
    """
    return not getattr(reason, "by_design", False)


def publish_refusals(label: str, results: Path | None = None) -> list[str]:
    """Why this label's rows may not be spliced into the front page.

    Each of these was found by a run that published anyway and reported
    success: foreign load, a half-gated arm and an unindexed
    remainder. The rows carry the evidence in every case; nothing
    read it at the point where the decision to publish is made.
    """
    out: list[str] = []
    rows_path = (results or RESULTS) / label / "rows.json"
    try:
        rows = results_io.rows_of(rows_path) or []
    except (OSError, ValueError) as exc:
        return [f"{label} has unreadable rows.json ({exc})"]

    # Foreign load that arrived *during* the run. The gate refuses to start
    # beside a busy process, so this is the case it cannot cover: a compile that
    # begins after the first row. `compare.py` already refuses the affected
    # rows' ratios, but the run went on to splice the survivors into the front
    # page and exit 0, which is how ten rows measured against a pinned `rustc`
    # came to be published with nothing but one summary line
    # saying so.
    meta = results_io.read_json(rows_path.with_name("run.json"))
    dirty = [r["id"] for r in rows if r.get("foreign")]
    if dirty:
        out.append(f"{label} measured {len(dirty)} row(s) under foreign load "
                   f"({', '.join(dirty[:6])}{', …' if len(dirty) > 6 else ''}): "
                   f"§7.1 does not tolerate one arm getting load the other did not")

    # §7.1's verdict travels on each row, and `workloads.py` re-checks per
    # invocation, so an arm can be half-gated: the sift1m run stamped
    # 25 of Qdrant's 26 rows FAIL, published anyway, and reported `gate=pass`
    # from an `env.txt` the two-row invocation had overwritten.
    bad_gate = [r["id"] for r in rows
                if (meta.get("session") or r.get("gate")) and r.get("gate") != workloads.Gate.passed]
    if bad_gate:
        out.append(f"{label} measured {len(bad_gate)} row(s) under a failed §7.1 gate "
                   f"({', '.join(bad_gate[:6])}{', …' if len(bad_gate) > 6 else ''}): "
                   f"those rows are development-grade and cannot be quoted")

    # A row that did not measure. laion 1111's five W16 rows failed on both
    # engines (bfb refused `--acorn` on a dataset source), the run exited 1,
    # and the page still replaced the clean 1109 pair with five `FAILED`
    # rows. `not_applicable` is a documented boundary, not a failure, so it
    # does not count.
    failed = [r["id"] for r in rows
              if r.get("status") not in (workloads.Status.ok, workloads.Status.not_applicable)]
    if failed:
        out.append(f"{label} has {len(failed)} row(s) that did not measure "
                   f"({', '.join(failed[:6])}{', …' if len(failed) > 6 else ''}): "
                   f"a page with a FAILED row would replace the published one")

    # A row the passes disagreed on is not in `rows.json` at all
    # (`aggregate.not_folded`), so nothing above can see it.
    if gone := meta.get("not_folded"):
        out.append(f"{label} lost {len(gone)} row(s) in the fold ("
                   + "; ".join(f"{wid}: {why}" for wid, why in list(gone.items())[:6])
                   + f"{'; …' if len(gone) > 6 else ''}): the tables would drop them unsaid")

    # Fewer than three passes are not §7.4's three repetitions (one is not even
    # §7.2(5)'s alternation), and fold no noise floor, so no ratio is banded. The report
    # banners that; README.md is keyed by corpus, not by label, so a clean
    # smoke run would otherwise have replaced the headline table with unbanded
    # numbers and exited 0. `reps` is stamped by `aggregate.fold`, so its
    # absence is one pass. `by_design`: withholds the README write without
    # failing the run, since it is what was asked for.
    counts = [r.get("reps", 1) for r in rows]
    if "reps" in meta:
        counts.append(meta["reps"])
    if any(type(n) is not int or n < 1 for n in counts):
        out.append(f"{label} has an invalid repetition count")
    elif len(set(counts)) > 1:
        out.append(f"{label} mixes different repetition counts in rows.json")
    elif counts and counts[0] < 3:
        passes = "a single pass" if counts[0] == 1 else f"{counts[0]} passes"
        out.append(Refusal(f"{label} is {passes}: §7.2(5) wants the arms alternated "
                           f"and §7.4 three repetitions, and no per-corpus noise floor is "
                           f"folded below three, so no ratio here is banded (--reps 3)",
                           by_design=True))

    if meta.get("session"):
        out += missing_readback(label, rows, results)
    out += unindexed_remainders(label, rows, results)
    return out


def searched_collections(rows: list | None) -> set[str]:
    """The collections a row searched: an upload's has no `n_queries`."""
    return {r["collection"] for r in rows or [] if r.get("n_queries") and r.get("collection")}


def missing_readback(label: str, rows: list, results: Path | None = None) -> list[str]:
    """Searched collections some pass has no read-back of.

    `capture_collections` never fails a run, and without its record the
    residency and index checks have nothing to compare and pass: a run where
    it failed published with neither.
    """
    root = results or RESULTS
    out = []
    for one in pass_labels(label, root):
        got = {c["collection"] for c in readback_of(one, root)}
        if gone := sorted(searched_collections(rows) - got):
            out.append(f"{one}: no read-back of {', '.join(gone)}, so neither the "
                       f"residency nor the index its rows searched is known")
    return out


def unindexed_remainders(label: str, rows: list | None = None,
                         results: Path | None = None) -> list[str]:
    """Collections the engine left partly outside its index, from the read-back.

    A row searching one is measuring a graph search *plus* a scan of whatever did
    not make it in, and nothing in the row says so: the qps is simply lower. Both
    engines are asked to index everything, so a remainder is a defect in the run:
    27,500 of bench0's 100,000 points is most of what W0's 6.05x
    was.

    Only collections a *query* row read. `bench1` is loaded with
    `--skip-wait-index` because W1 measures ingest and nothing searches it, so its
    whole corpus is outside the index by design, and once the engine reported an
    honest `0` there instead of `null`, every full run refused its own README over
    it. W1's row does carry `collection: bench1`, so `n_queries` is what separates
    a row that searched from one that uploaded.

    `rows` absent flags everything: a refusal is the fail-safe direction.
    """
    root = results or RESULTS
    out = []
    # From this run's own `run.json`, not from `workloads.upload_n()`: that
    # global follows `$STRAWMANN_DATASET`, so the check read the sift1m count
    # against dbpedia rows whenever the variable was not set in the calling
    # process, and flagged W11's own append as a remainder.
    try:
        uploaded = int(results_io.read_json(root / label / "run.json").get("upload_n") or 0)
    except (TypeError, ValueError):
        uploaded = 0
    if not uploaded:
        uploaded = workloads.upload_n()
    searched = searched_collections(rows) or None
    records = [(p, c) for p in pass_labels(label, root) for c in readback_of(p, root)]
    for one, c in records:
        pts, idx = c.get("points_count"), c.get("indexed_vectors_count")
        if pts is None or idx is None or idx >= pts:
            continue
        if searched is not None and c.get("collection") not in searched:
            continue
        # W15's rows query the text index; its placeholder vectors are never
        # searched, and Qdrant leaves a collection under its indexing
        # threshold (scifact's 5,183 points) wholly unindexed by design.
        if c.get("collection") == workloads.W15_COLLECTION:
            continue
        # More points than the run uploaded means a mutating row grew it.
        # Survivors are now read back *before* those run, so this branch is for
        # results predating that capture, where the only read-back is the late
        # one and W11's still-rebuilding remainder is that row's subject
        # (findings 25) rather than a defect in the rows before it. The nested
        # `after_mutating_rows` record is not walked here for the same reason.
        if pts > uploaded:
            continue
        out.append(f"{one}: {c['collection']} has {pts - idx:,} of {pts:,} points "
                   f"outside the index, so rows searching it measure a graph search "
                   f"plus a scan of the remainder")
    return out


def session_refusals(labels: list[str], skipped: list[str],
                     session: str, results: Path | None = None) -> list[Refusal]:
    """Why this invocation's two labels are not one measurement.

    `--skip qdrant` still rendered and published, pairing today's strawmANN arm
    with whatever an earlier run left under the Qdrant label on the same stamp:
    `compare.stale_reasons` compares stamps, not `session`, so nothing saw two
    runs. Skipping one engine is the run that was asked for (by design); a label
    whose `run.json` names another session is a defect.

    Skipping both is `compare.conformance_recovery`'s documented way to license
    rows already on disk, so there the two labels need only share a session
    with each other.
    """
    ran = [e for e in ("strawmann", "qdrant") if e not in skipped]
    if len(ran) == 1:
        gone = "qdrant" if ran == ["strawmann"] else "strawmann"
        return [Refusal(f"--skip {gone}: this run measured one engine, so the "
                        f"other label holds an earlier run's rows", by_design=True)]
    seen = {}
    for label in labels:
        try:
            meta = json.loads(((results or RESULTS) / label / "run.json").read_text())
        except (OSError, json.JSONDecodeError):
            meta = {}
        seen[label] = meta.get("session") if isinstance(meta, dict) else None
    want = session if ran else next(iter(seen.values()), None)
    return [Refusal(f"{label}: run.json names session {theirs!r}, not "
                    f"{want!r}; the pair is two runs")
            for label, theirs in seen.items() if not theirs or theirs != want]


def one_armed_rows(labels: list[str], runs: list[dict], root: Path) -> str | None:
    """Rows one arm has and the other lacks, which every table skips.

    For a label folded before `not_folded` was recorded. Both arms of a run
    record every row they were asked for, a declined one as `n/a`, so a row
    only one arm has was lost. An `n/a` row alone has no figure to lose, and
    two sessions, or an arm with no rows, are refused by name elsewhere.
    """
    if len(runs) != 2 or runs[0].get("session") != runs[1].get("session"):
        return None
    try:
        arms = [{r["id"]: r for r in results_io.rows_of(root / label / "rows.json") or []}
                for label in labels]
    except (OSError, ValueError):
        return None  # `publish_refusals` names the unreadable file
    if not all(arms):
        return None
    alone = [f"{wid} on {label}" for label, mine, theirs in zip(labels, arms, arms[::-1], strict=True)
             for wid, r in mine.items()
             if wid not in theirs and r.get("status") != workloads.Status.not_applicable]
    if not alone:
        return None
    return (f"{len(alone)} row(s) were measured on one engine only ({', '.join(alone[:6])}"
            f"{', …' if len(alone) > 6 else ''}): the tables would drop them unsaid")


def pair_refusals(labels: list[str], results: Path | None = None) -> list[str]:
    """Apply the same row and placement checks to live and saved pairs."""
    reasons: list[str] = []
    root = results or RESULTS
    if len({(root / label).resolve() for label in labels}) != 2:
        reasons.append("the two engines need distinct result directories")
    for label in labels:
        reasons.extend(publish_refusals(label, root))
    if why := placement_mismatch(labels, root):
        reasons.append(why)
    runs = [results_io.read_json(root / label / "run.json") for label in labels]
    hosts = [run.get("env_hash") for run in runs]
    if any(run.get("session") for run in runs) and not all(hosts):
        reasons.append("run.json is missing an environment hash")
    if any(host != hosts[0] for host in hosts):
        reasons.append("run.json environment hashes differ between engines")
    if (why := one_armed_rows(labels, runs, root)) is not None:
        reasons.append(why)
    if len(runs) == 2 and runs[0].get("reps", 1) != runs[1].get("reps", 1):
        reasons.append("run.json repetition counts differ between engines")
    return reasons


class PublicationFailed(Exception):
    def __init__(self, code: int):
        super().__init__(code)
        self.code = code


def render(labels: list[str], dataset: str, lax: bool = False,
           refusals: list[str] | None = None, features_only: bool = False) -> int:
    """Record, then render, then decide whether the README may change.

    Three refusals, each printed with what would have been done:

      * `results.py ingest` (there is no `record` subcommand; the call to one
        exited 2 on every full run and nothing read the code) refused the rows,
        so §8's sink holds nothing that licenses them;
      * `--lax` was used, so the §7.1 gate failed and every row is
        development-grade;
      * the differ's row has `licenses_comparative` false, so a table of ratios
        between the engines is not a claim §8 lets this project make.

    ...plus whatever `publish_refusals` found in the rows themselves.

    The HTML report is rendered regardless, from both labels in one page, since
    it carries its own licence banner; what is refused is splicing numbers into
    README.md and the per-dataset comparison document.

    Only a refusal that names a *defect* fails the run (`is_defect`). The three
    above all do; a single pass does not, because `smoke-test.sh` fixes
    `--reps 1` and a run doing what it was told is not a run that went wrong.

    `features_only` runs no differ by design, so the sink has nothing to
    license its rows with: it is not asked, and the missing licence is a
    by-design refusal. Both 1214 features runs exited 1 on that alone.
    """
    say("recording and rendering")
    rc = 0
    sink_ok = True
    for label in ([] if features_only else labels):
        code, out = sh([sys.executable, str(ROOT / "bench/harness/results.py"),
                        "ingest", label], 300, cwd=ROOT)
        print(out.rstrip(), flush=True)
        if code != 0:
            sink_ok = False
            rc |= 1
            print(f"  !! results.py ingest {label} exited {code}", file=sys.stderr)

    conf = {}
    cpath = RESULTS / labels[0] / "conformance.json"
    if cpath.exists():
        try:
            conf = json.loads(cpath.read_text())
        except json.JSONDecodeError:
            conf = {}
    comparative = bool(conf.get("licenses_comparative"))

    reasons = list(refusals or [])
    if not sink_ok:
        reasons.append("the §8 sink refused the rows (see above)")
    reasons += pair_refusals(labels)
    if lax:
        reasons.append("--lax: the §7.1 gate failed, every row is development-grade")
    if features_only:
        reasons.append(Refusal("--features-only: no §8 differ ran, so nothing "
                               "licenses these rows", by_design=True))
    elif not conf:
        reasons.append("no conformance.json: nothing licenses these numbers")
    elif not comparative:
        reasons.append(f"licenses_comparative is false (differ reached "
                       f"{conf.get('tier_reached')!r}): a ratio between the engines "
                       f"is not a claim §8 allows")

    # Rendered before the README is decided, not after: `--write-readme` asks
    # `compare.warn_unarchived` whether this pair has a page that is not in
    # `docs/reports/`, and with the page not yet written the answer was always
    # no. 1102's three panels lost their link with nothing said.
    #
    # One report, both labels, side by side: called once per label it produced
    # two single-engine pages and printed a path neither was at. No `-o`:
    # `report.default_out` keys the name by dataset and labels, and a second
    # spelling here is the copy that cannot see what the runs measured.
    code, out = sh(["uv", "run", "--project", str(ROOT / "bench"),
                    str(ROOT / "bench/harness/report.py"), *labels], 600, cwd=ROOT)
    print(out.rstrip(), flush=True)
    if code != 0:
        # Not "no report was written": `report.py` renders for ungated and
        # refused runs on purpose, since the page carries its own banner. A
        # non-zero exit here means it could not render, and it says why above.
        reasons.append(f"report.py exited {code}, so there is no verified report for this run")
        print(f"  !! report.py exited {code}; see its output above", file=sys.stderr)
        rc |= 1

    cmp_argv = [sys.executable, str(ROOT / "bench/harness/compare.py"), labels[0], labels[1]]
    if reasons:
        print("\n!! NOT writing README.md / docs/comparison-<dataset>.md, "
              "because:", flush=True)
        for r in reasons:
            print(f"!!   - {r}", flush=True)
        print(f"!! would have run: {' '.join([*cmp_argv, '--write-readme'])}", flush=True)
        print("!! the block it would have written follows, for the record:\n", flush=True)
        code, out = sh([*cmp_argv, "--readme"], 300, cwd=ROOT)
        print(out.rstrip(), flush=True)
        # Refusing to publish is not itself a failure, and conflating the two
        # cost the exit code its meaning: the single-pass refusal fires on every
        # smoke run, so `rc |= 1` made the script incapable of exiting 0 and
        # `done` cried wolf on a clean sift1m run that had just passed T4. Only
        # a refusal naming a defect fails the run; a by-design one still
        # withholds README.md.
        if code:
            print(f"compare.py --readme exited {code}", file=sys.stderr)
            rc |= code
        elif any(is_defect(r) for r in reasons):
            rc |= 1
        else:
            print("!! (every reason above is a property of the run that was "
                  "asked for, not a fault in it: this run has not failed)",
                  flush=True)
    else:
        from compare_landing import archive_report

        try:
            with archive_report(dataset, labels[0], labels[1]) as page:
                code, out = sh([*cmp_argv, "--write-readme"], 300, cwd=ROOT)
                print(out.rstrip(), flush=True)
                if code:
                    raise PublicationFailed(code)
        except PublicationFailed as failure:
            return failure.code
        except OSError as exc:
            print(f"Cannot archive report ({exc})", file=sys.stderr)
            return 1
        if page:
            print(f"  report copied into docs/reports/{page}", flush=True)

    return rc

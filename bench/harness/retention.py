"""Which label directories in `bench/results/` a run may prune, and the
prune itself.

Split out of `fullrun.py`, which keeps `main` and re-exports these.
"""

from __future__ import annotations

import re
import shutil
import time
from pathlib import Path

from run_common import RESULTS, ROOT

#: How long a label directory in `bench/results/` survives without a citation.
#:
#: Nothing pruned that directory: it is gitignored, and a run only ever clears
#: the label it is about to write. It reached 40 directories, 12 MB of which no
#: file in the tree referenced -- experiments, diagnostics, smoke output and
#: superseded pairs, indistinguishable by name from the runs the documents quote.
#:
#: But a bare age rule is what deleted `sm-dbp100k`/`qd-dbp100k`, and
#: `docs/comparison-dbpedia-openai-100K-1536-angular.md` can no longer be
#: regenerated because of it: the block is marked generated and there is nothing
#: left to generate it from. So age is the last of four tests, not the only one.
RETAIN_DAYS = 14


def cited_labels(results: Path | None = None) -> set[str]:
    """The label directories README.md or a document under `docs/` names.

    Documents only. A label in a harness docstring is an example of a command;
    a label in a document is a citation a reader can follow, and deleting what
    it points at is what orphans a generated block. `docs/reports/*.html` is
    skipped: 5 MB a page, and a page already names its labels in its filename.
    """
    results = results or RESULTS
    if not results.is_dir():
        return set()
    names = {p.name for p in results.iterdir() if p.is_dir()}
    if not names:
        return set()
    docs = [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]
    blob = "\n".join(p.read_text(errors="replace") for p in docs if p.is_file())
    cited = {n for n in names
             if re.search(rf"(?<![\w-]){re.escape(n)}(?![\w-])", blob)}
    # A family of A/B labels is cited by glob (`bench/results/ab-1116-*`), and
    # no member's own name appears: read by name alone, the 1130 night deleted
    # all nine `ab-1116-*` directories docs/backlog.md pointed at.
    prefixes = set(re.findall(r"bench/results/([\w.-]+)\*", blob))
    cited |= {n for n in names if any(n.startswith(p) for p in prefixes)}
    # A committed page cites its labels in its own filename
    # (`report-<dataset>-<a>-vs-<b>-<day>-<hhmm>`, `report.default_out`), and
    # nowhere else: `docs/reports/README.md` abbreviates the middle. Without
    # this the 0903 pair -- the second measurement of the same two binaries,
    # and so the only reproducibility check there is -- reads as disposable.
    pages = " ".join(q.name for q in (ROOT / "docs/reports").glob("report-*.html"))
    cited |= {n for n in names if n in pages}
    # An engine pair is one measurement. `compare.py` needs both sides, so
    # citing one arm protects the other: the dbp100k document was orphaned
    # because one label was cited by name and its opposite number was not.
    stems = {n[3:] for n in cited if n[:3] in ("sm-", "qd-")}
    return cited | {n for n in names
                    if n[:3] in ("sm-", "qd-") and n[3:] in stems}


def prunable(keep: set[str] | None = None, retain_days: int = RETAIN_DAYS,
             now: float | None = None, results: Path | None = None) -> list[Path]:
    """Label directories that may be deleted, oldest first.

    A directory has to fail all four tests to be returned:

      * cited by a document, or the other arm of a pair that is
        (`cited_labels`);
      * holds anything hand-written (`*.md`) or the only rendering of a run
        (`report-*.html`) -- an analysis nobody can re-derive from rows;
      * touched within `retain_days`;
      * named by the run doing the pruning.

    Files at the top of `bench/results/` are never touched: `noise.json` is the
    measured floor every ratio is banded with, and it is not a label.
    """
    results = results or RESULTS
    if not results.is_dir():
        return []
    keep = (keep or set()) | cited_labels(results)
    now = time.time() if now is None else now
    cutoff = now - retain_days * 86400

    def retained(d: Path) -> bool:
        if d.name in keep:
            return True
        if any(d.rglob("*.md")) or any(d.rglob("report-*.html")):
            return True
        newest = max((p.stat().st_mtime for p in d.rglob("*")), default=d.stat().st_mtime)
        return newest > cutoff

    # A fold, its `-repN` passes and the other engine's arm are one measurement,
    # kept or removed whole: judged one directory at a time, 1014 removed
    # `sm-dbp1m-perf-0930-rep1` and `-rep2` and left the fold and `-rep3`,
    # which were newer by hours.
    groups: dict[str, list[Path]] = {}
    for d in sorted(p for p in results.iterdir() if p.is_dir()):
        groups.setdefault(label_stem(d.name), []).append(d)
    out = []
    for members in groups.values():
        if not any(retained(d) for d in members):
            out.extend(members)
    return sorted(out)


def label_stem(name: str) -> str:
    """What a label shares with its passes and its pair: `sm-x-rep2` and
    `qd-x` both give `x`."""
    stem = re.sub(r"-rep\d+$", "", name)
    return stem[3:] if stem[:3] in ("sm-", "qd-") else stem


def prune(keep: set[str] | None = None, retain_days: int = RETAIN_DAYS) -> None:
    """Apply `RETAIN_DAYS`, naming every directory it removes.

    Printed rather than silent. A run that deletes measurements without saying
    which is the same failure as one that publishes numbers without saying
    where they came from.
    """
    dead = prunable(keep, retain_days)
    if not dead:
        return
    print(f"  retention: removing {len(dead)} label(s) no document cites and "
          f"nothing has touched in {retain_days} days", flush=True)
    for d in dead:
        print(f"          {d.name}", flush=True)
        shutil.rmtree(d)

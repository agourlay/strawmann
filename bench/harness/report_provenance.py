#!/usr/bin/env python3
"""Where the numbers came from: the host, the build of each engine, the
network path, the CPU affinity, the profile and segment policy, and the
order the arms were measured in.
"""

from __future__ import annotations

import html
import itertools
import re
from pathlib import Path
from typing import NamedTuple

import results_io

import compare_licence
import compare_markdown
import provenance
import workloads
from report_data import Run, is_text_pair, run_engine
from workloads import Gate

#: A region `renamed` leaves alone: where the label *is* the information.
KEEP_OPEN, KEEP_CLOSE = "<!--keep-labels-->", "<!--/keep-labels-->"


#: What a reader calls each engine. The run label (`sm-dbp1m-perf-0924`) is an
#: identifier for the result directory, and as a column header it made every
#: table read "sm-dbp1m-perf-0924 recall@100". The label stays where it
#: identifies something: the provenance table and the regenerate command.
ENGINE_NAMES = compare_markdown.DISPLAY


def display_names(runs: list[Run]) -> dict[str, str]:
    """`{label: name}`: the engine's name where it tells the arms apart.

    Two arms of one engine (an A/B of two commits) keep their labels, since
    the engine name would then say the same thing twice.
    """
    engines = [run_engine(r) for r in runs]
    if len(runs) == 2 and all(engines) and len(set(engines)) == 2:
        return {r.label: ENGINE_NAMES.get(e, e) for r, e in zip(runs, engines, strict=True)}
    return {r.label: r.label for r in runs}


def repro_command(runs: list[Run]) -> str:
    """The `fullrun.py` invocation that measures this page's pair, from what
    the runs recorded. A flag left at its default is not printed.

    The section used to spell the steps out, and the copy drifted: its recall
    sweeps wrote files no reader opens, and nothing measured Qdrant.
    """
    metas = [r.meta for r in runs]
    harness = next((m["harness"] for m in metas if m.get("harness")), {})

    def recorded(key: str) -> str | None:
        return next((m[key] for m in metas if m.get(key)), None)
    rows = [r for run in runs for r in run.rows]
    ids = {r["id"] for r in rows}
    features = [] if is_text_pair(runs) else [
        name for name, table in workloads.FEATURE_TABLES.items() if ids & {w.id for w in table()}]
    flags = [("--server-cpus", recorded("server_cpus_requested") or "4-11"),
             ("--client-cpus", "0-3"),
             ("--dataset", next((d["name"] for m in metas if (d := m.get("dataset") or {}).get("name")),
                                "sift1m")),
             ("--reps", str(recorded("reps") or 1))]
    if any((m.get("qdrant") or {}).get("binary") for m in metas):
        flags.append(("--qdrant-binary", "/path/to/qdrant"))
    defaults = {"--perf": None, "--placement": workloads.Placement.cached,
                "--segment-policy": workloads.SegmentPolicy.equal_work,
                "--oversampling-policy": workloads.OversamplingPolicy.defaults}
    asked = {"--perf": recorded("perf_set"), "--placement": recorded("memory_vectors_requested"),
             "--segment-policy": (harness.get("collection") or {}).get("segment_policy"),
             "--oversampling-policy": harness.get("oversampling_policy")}
    flags += [(flag, value) for flag, value in asked.items() if value and value != defaults[flag]]
    if results_io.feature_rows(rows):
        flags.append(("--features-only", ""))
    env = f"FEATURES={','.join(features)} " if features else ""
    return env + " \\\n  ".join(["bench/harness/fullrun.py",
                                  *(f"{flag} {value}".rstrip() for flag, value in flags)])


class GateSplit(NamedTuple):
    """How many of a run's rows were measured under a passing gate.

    `passed` and `total` are adjacent ints and the page prints them as a
    fraction, so a transposition reads as "26 of 24", or, worse, as a
    plausible fraction the other way round."""

    passed: int
    total: int
    failing: list[str]


def gate_split(run) -> GateSplit:
    """How many of a run's rows were measured under a passing §7.1 gate.

    `env.txt` and the label-level verdict describe *one* invocation of
    `workloads.py`, and an arm is more than one: `fullrun.py` runs the table,
    then the recall sweeps, then W11 on its own, because W11 mutates the
    collection the sweeps read. Each invocation re-runs the gate and rewrites
    `env.txt`, so the file the report shows is the last one's, and a label
    whose 25 table rows passed on a quiet box reads as "NOT quiescent" because
    the machine had not settled again by the time W11 started.

    The rows know better: each carries the gate it was measured under
    (`Row.gate`). Rows measured before the field existed count as neither.
    """
    stamped = [r for r in run.rows if r.get("gate")]
    bad = [r["id"] for r in stamped if r["gate"] != Gate.passed]
    return GateSplit(passed=len(stamped) - len(bad), total=len(stamped), failing=bad)


def _fmt(v, unknown: str = "unknown") -> str:
    return unknown if v in (None, "") else str(v)


def _tilde(v, unknown: str = "unknown") -> str:
    """`_fmt` with the operator's home collapsed to `~`.

    An archived report is a tracked file, and `check.py --only
    no-scratchpad-paths` refuses `/home/<user>/Workspace` in one. The path is
    worth keeping (which checkout, which `target/`, which flags); the username
    is not.
    """
    if v in (None, ""):
        return unknown
    try:
        home = str(Path.home())
    except (OSError, RuntimeError):
        return str(v)
    return str(v).replace(home + "/", "~/") if home and home != "/" else str(v)


def profile_of(run: Run) -> str:
    """Which experiment a run is: `isolated`, `as-deployed`, or unknown.

    `run.json` first, because that is where the harness records it; `env.txt`
    second, so a run measured by an older harness that still captured the gate
    output is readable; `unknown` last, which is what every run made before the
    profile existed will say. Never guessed from `isolcpus` here: one
    definition of the word, and `bench/setup.py` owns it.
    """
    p = (run.meta or {}).get("profile")
    if p:
        return str(p)
    m = re.search(r"measurement profile: (\S+)", run.env or "")
    return m.group(1) if m else "unknown"


def profiles_of(runs: list[Run]) -> list[str]:
    return sorted({profile_of(r) for r in runs})


def segment_policy_of(run: Run) -> str:
    """Which Qdrant experiment a run is, or `unnamed`.

    The second axis called `as-deployed` in this project, and deliberately
    reported beside the first: `profile_of` is the *scheduler* left as it
    ships, this is Qdrant's *segment count* left as it ships. A report that
    prints both words in one sentence is the reason neither has to be guessed
    from context.

    Read from the harness stamp, never inferred. A run made before
    `--segment-policy` existed asked for `segments: 1` and a ceiling above the
    corpus, which is exactly what `equal-work` now means, but calling it that
    here would be the report deciding what an old run intended, and the whole
    point of naming the axis is that a segment count is not a name. Those runs
    read `unnamed` and the banner prints the numbers they did ask for.
    """
    return str(((run.meta or {}).get("harness") or {})
               .get("collection", {}).get("segment_policy") or "unnamed")


def segment_policies_of(runs: list[Run]) -> list[str]:
    return sorted({segment_policy_of(r) for r in runs})


def segments_requested(runs: list[Run]) -> str:
    """What an `unnamed` run asked for, so the banner can say it in numbers."""
    asked = sorted({str(((r.meta or {}).get("harness") or {})
                        .get("collection", {}).get("segments", "?"))
                    for r in runs})
    return ", ".join(asked)


def interleaving(runs: list[Run]) -> dict:
    """Whether the two arms were interleaved, or run one after the other.

    §7.2(5) is explicit about the differential comparison: "the same bfb
    invocation against Qdrant, same host, **interleaved (A/B/A/B, not
    A-then-B, to control for drift)**". A-then-B confounds every difference
    between the engines with everything that changed on the box between the
    two blocks (thermals, page cache, whatever else drifted over the half
    hour), and the confound points the same way for every row, so it does not
    average out and no per-row noise floor can see it.

    Computed from the row timestamps rather than declared: merge every row's
    `when` across both runs, sort, and count the maximal same-engine stretches.
    Two blocks is A-then-B. More than two is some interleaving, and the count
    is how much. `{}` whenever the stamps cannot answer it: fewer than two
    engines carry them, they are all one instant, or an instant appears on
    both sides:
    unknown and sequential are different answers.
    """
    if len(runs) != 2:
        return {}
    # A folded run was alternated by construction: `fullrun --reps N` runs
    # pass 1 on A then B, pass 2 on A then B, and so on. Its rows carry the
    # first pass's timestamps, so the stamp test below would read the fold as
    # A-then-B and print a banner about a confound the run was built to
    # remove. The record says what happened; the stamps only survive it.
    reps = [(r.meta or {}).get("reps") for r in runs]
    if all(isinstance(n, int) and n > 1 for n in reps):
        return {"blocks": 2 * min(reps), "sequential": False,
                "first": runs[0].label,
                "spans": [f"{r.label} folded from {n} alternated passes"
                          for r, n in zip(runs, reps, strict=True)]}
    stamped = [(r["when"], run.label) for run in runs for r in run.rows if r.get("when")]
    if len({lab for _, lab in stamped}) < 2 or len({w for w, _ in stamped}) < 2:
        return {}
    per_engine: dict[str, set] = {}
    for w, lab in stamped:
        per_engine.setdefault(lab, set()).add(w)
    # An instant that appears on both sides makes the merge order the sort's
    # rather than the run's, and a banner saying "not interleaved" on the
    # strength of a tie is worse than no banner.
    if set.intersection(*per_engine.values()):
        return {}
    stamped.sort()
    blocks = 1 + sum(1 for (_, a), (_, b) in itertools.pairwise(stamped) if a != b)
    spans = []
    for run in runs:
        w = sorted(r["when"] for r in run.rows if r.get("when"))
        if w:
            spans.append(f"{run.label} {w[0]} to {w[-1]}")
    return {"blocks": blocks, "sequential": blocks <= 2,
            "first": stamped[0][1], "spans": spans}


def same_host(runs: list[Run]) -> bool:
    """One machine, or not.

    §7.1: results from different environments never share a chart. The test
    is the *static* half of the gate, the CPU model, governor, boost, SMT,
    isolation, THP and NUMA lines, plus the recorded hostname when there is
    one. The quiescence line and the environment hash change from run to run
    on the same box (the hash covers the busy-process list), and reading a
    hash difference as "two environments" put two gate cards for one laptop
    in the report and a banner saying they must not share a chart.
    """
    if len(runs) < 2:
        return True
    hosts = {(r.meta.get("host") or {}).get("hostname") for r in runs}
    hosts.discard(None)
    if len(hosts) > 1:
        return False
    first = [(c.kind, c.text) for c in runs[0].static_checks]
    return all([(c.kind, c.text) for c in r.static_checks] == first for r in runs[1:])


def bandwidth_of(runs: list[Run]) -> dict:
    """The memory bandwidth of the machine, and where the number came from.

    Recorded per run in `run.json` (`host.memory_bandwidth`) by
    `provenance.memory_bandwidth`: the strawmann server's own startup banner
    when `fullrun.py` kept its log, else `strawmann --probe` at the label's first invocation, else
    backfilled after the fact. It is a host property, so on one machine the
    report says it once; it prefers the startup measurement, and if the two
    runs' figures disagree by more than 10% it shows both, because that gap
    is itself a fact about the runs (a busy box, a different power state).
    """
    recs = [(r.label, (r.meta.get("host") or {}).get("memory_bandwidth"))
            for r in runs]
    recs = [(lbl, b) for lbl, b in recs if b and b.get("aggregate_gbps")]
    if not recs:
        return {"text": '<span class="muted">not recorded</span>',
                "source": "no run.json carries host.memory_bandwidth; "
                          "`workloads.py backfill <label>` probes it",
                "aggregate_gbps": None, "records": []}

    def fmt(b: dict) -> str:
        t = f'<b>{b["aggregate_gbps"]:.1f} GB/s</b> aggregate ({b.get("threads", "?")} threads)'
        if b.get("single_core_gbps") is not None:
            t += (f' · {b["single_core_gbps"]:.1f} GB/s single core '
                  f'({b.get("single_core_pct_of_bus", "?")}% of bus)')
        return t

    recs.sort(key=lambda lb: 0 if "startup" in (lb[1].get("source") or "") else 1)
    _label, best = recs[0]
    aggs = [b["aggregate_gbps"] for _, b in recs]
    if max(aggs) > 1.1 * min(aggs):
        text = " / ".join(f"{lbl}: {fmt(b)}" for lbl, b in recs)
        source = ("the two runs measured different bandwidths, which is a fact "
                  "about the runs, not the machine: " + "; ".join(
                      f"{lbl}: {b.get('source', 'unrecorded')} ({b.get('measured_at', '?')})"
                      for lbl, b in recs))
    else:
        text = fmt(best)
        source = f"{best.get('source', 'unrecorded')}, {best.get('measured_at', '?')}"
        if len(recs) > 1:
            source += f"; the {recs[1][0]} run agrees within 10%"
    return {"text": text, "source": source, "aggregate_gbps": best["aggregate_gbps"],
            "records": recs}


def _network_path(mode: str | None) -> str:
    """How the load generator reached the engine, which is not free.

    Publishing a port puts Docker's userland proxy in the request path: a host
    process relaying every gRPC byte, unpinned (affinity `0-11`, so neither the
    server set nor the client set, and observed running inside the cpuset the
    container was given), and charged to neither engine. strawmANN is a pinned
    native process the load generator connects to directly, so a published port
    taxes one arm of the comparison and not the other -- per request, in the
    percentiles this page compares.

    It belongs beside the digest rather than in a footnote because it is the
    same kind of fact: what actually ran. A run from before this was recorded
    says so instead of being presented as clean, since every such run published
    a port -- unknown and known-bad differ here only in that one of them can be
    checked.
    """
    # Classified once, then every case handled. The `mode == "host"` /
    # `if mode:` shape this replaces had no exhaustive form, which is how
    # `native` came to be reported as a published port for a fortnight.
    match provenance.classify_network(mode):
        case provenance.NetworkPath.native:
            return ('network <code>native</code> '
                    '<span class="pill ok">no container in the path, '
                    'like strawmann</span>')
        case provenance.NetworkPath.host:
            return ('network <code>host</code> '
                    '<span class="pill ok">same path as strawmann</span>')
        case provenance.NetworkPath.published:
            return (f'network <code>{_fmt(mode)}</code> '
                    f'<span class="pill bad">published port: a userland proxy '
                    f'relays every request (finding 26)</span>')
        case provenance.NetworkPath.unknown:
            return ('<span class="pill bad">network path not recorded</span> '
                    '<span class="muted">runs before 2026-08-18 published a '
                    'port, which put a userland proxy in the request path '
                    '(finding 26)</span>')


_cpus_in = provenance.cpus_in


def _as_ranges(cpus: set[int]) -> str:
    """`{4,5,6,7,8,9,10,11}` back to `4-11`."""
    out, run = [], []
    for c in sorted(cpus):
        if run and c == run[-1] + 1:
            run.append(c)
            continue
        if run:
            out.append(f"{run[0]}-{run[-1]}" if len(run) > 1 else str(run[0]))
        run = [c]
    if run:
        out.append(f"{run[0]}-{run[-1]}" if len(run) > 1 else str(run[0]))
    return ",".join(out)


def _mask_groups(text: str) -> list[tuple[str, int, int]]:
    """`(mask, threads, cores)` per group, with one-core groups coalesced.

    strawmANN pins each worker to a *single* core, so the raw capture on this
    host is nine groups (`0-11 x1, 4 x1, 5 x1, ... 11 x1`), which is true and
    unreadable, and buries the fact a reader wants: those eight workers cover
    exactly the `4-11` that was requested. Groups of one core each are merged
    into the range they span, carrying the thread count, so the cell shows
    "4-11 (8 cores) on 8 threads" beside the main thread's own line.
    """
    groups: list[tuple[str, int, int]] = []
    singles: dict[int, int] = {}
    for group in text.split(", "):
        mask, _, n = group.rpartition(" x")
        threads = int(n) if n.isdigit() else 1
        cpus = _cpus_in(mask)
        if len(cpus) == 1:
            singles[next(iter(cpus))] = singles.get(next(iter(cpus)), 0) + threads
        else:
            groups.append((mask, threads, len(cpus)))
    if singles:
        cpus = set(singles)
        groups.append((_as_ranges(cpus), sum(singles.values()), len(cpus)))
    groups.sort(key=lambda g: -g[1])
    return groups


def _affinity_cell(run: Run) -> str:
    """One engine's allowed cores, per thread group, or why there is none.

    `provenance.affinity` reports `<mask> x<threads>` per distinct mask,
    busiest first, because a per-thread-pinned engine has no single answer:
    strawmANN's `--pin --cpus` binds its workers and leaves the main thread on
    every core, while a container cpuset binds all of them. The first form of
    this cell read `/proc/<pid>/status` alone and so printed the main thread's
    mask, `0-11` for an engine whose workers were on `4-11`, against Qdrant's
    genuinely-restricted `4-11`, which stated the comparison's central fairness
    fact backwards and in the direction that flatters this project.

    A value with no `x<n>` is from that first form, and says so rather than
    being shown as though it described every thread.
    """
    meta = run.meta or {}
    lines = []

    # What the harness asked for. This is the fairness statement, and it is the
    # line to read across the two columns: `fullrun.py` gives both arms one
    # set, and where both say the same thing the comparison was set up even.
    want = meta.get("server_cpus_requested")
    if want:
        lines.append(f'<code>{html.escape(str(want))}</code> '
                     f'({provenance.cpu_count(str(want))} cores) '
                     f'<span class="muted">requested by the harness</span>')

    v = meta.get("engine_affinity")
    if not v:
        lines.append('<span class="pill bad">observed: not recorded</span> '
                     '<span class="muted">this run predates the capture</span>')
    else:
        text = str(v)
        if " x" not in text:
            # The single-mask form is `/proc/<pid>/status`, i.e. the main
            # thread. For an engine that pins its workers individually that is
            # not where the work ran, and reported plainly it invented a core
            # advantage: `0-11` for strawmANN against Qdrant's genuinely
            # cpuset-bound `4-11`, on a run where both were given `4-11`.
            lines.append(f'<code>{html.escape(text)}</code> ({provenance.cpu_count(text)} cores) '
                         f'<span class="pill bad">main thread only</span> '
                         f'<span class="muted">captured before per-thread masks were '
                         f'read, so it does not describe where the workers ran</span>')
        else:
            for mask, n, cores in _mask_groups(text):
                lines.append(f'<code>{html.escape(mask)}</code> ({cores} core'
                             f'{"" if cores == 1 else "s"}) '
                             f'<span class="muted">observed on {n} '
                             f'thread{"" if n == 1 else "s"}</span>')
    if not want:
        lines.append('<span class="muted">the requested set was not recorded, so '
                     'whether both engines were given the same cores cannot be '
                     'checked from this run</span>')
    return "<br>".join(lines)


def _older_binary(build: dict) -> tuple[str, str] | None:
    """The commit and the pill for a binary older than its checkout, either
    engine's: it was not built from that tree, so the commit is only where the
    tree stood when the run began. None when the run did not find it so."""
    if not build.get("binary_predates_commit"):
        return None
    code = f"<code>{_fmt(build.get('commit'))}{'-dirty' if build.get('dirty') else ''}</code>"
    pill = ('<span class="pill warn">binary predates its checkout: '
            'sha256 is the identity (§8.9)</span>')
    return f"commit unknown (the binary predates checkout {code})", pill


def _qdrant_ident(q: dict) -> str:
    """Qdrant's identity: a native binary by commit and sha256, else an image by digest."""
    if q.get("binary"):
        # A native binary. `run.json` identifies it more precisely than
        # an image tag would -- commit, binary hash, dirty flag -- and
        # until 2026-08-28 none of that was shown; the page printed
        # "image unknown, digest unknown" instead, which reads as "we
        # do not know what ran" for the one kind of run where it is
        # known best. §8.9 pins the published comparison by digest and
        # a path cannot carry one, so the pill says so rather than
        # pretending the two are equivalent.
        commit = _fmt(q.get("commit"))
        if q.get("dirty"):
            commit += "-dirty"
        code = f"<code>{commit}</code>"
        commit = f"commit {code}"
        pill = ('<span class="pill warn">native binary: pinned by commit, '
                'not by image digest (§8.9)</span>')
        outside = ('<span class="pill warn">native binary outside a checkout: '
                   'sha256 is the identity (§8.9)</span>')
        if older := _older_binary(q):
            commit, pill = older
        # A copy outside any checkout has no commit to pin by. 0927 ran
        # one and printed "commit unknown" beside "pinned by commit".
        # The server's own banner may still name the build it was.
        elif not q.get("commit"):
            commit = "commit unknown (no checkout around the binary)"
            pill = outside
        elif str(q.get("commit_source", "")).startswith("sidecar"):
            commit = (f"build {code} (from {_fmt(q['commit_source'])}, "
                      f"written beside the copy, not a checkout)")
            pill = outside
        elif q.get("commit_source") == "server banner":
            commit = f"build {code} (from the server's banner, not a checkout)"
            pill = outside
        bits = [f"version {_fmt(q.get('version'))}",
                f"binary <code>{_tilde(q.get('binary'))}</code>"
                + (f" (cargo profile <code>{q['cargo_profile']}</code>)"
                   if q.get("cargo_profile") else ""),
                f"sha256 <code>{_fmt(q.get('binary_sha256'))}</code> {commit}",
                pill,
                _network_path(q.get("network"))]
        return "<br>".join(bits)
    bits = [f"version {_fmt(q.get('version'))}",
            f"image <code>{_fmt(q.get('image'))}</code>",
            f"digest <code>{_fmt(q.get('digest'))}</code>",
            _network_path(q.get("network"))]
    return "<br>".join(bits)


def _strawmann_ident(r: Run, m: dict) -> str:
    """strawmANN's identity: commit, build mode, ISA tier and binary hash."""
    sm = m.get("strawmann") or {}
    if not sm:
        # A run whose provenance was reconstructed says so, in its own
        # words, rather than being reported as merely absent: "we know the
        # dataset and not the binary" is a different and more useful state
        # than "we know nothing".
        note = m.get("note")
        return (f'<span class="muted">{note}</span>' if note else
                '<span class="muted">unknown, this run predates run.json</span>')
    # §9 quotes numbers from ReleaseFast only, so anything else is called
    # out rather than printed as a neutral fact. A run that predates the
    # recording says "not recorded" and gets the same warning: unknown and
    # wrong are both reasons not to trust the row.
    mode = sm.get("optimize")
    if mode == "ReleaseFast":
        build = f"<code>{mode}</code>"
    elif mode:
        build = f'<code>{mode}</code> <span class="pill bad">not ReleaseFast (§9)</span>'
    else:
        build = '<span class="pill bad">build mode not recorded</span>'
    isa = m.get("isa_build")
    tier = sm.get("dispatch_tier")
    isa_bits = f"{_fmt(isa)} build" + (f", dispatch <code>{tier}</code>" if tier else "")
    if sm.get("vnni") is not None:
        isa_bits += f", vnni {'on' if sm['vnni'] else 'off'}"
    commit = f"commit <code>{_fmt(sm.get('commit'))}</code>"
    if older := _older_binary(sm):
        commit = " ".join(older)
    elif sm.get("dirty"):
        commit += ' <span class="pill bad">tree dirty</span>'
    bits = [commit,
            f"{build}, {isa_bits}",
            f"binary sha256 <code>{_fmt(sm.get('binary_sha256'))}</code>",
            f"built {_fmt(sm.get('binary_mtime'))} with zig {_fmt(sm.get('zig'))}"]
    # A run long enough to outlast a commit to the tree writes rows under
    # two commit labels while one binary serves all of them. The §8 sink
    # used to refuse that as "a subset re-run on a rebuilt binary", which
    # is a false diagnosis when the sha256 agrees; the true fact is worth
    # a line here rather than nothing at all.
    if drift := compare_licence.commit_drift(r.label, r.by_id()):
        bits.append(f'<span class="muted">{drift}</span>')
    return "<br>".join(bits)


def _engine_ident(r: Run) -> str:
    """The engine cell: what ran, identified as precisely as `run.json` allows."""
    m = r.meta or {}
    if "qdrant" in m:
        return _qdrant_ident(m["qdrant"])
    return _strawmann_ident(r, m)


def _when(r: Run) -> str:
    """When this arm was measured, as a window over its passes or rows."""
    # A folded label's rows carry pass 1's stamps; `aggregate.py` records
    # each pass's span, and the window is the whole run.
    spans = [p for p in ((r.meta or {}).get("passes") or [])
             if isinstance(p, dict) and p.get("started")]
    if spans:
        first = min(p["started"] for p in spans)
        last = max((p.get("last_row") or p["started"]) for p in spans)
        return f"{first} to {last} ({len(spans)} passes)"
    stamps = sorted(x for x in (row.get("when") for row in r.rows) if x)
    if not stamps:
        return '<span class="muted">not recorded</span>'
    return stamps[0] if stamps[0] == stamps[-1] else f"{stamps[0]} to {stamps[-1]}"


def _engine_row(name: str, cells: list[str]) -> str:
    """One cell spanning both engines when the value is the same for both.

    §8.5 puts one client, one encoder and one decoder in front of both
    engines on purpose: "any difference observed is then necessarily
    server-side". Printing the load generator and the client twice, in two
    columns, made that shared-by-design fact look like a coincidence of two
    independent choices, and cost a column of width to say nothing. Spanned
    and labelled, the row states the design instead of repeating it.
    """
    if len(cells) > 1 and len(set(cells)) == 1:
        return (f'<tr><td class="desc">{name}</td>'
                f'<td colspan="{len(cells)}">{cells[0]}'
                f'<span class="muted"> · both engines</span></td></tr>')
    return (f'<tr><td class="desc">{name}</td>'
            + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")


def _gate_scope(r: Run) -> str:
    """Which rows the environment above actually describes.

    Silence here is the bug: the last invocation's gate was being
    read as the label's, so one late row could stamp an entire arm
    development-grade, or, worse in the other direction, a quiet
    final invocation could vouch for rows measured on a busy box.
    """
    ok, total, bad = gate_split(r)
    if not total or not bad:
        return ""
    shown = ", ".join(bad[:4]) + ("…" if len(bad) > 4 else "")
    return (f' · <b>{ok} of {total} rows</b> were measured under a '
            f'passing gate; {shown} {"was" if len(bad) == 1 else "were"} '
            f'not. This line is the <em>last</em> invocation of '
            f'<code>workloads.py</code> for this label, and an arm is '
            f'several: the per-row stamp is what each figure carries.')


def _engines_table(runs: list[Run], shared_host: bool) -> str:
    """The per-engine half: identity, window, profile, client and cores."""
    rows = [("engine", [_engine_ident(r) for r in runs]),
            ("measured", [_when(r) for r in runs]),
            # Stated per run rather than once, because two runs having the same
            # profile is exactly the thing a reader must be able to check.
            ("profile", [f'<code>{profile_of(r)}</code>' for r in runs])]
    if not shared_host:
        # Two machines, or two states of one: the gate and the hash belong to
        # each run. On one machine they are said once, in the Host card.
        rows += [("§7.1 gate", [('<span class="pill ok">pass</span>' if r.gate_pass
                                 else '<span class="pill bad">FAIL</span>') for r in runs]),
                 ("environment hash", [f"<code>{r.env_hash}</code>" for r in runs])]
    rows += [
            ("load generator", [f"bfb {_fmt((r.meta or {}).get('bfb_pin'))}" for r in runs]),
            ("client", [_fmt((r.meta or {}).get('bfb_client')) for r in runs]),
            # How the engine was launched. strawmann's `--connections` decides
            # whether W4 can run at all, and a run that omits it fails with a
            # bare transport error that reads as an engine fault.
            ("launched as", [f"<code>{_tilde((r.meta or {}).get('engine_cmdline'), 'not recorded')}</code>"
                             for r in runs]),
            # The fairness fact, in the same units for both engines. It cannot
            # be read off `launched as`: strawmANN carries `--pin --cpus 4-11`
            # in its argv and the container carries `--cpuset-cpus` on the
            # `docker run` that is not in the engine's own command line, so the
            # table showed one engine pinned and the other apparently free on
            # the whole box. This is `Cpus_allowed_list`, read back from the
            # running process on both sides.
            ("cores the engine could use", [_affinity_cell(r) for r in runs])]

    body = "".join(_engine_row(name, cells) for name, cells in rows)
    # The one place the run label is the information: it names the result
    # directory every number here was read from. `renamed` leaves it alone.
    names = display_names(runs)
    head = "<th>setting</th>" + "".join(
        f"<th>{names[r.label]}"
        + (f'<br><code>{r.label}</code>' if names[r.label] != r.label else "")
        + "</th>" for r in runs)
    return (f'{KEEP_OPEN}<div class="tablewrap"><table><thead><tr>{head}</tr></thead>'
            f"<tbody>{body}</tbody></table></div>{KEEP_CLOSE}")


def _dataset_card(runs: list[Run], ds: dict) -> str:
    """The dataset both engines searched, and how its truth was obtained."""
    # The count, not the hashes: four truncated sha256s and "+22 more"
    # identified nothing a reader could check, and `datasets.json` pins
    # every part in full.
    n_parts = max(ds.get("checksum_count") or 0, len(ds.get("checksums") or {}))
    pins = ""
    extra = (f'<div class="muted">{n_parts} file{"" if n_parts == 1 else "s"}, '
             f"each pinned by sha256 in <code>datasets.json</code></div>"
             if n_parts else "")
    if is_text_pair(runs):
        # Documents and BM25: the vector card read "unknown × unknown,
        # unknown" on every BEIR page.
        return (
            f'<div class="factcard"><h3>Dataset</h3>'
            f'<div><b>{_fmt(ds.get("name"))}</b>, {_fmt(ds.get("n"))} documents, '
            f'BM25 over a text index, {_fmt(ds.get("n_queries"))} queries</div>'
            f'<div class="muted">truth: exact BM25 from the conformance oracle</div>'
            f"{pins}{extra}</div>")
    gt = ("recomputed by our fp64 oracle" if not ds.get("gt_shipped")
          else "shipped, and diffed against our fp64 recompute")
    return (
        f'<div class="factcard"><h3>Dataset</h3>'
        f'<div><b>{_fmt(ds.get("name"))}</b>, {_fmt(ds.get("n"))} × '
        f'{_fmt(ds.get("dim"))}, {_fmt(ds.get("metric"))}, '
        f'{_fmt(ds.get("n_queries"))} held-out queries</div>'
        f'<div class="muted">ground truth: {gt}'
        f"</div>{pins}{extra}</div>")


def _host_card(runs: list[Run], host: dict, shared_host: bool) -> str:
    """The machine, its bandwidth, and on one host each arm's start state."""
    bw = bandwidth_of(runs)
    gate = ""
    per_run = ""
    if shared_host:
        r0 = runs[0]
        gate = (' <span class="pill ok">§7.1 gate pass</span>' if r0.gate_pass
                else ' <span class="pill bad">§7.1 gate FAIL</span>')
        per_run = "".join(
            f'<div class="muted"><b>{r.label}</b> run start: '
            f'environment hash <code>{r.env_hash}</code>'
            + "".join(f" · {c.text}" for c in r.moment_checks)
            + _gate_scope(r) + "</div>"
            for r in runs)
    return (
        f'<div class="factcard"><h3>Host{gate}</h3>'
        f'<div>{_fmt(host.get("cpu"))}</div>'
        f'<div class="muted">{_fmt(host.get("cores"))} logical cores · '
        f'{(host.get("memory_bytes") or 0) / 1e9:.1f} GB · '
        f'kernel {_fmt(host.get("kernel"))}</div>'
        f'<div>memory bandwidth: {bw["text"]}</div>'
        f'<div class="muted">{bw["source"]}</div>'
        f'{per_run}</div>')


def provenance_table(runs: list[Run]) -> str:
    """What was measured, on what, by whom, and when.

    First section on the page because it is the first question an outside
    reader has, and because every number below is uninterpretable without it.
    A commit alone does not identify what ran, so the binary's own hash is
    beside it, and `dirty` is what turns a commit from an identity into an
    approximation.
    """
    ds = next((r.meta.get("dataset") for r in runs if r.meta.get("dataset")), {}) or {}
    host = next((r.meta.get("host") for r in runs if r.meta.get("host")), {}) or {}
    shared_host = same_host(runs)
    engines = _engines_table(runs, shared_host)
    shared = []
    if ds:
        shared.append(_dataset_card(runs, ds))
    if host:
        shared.append(_host_card(runs, host, shared_host))
    cards = f'<div class="factwrap">{"".join(shared)}</div>' if shared else ""
    return engines + cards

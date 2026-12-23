"""`--rps-reference`: the one saturation both open-loop arms are a fraction
of, and the previous pair of labels it is read from.

Split out of `fullrun.py`, which keeps `main` and re-exports these.
"""

from __future__ import annotations

import datetime as dt
import glob
import json
import math
import re
import sys
from pathlib import Path

from estimate import iso
from run_common import RESULTS, ROOT
from run_config import RunConfig

import paths
import workloads


def startup_rps_reference(arg: str | None, labels: list[str],
                          cfg: RunConfig) -> float | None:
    """The reference this run's open-loop arms use, as `main` resolves it.

    `arg` is `--rps-reference` as parsed, None when not given. Not given means
    `auto`, except on a text corpus: its table is W15 alone, closed loop, so
    there is no arm to pin and nothing to read. Every BM25 night printed
    `--rps-reference auto ... has nothing to read` and a refusal its report
    never made. A `--features-only` run is the same: no feature table has an
    open-loop row. Raises `ValueError` only for a reference asked for by name.
    """
    if arg is None and (paths.is_text(cfg.dataset) or cfg.features_only):
        return None
    reference = arg if arg is not None else "auto"
    try:
        return resolve_rps_reference(
            None if str(reference).lower() == "none" else reference, labels, cfg)
    except ValueError as e:
        if arg is not None:
            raise
        # The default, on a pair that has never been run. Proceed, and say what
        # it costs, before the hours rather than in the report afterwards.
        print(f"!! --rps-reference auto (the default) has nothing to read: {e}",
              file=sys.stderr)
        print("   this run's open-loop arms will each use their own engine's "
              "saturation, so the report will refuse to read their latency "
              "percentiles across the two columns. Re-running these labels "
              "afterwards will pick up a reference automatically.", file=sys.stderr)
        return None


def run_setting(cfg: RunConfig) -> tuple:
    """What a W4 saturation depends on besides the code, for this run.

    `perf_set` is "" for a run that attached nothing and the config's is None
    for the same state, so they are spelled alike here. The segment policy and
    the placement as well: each moves W4's saturation as much as perf does.
    Not the oversampling policy, which only quantized rows carry and W4 is not
    one.
    """
    return (cfg.perf_set or None, str(cfg.segment_policy), str(cfg.placement))


def setting_of(meta: Path) -> tuple[bool, tuple]:
    """`run_setting` as the run that wrote `meta` (a `run.json`) recorded it.

    Returns whether the setting is *known* alongside it: a missing `run.json`
    is no evidence rather than evidence perf was off. Both disqualify the
    reference; only the sentence differs. The segment policy is the one
    `cli` stamps under `harness.collection`, not the top-level `profile`,
    which is the host measurement profile (`as-deployed`, `isolated`).
    """
    if not meta.exists():
        return False, ()
    try:
        doc = json.loads(meta.read_text())
    except (OSError, json.JSONDecodeError):
        return False, ()
    collection = ((doc.get("harness") or {}).get("collection") or {})
    return True, ((doc.get("perf_set") or "") or None, collection.get("segment_policy"),
                  doc.get("memory_vectors_requested"))


def resolve_rps_reference(arg: str | None, labels: list[str],
                          cfg: RunConfig) -> float | None:
    """The saturation both open-loop arms are a fraction of, or None.

    §4 sets the fixed-rate arms at a fraction of *measured* saturation, and taken
    per engine that is two different offered loads (20,375/s against 13,362/s for
    the row both call "90% of saturation"), so the report refuses to read their
    percentiles across. One number for both makes that read legal, and it has to
    be the *slower* engine's: the faster one can serve the slower one's rate, not
    the reverse.

    `auto` reads it off this machine's previous run of these two labels. It is a
    reference, not a measurement; what matters is that both arms are offered the
    same absolute rate. Raises `ValueError` when `auto` has nothing to read,
    because falling back to per-engine references silently is how the refusal
    turns up in a report nobody expected it in.

    A run measured under a different instrument is not a reference: `--perf` costs
    throughput, so a saturation read off a perf-less run is high for a run that
    attaches it. Measured: a 3,484 reference from a perf-less
    container against a real 2,564 under perf, so W4-sat90 offered 3,136 to an
    engine serving 2,542 and returned a 7.5 s p50.
    """
    if arg is None:
        return None
    if str(arg).lower() != "auto":
        try:
            rate = float(arg)
        except (TypeError, ValueError):
            raise ValueError(f"{arg!r} is not a number or `auto`") from None
        if not (math.isfinite(rate) and rate > 0):
            raise ValueError(f"{arg!r} is not a rate an open-loop row can be offered")
        return rate
    here = run_setting(cfg)

    def spell(setting: tuple) -> str:
        perf, policy, placement = setting
        return f"perf {perf or 'off'}, segments {policy}, placement {placement}"

    # A fresh pair (a night's date-stamped labels) has no W4 of its own to
    # read, so `auto` reads the previous pair of the same family instead. So
    # does a pair that has rows under one label only, from a run that died.
    if not all((ROOT / "bench/results" / x / "rows.json").is_file() for x in labels):
        prev = previous_pair(labels)
        if prev is not None:
            print(f"--rps-reference auto: {', '.join(labels)} do not both have rows yet; "
                  f"reading the previous pair, {', '.join(prev)}", flush=True)
            labels = prev
    seen, wrong_instrument = {}, {}
    for label in labels:
        rows = ROOT / "bench/results" / label / "rows.json"
        if not rows.exists():
            continue
        try:
            got = {r["id"]: r for r in json.loads(rows.read_text())}
        except (OSError, json.JSONDecodeError):
            continue
        qps = (got.get(workloads.SATURATION_ROW) or {}).get("qps")
        if not (isinstance(qps, (int, float)) and qps > 0):
            continue
        known, was = setting_of(ROOT / "bench/results" / label / "run.json")
        if not known or was != here:
            wrong_instrument[label] = (known, was, float(qps))
            continue
        seen[label] = float(qps)
    if wrong_instrument:
        for label, (known, was, qps) in wrong_instrument.items():
            how = (f"it was measured with {spell(was)}" if known
                   else "there is no run.json saying which instrument measured it")
            print(f"!! ignoring {label}'s {workloads.SATURATION_ROW} of {qps:,.0f} qps "
                  f"for --rps-reference: {how}, and this run has {spell(here)}",
                  flush=True)
    if len(seen) < len(labels):
        missing = [x for x in labels if x not in seen]
        why = ""
        if wrong_instrument:
            why = (f" ({', '.join(sorted(wrong_instrument))} was not measured under "
                   f"this run's perf, segment and placement settings, or does not say "
                   f"what measured it, so it "
                   f"is not a reference for this run)")
        raise ValueError(
            f"`auto` needs a previous {workloads.SATURATION_ROW} for both labels on "
            f"this machine, and {', '.join(missing)} has none{why}. Run once without it "
            f"(each engine uses its own saturation, and the report refuses the "
            f"cross-engine latency read), then re-run with `auto`.")
    slower = min(seen, key=lambda k: seen[k])
    print(f"--rps-reference auto: {seen[slower]:,.0f} qps, {slower}'s previous "
          f"{workloads.SATURATION_ROW}, the slower of "
          + ", ".join(f"{k} {v:,.0f}" for k, v in seen.items()), flush=True)
    return seen[slower]


def label_started(label: str) -> dt.datetime | None:
    """When the run under `label` started, from its `run.json`."""
    try:
        meta = json.loads((RESULTS / label / "run.json").read_text())
        return iso(meta["started"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def label_time(label: str, now: dt.datetime | None = None) -> dt.datetime:
    """When a dated label was measured: its `run.json`'s `started`, else its
    trailing MMDD in the year that puts it nearest `now`.

    Labels carry no year, and published documents cite them, so the format
    stays. Read as a bare MMDD, December's pairs sorted after January's.
    """
    if (started := label_started(label)) is not None:
        return started
    now = now or dt.datetime.now(dt.UTC)
    month, day = int(label[-4:-2]), int(label[-2:])
    days = []
    for year in (now.year - 1, now.year, now.year + 1):
        try:
            days.append(dt.datetime(year, month, day, tzinfo=dt.UTC))
        except ValueError:
            continue
    return min(days, key=lambda d: abs(d - now)) if days else now


#: How long after a label's run started a relaunch into it is still that run.
#: A day, not a calendar date: a night launched at 18:30 that failed is
#: relaunched the next morning under the same label.
RELAUNCH_WINDOW = dt.timedelta(hours=24)


def reused_label(label: str, now: dt.datetime | None = None) -> str | None:
    """Why `label` (or one of its passes) belongs to an earlier run, or None.

    Labels carry MMDD and no year, so a 2027 night on a reused date would
    write into the label 2026's documents cite, and `rows.json` merges in
    place. A same-day relaunch stays allowed.
    """
    now = now or dt.datetime.now(dt.UTC)
    for d in [RESULTS / label, *sorted(RESULTS.glob(f"{glob.escape(label)}-rep*"))]:
        started = label_started(d.name)
        if started is not None and now - started > RELAUNCH_WINDOW:
            return (f"{d} holds a run started {started:%Y-%m-%d %H:%M}Z, more than "
                    f"a day ago; pick a new label, or move it aside")
    return None


def previous_pair(labels: list[str], now: dt.datetime | None = None) -> list[str] | None:
    """The newest earlier `sm-`/`qd-` pair of the family these labels belong to.

    A family is a label with its date taken off: `sm-sift-perf-0924` and
    `sm-sift-perf-rel-0921` are both `sm-sift-perf`, and `-rel-` is how every
    published pair is spelled, so it is part of the date suffix and not of the
    family. Ordered by when each was measured (`label_time`), not
    lexicographically: `rel-0903` sorted after `0910` on `r` > `0`, and the
    older pair won; nor by MMDD alone, which put a January run's December pair
    after it. A `-repN` pass directory does not end in a date and is not a
    pair. None for labels that do not follow the convention, or a family with
    no earlier pair.
    """
    dated = [re.fullmatch(r"(sm|qd)-(.+?)(?:-rel)?-\d{4}", x) for x in labels]
    if len(labels) != 2 or not all(dated):
        return None
    if {m.group(1) for m in dated} != {"sm", "qd"} or len({m.group(2) for m in dated}) != 1:
        return None
    stem = "sm-" + dated[0].group(2)
    # Strictly earlier than these labels, as the name says. "Newest other
    # than these" let a walk over pairs (the old W11 sizing) step from the
    # newest pair to the second and back to the newest, and stop there.
    # A label with no `run.json` is about to be measured, so it is now, not
    # midnight UTC of its MMDD: laion 1112's night started at 21:00Z and
    # passed over 1111, measured at 02:48Z that same day, for 1109.
    now = now or dt.datetime.now(dt.UTC)
    own = min(label_started(x) or now for x in labels)
    found = []
    for d in (ROOT / "bench/results").glob(f"{stem}-*"):
        m = re.fullmatch(re.escape(stem) + r"(-rel)?-(\d{4})", d.name)
        # Rows in both halves, or it is not a pair: a night the gate refused
        # leaves an `sm-` directory with no rows and no `qd-` twin (dbpedia
        # 1118), one that died in Qdrant's arm leaves both, and taking either
        # hid the pair before it from `--rps-reference auto`.
        twin = d.parent / ("qd-" + d.name.removeprefix("sm-"))
        if m and d.name not in labels and \
                all((x / "rows.json").is_file() for x in (d, twin)) and \
                (when := label_time(d.name, now)) < own:
            found.append((when, d.name))
    if not found:
        return None
    prev = max(found)[1]
    return [prev, "qd-" + prev.removeprefix("sm-")]

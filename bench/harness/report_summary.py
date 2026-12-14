#!/usr/bin/env python3
"""The page's opening: the licence card, the headline summary, the losses and
the KPI tiles.
"""

from __future__ import annotations

import re

import pandas as pd

import compare_licence
import procstat
import workloads
from report_charts import datasets_of
from report_data import (
    Run,
    describe,
    frontier_points,
    is_text_pair,
    matched_ratios,
    matched_recall_refusal,
    pair_rows,
    ratio_value,
    text_segment_note,
)
from report_latency import _us, open_loop_is_instrument_limited, open_loop_mismatch
from report_noise import VerdictKind, load_noise, ratio_verdict
from report_provenance import _tilde
from report_resources import has_writers, placement_refusal, written_before_writers
from report_throughput import INGEST_SUM, SWEEP_ID, _ingest_totals
from workloads import Direction


def _licence_mismatch(runs: list[Run]) -> dict:
    """The card when the two arms carry different conformance rows."""
    hashes = {r.conformance.get("hash") for r in runs if r.conformance}
    return {
        "known": True,
        "delta": None,
        "delta_missing": False,
        "tier": "mixed",
        "perf": False,
        "comparative": False,
        "hash": None,
        "headline": "The two labels carry different conformance rows.",
        "detail": ("§8 licenses a comparison from one differ run over both "
                   "engines; these arms were licensed by different runs "
                   f"({', '.join(sorted(h or 'none' for h in hashes))}), so "
                   "nothing here is a comparative claim. Run the differ once "
                   "against both labels."),
    }


def _licence_missing(runs: list[Run]) -> dict:
    """The card when no conformance row is recorded, with the command that
    would record one for exactly these labels and builds."""
    # The command named here used to be `cargo run --release -- differ
    # --json bench/results/<label>/conformance.json`, which is eight flags
    # short of the invocation `fullrun.run_conformance` builds and starts
    # neither engine -- the differ speaks gRPC to both at once. A reader
    # who followed it got an error, on a page already telling them their
    # numbers were unpublishable. The phase ignores `--skip strawmann` and
    # `--skip qdrant`, so `fullrun.py` can run it alone against labels
    # already on disk, and that is what to say.
    labels = " ".join(f"--{'strawmann' if i == 0 else 'qdrant'}-label {r.label}"
                      for i, r in enumerate(runs[:2]))
    names = datasets_of(runs)
    ds = names[0] if len(names) == 1 else ""
    # `--qdrant-binary` defaults to the pinned image. Omitting it here
    # would license rows measured against a source-built Qdrant with a
    # conformance row taken against a different one, and nothing compares
    # the two versions afterwards. See `compare.conformance_recovery`.
    binary = next((b for r in runs
                   if (b := (r.meta.get("qdrant") or {}).get("binary"))), "")
    # Named, not arranged: the differ records the commit the *checkout* is
    # on, not the one that built the binary in `zig-out`, so neither the
    # flag above nor `--skip build` can guarantee §8's "same build".
    named = [f"strawmANN {c}" for r in runs
             if (c := (r.meta.get("strawmann") or {}).get("commit"))]
    named += [f"Qdrant {v}" for r in runs
              if (v := (r.meta.get("qdrant") or {}).get("version"))]
    builds = (f" These rows were measured at {' and '.join(named)}; §8 wants "
              f"the row from those builds, so check the checkout before "
              f"trusting the one it writes." if named else "")
    return {
        "known": False,
        "delta": None,
        "delta_missing": False,
        "headline": "No conformance run is recorded beside these numbers.",
        "detail": ("§8: a performance number is publishable only if the same "
                   "build, on the same data, has a green conformance row. "
                   "Nothing here has one, so every figure below is a "
                   "development observation rather than a result about the "
                   "engines. The rows themselves are fine; run the differ "
                   "against them with `python3 bench/harness/fullrun.py"
                   + (f" --dataset {ds}" if ds else "")
                   + (f" --qdrant-binary {_tilde(binary)}" if binary else "")
                   + f" --skip build --skip strawmann --skip qdrant {labels}`."
                   + builds),
    }


def _licence_delta(conf: dict) -> dict | None:
    """The differ's measured score deltas and tolerance, or None when the row
    predates the structured fields."""
    # §8.9 lists `max|Δscore|` and `p99|Δscore|` as row fields and §8.1 calls
    # value equality within ε "the load-bearing claim". The differ measured
    # both and `Distribution::describe` rendered them into T1's prose, so the
    # page carried the verdict and not the number behind it — and §8.4's
    # reason for measuring a distribution rather than a bit ("a run that
    # passes with a max delta 10x worse than yesterday's is a regression")
    # needs the number. A run whose differ predates the structured fields says
    # so rather than showing a blank.
    delta = None
    if conf.get("max_delta") is not None:
        # `epsilon_relative` is a *bool* (`tolerance.rs`: `pub relative: bool`)
        # saying which kind of tolerance ε is, not a second ε. Formatted as a
        # number it rendered `True` as `1.000e+00`, so the page claimed a
        # tolerance of 100% beside a max delta of zero — a plausible-looking
        # figure that was a boolean in disguise.
        delta = {"max": conf["max_delta"], "p99": conf.get("p99_delta"),
                 "eps": conf.get("epsilon"),
                 "kind": "relative" if conf.get("epsilon_relative") else "absolute",
                 # `calibrate` writes a measured cell; without one the differ
                 # falls back to §8.4's analytic floor and records which. The
                 # page said "calibrated" for both.
                 "source": conf.get("epsilon_source")}
    return delta


def _licence_detail(conf: dict) -> str:
    """What the reached tiers license, in prose."""
    comparative = conf.get("licenses_comparative")
    # A text row's tiers are its own (`text-differ`): T1 every score against
    # the f64 oracle, T2 the tie-aware ranking, on both engines. T3 is a
    # vector tier and was never run.
    if conf.get("metric") == "BM25":
        return ("T1 (every BM25 score within its tolerance of the f64 oracle) and T2 "
                "(tie-aware rank) passed on both engines: the same documents at the same "
                "scores, so a throughput comparison is licensed (§8)."
                if comparative else
                "T1 or T2 did not pass on both engines, so their results differ and no "
                "throughput comparison is licensed (§8).")
    return (("T1 passed, so single-engine performance rows are licensed (§8). "
             if conf.get("licenses_perf") else
             "T1 did not pass, so §8 licenses no performance number here. ")
            + ("T3 passed, so a strawmANN-vs-Qdrant throughput comparison is "
               "licensed: the engines are at equal recall (§7.4)."
               if comparative else
               "T3 did not pass, so §7.4 does not license a throughput or latency "
               "comparison between the engines: they are at unequal recall, and "
               "the faster one may simply be searching less."))


def licence_of(runs: list[Run]) -> dict:
    """What §8 and §7.4 permit these numbers to be used for.

    The differ already decides this and prints it; a report that omits it hands
    a reader a table of ratios with no statement of whether the two engines
    were ever shown to compute the same answers. Absent conformance is reported
    as absent, which is itself the finding on this host today.
    """
    # `compare.conformance_row`, the row and the refusal `compare.licence`
    # uses: this card used to take the first arm's and say "licensed" under a
    # top banner saying UNLICENSED, and then kept its own copy of the rule.
    conf, mismatch = compare_licence.conformance_row(runs[0].label, runs[-1].label)
    if mismatch:
        return _licence_mismatch(runs)
    if not conf:
        return _licence_missing(runs)
    tier = conf.get("tier_reached") or "none"
    delta = _licence_delta(conf)
    return {
        "known": True,
        "delta": delta,
        "delta_missing": delta is None,
        "tier": tier,
        "perf": bool(conf.get("licenses_perf")),
        "comparative": bool(conf.get("licenses_comparative")),
        "hash": conf.get("hash"),
        "headline": f"Conformance tier reached: {tier}.",
        "detail": _licence_detail(conf),
    }


#: Rows the summary card leaves out of its ranges, and why. Both are in the
#: table with their caveats; neither belongs in the first sentence a skimming
#: reader sees. W0's 34.52x was once the top of the headline range and measures
#: traversal overhead at d=4, which the table itself says is not a search over
#: real vectors. Applied to the losses list for the same reason it was applied
#: to the range: a summary that excludes a row from the wins and admits it to
#: the losses is not a summary, it is an argument.
SUMMARY_EXCLUDES = {
    "W0": "the d=4 floor, which measures graph traversal overhead rather than search",
}


def summary(runs: list[Run], df: pd.DataFrame) -> dict:
    """The conclusion, computed rather than written.

    A reader who opens this page should be able to state what it shows and what
    it does not before scrolling. Every figure here is derived from the tables
    below, so it cannot drift from them the way a hand-written abstract does.
    """
    have = [r for r in runs if r.recall.get("points")]
    out: dict = {"matched": None, "losses": [], "licence": None, "matched_refusal": ""}

    if len(runs) == 2:
        out["matched_refusal"] = matched_recall_refusal(runs)
        # A summary that states only the wins is an advertisement. These are
        # the rows the same arithmetic, with the same refusals, calls losses.
        out["losses"] = losses(runs)

    if len(runs) == 2 and is_text_pair(runs):
        # W15: every row's results are the oracle's on both engines (T1, T2),
        # so the rows compare as they stand, at equal results.
        a, b = runs
        ratios = [v for jr in pair_rows(runs)
                  if jr.id.startswith("W15") and (v := ratio_value(jr.ratio)) is not None]
        # Gated on the refusal: "at equal results" is the licence's claim.
        if ratios and not out["matched_refusal"]:
            out["text"] = {"lo": min(ratios), "hi": max(ratios), "a": a.label, "b": b.label,
                           "note": text_segment_note(runs)}
        return out

    if len(have) == 2 and not out["matched_refusal"]:
        a, b = have
        pa, pb = frontier_points(a, bfb_only=True), frontier_points(b, bfb_only=True)
        rows = matched_ratios(pa, pb)
        if rows:
            bands = [r["band"] for r in rows if r["band"]]
            out["matched"] = {"lo": min(r["ratio"] for r in rows),
                              "hi": max(r["ratio"] for r in rows),
                              "lo_recall": min(r["recall"] for r in rows),
                              "hi_recall": max(r["recall"] for r in rows),
                              # The same range once the recall CIs the Recall
                              # section prints are carried through the
                              # interpolation. Stated beside the headline
                              # because it is wider than the headline by more
                              # than the headline's own spread.
                              "ci_lo": min(b_[0] for b_ in bands) if bands else None,
                              "ci_hi": max(b_[1] for b_ in bands) if bands else None,
                              "a": a.label, "b": b.label,
                              "smoke": smoke_ordering(a, b)}
    return out


def losses(runs: list[Run]) -> list[dict]:
    """Rows where the first engine is the slower one, past the noise floor.

    Read from `compare.Row` like every other ratio on the page, so a row the
    throughput table refused cannot appear here either, and `SUMMARY_EXCLUDES`
    (the d=4 floor, the declined row) is honoured for the same reason
    it is honoured in the headline range.
    """
    if len(runs) != 2:
        return []
    noise = load_noise(runs)
    out = []
    for jr in pair_rows(runs):
        if jr.id in SUMMARY_EXCLUDES:
            continue
        v = ratio_value(jr.ratio)
        if v is None or v >= 1.0:
            continue
        # A bullet in the summary is a claim, so it needs a floor to clear.
        # Without this a row with no measured spread was listed as a loss on
        # the strength of never having been judged — the same trap
        # `ratio_verdict` avoids by refusing to stay silent, inverted.
        if ratio_verdict(jr.id, v, noise).kind != VerdictKind.clears:
            continue
        # A ratio inside the recall band is still two recalls: W12-sel1-ef64's
        # 0.79x was strawmANN's exact 1.0000 against Qdrant's 0.9963, and the
        # bullet read as the same answer delivered slower.
        recall = (f"{runs[0].label} at recall {jr.rec_a:.4f}, {runs[1].label} at {jr.rec_b:.4f}"
                  if jr.rec_a is not None and jr.rec_b is not None
                  and f"{jr.rec_a:.4f}" != f"{jr.rec_b:.4f}" else "")
        out.append({"id": jr.id, "desc": describe(jr.id), "ratio": jr.ratio, "recall": recall})
    return out


def grouped_losses(items: list[dict]) -> list[dict]:
    """`losses`, one entry per question rather than per sweep point.

    The summary listed six rows, four of them points of two filtered `ef`
    sweeps, each under its full description: a paragraph where the finding is
    "filtered search and exact search". A sweep point joins its base row
    (`W12-sel1-ef64` joins `W12-sel1`) and the entry carries the ratio range.
    """
    out: dict[str, dict] = {}
    for loss in items:
        m = SWEEP_ID.match(loss["id"])
        fam = m["fam"] if m else loss["id"]
        g = out.setdefault(fam, {"id": fam, "ids": [], "ratios": [],
                                 "desc": describe(fam) or re.sub(r",? ef=\d+", "", loss["desc"])})
        g["ids"].append(loss["id"])
        g.setdefault("descs", []).append(loss.get("desc") or "")
        g["ratios"].append(ratio_value(loss["ratio"]))
        g.setdefault("recalls", []).append(loss.get("recall", ""))
    for g in out.values():
        lo, hi = min(g["ratios"]), max(g["ratios"])
        g["ratio"] = f"{lo:.2f}x" if lo == hi else f"{lo:.2f} to {hi:.2f}x"
        g["points"] = len(g["ids"])
        # A lone sweep point is named as itself: under its family's id it read
        # as the base row, which the throughput table shows winning.
        if g["points"] == 1:
            g["id"] = g["ids"][0]
            # Its own description too: under the family's it read as the base
            # row, "filtered search, one keyword (W12-sel1-ef64)".
            g["desc"] = g["descs"][0] or g["desc"]
        elif g["id"] not in g["ids"]:
            # Points of a sweep without their base row: name them, since the
            # base row's id reads as the row the table shows a verdict for.
            g["id"] = ", ".join(g["ids"])
        # One recall pair per bullet: a family of settings has one per point,
        # and the throughput table beside it prints them all.
        g["recall"] = g["recalls"][0] if g["points"] == 1 else ""
    return list(out.values())


def _kpi(label: str, values: list[str], sub: str, raw: list[float],
         judged: bool = True) -> dict:
    """A two-engine tile; `better` is the index of the lower figure, if any.

    No winner when the figures print equal ("24 s" against "24 s"), or when
    `judged` is False: a timing with no noise verdict behind it (the floor is
    built from search passes, so neither build time nor the open-loop tail
    has one) is two numbers, not a result.
    """
    better = (None if not judged or min(raw) == max(raw) or len(set(values)) == 1
              else raw.index(min(raw)))
    return {"label": label, "cells": values, "sub": sub, "better": better}


def kpis(runs: list[Run], df: pd.DataFrame, summ: dict) -> list[dict]:
    """The summary's headline figures, each from the section that states it.

    Throughput at matched recall (the page's conclusion), the open-loop tail at
    the highest offered fraction, upload plus build, and the memory and disk
    the run cost. A tile the data cannot support is left out rather than
    drawn empty: no matched ratio, a latency the generator is known to have
    distorted, or a residency split that refuses the storage rows.
    """
    if len(runs) != 2:
        return []
    a, b = runs
    out = []
    m = summ.get("matched")
    if m:
        rng = f'{m["lo"]:.2f}x' if m["lo"] == m["hi"] else f'{m["lo"]:.2f} to {m["hi"]:.2f}x'
        out.append({"label": "throughput at equal recall", "headline": rng,
                    "sub": f'{a.label} over {b.label}, recall@10 '
                           f'{m["lo_recall"]:.3f} to {m["hi_recall"]:.3f}',
                    "cells": [], "better": None})
    if not open_loop_is_instrument_limited(runs):
        opens = [r for r in a.rows if r.get("load_mode") == workloads.LoadMode.open_loop
                 and r.get("rps_fraction")]
        top = max(opens, key=lambda r: r["rps_fraction"], default=None)
        if top is not None:
            ps = [((run.by_id().get(top["id"]) or {}).get("latency") or {}).get("client_p99_us")
                  for run in runs]
            # Two different offered loads: the Latency section refuses to read
            # these side by side, and a tile marking one `better` above the fold
            # read them anyway (laion 0927, h-and-m 0929).
            if all(p is not None for p in ps) and not open_loop_mismatch(runs):
                out.append(_kpi(f'p99 latency at {top["rps_fraction"]:.0%} load',
                                [_us(p) for p in ps],
                                f'{top["id"]}, open loop, one offered rate', ps,
                                judged=False))
    totals, floored = _ingest_totals(runs)
    if all(t is not None for t in totals) and not floored:
        out.append(_kpi("upload and index build", [f"{t:,.0f} s" for t in totals],
                        " + ".join(INGEST_SUM), totals, judged=False))
    if not placement_refusal(runs):
        if mem := memory_kpi(runs):
            out.append(mem)
        if disk := disk_kpi(runs):
            out.append(disk)
    for k in out:
        k.setdefault("headline", "")
    return out


def memory_kpi(runs: list[Run]) -> dict | None:
    """The peak memory tile, over the rows before the concurrent writes.

    `rss_peak_bytes` is `VmHWM`, the process's high-water mark since start,
    and nearly all of it is mapped vector files, which RSS counts once per
    mapping. While W11 rewrote Qdrant's segments on 0925 it read 68.1 GiB on
    a 54.6 GiB host with no memory pressure: old and new files mapped at
    once, the same pages counted twice. The rows before the mutating ones are
    the state every search row was measured in, as the storage table reads
    them (`procstat.settled_rows`), and the anonymous peak beside it is what
    the engine itself allocates.
    """
    peaks, anon = [], []
    for run in runs:
        pre = procstat.settled_rows(run.rows)
        got = [r["rss_peak_bytes"] for r in pre if r.get("rss_peak_bytes") is not None]
        peaks.append(max(got) if got else None)
        got = [r["rss_anon_bytes"] for r in pre if r.get("rss_anon_bytes") is not None]
        anon.append(max(got) if got else None)
    if any(v is None for v in peaks):
        return None
    sub = ("largest before the concurrent-write rows (W11)" if has_writers(runs)
           else "largest over the run")
    if all(v is not None for v in anon):
        sub += "; of it, anonymous " + " / ".join(procstat.human_bytes(v) for v in anon)
    return _kpi("peak memory (RSS)", [procstat.human_bytes(v) for v in peaks], sub, peaks)


def disk_kpi(runs: list[Run]) -> dict | None:
    """The written-to-disk tile: the rows before the writers, and what the
    writers added beside it rather than inside it."""
    parts = [written_before_writers(run) for run in runs]
    vals = [v for v, _ in parts]
    if any(v is None for v in vals):
        return None
    sub = ("before the concurrent-write rows (W11)" if has_writers(runs)
           else "summed over every row")
    if any(extra for _, extra in parts):
        sub += "; they wrote " + " / ".join(procstat.human_bytes(x) for _, x in parts) + " more"
    return _kpi("written to disk", [procstat.human_bytes(v) for v in vals], sub, vals)


def smoke_ordering(a: Run, b: Run) -> dict | None:
    """How the conformance binary's own single-client rate orders the engines.

    The headline said "the same recall sweep read against the conformance
    harness's own single-client rate gives the opposite ordering" as a fixed
    sentence in the template. It happened to be true of the run it was written
    on and would have been printed unchanged on one where it was not. So it is
    computed: per `ef` where both sweeps carry a smoke rate, the ratio a/b, and
    a verdict of `opposite`, `same` or `mixed` against the bfb matched-recall
    ratio (which is > 1 when `a` is faster). `None` when either side lacks the
    smoke rate, and the template then says nothing about it.

    The smoke rate is a `QueryBatch` of 32 from one client, sequentially: a
    different instrument from bfb, which is why no ratio between the two is
    formed and why its ordering is reported as an observation, not a result.
    """
    sa = {int(p["ef"]): p.get("smoke_qps") for p in a.recall.get("points", [])
          if p.get("ef") is not None and not p.get("exact")}
    sb = {int(p["ef"]): p.get("smoke_qps") for p in b.recall.get("points", [])
          if p.get("ef") is not None and not p.get("exact")}
    pairs = [(ef, sa[ef] / sb[ef]) for ef in sorted(sa) if ef in sb and sa[ef] and sb[ef]]
    if not pairs:
        return None
    ratios = [r for _, r in pairs]
    if all(r < 1 for r in ratios):
        verdict = Direction.opposite
    elif all(r >= 1 for r in ratios):
        verdict = Direction.same   # equal rates order nobody, and are not "opposite"
    else:
        verdict = Direction.mixed
    return {"lo": min(ratios), "hi": max(ratios), "n": len(pairs), "verdict": verdict}

"""The noise floor a verdict is judged against, and the verdict.

Moved out of `report.py`, which re-exports every name here.
"""

from __future__ import annotations

from enum import StrEnum

import compare_licence
import compare_markdown
import compare_ratio
import regression
from regression import SIGMA, noise_band
from report_data import Run
from row_lookup import UPLOAD_ROWS


def noise_refusal(runs: list) -> str | None:
    """Why the floor on disk may not band these rows, as the page says it, or
    None. `compare_licence.floor_refused` decides; this only words it.

    Run-to-run spread is a property of a corpus at a dimension, of each
    engine and of the environment (SMT, governor, isolation), so a floor
    measured on another corpus, on one engine only (findings 38: strawmANN's
    0.46% on W3 against Qdrant's own 13.16%), or under another environment
    hash (findings 46) is not a weaker answer but an answer to another
    question. The page kept three copies of these rules, comparing
    `runs[1]` in one and `runs[-1]` in another, and they drifted from the
    README's; it now asks the README's gate.
    """
    if len(runs) < 2:
        return None
    meta = noise_meta(runs)
    if not meta.get("rsd"):
        return None
    a, b = runs[0].label, runs[-1].label
    match compare_licence.floor_refused(meta, a, b):
        case "dataset":
            return (f"The noise floor was measured on {meta.get('dataset')} and these "
                    f"rows are {compare_licence.floor_dataset_mismatch(meta, a, b)}; "
                    f"run-to-run spread does not carry between corpora, so no row "
                    f"here is banded.")
        case "env":
            return ("The noise floor was measured under another environment hash than "
                    "these rows (SMT, governor, isolation: findings 46), so no row here "
                    "is banded.")
        case "engine":
            arms = meta.get("arms")
            engines = {(r.meta.get("engine_comm") or r.label) for r in runs}
            whose = (f"was measured on {', '.join(arms)}" if arms
                     else "does not say which engine it was measured on")
            return (f"The noise floor {whose} and these rows are "
                    f"{', '.join(sorted(engines))}; run-to-run spread does not carry "
                    f"between engines, so no row here is banded.")
    return None


def load_noise(runs: list | None = None) -> dict[str, float]:
    """The measured run-to-run spread, per row, from `bench/results/noise.json`.

    Empty when `noise_refusal` refuses the floor for `runs`, so every row
    falls to `ratio_verdict`'s "no noise floor measured for this row" instead of
    borrowing another corpus's, engine's or environment's spread.

    `regression.py --measure-noise` writes it from repeated identical passes
    over one unchanged server, contaminated repetitions discarded rather than
    averaged in; how many of each is in the file (`noise_meta`), not here.
    """
    if runs is not None and noise_refusal(runs):
        return {}
    return noise_meta(runs).get("rsd", {}) or {}


def noise_meta(runs: list | None = None) -> dict:
    """The floor that describes these runs, whole, or `{}`.

    `regression.floor_for` prefers the folded per-label `noise.json` a
    `--reps N` run writes for itself over the global one, which on this host is
    a sift1m fold measured on strawmANN alone in another session. Called
    without `runs` it is the global file, as before: the callers that have the
    runs pass them, and the ones that do not are asking about the file.
    """
    return regression.floor_for([r.label for r in runs] if runs else [])


def noise_provenance(runs: list[Run]) -> dict:
    """How the floor was measured, said from the file rather than from memory.

    The page used to say "six identical passes, one discarded as contaminated"
    in prose, while `noise.json` on the same host said `discarded: []`. And a
    floor measured under another harness stamp than these rows' is noted, not
    refused: it is still a spread of this host, and not one of these rows.
    """
    m = noise_meta(runs)
    if not m:
        return {}
    reps = m.get("reps") or {}
    n = m.get("n_dirs") or (max(reps.values()) + len(m.get("discarded") or [])
                            if reps else 0)
    out = {"passes": n, "discarded": len(m.get("discarded") or []),
           "kept": max(reps.values()) if reps else 0, "source": m.get("source", ""),
           # Which arms the spread was measured on. Empty for the borrowed
           # global floor, which is strawmANN's alone; a `--reps N` run folds
           # one per engine and the sentence about assuming Qdrant is no
           # noisier stops being true of it. Engine names, not the process
           # names a floor records ("qdrant-dev-e58b").
           "arms": [compare_markdown.DISPLAY.get(
               compare_licence.engine_kind({"engine_comm": arm}) or "", arm)
               for arm in m.get("arms") or []],
           "stamp_note": ""}
    # Per engine: "6 identical passes" over two engines read as six each.
    out["per_engine"] = (n // len(out["arms"]) if len(out["arms"]) > 1
                         and n % len(out["arms"]) == 0 else None)
    # Which of *these* rows the floor speaks for. Silence on a row with no
    # floor already reads as "judged and fine" in `ratio_verdict`; saying it
    # once, in aggregate, is what stops a reader assuming the whole table was
    # judged. The ingest rows are the ones this matters most for: the floor is
    # built from search passes over an already-built graph, so no build time
    # on the page has a spread behind it, and the section that reports build
    # time carries no verdicts at all.
    rsd = m.get("rsd") or {}
    ids = list(dict.fromkeys(r["id"] for run in runs for r in run.rows))
    out["covered"] = sum(1 for i in ids if i in rsd)
    out["rows"] = len(ids)
    out["uncovered_ingest"] = [i for i in ids if i not in rsd and i in UPLOAD_ROWS]
    ds_note = noise_refusal(runs)
    if ds_note:
        out["stamp_note"] = ds_note
        return out
    fh = m.get("harness_hash")
    stamps = {r.label: (r.meta.get("harness") or None) for r in runs}
    if fh is None:
        out["stamp_note"] = ("The floor carries no harness stamp (measured before floors "
                             "were stamped), so it may not describe these rows' "
                             "configuration.")
    elif fh == "mixed":
        out["stamp_note"] = ("The floor was measured over repetitions with differing "
                             "harness stamps; its spread is not one configuration's.")
    else:
        from workloads import stamp_hash
        off = [lbl for lbl, st in stamps.items() if st and stamp_hash(st) != fh]
        if off:
            out["stamp_note"] = (f"The floor was measured under a different harness "
                                 f"stamp than {' and '.join(off)}, so its spread may "
                                 f"not describe these rows.")
    return out


#: Half-width past which a noise band stops being a verdict and starts being
#: an admission that the row did not discriminate. 25% is chosen, not measured:
#: it is comfortably wider than any real effect this table reports (the largest
#: is W5 at 4.8x, the smallest called difference is 2%) and comfortably narrower
#: than the ±27% and ±64% bands a single unlucky pass produced.
UNDISCRIMINATING_BAND = 0.25


def reps_of(runs) -> int | None:
    """How many passes each arm folded, when they agree. `None` otherwise."""
    ns = {(r.meta or {}).get("reps") for r in runs}
    return ns.pop() if len(ns) == 1 and isinstance(next(iter(ns), None), int) else None


class VerdictKind(StrEnum):
    """What a ratio's verdict says, so no caller matches its wording."""
    none = "none"
    no_floor = "no-floor"
    clears = "clears"
    too_noisy = "too-noisy"
    inconclusive = "inconclusive"


class Verdict(str):
    """`ratio_verdict`'s sentence, carrying its `kind`. A `str` so every
    reader of the sentence is unchanged; callers that decide on it read
    `kind` where they matched a prefix."""
    kind: VerdictKind
    #: The half-width the ratio was judged against, or None without a floor.
    band: float | None

    def __new__(cls, text: str, kind: VerdictKind, band: float | None = None) -> Verdict:
        v = super().__new__(cls, text)
        v.kind, v.band = kind, band
        return v

    @property
    def undecided(self) -> bool:
        """Inside the band, or too noisy to have one: no direction."""
        return self.kind in (VerdictKind.inconclusive, VerdictKind.too_noisy)


def ratio_verdict(wid: str, ratio: float | None, noise: dict[str, float],
                  reps: int | None = None) -> Verdict:
    """Whether a ratio clears the noise floor, or is indistinguishable from 1.

    Two engines, so the spreads add: a 3σ threshold on the ratio is
    `3 · √2 · rsd` (`regression.noise_band(rsd, arms=2)`, the one definition
    of the threshold), where `rsd` combines both arms' folded floors
    (`regression.floor_for`). The side of the band is `compare.band_side`,
    symmetric in log space, the rule the README tables use: `abs(ratio - 1)`
    called 0.81x inconclusive at band 0.21 while the README printed it as a
    result, and dropped Qdrant leads from the summary's loss list.

    A ratio inside that band is not a small difference, it is *no measured
    difference*, and the entire point of having a floor is that the table says
    so instead of leaving a reader to treat 1.05x as a result.
    """
    if ratio is None:
        return Verdict("", VerdictKind.none)
    if wid not in noise:
        # Silence here reads as "judged and fine": W4 carried "clears the ±19%
        # noise floor" while W10-ef32 carried a bare 2.11x, and nothing told a
        # reader that the second had never been measured for spread at all.
        # `noise.json` does not cover every row, and the count moves as
        # rows are added; `noise_provenance` reports the coverage of
        # *these* rows rather than a number frozen in a comment.
        return Verdict("no noise floor measured for this row", VerdictKind.no_floor)
    band = noise_band(noise[wid], arms=2)
    # `noise_band` returns `max(3*sqrt(2)*rsd, MIN_EFFECT)`, so on a quiet row
    # the number printed is the policy minimum and not this host's measured
    # spread. Calling both of them "the noise floor" told a reader that 2% had
    # been measured here; it is the smallest effect this project will report,
    # and the measured spread is usually well under it.
    measured = SIGMA * (2 ** 0.5) * noise[wid]
    what = ("minimum reportable effect" if band > measured + 1e-12
            else "measured noise floor")
    if compare_ratio.band_side(ratio, band) != 0:
        return Verdict(f"clears the ±{band * 100:.0f}% {what}", VerdictKind.clears, band)
    # A band this wide is not a verdict, it is an admission.
    #
    # "within the ±64% band: no measured difference, not a small one" is the
    # right sentence for ±5% and a false comfort at ±64%: nothing this row
    # could plausibly have measured would have cleared it, so the row did not
    # discriminate between "identical" and "one engine twice the other". The
    # sift1m run printed exactly that, from a three-sample rsd where
    # Qdrant's W3 read 1,368, 2,063 and 1,580 — one unlucky pass, and an rsd
    # estimated from three points is itself a very noisy number.
    #
    # Past this width the honest report is that the row needs more passes.
    if band >= UNDISCRIMINATING_BAND:
        return Verdict(f"too noisy to judge: ±{band * 100:.0f}% over {reps or '?'} passes, "
                       f"wider than any difference this row could show; needs more passes",
                       VerdictKind.too_noisy, band)
    return Verdict(f"inconclusive: within the ±{band * 100:.0f}% {what}",
                   VerdictKind.inconclusive, band)

"""The bfb command line a row runs, its warm-up, its `-n` scaling, and the
offered rate an open-loop row is given from the measured saturation.

Moved out of `workloads.py`, which re-exports every name here.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
from pathlib import Path

from context import CTX
from qdrant_config import (
    W15_COLLECTION,
    W16_COLLECTION,
    search_config,
    tests_search_config,
    tests_upload_config,
    text_search_config,
    text_upload_config,
)
from tables_features import feature_scroll_config, feature_search_config, feature_upload_config

from row_schema import Status
from workload_types import DatasetOperation, FeatureOperation, FeatureSpec, TextSpec, Workload


def _placement_of(args: list) -> tuple[str | None, list[str]]:
    """`--memory-vectors`'s value and the args without it. bfb's config
    subcommands take no such flag: the placement moves into the upload
    config, and a search creates nothing."""
    out = [str(a) for a in args]
    if "--memory-vectors" not in out:
        return None, out
    i = out.index("--memory-vectors")
    return out[i + 1], out[:i] + out[i + 2:]


def command_for(w: Workload, uri: str, results: Path, common: list[str]) -> list[str]:
    """The bfb invocation for one row.

    A row with `query_collection` goes through `bfb search --file`, whose
    queries come from the dataset; everything else keeps the flag-driven path.
    The generated config is written into the result directory rather than a
    temporary file, so what a run measured is recoverable from what it left
    behind.

    The global flags still apply on the subcommand path: `--search-limit`,
    `--search-hnsw-ef`, `--quantization-*`, `-n`, `-p`, `-t`, `-c`, `--rps` and
    `--json` are all read from `Args` by the config processor.
    """
    base = [str(CTX.BFB), *common, "--uri", uri, "--json", str(results / f"{w.id}.json")]
    if w.spec is not None:
        memory, args = _placement_of(w.args)
        match w.spec:
            case TextSpec(kind=kind) as text:
                body = (text_upload_config(W15_COLLECTION, memory) if kind == DatasetOperation.upload
                        else text_search_config(W15_COLLECTION, text))
            case DatasetOperation() as kind:
                body = (tests_upload_config(W16_COLLECTION, memory) if kind == DatasetOperation.upload
                        else tests_search_config(W16_COLLECTION))
            case FeatureSpec(kind=FeatureOperation.delete) as spec:
                return [*base, "--collection-name", spec.collection, "--skip-create", "--skip-upload", *args]
            case FeatureSpec(kind=kind) as spec:
                match kind:
                    case FeatureOperation.upload:
                        body = feature_upload_config(spec, memory)
                    case FeatureOperation.scroll:
                        body = feature_scroll_config(spec)
                    case FeatureOperation.search:
                        body = feature_search_config(spec)
                    case _:
                        raise ValueError(f"Unknown operation {kind}")
            case _:
                raise ValueError(f"Unknown workload {w.id}")
        cfg = results / f"{w.id}.{kind}.yaml"
        cfg.write_text(body)
        return [*base, kind, "--file", str(cfg), *args]
    if w.query_collection is None:
        return base + w.args
    cfg = results / f"{w.id}.search.yaml"
    cfg.write_text(search_config(w.query_collection, w.query_strategy,
                                 w.keyword_filter))
    # `--collection-name`, `--search` and `--skip-setup` are the flag path's
    # spelling; the subcommand takes the collection from the config and does
    # not create anything.
    passthrough = []
    skip_next = False
    for _i, a in enumerate(w.args):
        if skip_next:
            skip_next = False
            continue
        if a == "--collection-name":
            skip_next = True
            continue
        if a in ("--search", "--skip-setup"):
            continue
        passthrough.append(a)
    return [*base, "search", "--file", str(cfg), *passthrough]


def warmup_command(cmd: list[str], results: Path, wid: str) -> list[str] | None:
    """The same bfb invocation at `WARMUP_N` queries, writing beside the row.

    None where there is nothing to warm up: a row without `-n` (an upload) is
    not searched twice, since creating its collection twice is not a warm-up.
    The JSON goes to `<id>.warmup.json`, never to the row's own path: a
    measured pass that then failed to write would otherwise leave the warm-up's
    file to be read as the measurement.
    """
    if "-n" not in cmd:
        return None
    out = list(cmd)
    i = out.index("-n")
    try:
        out[i + 1] = str(min(int(out[i + 1]), CTX.WARMUP_N))
    except (IndexError, ValueError):
        return None
    if "--json" in out:
        out[out.index("--json") + 1] = str(results / f"{wid}.warmup.json")
    return out


def scale_n(args: list[str], factor: int) -> list[str]:
    """`-n` multiplied, for `--min-duration`: a row that finishes in under
    `MIN_ROW_S` is measuring bfb's ramp, and the fix is more queries."""
    if factor <= 1 or "-n" not in args:
        return list(args)
    out = list(args)
    i = out.index("-n")
    with contextlib.suppress(IndexError, ValueError):
        out[i + 1] = str(int(out[i + 1]) * factor)
    return out


#: The row whose measured throughput the open-loop arms are a fraction of.
SATURATION_ROW = "W4"


#: The highest rate bfb, at the pinned commit on four client cores, will
#: actually send. Measured rather than extrapolated: 29,734 delivered of 30,000
#: offered, against a server saturating at 32,900; above that the generator's
#: ceiling and the server's could not be told apart here.
#:
#: Was 4,000 until findings 33, which was the reaping bug measuring itself
#: (delivery decayed with load: 99% at 2,000/s, 77% at 20,000). §4's fractions
#: are of what the *engine* can serve, so capping here keeps the offered rate a
#: rate that was offered.
GENERATOR_CEILING_QPS = 30000.0


def with_placement(w: Workload, placement: str | None) -> Workload:
    """`w` with `--memory-vectors <placement>` where the row creates a collection.

    The two engines' defaults differ — strawmANN `pinned`, Qdrant `cached` — so an
    unconfigured run compares two residencies. Qdrant does not report a placement
    unless asked, so the refusal read "not captured for qdrant", which looks like
    a harness oversight rather than the real state. Asking it for `cached` changes
    nothing it does and makes it say so.

    Provenance, not configuration, and so deliberately absent from the harness
    stamp. Only the collection-creating rows: `--memory-vectors` is creation-time
    and a search row runs with `--skip-setup`.
    """
    if not placement or "--skip-setup" in w.args:
        return w
    return dataclasses.replace(w, args=[*w.args, "--memory-vectors", placement])


def saturation_qps(done: list, label_dir: Path) -> float | None:
    """The saturating row's measured qps, from this session or the last one.

    This session first: a `--only W4,W4-sat50` run measures W4 and the arm
    against *that* number, which is the point of "measured saturation". A
    previous `rows.json` second, so `--only W4-sat50` on its own resolves
    rather than refusing — but only from a row that actually succeeded, since
    a fraction of a failed row's qps is a fraction of nothing.

    None when neither has it. The caller refuses the row; it does not invent a
    rate, because a rate nobody measured is exactly the constant this change
    removed.
    """
    for r in done:
        if getattr(r, "id", None) == SATURATION_ROW and r.status == Status.ok and r.qps:
            return float(r.qps)
    path = label_dir / "rows.json"
    if path.exists():
        try:
            for r in json.loads(path.read_text()):
                if r.get("id") == SATURATION_ROW and r.get("status") == Status.ok and r.get("qps"):
                    return float(r["qps"])
        except (OSError, json.JSONDecodeError):
            pass
    return None


def resolve_rps(w: Workload, sat: float | None) -> tuple[Workload, int | None]:
    """`w` with its `--rps` filled in from `sat`, and the rate chosen.

    A row with no fraction passes through untouched. A row with one and no
    saturation to scale comes back with `None` for the rate, and the caller
    files it as a failure naming the missing row rather than running it at
    whatever bfb defaults to.
    """
    if w.rps_fraction is None:
        return w, None
    if not sat:
        return w, None
    # The *reference* is capped, not the resulting rate. Capping the rate
    # collapsed all three arms onto the ceiling — 50%, 70% and 90% of 22,995
    # all became 4,000 — which is one arm wearing three names. Capping the
    # reference keeps three distinct rates inside the range the generator has
    # been measured to deliver, which is what the fractions are for: a load
    # ladder, not a single point.
    rate = max(1, round(min(sat, GENERATOR_CEILING_QPS) * w.rps_fraction))
    return dataclasses.replace(w, args=[*w.args, "--rps", str(rate)]), rate

"""The harness side of §8: the build identity the differ hashes and the
differ's command line for a vector or a text corpus.

Split out of `fullrun.py`, which keeps `main` and re-exports these.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from run_common import CONF, QDRANT_IMAGE, RESULTS

import paths
import provenance
import results


def qdrant_target(binary: Path | None) -> str:
    """What the header line says this run is about to measure.

    `QDRANT_IMAGE` was printed unconditionally, so every `--qdrant-binary` run
    (which is every `--perf` run) announced `qdrant/qdrant:v1.19.0` and then
    measured a native build reporting 1.19.1-dev. `run.json` and the report had it
    right all along; the wrong one was the single line a reader watches while the
    hours pass.

    The version cannot be printed here (it comes from the server, which has not
    started), so this names the path that was pinned and says where the version
    will come from.
    """
    if binary is not None:
        return f"{binary} (native; version read from the server at startup)"
    return f"{QDRANT_IMAGE} (container, pinned by digest)"


def build_identity(qdrant_version: str | None, server_log: Path | None = None) -> dict:
    """What §8 binds a perf row to: "the same build, on the same data".

    The differ reads these from the environment and defaults them to
    `"unknown"`/`"unpinned"`. Nothing set them, so every conformance hash
    identified its dataset and its outcomes but not the builds that produced
    them, which is the first half of §8's sentence. The ISA build is what the
    server in `server_log` says it is, as for a perf row.
    """
    env = dict(os.environ)
    commit = provenance.git_head(None, short=12, timeout=30) or "unknown"
    if provenance.tree_dirty():
        # A dirty tree is a different build and must hash differently, or two
        # runs from one commit with different working trees collide.
        # `provenance.tree_dirty` rather than a second `git status`: this asked
        # over the whole tree while the perf rows asked over the build inputs,
        # so §8 once refused a whole dataset over a disagreement about
        # README.md.
        commit = f"{commit}-dirty"
    env["STRAWMANN_COMMIT"] = commit
    env["STRAWMANN_ISA_BUILD"] = (os.environ.get("STRAWMANN_ISA_BUILD")
                                  or provenance.isa_build(server_log=server_log) or "native")
    if qdrant_version:
        env["QDRANT_VERSION"] = qdrant_version
    return env


def conformance_qdrant(version: str | None, binary: Path | None) -> str | None:
    """The Qdrant the differ is told it tested, spelled as the perf rows spell
    it (`results.qdrant_identity`): a native binary's sha256 is what run.json
    records, cut to the same 16 digits."""
    sha = provenance.file_digest(binary) if binary else None
    return results.qdrant_identity({"version": version,
                                    "binary_sha256": sha[:16] if sha else None})


def vector_differ_argv(dataset: str, strawmann_uri: str, qdrant_uri: str,
                       out: Path) -> list[str]:
    # Read here rather than at import, so `--data-dir` reaches the differ too.
    base, queries, gt = paths.dataset(dataset)
    return paths.conformance_argv(
        "differ",
        "--strawmann", strawmann_uri,
        "--qdrant", qdrant_uri,
        "--base", str(base),
        "--queries", str(queries),
        "--ground-truth", str(gt),
        "--metric", paths.metric(dataset),
        # Named, not inferred: the differ falls back to the base file's stem,
        # and `base.fbin` is the stem of two different corpora.
        "--dataset", dataset,
        "--json", str(out),
    )


def text_differ_argv(dataset: str, strawmann_uri: str, qdrant_uri: str,
                     out: Path) -> list[str]:
    """The text differ over the corpus W15 measured, under its tokenizer and
    BM25's defaults; its T1 for strawmANN licenses the W15 rows."""
    tc = paths.text_dataset(dataset)
    return paths.conformance_argv(
        "text-differ",
        "--strawmann", strawmann_uri, "--qdrant", qdrant_uri,
        "--corpus", str(tc.corpus), "--queries", str(tc.queries),
        *paths.text_tokenizer_flags(dataset),
        *(["--qrels", str(tc.qrels)] if tc.qrels else []),
        "--dataset", dataset, "--json", str(out))


def written_at(path: Path) -> int | None:
    """When `path` was last written, `None` while it does not exist."""
    return path.stat().st_mtime_ns if path.exists() else None


def run_conformance(dataset: str, strawmann_uri: str, qdrant_uri: str, labels: list[str],
                    client_cpus: str, env: dict) -> int:
    """§8's green row, without which the sink refuses every perf row.

    Both engines run at once here. That would be wrong for a throughput
    measurement and is fine for a correctness one: the differ compares answers,
    not speeds, and it is the only phase where the two are up together.
    """
    out = RESULTS / labels[0] / "conformance.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    argv = ["taskset", "-c", client_cpus,
            *(text_differ_argv(dataset, strawmann_uri, qdrant_uri, out)
              if paths.is_text(dataset)
              else vector_differ_argv(dataset, strawmann_uri, qdrant_uri, out))]
    print(f"  {' '.join(argv)}", flush=True)
    print(f"  build identity: strawmann={env.get('STRAWMANN_COMMIT')} "
          f"isa={env.get('STRAWMANN_ISA_BUILD')} qdrant={env.get('QDRANT_VERSION')}",
          flush=True)
    before = written_at(out)
    r = subprocess.run(argv, cwd=CONF, env=env)
    if written_at(out) != before:
        # The same row speaks for both arms: it is one comparison of one pair
        # of builds, and copying it is how the sink finds it under either label.
        # Asked of the file and not of the exit code: `text-differ` exits 1 on
        # a failed licence with its row written, and `differ` exits 0, so a
        # failed text run left the other label with no row or an older run's.
        for other in labels[1:]:
            dest = RESULTS / other / "conformance.json"
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(out.read_text())
    return r.returncode

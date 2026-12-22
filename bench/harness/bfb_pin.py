"""The bfb commit the harness is pinned to (§8.9), and the checks that refuse a
checkout or a binary off it.

Moved out of `workloads.py`, which re-exports every name here.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

from context import CTX

import provenance

#: Pinned per §8.9 alongside the Qdrant version, recorded in every run, and
#: enforced: `check_bfb_pin` refuses a run whose checkout is not this commit.
#:
#: The patch that first set this pin is findings 32 — `--rps` reaped at most one
#: completion per rate-limiter tick, so every open-loop row measured the
#: generator's drain backlog. It was the one-commit fork `6f216634` until that
#: merged upstream as qdrant/bfb#172 (`0c1aafee`), and the fix is still in
#: everything since.
#:
#: Moved forward to `fc6632e5` on 2026-09-08, three commits on: #173, #174 and
#: #176, which add a serverless multi-collection benchmark mode. Advanced
#: rather than reverted because the whole of it is *additive* — `src/serverless/`
#: is new files and a new subcommand — and because the six shared files it
#: touches do not change the single-collection path §4's rows measure:
#:
#:   * `processor.rs` gains `request_count` / `request_size`, whose default
#:     implementations are the `total_items.div_ceil(get_batch_size())` and
#:     `get_batch_size()` that `stats.rs` used to inline. Same arithmetic, so
#:     the default processor's batch count and progress accounting are
#:     unchanged.
#:   * `client.rs` makes `retry_with_clients` generic over the client type so
#:     the serverless client can share one retry policy. Same policy.
#:   * `args/mod.rs` adds the `serverless` subcommand and widens
#:     `parse_number`'s visibility.
#:
#: Verified by reading the diff rather than assumed from the titles: "KeywordIndex
#: builder" in #176 is the serverless collections module, not the field index
#: W12 depends on, which bfb still builds the same way.
#:
#: Moved forward to `29240511` on 2026-10-02, seven commits on: #177 to #183,
#: multivector and hybrid (prefetch, fusion) queries, `--acorn`, and a
#: serverless fix. Advanced for the same reason: none of it changes a request
#: §4's rows send, which are dense, file-sourced, unfused and without prefetch:
#:
#:   * `search/from_config.rs`, the path every dataset-sourced row takes
#:     (`search --file`), moves the search params into `search_params()`
#:     unchanged and builds the dense query through `DenseQuery::Single`'s
#:     `into_vector_input`, which is the same `VectorInput::new_dense`.
#:     Prefetch and fusion are taken only when a config asks for them.
#:   * `--acorn` and `--acorn-max-selectivity` default off and are read only
#:     there; with the flag off the request carries no ACORN params.
#:   * `generators/queries.rs` keeps `FromStart` at `req_id % n` and
#:     `RandomSample` per element, so W5's batch reasoning (`search_config`)
#:     still holds; filter generation is untouched.
#:   * `search/from_args.rs` builds the same dense `VectorInput` earlier.
#:   * `Cargo.lock` moves `qdrant-client` 1.16.1-dev from rust-client
#:     `31b5f12` to `18002ab`, whose one commit (#297) is serverless only.
#:
#: A pin move is still a change of instrument. Rows measured under `fc6632e5`
#: and rows measured under this one carry different `bfb_pin` stamps, and
#: `compare.py` reads that stamp — which is the mechanism working, not a
#: problem to route around.
#: Moved forward to `caaeeef` on 2026-10-07, one commit on: #185, the `kind:
#: text` request (BM25 over a text index) and `scoring`/`lowercase`/`stopwords`/
#: `stemmer` on text payload fields, which W15 needs. Read for what it changes
#: in a request §4's other rows send:
#:
#:   * `search/from_config.rs` takes the query as one `MainQuery`, a vector or a
#:     text query, where it took a vector; a dense request still builds
#:     `Query::new_nearest` from the same `VectorInput`, with the same `using`.
#:     `--search-quality` and `--prefetch` are refused only with a text request.
#:   * `collection/from_config.rs` sends the new text index options only when a
#:     field sets them; no field of §4's other rows does.
#:   * `Cargo.lock` moves `qdrant-client` 1.16.1-dev from rust-client `18002ab`
#:     to `71143d8` (qdrant/rust-client#299): the proto regenerated from Qdrant
#:     dev, which adds fields and changes no field a dense request sets.
#: Moved forward to `22e5481` on 2026-10-12, one commit on: #186, which only
#: moves `Cargo.lock`'s `qdrant-client` from rust-client `71143d8` to `637cee6`
#: (qdrant/rust-client#301) and fixes the one test that read `TextQuery.k`.
#: qdrant#11012 nested `TextQuery`'s `k` and `b` in `scoring.bm25` and reserved
#: their old fields 2 and 3, which a current Qdrant drops, so under `caaeeef`
#: every W15 ladder row would have run Qdrant at 1.2 / 0.75. The builder bfb
#: calls kept its signatures, so no request code changed, and the rest of the
#: regenerated proto adds only `Datatype.Turbo16`, which no row sends.
#: Moved forward to `96fd5f0` on 2026-10-12, two commits on: #187 updates the
#: Rust dependencies and #188 adds a Dependabot config. Read in `Cargo.lock`:
#: `qdrant-client` stays at rust-client `637cee6`, and `tonic`, `prost` and
#: `rand_core` are unchanged, so no request a row sends is encoded differently.
#: The client's transport moves (`tokio` 1.52.3 to 1.53.2, `h2` 0.4.13 to
#: 0.4.20, `hyper` 1.9.0 to 1.12.0), which can shift client-side overhead, and
#: `parquet` 59 to 60 reads dataset files only. `self_update.rs` formats a
#: digest for `sha2` 0.11. A different instrument all the same, which the
#: `bfb_pin` stamp records.
#: Moved forward to `d2a6b6c` on 2026-10-13, one commit on: #189 moves
#: `Cargo.lock`'s `qdrant-client` to rust-client `0309260` (#302), whose only
#: change is qdrant#11112 renumbering `TextQuery`'s `scoring` oneof from 4 to
#: 2. A Qdrant before 1cb0f1800 holds field 2 reserved and drops it, so this
#: pin needs a BM25 Qdrant at or after that commit, or the k1/b ladder runs at
#: the defaults with no error, as under qdrant#11012. No other request moves.
#: Moved forward to `1498125` on 2026-11-13, two commits on: #193 sends a
#: dataset condition's `match` string as a keyword match (qdrant-client's
#: `From<String>` made one with whitespace a full-text match), and adds
#: `match_any` and `match_text`; #190 adds an example. `Cargo.lock` is
#: unchanged, so the client, its codec and every request a row sends outside
#: `src/dataset/conditions.rs` (W16's conditions) are the same bytes. It flips
#: `paths.BFB_SENDS_KEYWORD_MATCH`, which puts h-and-m's W16 rows in its table.
#: Moved on 2026-12-12 to `4a5ae54`, the head of qdrant/bfb#198 (`mmr` and
#: `formula` on dense requests) stacked on #197 (`--delete`), both drafts, so
#: W23 and W25 can run before they merge. Their base is dev at 8cbc479, three
#: commits past 1498125: #194's text prefetch stages, #195's dataset text
#: pairing and #196's nDCG. `Cargo.lock` is unchanged and none of the five
#: touches a request an older row sends.
BFB_PIN = ("qdrant/bfb#198 @ 4a5ae54 (mmr and formula, stacked on #197's --delete, "
           "off dev 8cbc479: #194-#196 on top of #193's keyword match strings, "
           "#189's TextQuery oneof at field 2 for qdrant#11112, #187's dependency "
           "update, #185's text requests and #172, findings 32's --rps reaping fix)")


#: What to fetch for the pinned commit. A draft's head is on no branch of
#: qdrant/bfb, so fetching `dev` does not bring it; back to `dev` when it merges.
BFB_REF = "pull/198/head"


#: The short hash inside `BFB_PIN`, which is what the checkout is checked
#: against. Written once, parsed once, rather than repeated.
BFB_COMMIT = "4a5ae54"


BFB_CLIENT = "qdrant-client 1.16.1-dev (git dev branch)"


HARNESS_CLIENT = "qdrant-client git 0309260 (dev, qdrant/rust-client#302 merged, 1.16.1-dev line)"


def stale_bfb_binary(repo: Path) -> str | None:
    """Why this binary cannot have been built from the pinned commit, or None.

    The checkout being right is not the binary being right, and moving the pin is
    when the two come apart: `git checkout` was instant and
    `cargo build` was not, so for several minutes `check_bfb_pin` passed against a
    binary five days older than the commit it vouched for.

    One-way and therefore cheap: older than the commit definitely did not come
    from it, newer only might have. Nothing here rebuilds anything. Silent when
    either timestamp is unavailable — the absence of a check is not a verdict.
    """
    if not CTX.BFB.exists():
        return None
    r = subprocess.run(["git", "-C", str(repo), "show", "-s", "--format=%ct",
                        BFB_COMMIT], capture_output=True, text=True)
    if r.returncode != 0 or not r.stdout.strip().isdigit():
        return None
    committed = int(r.stdout.strip())
    built = CTX.BFB.stat().st_mtime
    if built >= committed:
        return None
    why = (f"bfb at {CTX.BFB} was built {time.strftime('%Y-%m-%d %H:%M', time.localtime(built))}, "
           f"before {BFB_COMMIT} was committed "
           f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(committed))}.\n"
           f"  The checkout is pinned but the binary is not built from it, so "
           f"every row would be stamped with code that did not produce it.\n"
           f"  `cargo build --release --manifest-path {repo}/Cargo.toml`\n"
           f"  (or BFB_PIN_LAX=1 to measure with this one anyway)")
    if os.environ.get("BFB_PIN_LAX"):
        print(f"!! {why}", file=sys.stderr)
        return None
    return why


def check_bfb_pin() -> str | None:
    """Why this bfb checkout may not produce a published row, or None.

    §9 pins the toolchain because "a benchmark that silently changes its load
    generator is not a benchmark", and nothing enforced that for the one tool
    that generates every number: `BFB_PIN` was a string in this file and the
    binary was whatever had last been built next door. The two disagreeing is
    not a caveat — the stamp in `run.json` would name a commit that did not
    produce the row.

    Skipped when the checkout cannot be found or is not a git tree (a released
    tarball, CI): silence there is the absence of a check, and the run stamps
    what it was told. `BFB_PIN_LAX=1` downgrades a mismatch to a warning, for
    bisecting the generator itself.
    """
    repo = CTX.BFB.parent.parent.parent if CTX.BFB.parent.name == "release" else CTX.BFB.parent
    if not (repo / ".git").exists():
        return None
    head = provenance.git_head(repo)
    if head is None:
        return None
    if head.startswith(BFB_COMMIT):
        return stale_bfb_binary(repo)
    why = (f"bfb at {repo} is {head[:8]}, and this harness is pinned to "
           f"{BFB_PIN}.\n  Every row would be stamped with a commit that did not "
           f"produce it.\n  `git -C {repo} fetch origin {BFB_REF} && git -C {repo} "
           f"checkout {BFB_COMMIT} && cargo build --release --manifest-path "
           f"{repo}/Cargo.toml`\n  (or BFB_PIN_LAX=1 to measure with this one anyway)")
    if os.environ.get("BFB_PIN_LAX"):
        print(f"!! {why}", file=sys.stderr)
        return None
    return why

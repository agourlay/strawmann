#!/usr/bin/env python3
"""Where this project is allowed to put things, in one place.

Six files each carried their own `Path.home() / ".cache/strawmann/datasets"`,
none honouring `XDG_CACHE_HOME`, and a docstring recommending
`--storage ~/qdrant_storage`, which is how 1.6 GB ended up loose in a home
directory. Everything written outside the checkout now lives under one root:

    $STRAWMANN_CACHE                  default ${XDG_CACHE_HOME:-~/.cache}/strawmann
      datasets/                       $STRAWMANN_DATA
      qdrant-storage/                 $QDRANT_STORAGE

Each level stays individually overridable, because a 16 GB dataset directory is
the one thing a user may reasonably want on another disk. Results stay in the
checkout (`bench/results/`, gitignored): they belong to the tree that produced
them, not to the user's cache.

## Where a root comes from

Four sources, highest first, so a lasting choice is written once and still
overridable for one run:

| source | scope |
|---|---|
| `--data-dir` | this run |
| `$STRAWMANN_DATA`, `$STRAWMANN_CACHE`, `$QDRANT_STORAGE` | this shell |
| `$XDG_CONFIG_HOME/strawmann/config.toml`, a `[paths]` table | this user |
| the layout above | always |

`SOURCES` records which of the four each root came from, because a default and
an inherited variable produce identical output and are not the same thing to
debug (`scripts/doctor.py` reports it). A malformed config file is an error,
not a shrug: a typo in the file that says where 16 GB lives would otherwise
look exactly like "nothing is fetched".

## Overriding for one run

`use_data_dir` **also exports `$STRAWMANN_DATA`**, so the directory is chosen
once at the outermost tool and every spawned tool (`workloads.py`,
`recall.py`, bfb, the conformance binary) agrees without being told again.
That export is also what lets a directory be shared with bfb or
vector-db-benchmark, which use the same `<root>/<dataset>/...` layout.

Because the override lands after import, a dataset path must be read from
`paths.DATA` at use, not copied into a module constant at import time.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import NamedTuple

from path_config import CONFIG_KEYS as CONFIG_KEYS
from path_config import read_config, resolve_root


def _env_path(name: str, default: Path) -> Path:
    v = os.environ.get(name)
    return Path(v).expanduser() if v else default


def checkout_root() -> Path:
    """The checkout whose `bench/results` and `conformance` are read and
    written: this one, or `$STRAWMANN_ROOT`'s (the tests, and an arm's child).

    A function because each module binds its own `ROOT` at import, and the
    tests move the variable and reload them.
    """
    return Path(os.environ.get("STRAWMANN_ROOT", Path(__file__).resolve().parents[2]))


def conformance_argv(command: str, *args: str) -> list[str]:
    """`conformance`'s binary running `command`, from its directory: cargo
    rebuilds it when its source moved."""
    return ["cargo", "run", "--release", "--quiet", "--", command, *args]


#: `XDG_CACHE_HOME` first, as the spec says, and `~/.cache` only as its
#: documented fallback. Hardcoding the fallback is what made this unmovable.
XDG_CACHE = _env_path("XDG_CACHE_HOME", Path.home() / ".cache")
XDG_CONFIG = _env_path("XDG_CONFIG_HOME", Path.home() / ".config")

#: `$STRAWMANN_CONFIG` names another file, which is how the tests point this at
#: a temporary one without touching the user's.
CONFIG_FILE = _env_path("STRAWMANN_CONFIG", XDG_CONFIG / "strawmann" / "config.toml")

CONFIG = read_config(CONFIG_FILE)

#: Where each root came from, for `scripts/doctor.py`. Keyed as `CONFIG_KEYS`.
SOURCES: dict[str, str] = {}


def _root(key: str, env: str, default: Path) -> Path:
    """One root, resolved environment first and config file second."""
    path, SOURCES[key] = resolve_root(key, env, default, CONFIG, os.environ, CONFIG_FILE)
    return path


CACHE = _root("cache", "STRAWMANN_CACHE", XDG_CACHE / "strawmann")
DATA = _root("datasets", "STRAWMANN_DATA", CACHE / "datasets")
QDRANT_STORAGE = _root("qdrant_storage", "QDRANT_STORAGE", CACHE / "qdrant-storage")
#: Where strawmANN maps `cached`/`cold` arenas from. Needed because §7.4's
#: comparison is run at one residency for both engines and the only residency
#: both can serve is a file-backed one: Qdrant refuses `pinned` for dense
#: vectors outright. Its own store, not Qdrant's, so the two engines' disk
#: counters describe their own files.
STRAWMANN_STORAGE = _root("strawmann_storage", "STRAWMANN_STORAGE",
                          CACHE / "strawmann-storage")


def validate_storage(data: Path, qdrant: Path, strawmann: Path) -> None:
    """Keep both stores separate from each other and the source data."""
    roots = [data.resolve(), qdrant.resolve(), strawmann.resolve()]
    for i, root in enumerate(roots):
        for other in roots[:i]:
            if root.is_relative_to(other) or other.is_relative_to(root):
                raise SystemExit(f"dataset and storage directories overlap: {root} and {other}")


validate_storage(DATA, QDRANT_STORAGE, STRAWMANN_STORAGE)


#: The cores the engine and the load generator get when a driver is not told:
#: this host's measured split, one definition for every driver that defaults
#: them (it was written out in six places). `$SERVER_CPUS` and `$CLIENT_CPUS`
#: override, read at the call so a night unit's `--setenv` reaches them.
DEFAULT_SERVER_CPUS = "4-11"
DEFAULT_CLIENT_CPUS = "0-3"


def server_cpus() -> str:
    return os.environ.get("SERVER_CPUS") or DEFAULT_SERVER_CPUS


def client_cpus() -> str:
    return os.environ.get("CLIENT_CPUS") or DEFAULT_CLIENT_CPUS


def use_data_dir(path: str | Path | None) -> Path:
    """Adopt `path` as the dataset root for this process *and its children*.

    `None` changes nothing, so a caller can hand it `args.data_dir` unguarded.

    Exporting `$STRAWMANN_DATA` is the point: the directory is chosen at the
    outermost tool and inherited by every subprocess below it, including ones
    that are not ours. Rebinding the module global is the other half, and it
    only reaches code that reads `paths.DATA` at call time.
    """
    global DATA
    if path is None:
        return DATA
    if not str(path).strip():
        raise SystemExit("--data-dir cannot be empty")
    candidate = Path(path).expanduser()
    validate_storage(candidate, QDRANT_STORAGE, STRAWMANN_STORAGE)
    DATA = candidate
    SOURCES["datasets"] = "--data-dir"
    os.environ["STRAWMANN_DATA"] = str(DATA)
    return DATA


def add_data_argument(ap: argparse.ArgumentParser) -> None:
    """`--data-dir`, spelled the same way by every tool that reads a dataset."""
    ap.add_argument("--data-dir", metavar="DIR", default=None,
                    help=f"dataset root to read and write (default {DATA}); "
                         f"exported as $STRAWMANN_DATA so every tool this one "
                         f"spawns reads the same directory")


#: The converted corpus of every dataset a benchmark row can read, relative to
#: that dataset's own directory.
#:
#: Written down rather than derived: the fetcher's output is not this. SIFT1M's
#: fvecs went through `convert-vecs` and dbpedia's parquet shards through
#: `convert-parquet`, on different days, and the two tools were told different
#: output names. Guessing one convention would report "missing file" for a
#: dataset that is fully fetched and converted, which reads as a fetch problem
#: and is not one.
#:
#: A dataset is in here when its corpus exists in a form a row can open, which
#: for the `tar` entries in `datasets.json` means `convert-npy` has been run
#: over the extracted bundle. Their `tests.jsonl` ships neighbours computed
#: *under each query's filter*, which is not §4.3's unfiltered ground truth, so
#: a bundle entry is in here once the fp64 `oracle` has also been run over the
#: converted files. `laion-small-clip` and `h-and-m-2048-angular-filters`
#: have been, since 2026-09-27. h-and-m's bundle extracts to
#: `h-and-m-2048-angular/hnm` (the descriptor's `extract.dir`), and its fbin
#: sits under the dataset's own name like every other entry's.
_CORPUS = {
    "sift1m": ("sift1m.fbin", "sift1m_query.fbin"),
    "dbpedia-openai-1m": ("base.fbin", "queries.fbin"),
    "dbpedia-openai-100K-1536-angular": ("base.fbin", "queries.fbin"),
    "laion-small-clip": ("base.fbin", "queries.fbin"),
    "h-and-m-2048-angular-filters": ("base.fbin", "queries.fbin"),
    "industrial-title-granite-768": ("base.fbin", "queries.fbin"),
}

#: `datasets.json`, for the dimension and the metric. Read from the descriptor
#: rather than restated, so a dataset is defined in exactly one file.
_DESCRIPTOR = Path(__file__).resolve().parents[2] / "conformance/datasets/datasets.json"


def _entry(name: str) -> dict:
    try:
        doc = json.loads(_DESCRIPTOR.read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise SystemExit(f"cannot read {_DESCRIPTOR}: {e}") from e
    for d in doc:
        if d["name"] == name:
            return d
    raise SystemExit(f"{name}: not in {_DESCRIPTOR}")


#: The descriptor formats that are text corpora for W15, BM25 over a text index
#: (decisions.md, 2026-10-07), rather than vector corpora: the BEIR sets. Their
#: files are `datasets.py`'s `text/` and `bfb/`.
TEXT_FORMATS = frozenset({"beir"})

#: A text point's vector: a placeholder both engines hold and the text query
#: never reads (`datasets.TEXT_PLACEHOLDER`, conformance's `engine.rs`). Neither
#: engine requires one; it stays because it is what the published W15 uploads
#: sent.
TEXT_PLACEHOLDER_DIM = 4
TEXT_PLACEHOLDER_METRIC = "dot"


def text_names() -> list[str]:
    try:
        doc = json.loads(_DESCRIPTOR.read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise SystemExit(f"cannot read {_DESCRIPTOR}: {e}") from e
    return sorted(d["name"] for d in doc if d.get("format") in TEXT_FORMATS)


def is_text(name: str) -> bool:
    """Whether `name` is a text corpus, measured by W15 alone."""
    return name in text_names()


def runnable() -> list[str]:
    """Datasets a benchmark row can read, whether or not they are on this disk.

    The choice list for `--dataset`. Presence is a separate question and a
    separate error: "not a dataset this harness can run" and "that dataset is
    not converted yet" send the reader to different places. Text corpora run
    W15's rows and no others.
    """
    return sorted([*_CORPUS, *text_names()])


def metric(name: str) -> str:
    """The distance `name`'s ground truth was computed under.

    The descriptor's, always. A collection created under one metric and scored
    against ground truth computed under another is the exact failure the
    `METRIC` note in `workloads.py` records, and it survived review once
    because the recall it produced still looked plausible. A text corpus has
    none: its placeholder vectors are compared by dot product, which no row
    reads.
    """
    if is_text(name):
        return TEXT_PLACEHOLDER_METRIC
    return _entry(name)["distance"]


def dim(name: str) -> int:
    """`name`'s vector width, for the `-d` every upload row sends."""
    if is_text(name):
        return TEXT_PLACEHOLDER_DIM
    return _entry(name)["vector_size"]


def n_queries(name: str) -> int:
    """How many held-out queries `name` ships, from the descriptor.

    The ceiling on a recall sweep. Asking for more than this silently measures
    fewer, and the recall a sweep reports is a proportion whose confidence
    interval is set by exactly this number.
    """
    return int(_entry(name)["n_queries"])


class Corpus(NamedTuple):
    """The three files a dataset is, by name rather than by position.

    A `NamedTuple` because these are three `Path`s of one type returned in a
    fixed order, unpacked by convention at every call site and indexed `[0]` at
    one. Transposing two is silent, and the wrong one of these is not a crash:
    scoring against `queries` as if it were `base`, or against another
    dataset's ground truth, produces a plausible recall number, which is the
    class of mistake this project has made most often.

    Still a tuple, so `base, queries, gt = paths.dataset(x)` and `[0]` keep
    working exactly as they did.
    """

    base: Path
    queries: Path
    ground_truth: Path


def dataset(name: str) -> Corpus:
    """`name`'s converted base, its held-out queries, and its cached ground truth.

    Resolved on call, so `use_data_dir` reaches it. `recall.py`, `workloads.py`
    and `fullrun.py` all need the trio and each used to spell it out from its
    own copy of `DATA`, which is three places for one layout to be written down.
    """
    if name not in _CORPUS:
        raise SystemExit(f"{name}: no converted corpus; harness datasets are "
                         f"{', '.join(runnable())}")
    base, queries = _CORPUS[name]
    d = DATA / name
    return Corpus(base=d / base, queries=d / queries,
                  ground_truth=d / "gt" / f"{name}.{metric(name)}.k100.gt.json")


def missing_file_message(f: Path, name: str) -> str:
    """What `fullrun.py` and `recall.py` print when one of `name`'s files is absent.

    Names the conversion separately from the fetch: for every dataset but
    SIFT1M the missing file is the converted corpus or the fp64 ground truth,
    neither of which `fetch` produces. Sending the reader there costs a
    re-download and still leaves the file missing.
    """
    return (f"missing {f}\n"
            f"the archives come from: conformance/datasets/datasets.py fetch {name}\n"
            f"the fbin and the ground truth are made by the dataset's own "
            f"conversion (for dbpedia-openai-1m: bench/harness/headline.py, "
            f"for industrial-title-granite-768: bench/harness/industrial.py)")


class TextCorpus(NamedTuple):
    """A text corpus's files: `corpus.jsonl`, `queries.txt` and, when judged,
    `qrels.tsv` (the oracle's side), and the `bfb/` directory bfb uploads."""

    corpus: Path
    queries: Path
    qrels: Path | None
    bfb: Path


def text_tokenizer_flags(name: str) -> list[str]:
    """`name`'s text index options as the conformance binary's flags."""
    o = text_index(name)
    for k in ("stopwords", "stemmer"):
        if o.get(k) not in (None, "english"):
            raise SystemExit(f"{name}: {k} {o[k]!r}; the oracle has English only (decisions.md)")
    return ["--lowercase", str(o["lowercase"]).lower(),
            *(["--english-stopwords"] if o.get("stopwords") else []),
            *(["--english-stemmer"] if o.get("stemmer") else [])]


def text_dataset(name: str) -> TextCorpus:
    """`name`'s text files, resolved on call so `use_data_dir` reaches them."""
    if not is_text(name):
        raise SystemExit(f"{name}: not a text corpus; text corpora are {', '.join(text_names())}")
    d = DATA / name
    qrels = d / "text" / "qrels.tsv"
    return TextCorpus(d / "text" / "corpus.jsonl", d / "text" / "queries.txt",
                      qrels if qrels.exists() else None, d / "bfb")


def text_n(name: str) -> int:
    """How many documents `name` holds: its descriptor `n`, one point each."""
    return int(_entry(name)["n"])


def text_index(name: str) -> dict:
    """The tokenizer options `name`'s text index takes: lowercase always, and
    the descriptor's `text_index` (`stopwords`, `stemmer`) when it names them."""
    return {"lowercase": True, **(_entry(name).get("text_index") or {})}


class FilteredTests(NamedTuple):
    """A corpus whose `tests.jsonl` ships its own filtered queries (findings 55).

    `tar_dir` is the extracted vector-db-benchmark bundle (`vectors.npy`,
    `payloads.jsonl`, `tests.jsonl`) relative to the dataset root, which is
    how bfb's `type: dataset, format: tar` source names it. `fields` are the
    payload indexes W16 declares, as `(name, bfb type)`: the fields the tests'
    conditions read and nothing more, since an index nobody filters on is
    upload time both engines pay for no row. `k` is how many neighbours each
    test ships under its condition.
    """

    tar_dir: str
    fields: tuple[tuple[str, str], ...]
    k: int
    #: Whether bfb has to send the tests' `match` strings as keyword matches
    #: for the row to be the dataset's query (`BFB_SENDS_KEYWORD_MATCH`).
    needs_keyword_match: bool = False


#: Whether the pinned bfb sends a dataset condition's `match` string as a
#: keyword match. Before qdrant/bfb#193 it did not: qdrant-client's
#: `From<String> for MatchValue` made any value with whitespace a `text` match,
#: which strawmANN refuses (§1) and which Qdrant answers as a substring match on
#: a keyword field, not the dataset's question. 4,255 of h-and-m's 10,000 tests
#: carry such a value ("Light Orange"). True since the pin moved past #193
#: (`workloads.BFB_PIN`, 2026-11-13), which is what puts h-and-m's W16 rows in
#: its table. laion's conditions are float ranges and never needed it.
BFB_SENDS_KEYWORD_MATCH = True

#: The corpora W16 runs on, keyed as `_CORPUS`. The bundle directories are
#: `datasets.json`'s `extract.dir`, or its `bundle` where a converter of ours
#: made it (`industrial.py`). The fields are written down rather than read
#: from there: its `payload_schema` lists all 24 h-and-m fields where the tests
#: filter on ten.
#: Those ten are `filters.json`'s `name`s, the fields the query generator drew
#: its conditions from.
FILTERED_TESTS = {
    "laion-small-clip": FilteredTests(
        "laion-small-clip/laion-small-clip", (("similarity", "float"),), 10),
    "h-and-m-2048-angular-filters": FilteredTests(
        "h-and-m-2048-angular/hnm",
        tuple((f, "keyword") for f in (
            "index_group_name", "colour_group_name", "department_name",
            "garment_group_name", "graphical_appearance_name",
            "perceived_colour_master_name", "perceived_colour_value_name",
            "product_group_name", "product_type_name", "section_name")),
        25, needs_keyword_match=True),
    "industrial-title-granite-768": FilteredTests(
        "industrial-title-granite-768/bundle",
        tuple((f, "keyword") for f in ("category_1", "category_2", "material", "color")),
        10, needs_keyword_match=True),
}


def filtered_tests(name: str) -> FilteredTests | None:
    """`name`'s shipped filtered tests, when a W16 row can run them on the
    pinned bfb, else None: h-and-m is None until `BFB_SENDS_KEYWORD_MATCH`."""
    spec = FILTERED_TESTS.get(name)
    if spec is None or (spec.needs_keyword_match and not BFB_SENDS_KEYWORD_MATCH):
        return None
    return spec


def tests_dir(name: str) -> Path:
    """The extracted bundle bfb uploads from and searches, resolved on call
    so `use_data_dir` reaches it."""
    return DATA / FILTERED_TESTS[name].tar_dir


def tests_n(name: str) -> int:
    """Rows the bundle holds, its descriptor `n`: W16 uploads all of them,
    because a test's `closest_ids` may name any row of it."""
    return int(_entry(name)["n"])


def tests_files(name: str) -> list[Path]:
    """What W16 and its recall read, or [] for a corpus W16 does not run on."""
    if filtered_tests(name) is None:
        return []
    d = tests_dir(name)
    return [d / "vectors.npy", d / "payloads.jsonl", d / "tests.jsonl"]


def source(key: str) -> str:
    """Where `key`'s root came from, in words rather than as a path.

    `SOURCES` stores the config file by name so that two different files (a
    test's and the user's) stay distinguishable; every reader wants the short
    form, so it lives here rather than in each of them.
    """
    s = SOURCES.get(key, "default")
    return "config file" if s == str(CONFIG_FILE) else s


def describe() -> str:
    """The layout and where each part of it came from."""
    have = "present" if CONFIG_FILE.exists() else "not created"
    return (f"config         {CONFIG_FILE} ({have})\n"
            f"cache          {CACHE} ({source('cache')})\n"
            f"  datasets     {DATA} ({source('datasets')})\n"
            f"  qdrant       {QDRANT_STORAGE} ({source('qdrant_storage')})\n"
            f"  strawmann    {STRAWMANN_STORAGE} ({source('strawmann_storage')})")


if __name__ == "__main__":
    print(describe())

#!/usr/bin/env python3
"""Industrial and Scientific titles as a filtered bundle for W16.

The upstream bucket holds vectors, product details and *unfiltered* neighbours
(`datasets.json`, `industrial-title-granite-768`). W16 wants a
vector-db-benchmark bundle whose every query carries a condition and the
neighbours computed under it, so this makes one:

  1. `datasets.py verify` on the fetched files;
  2. `bundle/`: `vectors.npy`, `payloads.jsonl`, `tests.jsonl`, and
     `filters.jsonl`, which names each test's arm and match count;
  3. `conformance dataset-truth-check`, our Rust fp64 oracle against the
     neighbours step 2 computed in numpy;
  4. `base.fbin`, `queries.fbin` and the unfiltered k=100 truth, which the
     other rows of a full run read.

What this corpus adds is filters *correlated* with the query, so the tests are
five arms (`ARMS`). Four filter a query by its own product's value: at equal
selectivity (about 1%) a level 2 category admits most of the query's
neighbours and a material few. The fifth, `category_2_other`, asks for a
category from another branch of the tree, where the admitted points are far
from the query. The arms are interleaved, so any prefix of the file samples
all five.

Usage (under bench/.venv/bin/python; numpy comes with pandas):
    industrial.py [--data-dir DIR] [--bundle-only]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import headline

import paths

DATASET = "industrial-title-granite-768"

#: Neighbours each test ships, and the fewest points a condition may admit:
#: every truth is full depth.
K = 10


class Arm(NamedTuple):
    """One kind of condition: the payload field it matches, how many tests
    carry it, and whether the value is another product's."""

    field: str
    tests: int
    other: bool = False


#: 5,000 tests, which `FILTERED_QUERIES`' 50,000 is a multiple of, so every
#: test is sent equally often. `color` and `material` are bounded by how many
#: of the 2,000 queries state one that at least `K` documents share. Brand,
#: manufacturer and leaf category are left out: they admit too few points for
#: anything but an exact scan.
ARMS = {
    "category_1": Arm("category_1", 1250),
    "category_2": Arm("category_2", 1300),
    "category_2_other": Arm("category_2", 1300, other=True),
    "material": Arm("material", 750),
    "color": Arm("color", 400),
}


class Test(NamedTuple):
    arm: str
    field: str
    value: str
    query: int


def payload(details: dict) -> dict[str, str]:
    """The four keyword fields of one product; one it does not state is absent."""
    cats = details.get("categories") or []
    d = details.get("details") or {}
    # Level 0 is the root, "Industrial & Scientific", on nearly every product.
    fields = {"category_1": cats[1] if len(cats) > 1 else None,
              "category_2": cats[2] if len(cats) > 2 else None,
              "material": d.get("Material"), "color": d.get("Color")}
    return {k: v for k, v in fields.items() if isinstance(v, str) and v.strip()}


def _order(*key: str) -> str:
    return hashlib.sha1("\0".join(key).encode()).hexdigest()


def draw_tests(asins: list[str], queries: list[dict[str, str]],
               docs: list[dict[str, str]], arms: dict[str, Arm] | None = None,
               k: int = K) -> list[Test]:
    """Each arm's tests, interleaved, decided by hashes of the asins alone.

    An arm that cannot be filled is an error: a short one would change what
    the mix measures without a word.
    """
    arms = ARMS if arms is None else arms
    counts = {f: Counter(d[f] for d in docs if f in d) for f in {a.field for a in arms.values()}}
    out: list[tuple[str, Test]] = []
    for name, arm in arms.items():
        usable = sorted((q for q, p in enumerate(queries)
                         if counts[arm.field][p.get(arm.field)] >= k),
                        key=lambda q: _order(name, asins[q]))
        picked = []
        for i, q in enumerate(usable):
            if len(picked) == arm.tests:
                break
            value = queries[q][arm.field]
            if arm.other:
                # The next query's value from another top category, so this
                # arm's selectivities are drawn as the own-value arm's are.
                value = next((queries[o][arm.field] for o in usable[i + 1:] + usable[:i]
                              if queries[o].get("category_1") != queries[q].get("category_1")
                              and queries[o][arm.field] != value), None)
                if value is None:
                    continue
            picked.append(Test(name, arm.field, value, q))
        if len(picked) < arm.tests:
            raise SystemExit(f"{name}: {len(picked)} queries can carry it and it wants {arm.tests}")
        out += [(_order("mix", name, asins[t.query]), t) for t in picked]
    return [t for _, t in sorted(out)]


def unit(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def filtered_truth(base: np.ndarray, queries: np.ndarray, docs: list[dict[str, str]],
                   tests: list[Test], k: int = K) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """Per test, `(points admitted, ids, scores)`: the exact fp64 cosine top `k`
    among the points its condition admits, ties by ascending id."""
    groups: dict[tuple[str, str], list[int]] = {}
    for i, t in enumerate(tests):
        groups.setdefault((t.field, t.value), []).append(i)
    rows: dict[tuple[str, str], list[int]] = {g: [] for g in groups}
    for i, d in enumerate(docs):
        for item in d.items():
            if item in rows:
                rows[item].append(i)
    out: dict[int, tuple[int, np.ndarray, np.ndarray]] = {}
    for g, members in groups.items():
        ids = np.array(rows[g])
        scores = unit(queries[[tests[i].query for i in members]]) @ unit(base[ids]).T
        for i, s in zip(members, scores, strict=True):
            top = np.lexsort((ids, -s))[:k]
            out[i] = (len(ids), ids[top], s[top])
    return [out[i] for i in range(len(tests))]


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def write_bundle(src: Path, out: Path, dim: int, arms: dict[str, Arm] | None = None) -> int:
    """Convert the upstream files in `src` to the bundle `out`; the tests written.

    Built beside `out` and renamed into place, so a bundle that exists is whole.
    """
    products = {d["asin"]: payload(d) for d in read_jsonl(src / "details.jsonl")}
    doc_asins, asins = ([r["asin"] for r in read_jsonl(src / f)]
                        for f in ("docs.jsonl", "queries.jsonl"))
    docs = [products[a] for a in doc_asins]
    base = np.memmap(src / "docs.f32", dtype="<f4", mode="r").reshape(-1, dim)
    queries = np.fromfile(src / "queries.f32", dtype="<f4").reshape(-1, dim)
    # Row i of the vectors is line i of the jsonl: another length pairs
    # payloads with the wrong points (§4.3).
    if len(docs) != len(base) or len(asins) != len(queries):
        raise SystemExit(f"{src}: {len(docs)} documents for {len(base)} vectors, "
                         f"{len(asins)} queries for {len(queries)}")
    tests = draw_tests(asins, [products[a] for a in asins], docs, arms)
    truth = filtered_truth(base, queries, docs, tests)

    partial = out.with_name(out.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    np.save(partial / "vectors.npy", base)
    write_jsonl(partial / "payloads.jsonl", docs)
    write_jsonl(partial / "tests.jsonl", [
        {"query": queries[t.query].tolist(),
         "conditions": {"and": [{t.field: {"match": {"value": t.value}}}]},
         "closest_ids": ids.tolist(), "closest_scores": scores.tolist()}
        for t, (_, ids, scores) in zip(tests, truth, strict=True)])
    write_jsonl(partial / "filters.jsonl", [
        {"arm": t.arm, "field": t.field, "value": t.value, "query": t.query, "matches": n}
        for t, (n, _, _) in zip(tests, truth, strict=True)])
    partial.rename(out)
    return len(tests)


def make(path_list: tuple[Path, ...], build: Callable[[], object]) -> None:
    if all(p.exists() for p in path_list):
        print("  present, skipping")
    else:
        build()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle-only", action="store_true",
                    help="stop after the bundle and its check: no fbin, no unfiltered truth")
    paths.add_data_argument(ap)
    args = ap.parse_args()
    paths.use_data_dir(args.data_dir)
    src, bundle = paths.DATA / DATASET, paths.tests_dir(DATASET)
    base, queries, gt = paths.dataset(DATASET)

    headline.step(1, "verify the fetch")
    if subprocess.run([str(paths.checkout_root() / "conformance/datasets/datasets.py"),
                       "verify", DATASET]).returncode:
        print(f"fetch it first: conformance/datasets/datasets.py fetch {DATASET}", file=sys.stderr)
        return 1

    headline.step(2, f"the filtered bundle -> {bundle}")
    make((bundle,), lambda: print(f"  {write_bundle(src, bundle, paths.dim(DATASET)):,} tests"))

    headline.step(3, "the shipped neighbours against the Rust fp64 oracle")
    headline.cargo("dataset-truth-check", "--dataset-dir", bundle,
                   "--metric", paths.metric(DATASET))
    if args.bundle_only:
        return 0

    headline.step(4, "fbin and the unfiltered k=100 truth")
    make((base, queries), lambda: headline.cargo(
        "convert-npy", "--in-dir", bundle, "--out-base", base, "--out-queries", queries,
        partial=(base, queries)))
    gt.parent.mkdir(parents=True, exist_ok=True)
    make((gt,), lambda: headline.cargo(
        "oracle", "--base", base, "--queries", queries, "--metric", paths.metric(DATASET),
        "--k", 100, "--dataset", DATASET, "--out", gt, partial=(gt,)))
    return 0


if __name__ == "__main__":
    sys.exit(main())

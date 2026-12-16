"""What identifies a row: the stamp keys and their hash, the build keys, and
the collections the recall sweeps search.

A leaf: it imports nothing of the harness. `workloads`, `recall` and
`regression` each need some of it, and when it lived in `workloads` and
`recall` the three imported each other in a cycle (`workloads` -> `recall`
-> `regression` -> `workloads`), hidden behind function-local imports. Every
name is re-exported where it used to live.
"""

from __future__ import annotations

import json

#: The `run.json` fields two labels must agree on before their rows can be
#: ratioed. Each changes what the row *is*: a cosine collection is not a Euclid
#: one, a random query is not a dataset query, a Qdrant collection in eight
#: segments below its indexing threshold is a plain scan.
#: `compare.stale_reasons` checks them per label; `stamp_hash` folds them into
#: every row.
#:
#: **A key here has to earn the invalidation of every published row**, since
#: adding one changes `stamp_hash` for all of them. `perf` and `dataset` do not
#: earn it: both are already guarded elsewhere (`perf_set` on the row,
#: `dataset.name` in `stale_reasons`), so adding them would only make unchanged
#: rows report themselves as re-run. `engine_settle` does: it moves the row
#: after an upload by up to 1.7x (Qdrant's W3 went 1,180/2,013/1,402 to
#: 1,951/1,965/1,977 when it landed (findings 44), inverting the headline), and
#: the affected row carries no local signal, so without it `regression.py`
#: serves a 28.16% floor over rows whose spread is 0.66%.
STAMP_KEYS = ["metric", "query_source", "upload_n", "w11_n", "queries",
              "exact_queries", "collection", "ef", "bfb_pin", "engine_settle",
              "oversampling_policy", "w11_append_rate", "client", "w12", "features"]

#: Keys that did *not* earn the invalidation above, so a stamp from before one
#: of them hashes exactly as its rows were hashed when they were measured.
#: `oversampling_policy` (19b1761) names a knob that did not exist before it:
#: every earlier run measured Qdrant's defaults, and nothing about those rows
#: changed. Hashed as `None`, it turned every pre-19b1761 run's own rows into
#: "re-run under a different harness" against its own `run.json`, and the
#: 0921 and 0908 sift1m pages lost every ratio on re-render. Across eras the
#: label-level check still refuses: `None` against `defaults` is STALE.
#: `w11_append_rate` likewise: every run before it recorded no rate, and its
#: rows are still its rows. `client` too: a run before it is still the run it
#: was, and the label-level check refuses a ratio across the two eras.
#: `w12` as well, and a new key rather than `w12_n` hashed: every stamp
#: already records `w12_n`, so hashing it would re-key every published row.
STAMP_KEYS_SINCE = ("oversampling_policy", "w11_append_rate", "client", "w12", "features")


def stamp_hash(stamp: dict) -> str:
    """One row's identity under the harness: `STAMP_KEYS`, hashed.

    `run.json` carries the stamp of the *last* invocation and `rows.json`
    merges rows in place, so after `workloads.py run <uri> <label> W3` the file
    holds one row measured under today's harness beside twenty measured under
    whatever it was before, and the label-level stamp vouches for all of them.
    Each row therefore carries a hash of the stamp it was measured under, so a
    comparison can refuse the rows the stamp does not describe. The `-n` a row
    actually ran with is *not* part of it: qps is a rate, and `--min-duration`
    doubles `-n` for the faster engine only, by design. It is recorded on the
    row (`n_requested`) and noted when it differs from the table's.
    """
    import hashlib
    key = {k: stamp.get(k) for k in STAMP_KEYS
           if k in stamp or k not in STAMP_KEYS_SINCE}
    return hashlib.sha256(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()[:12]


#: The `Result` fields that together name the build a row was measured on.
#: `compare.stale_reasons` refuses a label whose rows carry more than one
#: value of this tuple; the gate is flagged separately (`compare.gate_of`).
#: `visited_set` sits here for the same reason `isa_build` and `optimize` do:
#: two binaries that differ only in `-Dvisited` answer identically and move
#: different amounts of memory, so a label whose rows came from both is a mixed
#: build and `compare.mixed_build_reasons` says so rather than averaging them.
BUILD_KEYS = ("engine_build", "engine_binary", "isa_build", "optimize", "profile",
              "visited_set")


#: The collections §4's search rows actually query, and what each one is.
#: `bench2` is the fp32 collection W3/W4/W5/W9/W10 use; the rest are §6.7's
#: encodings, built by their own upload rows.
COLLECTIONS = {
    "bench2": "fp32",
    "bench6": "SQ8 scalar quantization",
    "bench7": "binary quantization",
    "bench7b2": "binary quantization, 2 bits",
    "bench7b15": "binary quantization, 1.5 bits",
    "bench14t1": "TurboQuant, 1 bit",
    "bench14t15": "TurboQuant, 1.5 bits",
    "bench14t2": "TurboQuant, 2 bits",
    "bench14t4": "TurboQuant, 4 bits",
    "bench8": "product quantization x16",
    # Swept once per grade rather than once: W12's rows differ only in
    # selectivity (`FILTER_GRADES`), and each grade needs its own restricted
    # ground truth. Absent from this map until 2026-09-08, which is why W12
    # was the row §8 refused for having a qps and no recall.
    "bench12": "fp32 with keyword payloads (filtered)",
    # Swept in its own phase, after W16's rows (`workloads.isolated_groups`),
    # against the dataset's own filtered tests rather than our ground truth.
    "bench16": "fp32 with the dataset's own payload, each query under its own condition",
}

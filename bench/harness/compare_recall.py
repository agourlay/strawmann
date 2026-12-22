"""The recall a row is joined to: §6.7's key, and the sweep it names."""

from __future__ import annotations

import recall as recall_mod
from row_lookup import collection_of, recall_joinable_of


def recall_key_of(row: dict, wid: str) -> tuple[str | None, int | None, bool]:
    """(collection, ef, joinable) for a row: from the row itself when it says,
    from §4's table otherwise. `ef` is the row's own and never the table's:
    the table's `ef` today is not what a row measured before it was stated."""
    coll = row.get("collection") or collection_of().get(wid)
    ef = row.get("ef")
    joinable = row.get("recall_joinable", True) and recall_joinable_of().get(wid, True)
    return coll, ef, joinable


def quant_key_of(row: dict) -> recall_mod.QuantParams:
    """The quantization search parameters the row sent; the sweep must match.

    From the row only, never from today's table: a row that predates the
    field sent whatever it sent, and stamping W7's oversampling onto it would
    join a sweep to a measurement it does not describe.

    `recall.QuantParams`, not a second unnamed pair of the same two values:
    §6.7's join key is one thing, and it was spelled `(float | None, bool |
    None)` in this module and named in that one."""
    return recall_mod.QuantParams(row.get("quantization_oversampling"),
                                  row.get("quantization_rescore"))


_RECALL_CACHE: dict[tuple, dict[int, dict]] = {}


def recall_sweep(label: str, dataset: str, collection: str,
                 oversampling: float | None = None,
                 rescore: bool | None = None,
                 grade: str | None = None,
                 acorn: bool | None = None) -> dict[int, dict]:
    key = (label, dataset, collection, oversampling, rescore, grade, acorn)
    if key not in _RECALL_CACHE:
        _RECALL_CACHE[key] = recall_mod.load_recall(label, dataset, collection,
                                                    oversampling, rescore, grade, acorn)
    return _RECALL_CACHE[key]


def recall_point(label: str, dataset: str, row: dict, wid: str) -> dict | None:
    # W15 has no `ef`: its recall is the text-relevance run of the row's own
    # k1/b/filter variant (`recall.load_text_recall`, the sink's join too).
    if wid.startswith("W15"):
        return recall_mod.load_text_recall(label, dataset, wid)
    coll, ef, joinable = recall_key_of(row, wid)
    if not coll or ef is None or not joinable:
        return None
    # The grade comes off the row id: a filtered row is joined only to the
    # sweep of its own condition (W12 point 3), and an unfiltered row only to
    # an unfiltered sweep.
    return recall_sweep(label, dataset, coll, *quant_key_of(row),
                        grade=recall_mod.grade_of(wid), acorn=row.get("acorn")).get(int(ef))


def recall_at(label: str, dataset: str, row: dict, wid: str) -> float | None:
    point = recall_point(label, dataset, row, wid)
    return None if point is None else point.get("recall_at_10")

"""`industrial.py`: the bundle W16 reads, from the upstream files."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import industrial as ind

import paths

ROOTS = ("Tools", "Safety")


def product(i: int) -> dict:
    """Two top categories of two subcategories each; every third has no material."""
    top = ROOTS[i % 2]
    return {"asin": f"A{i}", "categories": ["Industrial & Scientific", top, f"{top} {i % 4}"],
            "details": {"Color": "Light Orange", **({} if i % 3 == 0 else {"Material": "Steel"})}}


ARMS = {"category_2": ind.Arm("category_2", 6),
        "category_2_other": ind.Arm("category_2", 6, other=True),
        "material": ind.Arm("material", 4)}


class Bundle(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src = Path(tmp.name)
        n, nq = 80, 12
        rows = [product(i) for i in range(n + nq)]
        rng = np.random.default_rng(7)
        self.x = rng.normal(size=(n + nq, 4)).astype("<f4")
        self.x[8] = self.x[4]  # a duplicate title: an exact tie
        self.docs, self.queries = rows[:n], rows[n:]
        # Upstream orders the details by neither file.
        ind.write_jsonl(self.src / "details.jsonl", rows[::-1])
        ind.write_jsonl(self.src / "docs.jsonl", [{"asin": r["asin"]} for r in self.docs])
        ind.write_jsonl(self.src / "queries.jsonl", [{"asin": r["asin"]} for r in self.queries])
        self.x[:n].tofile(self.src / "docs.f32")
        self.x[n:].tofile(self.src / "queries.f32")
        self.out = self.src / "bundle"

    def convert(self):
        ind.write_bundle(self.src, self.out, 4, ARMS)
        return (ind.read_jsonl(self.out / "tests.jsonl"),
                ind.read_jsonl(self.out / "filters.jsonl"),
                ind.read_jsonl(self.out / "payloads.jsonl"))

    def test_rows_payloads_and_vectors_line_up(self):
        _, _, payloads = self.convert()
        np.testing.assert_array_equal(np.load(self.out / "vectors.npy"), self.x[:80])
        self.assertEqual(payloads, [ind.payload(r) for r in self.docs])
        self.assertNotIn("material", payloads[0])
        self.assertFalse((self.src / "bundle.partial").exists())

    def test_the_neighbours_are_the_brute_force_top_k_under_the_condition(self):
        tests, filters, payloads = self.convert()
        unit = self.x.astype(np.float64)
        unit /= np.linalg.norm(unit, axis=1, keepdims=True)
        for t, f in zip(tests, filters, strict=True):
            np.testing.assert_array_equal(np.array(t["query"], "<f4"), self.x[80 + f["query"]])
            self.assertEqual(t["conditions"],
                             {"and": [{f["field"]: {"match": {"value": f["value"]}}}]})
            admitted = [i for i, p in enumerate(payloads) if p.get(f["field"]) == f["value"]]
            self.assertEqual(f["matches"], len(admitted))
            want = sorted(admitted, key=lambda i: (-round(float(unit[i] @ unit[80 + f["query"]]), 12), i))
            self.assertEqual(t["closest_ids"], want[:ind.K])
            self.assertEqual(t["closest_scores"], sorted(t["closest_scores"], reverse=True))

    def test_own_arms_take_the_querys_value_and_the_other_arm_another_branchs(self):
        _, filters, _ = self.convert()
        seen = dict.fromkeys(ARMS, 0)
        for f in filters:
            seen[f["arm"]] += 1
            mine = ind.payload(self.queries[f["query"]])
            if ARMS[f["arm"]].other:
                self.assertFalse(f["value"].startswith(mine["category_1"]), f)
            else:
                self.assertEqual(f["value"], mine[f["field"]])
        self.assertEqual(seen, {name: a.tests for name, a in ARMS.items()})

    def test_the_conversion_is_reproducible(self):
        self.convert()
        first = (self.out / "tests.jsonl").read_bytes()
        self.out.rename(self.src / "earlier")
        self.convert()
        self.assertEqual((self.out / "tests.jsonl").read_bytes(), first)

    def test_an_arm_that_cannot_be_filled_and_misaligned_files_are_refused(self):
        with self.assertRaisesRegex(SystemExit, "material: 8 queries"):
            ind.write_bundle(self.src, self.out, 4, {"material": ind.Arm("material", 9)})
        self.x[:79].tofile(self.src / "docs.f32")
        with self.assertRaisesRegex(SystemExit, "80 documents for 79 vectors"):
            ind.write_bundle(self.src, self.out, 4, ARMS)
        self.assertFalse(self.out.exists())


class Payload(unittest.TestCase):
    def test_only_stated_strings_are_kept(self):
        self.assertEqual(ind.payload({"asin": "x", "categories": [], "details": {}}), {})
        self.assertEqual(ind.payload({"categories": ["Root", "A"],
                                      "details": {"Color": " ", "Material": {"a": 1}}}),
                         {"category_1": "A"})


class Registration(unittest.TestCase):
    """The converter, the harness and the descriptor describe one corpus."""

    def test_the_arms_are_the_descriptors_and_w16s(self):
        reg = json.loads((Path(__file__).resolve().parents[2]
                          / "conformance/datasets/datasets.json").read_text())
        entry = next(d for d in reg if d["name"] == ind.DATASET)
        spec = paths.FILTERED_TESTS[ind.DATASET]
        self.assertEqual(sum(a.tests for a in ind.ARMS.values()), entry["n_queries"])
        self.assertEqual(50_000 % entry["n_queries"], 0)
        self.assertEqual(dict(spec.fields), entry["payload_schema"])
        self.assertEqual({a.field for a in ind.ARMS.values()}, set(entry["payload_schema"]))
        self.assertEqual((spec.tar_dir, spec.k), (entry["bundle"], ind.K))
        self.assertIn(ind.DATASET, paths.runnable())


if __name__ == "__main__":
    unittest.main()

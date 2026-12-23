"""The mutant list must keep up with the source it edits."""

import tempfile
import unittest
from pathlib import Path

import model_mutants as mm


class MutantTests(unittest.TestCase):
    def test_every_mutant_still_applies(self):
        for mutant in mm.load():
            with self.subTest(mutant["name"]):
                source = (mm.ROOT / mutant["file"]).read_text()
                self.assertNotEqual(mm.mutate(source, mutant), source)

    def test_names_are_unique(self):
        names = [m["name"] for m in mm.load()]
        self.assertEqual(len(names), len(set(names)))

    def test_a_text_that_moved_or_repeats_is_refused(self):
        mutant = {"name": "m", "file": "f", "old": "a", "new": "b"}
        for source in ("xyz", "a a"):
            with self.assertRaises(ValueError):
                mm.mutate(source, mutant)

    def test_a_result_is_judged_against_its_entry(self):
        known, plain = {"missed": "no such index"}, {}
        hit, other = {"live": (True, "x")}, {"simulator": (False, "timed out")}
        for mutant, failed, expected in ((plain, hit, True), (plain, {}, False), (plain, hit | other, True),
                                         (known, {}, True), (known, hit, False),
                                         (plain, other, False), (known, other, False)):
            with self.subTest(mutant=mutant, failed=failed):
                self.assertIs(mm.verdict(mutant, failed)[1], expected)

    def test_only_a_saved_failure_is_a_catch(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(mm.judge(0, "", Path(d)))
            self.assertEqual(mm.judge(1, "seed 1 ok\nError: no port\n", Path(d)), (False, "Error: no port"))
            self.assertEqual(mm.judge(None, "noise", Path(d)), (False, "timed out"))
            (Path(d) / "seed-3").mkdir()
            (Path(d) / "seed-3/error.txt").write_text("round 88\n\nCaused by:\n    0: vector value\n")
            for code in (1, None):
                self.assertEqual(mm.judge(code, "noise", Path(d)), (True, "0: vector value"))


if __name__ == "__main__":
    unittest.main()

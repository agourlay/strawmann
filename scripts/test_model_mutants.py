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
        for mutant, caught, expected in ((plain, {"live": "x"}, True), (plain, {}, False),
                                         (known, {}, True), (known, {"live": "x"}, False)):
            with self.subTest(mutant=mutant, caught=caught):
                self.assertIs(mm.verdict(mutant, caught)[1], expected)

    def test_the_reason_is_the_saved_cause_or_the_last_line(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(mm.reason("seed 1 ok\nError: no port\n", Path(d)), "Error: no port")
            (Path(d) / "seed-3").mkdir()
            (Path(d) / "seed-3/error.txt").write_text("round 88\n\nCaused by:\n    0: vector value\n")
            self.assertEqual(mm.reason("noise", Path(d)), "0: vector value")


if __name__ == "__main__":
    unittest.main()

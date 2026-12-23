"""`snowball_rs_to_zig.py` on small generated-Rust shapes.

    python3 -m unittest discover -s scripts -p 'test_*.py'

The full check is the Zig stemmer tests against the crate's vocabulary; these
pin the translation's own rules and its refusals, offline.
"""

from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import snowball_rs_to_zig as s

TABLE = [
    "static A_0: &'static [Among<Context>; 2] = &[",
    'Among("ss", -1, 2, None),',
    'Among("ies", -1, 1, None),',
    "];",
]
GROUPING = ["static G_v: &'static [u8; 4] = &[17, 65, 16, 1];"]
FN = [
    "fn r_shortv(env: &mut SnowballEnv, context: &mut Context) -> bool {",
    "    let v_1 = env.limit - env.cursor;",
    "    if !env.out_grouping_b(G_v, 97, 121) {",
    "        return false;",
    "    }",
    "    return true;",
    "}",
]
STEM = [
    "pub fn stem(env: &mut SnowballEnv) -> bool {",
    "    let mut context = &mut Context {",
    "        b_Y_found: false,",
    "        i_p2: 0,",
    "    };",
    "    if !r_shortv(env, context) {",
    "        return false;",
    "    }",
    "    return true;",
    "}",
]


class TranslateTests(unittest.TestCase):
    def test_tables_groupings_and_functions_translate(self):
        out = s.translate(TABLE + GROUPING + FN + STEM, "english.rs")
        # The source is whatever path was given: no version is claimed for it.
        self.assertNotRegex(out.partition("const")[0], r"\d+\.\d+\.\d+")
        self.assertIn('.{ .s = "ies", .substring_i = -1, .result = 1 },', out)
        self.assertIn("const G_v = [_]u8{ 17, 65, 16, 1 };", out)
        self.assertIn("fn r_shortv(env: *Env, ctx: *Context) bool {", out)
        # Zig refuses an unused local or parameter; generated Rust does not.
        self.assertIn("    _ = ctx;", out)
        self.assertIn("    _ = v_1;", out)
        self.assertIn("    if (!env.out_grouping_b(&G_v, 97, 121)) {", out)
        self.assertIn("    var context = Context{ .b_Y_found = false, .i_p2 = 0 };", out)
        self.assertIn("    if (!r_shortv(env, ctx)) {", out)
        self.assertTrue(out.endswith("}\n"))

    def test_an_unknown_line_shape_is_refused_with_its_place(self):
        bad = [*FN[:2], "    env.do_something_new();", *FN[2:]]
        with self.assertRaisesRegex(s.Untranslatable, r"english\.rs:3: no rule for"):
            s.translate(bad, "english.rs")

    def test_a_table_holding_other_than_it_declares_is_refused(self):
        with self.assertRaisesRegex(s.Untranslatable, "A_0 declares 2 entries and holds 1"):
            s.translate(TABLE[:2] + TABLE[3:], "english.rs")

    def test_an_among_entry_with_a_routine_is_refused(self):
        table = [*TABLE[:1], 'Among("ss", -1, 2, Some(&r_x)),', *TABLE[2:]]
        with self.assertRaisesRegex(s.Untranslatable, "an among entry with a routine"):
            s.translate(table, "english.rs")

    def test_a_file_ending_inside_a_function_is_refused_not_an_index_error(self):
        with self.assertRaisesRegex(s.Untranslatable, "ends inside"):
            s.translate(FN[:3], "english.rs")

    def test_a_malformed_context_field_is_refused_with_its_place(self):
        bad = [*STEM[:2], "        b_Y_found false,", *STEM[3:]]
        with self.assertRaisesRegex(s.Untranslatable, r"english\.rs:3: a context field"):
            s.translate(bad, "english.rs")

    def test_main_reports_a_refusal_and_exits_nonzero(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "english.rs"
            src.write_text("\n".join([*FN[:2], "    env.do_something_new();", *FN[2:]]))
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertEqual(s.main(["snowball_rs_to_zig.py", str(src)]), 1)
        self.assertIn("english.rs:3: no rule for", err.getvalue())

    def test_main_without_a_source_prints_usage_and_exits_2(self):
        self.assertEqual(s.main(["snowball_rs_to_zig.py"]), 2)


if __name__ == "__main__":
    unittest.main()

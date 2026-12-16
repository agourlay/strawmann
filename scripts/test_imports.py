"""Keep local imports acyclic, including test helpers and deferred imports."""

from __future__ import annotations

import ast
import graphlib
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ImportTests(unittest.TestCase):
    def assert_acyclic(self, graph):
        try:
            graphlib.TopologicalSorter(graph).prepare()
        except graphlib.CycleError as exc:
            self.fail("Import cycle through " + " -> ".join(map(str, exc.args[1])))

    def test_zig_modules(self):
        graph = {}
        for path in (ROOT / "src").rglob("*.zig"):
            # Only literal source imports. Ignore documentation and the
            # standard library and generated build options.
            source = re.sub(r"//.*", "", path.read_text())
            graph[path.relative_to(ROOT)] = {
                (path.parent / name).resolve().relative_to(ROOT)
                for name in re.findall(r'@import\("([^"]+\.zig)"\)', source)
            }
        self.assert_acyclic(graph)

    def test_harness_modules(self):
        paths = {p.stem: p for p in (ROOT / "bench/harness").glob("*.py")}
        graph = {}
        for name, path in paths.items():
            imports = set()
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.Import):
                    imports.update(alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom):
                    imports.add(node.module)
            graph[name] = paths.keys() & imports
        self.assert_acyclic(graph)

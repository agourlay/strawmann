#!/usr/bin/env python3
"""Shared report fixtures."""

from __future__ import annotations

import importlib
import importlib.util
import tempfile
import unittest
from pathlib import Path

from harness_fixtures import CONF_T3, Fixture, _reload, _sweep, good_stamp


class ReportCase(unittest.TestCase):
    """A case that needs `report`: skipped outside the uv project, which alone
    has jinja2, pandas and plotly; `cls.report` is the module."""

    @classmethod
    def setUpClass(cls):
        try:
            # Imported to find out whether they are installed, not to use
            # them: this suite skips rather than fails outside the uv project.
            import jinja2  # noqa: F401
            import pandas  # noqa: F401
            import plotly  # noqa: F401
        except ImportError as e:  # the uv project only
            raise unittest.SkipTest(
                "report.py needs the uv project (jinja2/pandas/plotly)") from e
        cls.report = importlib.import_module("report")


    def _pair(self, tmp: Path, a_rows, b_rows, stamp_a=None, stamp_b=None,
              conf_a=CONF_T3, conf_b=CONF_T3, sw_a=None, sw_b=None,
              colls=None):
        tmp = Path(tempfile.mkdtemp(dir=tmp))   # a fresh root per pair
        fx = Fixture(tmp)
        mods = _reload(tmp)
        report = importlib.reload(self.report)
        sw = [("recall.sift1m.bench2.json", _sweep("bench2", "sift1m", 0.98))]
        fx.label("a", a_rows, stamp_a or good_stamp(), conf_a,
                 sw if sw_a is None else sw_a, collections=colls)
        fx.label("b", b_rows, stamp_b or good_stamp(), conf_b,
                 sw if sw_b is None else sw_b, collections=colls)
        mods["compare"]._RECALL_CACHE.clear()
        runs = [report.load_run("a"), report.load_run("b")]
        return report, runs, report.frame(runs)

    @staticmethod
    def _section(html: str, wid: str) -> str:
        return html.split(f'id="wl-{wid}"', 1)[1].split("</section>", 1)[0]

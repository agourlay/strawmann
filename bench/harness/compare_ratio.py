"""What a ratio cell can hold: a number, a word, or the refusal of one."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum


def fmt_ratio(v: float) -> str:
    """A ratio as every table prints it: three significant figures from 10x
    up, two decimals below. "18,908.49x" carried six digits of a figure whose
    first two were the finding."""
    if v >= 100:
        return f"{v:,.0f}x"
    return f"{v:.1f}x" if v >= 10 else f"{v:.2f}x"


class Ratio(str):
    """`Row.ratio`: the cell's text (`1.23x`, `parity`, `saturated`, `-`)
    with the original number retained for calculations."""
    value: float | None

    @classmethod
    def measured(cls, value: float) -> Ratio:
        r = super().__new__(cls, fmt_ratio(value))
        r.value = value
        return r

    @classmethod
    def of(cls, text: str) -> Ratio:
        """Read a preformatted cell, including legacy report input."""
        if isinstance(text, cls):
            return text
        r = super().__new__(cls, text)
        try:
            r.value = float(text[:-1].replace(",", "")) if text.endswith("x") else None
        except ValueError:
            r.value = None
        return r


@dataclass(frozen=True)
class Refused:
    reason: str


@dataclass(frozen=True)
class Measured:
    value: float


class ComparisonStatus(StrEnum):
    parity = "parity"
    saturated = "saturated"
    short = "short of offer"
    offered = "offered"


@dataclass(frozen=True)
class Unavailable:
    """Missing or incomparable ratio. Individual measurements may still be useful."""


Outcome = Measured | Refused | Unavailable | ComparisonStatus


def band_side(ratio: float, band: float) -> int:
    """+1 above `band`, -1 below it, 0 inside: symmetric in log space.

    `abs(ratio - 1) <= band` was not: at band 0.21 it called 0.80x parity and
    the same pair swapped, 1.25x, a ratio. strawmANN is column a, so Qdrant
    leads were absorbed into parity more easily than strawmANN's. Here 1.21x
    and 1/1.21x sit on the band's two edges alike.
    """
    edge = math.log1p(band)
    x = math.log(ratio)
    return (x > edge) - (x < -edge)

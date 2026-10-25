"""Disproportionality statistics and the two baseline signal rules (DSI-5).

Given the 2x2 table for one drug-event pair

                      event E   not event E
        drug D           a          b
        other drugs      c          d

we compute PRR, ROR, the 95% confidence interval of ROR, and chi-square,
then apply two standard signal-detection rules:

  Baseline 1 (B1) - Evans rule (Evans et al., 2001):
        a >= 3  AND  PRR >= 2  AND  chi-square >= 4
  Baseline 2 (B2) - ROR confidence-interval rule (van Puijenbroek et al., 2002):
        a >= 3  AND  lower bound of the 95% CI of ROR > 1

Our system's flag step (algorithm step 4) uses B1 OR B2.
All numbers are computed here in code - never by the AI agents.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

MIN_REPORTS = 3


@dataclass
class SignalStats:
    a: int
    b: int
    c: int
    d: int
    prr: float | None
    ror: float | None
    ror_low: float | None
    ror_high: float | None
    chi2: float | None
    b1_evans: bool
    b2_ror_ci: bool

    @property
    def combined(self) -> bool:
        """Our step-4 flag: B1 OR B2."""
        return self.b1_evans or self.b2_ror_ci

    def to_dict(self) -> dict:
        out = asdict(self)
        out["combined"] = self.combined
        return out


def prr(a: int, b: int, c: int, d: int) -> float | None:
    """Proportional reporting ratio = [a/(a+b)] / [c/(c+d)]."""
    if a + b == 0 or c == 0 or c + d == 0:
        return None
    return (a / (a + b)) / (c / (c + d))


def ror_with_ci(a: int, b: int, c: int, d: int, z: float = 1.96) -> tuple[float | None, float | None, float | None]:
    """Reporting odds ratio = (a*d)/(b*c), with its 95% CI on the log scale.

    SE(ln ROR) = sqrt(1/a + 1/b + 1/c + 1/d). Undefined (None) if any cell is 0.
    """
    if min(a, b, c, d) == 0:
        return None, None, None
    ror = (a * d) / (b * c)
    se = math.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    return ror, math.exp(math.log(ror) - z * se), math.exp(math.log(ror) + z * se)


def chi_square(a: int, b: int, c: int, d: int) -> float | None:
    """Pearson chi-square (1 degree of freedom, no continuity correction)."""
    n = a + b + c + d
    row1, row2, col1, col2 = a + b, c + d, a + c, b + d
    if 0 in (n, row1, row2, col1, col2):
        return None
    return n * (a * d - b * c) ** 2 / (row1 * row2 * col1 * col2)


def evaluate(a: int, b: int, c: int, d: int) -> SignalStats:
    """All statistics plus both baseline flags for one 2x2 table."""
    p = prr(a, b, c, d)
    r, lo, hi = ror_with_ci(a, b, c, d)
    x2 = chi_square(a, b, c, d)
    b1 = a >= MIN_REPORTS and p is not None and x2 is not None and p >= 2 and x2 >= 4
    b2 = a >= MIN_REPORTS and lo is not None and lo > 1
    return SignalStats(a, b, c, d, p, r, lo, hi, x2, bool(b1), bool(b2))
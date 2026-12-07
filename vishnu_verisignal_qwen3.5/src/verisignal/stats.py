"""Disproportionality statistics from a 2x2 table of report counts."""
from __future__ import annotations

import math


def disproportionality(a: int, b: int, c: int, d: int, **_) -> dict[str, float | None]:
    """ROR with 95% CI, PRR and Pearson chi-squared. Adds 0.5 to every cell when any cell is zero."""
    if min(a, b, c, d) == 0:
        a, b, c, d = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    ror = (a * d) / (b * c)
    se = math.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    lo, hi = math.exp(math.log(ror) - 1.96 * se), math.exp(math.log(ror) + 1.96 * se)
    prr = (a / (a + b)) / (c / (c + d))
    n = a + b + c + d
    chi2 = n * (a * d - b * c) ** 2 / ((a + b) * (c + d) * (a + c) * (b + d))
    return {"ror": ror, "ror_lo": lo, "ror_hi": hi, "prr": prr, "chi2": chi2}


def ror_flag(counts: dict, min_cases: int = 1) -> bool:
    """Signal when the lower bound of the ROR's 95% CI is above 1 (and at least `min_cases` reports)."""
    return counts["a"] >= min_cases and disproportionality(**counts)["ror_lo"] > 1


def evans_flag(counts: dict) -> bool:
    """Evans et al. (2001): at least 3 reports, PRR >= 2 and chi-squared >= 4."""
    s = disproportionality(**counts)
    return counts["a"] >= 3 and s["prr"] >= 2 and s["chi2"] >= 4

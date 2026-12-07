"""Tests for the statistics module and the two baselines (DSI-5)."""
from dsi.stats.disproportionality import chi_square, evaluate, prr, ror_with_ci

# Real numbers: ciprofloxacin + aortic aneurysm, FAERS reports up to 2017-12-31
CIPRO = (42, 41_699, 4_728, 8_569_372)


def test_prr():
    assert round(prr(*CIPRO), 2) == 1.82


def test_ror_and_ci():
    ror, low, high = ror_with_ci(*CIPRO)
    assert round(ror, 2) == 1.83
    assert round(low, 2) == 1.35 and round(high, 2) == 2.47


def test_chi_square():
    assert round(chi_square(*CIPRO), 1) == 15.5


def test_cipro_missed_by_b1_flagged_by_b2():
    s = evaluate(*CIPRO)
    assert s.b1_evans is False   # PRR 1.82 is below 2
    assert s.b2_ror_ci is True   # lower CI 1.35 is above 1
    assert s.combined is True


def test_strong_signal_flagged_by_both():
    s = evaluate(30, 970, 100, 99_900)
    assert s.b1_evans and s.b2_ror_ci


def test_fewer_than_three_reports_never_flagged():
    s = evaluate(2, 10, 1, 100_000)
    assert not s.b1_evans and not s.b2_ror_ci


def test_zero_reports_does_not_crash():
    s = evaluate(0, 100, 50, 10_000)
    assert s.ror is None and not s.combined


    # ---------------- 5 real examples, checked against hand calculations ----------------
import pytest

# (a, b, c, d) from FAERS (reports/eda_summary.json) and the values worked out by hand:
# PRR = [a/(a+b)] / [c/(c+d)],  ROR = ad/bc,  CI = exp(ln ROR +/- 1.96*sqrt(1/a+1/b+1/c+1/d))
FIVE_EXAMPLES = [
    # name,                        a,     b,      c,      d,          PRR,  ROR,  low,  high
    ("ciprofloxacin + aortic aneurysm", 42,  41_699,  4_728,  8_569_372, 1.82, 1.83, 1.35, 2.47),
    ("montelukast + suicidal ideation", 1_631, 77_802, 53_672, 10_158_769, 3.91, 3.97, 3.78, 4.17),
    ("semaglutide + ileus",             15,  16_104,  9_304, 15_596_042, 1.56, 1.56, 0.94, 2.59),
    ("levetiracetam + DRESS",           764, 97_916, 17_318, 15_769_776, 7.06, 7.11, 6.61, 7.64),
]


@pytest.mark.parametrize("name,a,b,c,d,exp_prr,exp_ror,exp_low,exp_high", FIVE_EXAMPLES)
def test_matches_hand_calculation(name, a, b, c, d, exp_prr, exp_ror, exp_low, exp_high):
    s = evaluate(a, b, c, d)
    assert round(s.prr, 2) == exp_prr
    assert round(s.ror, 2) == exp_ror
    assert round(s.ror_low, 2) == exp_low and round(s.ror_high, 2) == exp_high


def test_fifth_example_zero_reports_has_no_ror():
    # fezolinetant + drug-induced liver injury: 0 reports a year before the warning
    s = evaluate(0, 184, 21_627, 17_321_432)
    assert s.ror is None and s.ror_low is None
    assert not s.b1_evans and not s.b2_ror_ci
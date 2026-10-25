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
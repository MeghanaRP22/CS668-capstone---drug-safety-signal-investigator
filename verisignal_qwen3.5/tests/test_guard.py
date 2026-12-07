"""Specialist number check (method multi_guard): which numbers in an agent's answer count as verified."""
from verisignal.agents.multi import check_numbers

COUNTS = {"cutoff_date": "2012-03-31", "drug": "Zaleplon", "event": "Nightmares", "a": 3, "b": 131, "c": 8043,
          "d": 2715578, "n": 2723755, "ror": 7.732, "ror_lo": 2.461, "ror_hi": 24.29, "prr": 7.581, "chi2": 17.184}
TREND = {"cutoff_date": "2012-03-31", "reports_per_year": {"2004": 0, "2005": 0, "2006": 0, "2007": 1, "2008": 1,
                                                           "2009": 0, "2010": 1, "2011": 0, "2012": 0}}


def test_numbers_from_the_tool_pass():
    assert check_numbers("There are 3 reports [E1]; ROR 7.73 (95% CI 2.46 to 24.29), above 1.", [COUNTS]) == []


def test_correct_total_of_yearly_counts_passes():
    assert check_numbers("3 reports in total from 2007 to 2010 [E2].", [TREND]) == []


def test_wrong_total_is_flagged():
    # the real error from the single-agent run: one report each in 2007, 2008 and 2010 is 3, not 4
    assert check_numbers("4 reports between 2004 and 2012 [E2].", [TREND]) == ["4"]


def test_invented_statistic_is_flagged():
    assert check_numbers("The p-value is 0.0000086 [E1].", [COUNTS]) == ["0.0000086"]


def test_evidence_ids_are_not_numbers():
    assert check_numbers("See [E1] and E2.", [COUNTS]) == []

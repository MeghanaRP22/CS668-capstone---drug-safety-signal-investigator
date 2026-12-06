"""Verdict rule: a deterministic guardrail on the final verdict (method multi_rule).

The verifier checks each claim against its evidence, but not whether the verdict follows from the evidence. The
pilot found reports with the verdict "known" although the label in force at the cut-off did not list the event.
This rule enforces the decision guide given to every agent (common.REPORT_GUIDE) in code:

    known        only if the label in force at the cut-off lists the event (and always then)
    new signal   only if the event is not on that label AND there is a statistical signal (ROR 95% CI lower
                 bound above 1) or at least one article
    insufficient whenever the event is not on the label

A verdict outside the allowed set is replaced: by the only allowed verdict if there is one, otherwise by "new signal"
when the model's own score is at least 0.5 and "insufficient" when it is lower. The score itself is never changed,
so the rule can alter detections (sensitivity, false alarms) but not the ranking (AUC).

The rule reads only the run's own tool results from the evidence ledger, and it runs after everything else, so
applying it to stored runs gives exactly what a run with the rule switched on would have produced.
"""
from __future__ import annotations

VERDICTS = ("known", "new signal", "insufficient")


def allowed_verdicts(results: list[dict]) -> tuple[set[str], dict]:
    """The verdicts the evidence allows, and the facts used. `results` are the tool results of one run."""
    labels = [r for r in results if "found_label" in r]
    counts = [r for r in results if all(k in r for k in "abcd")]
    lit = [r for r in results if "total" in r and "articles" in r]
    if not labels:
        return set(VERDICTS), {"reason": "no label evidence, rule not applied"}
    in_label = any(bool(r.get("event_in_label")) for r in labels)
    signal = any(bool(r.get("ror_signal")) for r in counts)
    articles = max((int(r.get("total") or 0) for r in lit), default=0)
    facts = {"event_in_label": in_label, "ror_signal": signal, "articles": articles}
    if in_label:
        return {"known"}, facts
    return ({"insufficient", "new signal"} if (signal or articles > 0) else {"insufficient"}), facts


def apply_verdict_rule(report: dict, results: list[dict]) -> tuple[dict, dict | None]:
    """Return the report with a rule-consistent verdict, and a record of the change (None if none was needed)."""
    allowed, facts = allowed_verdicts(results)
    verdict = report.get("verdict")
    if verdict in allowed:
        return report, None
    if len(allowed) == 1:
        new = next(iter(allowed))
    else:
        new = "new signal" if float(report.get("score") or 0) >= 0.5 else "insufficient"
    fix = {"from": verdict, "to": new, "allowed": sorted(allowed), **facts}
    return {**report, "verdict": new, "verdict_before_rule": verdict}, fix
